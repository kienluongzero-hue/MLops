import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from predictive_maintenance.api import app
from predictive_maintenance.bundle import ModelBundle
from predictive_maintenance.config import load_params
from predictive_maintenance.features import FEATURES
from predictive_maintenance.predict import predict_file


class _Fake:
    def predict_proba(self, frame):
        return np.tile([0.9, 0.1], (len(frame), 1))


@pytest.fixture
def fake_api(monkeypatch):
    monkeypatch.setattr(
        "predictive_maintenance.api.load_model",
        lambda: ModelBundle(_Fake(), 0.5, list(FEATURES), {"model_version": "t"}),
    )
    return TestClient(app)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kind=st.sampled_from(["L", "M", "H"]),
    air=st.floats(min_value=1, max_value=1000, allow_nan=False),
    process=st.floats(min_value=1, max_value=1000, allow_nan=False),
    speed=st.integers(min_value=1, max_value=100_000),
    torque=st.floats(min_value=0, max_value=1000, allow_nan=False),
    wear=st.integers(min_value=0, max_value=100_000),
)
def test_any_valid_reading_is_scored_without_server_error(fake_api, kind, air, process, speed, torque, wear):
    response = fake_api.post(
        "/predict",
        json={
            "type": kind,
            "air_temperature": air,
            "process_temperature": process,
            "rotational_speed": speed,
            "torque": torque,
            "tool_wear": wear,
        },
    )
    assert response.status_code == 200
    assert 0.0 <= response.json()["failure_probability"] <= 1.0


def test_single_reading_latency_budget_with_real_model(trained, synthetic_frame):
    """Course deployment lesson: state a latency budget and test it (generous, to be CI-safe)."""
    root, _ = trained
    bundle = ModelBundle.load(root / "model.joblib")
    row = synthetic_frame[FEATURES].head(1)
    bundle.model.predict_proba(row)  # warm-up
    timings = []
    for _ in range(30):
        started = time.perf_counter()
        bundle.model.predict_proba(row)
        timings.append(time.perf_counter() - started)
    assert np.median(timings) < 0.25


def test_batch_cli_scores_csv_and_records_version(trained, synthetic_frame, tmp_path):
    root, _ = trained
    synthetic_frame[FEATURES].head(25).to_csv(tmp_path / "in.csv", index=False)
    result = predict_file(tmp_path / "in.csv", tmp_path / "out.csv", root / "model.joblib")
    saved = pd.read_csv(tmp_path / "out.csv")
    assert len(saved) == 25 and {"failure_probability", "predicted_failure", "model_version"} <= set(saved.columns)
    assert result["failure_probability"].between(0, 1).all()


def test_batch_cli_rejects_missing_columns(trained, tmp_path):
    root, _ = trained
    pd.DataFrame({"Type": ["L"]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        predict_file(tmp_path / "bad.csv", tmp_path / "o.csv", root / "model.joblib")


def test_params_file_environment_variable_selects_params(monkeypatch, tmp_path):
    alt = tmp_path / "p.yaml"
    alt.write_text("seed: 7\n")
    monkeypatch.setenv("PARAMS_FILE", str(alt))
    assert load_params()["seed"] == 7
    monkeypatch.delenv("PARAMS_FILE")
    assert load_params()["seed"] == 42


def test_ci_report_renders_markdown_from_real_metrics(trained):
    import json

    from predictive_maintenance.ci_report import render

    root, _ = trained
    text = render(json.loads((root / "metrics.json").read_text()))
    assert text.startswith("## Model report") and "| Actually failed |" in text and "95% CI" in text


def test_params_are_found_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PARAMS_FILE", raising=False)
    assert load_params()["seed"] == 42


def _key_paths(mapping, prefix=""):
    paths = set()
    for key, value in mapping.items():
        paths.add(prefix + key)
        if isinstance(value, dict):
            paths |= _key_paths(value, prefix + key + ".")
    return paths


def test_ci_params_have_the_same_keys_as_main_params():
    """CI runs with params.ci.yaml; a key missing there only fails on GitHub, so check parity here."""
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1]
    main = yaml.safe_load((root / "params.yaml").read_text())
    ci = yaml.safe_load((root / "params.ci.yaml").read_text())
    assert _key_paths(main) == _key_paths(ci)
