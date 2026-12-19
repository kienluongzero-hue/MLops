import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from predictive_maintenance.api import app, load_model
from predictive_maintenance.decision import decide
from predictive_maintenance.features import (
    FAILURE_MODES,
    FEATURES,
    NO_FAILURE,
    STATES,
    TARGET,
    assign_failure_states,
    select_features,
)

READING = {"type": "L", "air_temperature": 298.1, "process_temperature": 308.6,
           "rotational_speed": 1551, "torque": 42.8, "tool_wear": 0}


def _raw(rows):
    base = {"UDI": 0, "Type": "L", "Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 100,
            "Machine failure": 0, **{mode: 0 for mode in FAILURE_MODES}}
    return pd.DataFrame([{**base, "UDI": index + 1, **row} for index, row in enumerate(rows)])


def test_failure_state_rules():
    raw = _raw([
        {},                                                        # healthy
        {"Machine failure": 1, "HDF": 1},                          # single mode
        {"Machine failure": 1, "PWF": 1, "OSF": 1},                # priority PWF > OSF
        {"Machine failure": 1, "TWF": 1, "PWF": 1, "OSF": 1},      # priority TWF first
        {"Machine failure": 1, "HDF": 1, "OSF": 1},                # priority HDF > OSF
        {"RNF": 1},                                                # random failure only -> No Failure
        {"Machine failure": 1, "TWF": 1, "RNF": 1},                # RNF never wins over a learnable mode
        {"Machine failure": 1},                                    # unexplained -> excluded
    ])
    labelled, summary = assign_failure_states(raw)
    assert labelled[TARGET].tolist() == [NO_FAILURE, "HDF", "PWF", "TWF", "HDF", NO_FAILURE, "TWF"]
    assert summary["excluded_unexplained_failures"] == 1
    assert summary["excluded_udi"] == [8]
    assert summary["rnf_only_rows_as_no_failure"] == 1
    assert summary["multi_mode_rows"] == 3
    assert sum(summary["state_counts"].values()) == len(labelled) == 7


def test_failure_mode_flags_never_become_features():
    labelled, _ = assign_failure_states(_raw([{"Machine failure": 1, "OSF": 1}]))
    x, y = select_features(labelled)
    assert list(x.columns) == FEATURES
    assert not set(FAILURE_MODES + ["Machine failure", "UDI"]) & set(x.columns)
    assert y.tolist() == [STATES.index("OSF")]


def test_non_binary_flags_are_rejected():
    with pytest.raises(ValueError, match="binary"):
        assign_failure_states(_raw([{"HDF": 2}]))


def test_missing_feature_fails_before_training():
    with pytest.raises(ValueError, match="Missing required columns"):
        select_features(pd.DataFrame({TARGET: [NO_FAILURE]}))


def test_unknown_state_is_rejected():
    labelled, _ = assign_failure_states(_raw([{}]))
    labelled[TARGET] = "RNF"
    with pytest.raises(ValueError, match=TARGET):
        select_features(labelled)


def test_decision_rule_names_most_likely_failure_mode_only_when_alerting():
    probabilities = np.array([
        [0.90, 0.02, 0.05, 0.02, 0.01],  # P(failure) 0.10 < 0.5 -> No Failure
        [0.30, 0.10, 0.40, 0.15, 0.05],  # alert -> HDF
        [0.45, 0.20, 0.05, 0.05, 0.25],  # alert -> OSF beats TWF
    ])
    assert decide(probabilities, 0.5).tolist() == [0, 2, 4]


class FakeModel:
    def __init__(self, rows):
        self.rows = rows

    def predict_proba(self, frame):
        assert list(frame.columns) == FEATURES
        return np.array(self.rows[: len(frame)])


@pytest.fixture
def fake_bundle(monkeypatch, tmp_path):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    bundle = {"model": FakeModel([[0.2, 0.05, 0.6, 0.1, 0.05], [0.95, 0.01, 0.02, 0.01, 0.01]]),
              "threshold": 0.6, "states": STATES, "model_version": "test/1", "model_name": "fake"}
    monkeypatch.setattr("predictive_maintenance.api.load_model", lambda: bundle)
    return log


def test_api_returns_failure_state_and_logs(fake_bundle):
    response = TestClient(app).post("/predict", json=READING)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_state"] == "HDF"
    assert body["alert"] is True
    assert body["failure_probability"] == pytest.approx(0.8)
    assert list(body["state_probabilities"]) == STATES
    assert body["model_version"] == "test/1"
    logged = [json.loads(line) for line in fake_bundle.read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1
    assert logged[0]["predicted_state"] == "HDF"
    assert set(FEATURES) <= set(logged[0])


def test_batch_endpoint(fake_bundle):
    response = TestClient(app).post("/predict/batch", json={"readings": [READING, READING]})
    assert response.status_code == 200
    states = [item["predicted_state"] for item in response.json()["predictions"]]
    assert states == ["HDF", NO_FAILURE]


def test_invalid_reading_is_rejected(fake_bundle):
    response = TestClient(app).post("/predict", json={**READING, "type": "X"})
    assert response.status_code == 422


def test_model_info(fake_bundle):
    response = TestClient(app).get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_version"] == "test/1"
    assert list(response.json()["states"]) == STATES


def test_health_reports_missing_artifact(monkeypatch):
    load_model.cache_clear()
    monkeypatch.setenv("MODEL_PATH", "missing-model.joblib")
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    load_model.cache_clear()


def test_unwritable_log_does_not_block_prediction(fake_bundle, monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    monkeypatch.setenv("PREDICTION_LOG", str(blocker / "predictions.jsonl"))
    response = TestClient(app).post("/predict", json=READING)
    assert response.status_code == 200
