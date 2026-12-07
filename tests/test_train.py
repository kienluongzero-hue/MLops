import json

import joblib
import pytest

from predictive_maintenance.features import FEATURES
from predictive_maintenance.train import candidates, select_model


def test_training_writes_all_artifacts_with_expected_schema(trained):
    root, result = trained
    for name in ("model.joblib", "metrics.json", "reference.csv"):
        assert (root / name).is_file()
    saved = json.loads((root / "metrics.json").read_text())
    assert saved["selected_model"] in {"logistic_regression", "random_forest", "xgboost"}
    assert saved["threshold_source"] == "out_of_fold"
    assert 0.05 <= saved["threshold"] <= 0.95
    assert set(saved["calibration"]) == {"method", "applied", "brier_uncalibrated", "brier_calibrated"}
    assert saved["split_rows"]["train"] + saved["split_rows"]["test"] == saved["dataset_rows"]
    interval = saved["test"]["confidence_interval_95"]["average_precision"]
    assert interval[0] <= interval[1]
    for values in saved["validation"].values():
        assert values["average_precision_std"] >= 0


def test_saved_bundle_predicts_probabilities(trained, synthetic_frame):
    root, _ = trained
    bundle = joblib.load(root / "model.joblib")
    assert bundle["features"] == FEATURES
    proba = bundle["model"].predict_proba(synthetic_frame[FEATURES].head(20))[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_training_is_reproducible(trained, tmp_path, synthetic_frame, fast_params, monkeypatch):
    from predictive_maintenance.train import train

    _, first = trained
    data = tmp_path / "d.csv"
    synthetic_frame.to_csv(data, index=False)
    monkeypatch.chdir(tmp_path)
    second = train(data, tmp_path / "m.joblib", tmp_path / "x.json", tmp_path / "r.csv", params=fast_params)
    assert second["selected_model"] == first["selected_model"]
    assert second["threshold"] == pytest.approx(first["threshold"])
    assert second["test"]["average_precision"] == pytest.approx(first["test"]["average_precision"], abs=1e-6)


def test_select_model_prefers_simpler_model_within_one_standard_error():
    summary = {
        "logistic_regression": {"mean": 0.40, "std": 0.05, "n": 5},
        "random_forest": {"mean": 0.78, "std": 0.10, "n": 5},
        "xgboost": {"mean": 0.80, "std": 0.10, "n": 5},
    }
    assert select_model(summary, "one_se") == "random_forest"
    assert select_model(summary, "best") == "xgboost"


def test_xgboost_class_weight_is_derived_from_data(fast_params):
    import pandas as pd

    y = pd.Series([0] * 90 + [1] * 10)
    assert candidates(y, fast_params)["xgboost"].get_params()["scale_pos_weight"] == pytest.approx(9.0)
