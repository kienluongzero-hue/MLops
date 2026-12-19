import json

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("xgboost")

from predictive_maintenance.features import FEATURES, STATES, TARGET  # noqa: E402
from predictive_maintenance.train import train  # noqa: E402

PARAMS = {
    "seed": 7,
    "split": {"test_size": 0.2, "validation_size": 0.2},
    "train": {
        "selection_metric": "macro_f1",
        "alert_beta": 2,
        "threshold_grid": {"start": 0.05, "stop": 0.95, "num": 19},
        "models": {
            "logistic_regression": {"C": 1.0, "max_iter": 500},
            "random_forest": {"n_estimators": 20, "min_samples_leaf": 2},
            "xgboost": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.3,
                        "subsample": 1.0, "colsample_bytree": 1.0},
        },
    },
    "mlflow": {"experiment": "test", "registered_model": "test-model", "alias": "champion"},
}


def _synthetic(rows_per_state):
    """Each failure state shifts a different sensor, so the classes are learnable."""
    rng = np.random.default_rng(0)
    shift = {"No Failure": {}, "TWF": {"Tool wear [min]": 120}, "HDF": {"Air temperature [K]": 6},
             "PWF": {"Rotational speed [rpm]": 900}, "OSF": {"Torque [Nm]": 25}}
    frames = []
    for state, count in rows_per_state.items():
        frame = pd.DataFrame({
            "Type": rng.choice(["L", "M", "H"], size=count),
            "Air temperature [K]": rng.normal(300, 1, count),
            "Process temperature [K]": rng.normal(310, 1, count),
            "Rotational speed [rpm]": rng.normal(1500, 100, count),
            "Torque [Nm]": rng.normal(40, 5, count),
            "Tool wear [min]": rng.integers(0, 120, count),
        })
        for column, delta in shift[state].items():
            frame[column] = frame[column] + delta
        frame[TARGET] = state
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_training_selects_registers_and_exports_a_multiclass_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    data = tmp_path / "labelled.csv"
    _synthetic({"No Failure": 400, "TWF": 40, "HDF": 40, "PWF": 40, "OSF": 40}).to_csv(data, index=False)

    result = train(data, tmp_path / "model.joblib", tmp_path / "metrics.json",
                   tmp_path / "reference.csv", tmp_path / "plots", params=PARAMS)

    assert result["selected_model"] in {"logistic_regression", "random_forest", "xgboost"}
    assert result["model_version"] == "test-model/1"
    assert set(result["test"]["per_class"]) == set(STATES)
    assert np.asarray(result["test"]["confusion_matrix"]).shape == (len(STATES), len(STATES))
    assert result["test"]["macro_f1"] > 0.8
    assert json.loads((tmp_path / "metrics.json").read_text()) == result

    bundle = joblib.load(tmp_path / "model.joblib")
    assert bundle["states"] == STATES
    probabilities = bundle["model"].predict_proba(pd.read_csv(tmp_path / "reference.csv").head(5))
    assert probabilities.shape == (5, len(STATES))
    assert list(pd.read_csv(tmp_path / "reference.csv").columns) == FEATURES
    assert (tmp_path / "plots" / "confusion_test.csv").is_file()

    from mlflow.tracking import MlflowClient
    version = MlflowClient().get_model_version_by_alias("test-model", "champion")
    assert str(version.version) == "1"
    assert float(version.tags["threshold"]) == result["threshold"]


def test_training_refuses_a_state_with_too_few_records(tmp_path):
    data = tmp_path / "labelled.csv"
    _synthetic({"No Failure": 200, "TWF": 5, "HDF": 40, "PWF": 40, "OSF": 40}).to_csv(data, index=False)
    with pytest.raises(ValueError, match="at least"):
        train(data, tmp_path / "m.joblib", tmp_path / "m.json", tmp_path / "r.csv", tmp_path / "p", params=PARAMS)
