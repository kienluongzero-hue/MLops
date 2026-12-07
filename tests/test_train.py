import json

import joblib
import numpy as np
import pandas as pd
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


def test_mlflow_run_is_traceable_and_model_registered(trained):
    import mlflow

    root, result = trained
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias("predictive-maintenance", "champion")
    run = client.get_run(version.run_id)
    assert {"git_sha", "git_dirty", "data_md5"} <= set(run.data.tags)
    assert run.data.params["selected"] == "True"
    assert run.data.metrics["test_average_precision"] == pytest.approx(result["test"]["average_precision"])


def test_pipeline_can_overfit_a_tiny_sample(synthetic_frame):
    """Debugging sanity check from the course: if a flexible model cannot fit 60 rows, the pipeline is broken."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score

    from predictive_maintenance.features import select_features
    from predictive_maintenance.train import make_pipeline

    x, y = select_features(synthetic_frame)
    positives = y[y == 1].index[:15]
    negatives = y[y == 0].index[:45]
    index = positives.union(negatives)
    model = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=0)).fit(x.loc[index], y.loc[index])
    assert average_precision_score(y.loc[index], model.predict_proba(x.loc[index])[:, 1]) > 0.99


@pytest.mark.parametrize("model_name", ["logistic_regression", "random_forest", "xgboost"])
def test_each_candidate_outputs_valid_probabilities(model_name, synthetic_frame, fast_params):
    from predictive_maintenance.features import select_features
    from predictive_maintenance.train import make_pipeline

    x, y = select_features(synthetic_frame)
    model = make_pipeline(candidates(y, fast_params)[model_name]).fit(x.head(600), y.head(600))
    proba = model.predict_proba(x.tail(100))
    assert proba.shape == (100, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert proba.sum(axis=1) == pytest.approx(1.0)


def test_physical_features_follow_the_dataset_definitions():
    from predictive_maintenance.features import DERIVED_FEATURES, add_physical_features

    frame = pd.DataFrame(
        [
            {
                "Type": "L",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 100,
            }
        ]
    )
    out = add_physical_features(frame)
    assert out["Temperature difference [K]"].iloc[0] == pytest.approx(10.0)
    assert out["Power [W]"].iloc[0] == pytest.approx(40.0 * 1500 * 2 * np.pi / 60)
    assert out["Wear x torque [min Nm]"].iloc[0] == pytest.approx(4000.0)
    assert set(DERIVED_FEATURES) <= set(out.columns) and set(frame.columns) <= set(out.columns)
    assert not set(DERIVED_FEATURES) & set(frame.columns)


@pytest.mark.parametrize("physical", [True, False])
def test_pipeline_accepts_only_raw_columns_with_or_without_physical_features(physical, synthetic_frame):
    from sklearn.linear_model import LogisticRegression

    from predictive_maintenance.features import FEATURES, select_features
    from predictive_maintenance.train import make_pipeline

    x, y = select_features(synthetic_frame)
    model = make_pipeline(LogisticRegression(max_iter=500), physical=physical).fit(x.head(800), y.head(800))
    assert list(x.columns) == FEATURES
    assert model.predict_proba(x.tail(5)).shape == (5, 2)
    assert ("derive" in model.named_steps) is physical
