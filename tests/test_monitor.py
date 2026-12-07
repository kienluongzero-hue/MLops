import numpy as np
import pandas as pd

from predictive_maintenance.monitor import compare


def _reference():
    rng = np.random.default_rng(42)
    rows = 300
    return pd.DataFrame(
        {
            "Type": rng.choice(["L", "M", "H"], size=rows, p=[0.5, 0.3, 0.2]),
            "Air temperature [K]": rng.normal(300, 2, rows),
            "Process temperature [K]": rng.normal(310, 2, rows),
            "Rotational speed [rpm]": rng.normal(1500, 100, rows),
            "Torque [Nm]": rng.normal(40, 10, rows),
            "Tool wear [min]": rng.integers(0, 240, rows),
        }
    )


def _compare(tmp_path, reference, current):
    reference_path = tmp_path / "reference.csv"
    current_path = tmp_path / "current.csv"
    output_path = tmp_path / "report.json"
    reference.to_csv(reference_path, index=False)
    current.to_csv(current_path, index=False)
    report = compare(reference_path, current_path, output_path)
    assert output_path.is_file()
    return report


def test_same_distribution_has_no_alert(tmp_path):
    reference = _reference()
    report = _compare(tmp_path, reference, reference.copy())
    assert report["status"] == "ok"
    assert report["drifted_features"] == []


def test_shifted_batch_identifies_changed_features(tmp_path):
    reference = _reference()
    current = reference.copy()
    current["Air temperature [K]"] += 5
    current["Type"] = "H"
    report = _compare(tmp_path, reference, current)
    assert report["status"] == "alert"
    assert "Air temperature [K]" in report["drifted_features"]
    assert "Type" in report["drifted_features"]


def test_invalid_values_raise_quality_alert(tmp_path):
    reference = _reference()
    current = reference.copy()
    current.loc[0, "Type"] = "unknown"
    current.loc[1, "Torque [Nm]"] = np.nan
    report = _compare(tmp_path, reference, current)
    assert report["data_quality_alert"]
    assert report["quality_issues"] == {"Type": 1, "Torque [Nm]": 1}


def test_psi_is_zero_for_identical_and_large_for_shifted_distributions():
    from predictive_maintenance.monitor import psi

    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert psi(base, base) == 0.0
    assert psi(base, rng.normal(0, 1, 5000)) < 0.05
    assert psi(base, rng.normal(2, 1, 5000)) > 0.5


def test_numeric_features_report_psi_and_it_can_trigger_drift(tmp_path):
    reference = _reference()
    shifted = _reference().copy()
    shifted["Torque [Nm]"] += 25.0
    report = _compare(tmp_path, reference, shifted)
    assert report["features"]["Torque [Nm]"]["psi"] > 0.2
    assert "Torque [Nm]" in report["drifted_features"]


class _ScoreModel:
    def __init__(self, level):
        self.level = level
        self.threshold = 0.5
        self.version = "test-version"
        self.model = self

    def predict_proba(self, frame):
        p = np.full(len(frame), self.level)
        return np.column_stack([1 - p, p])


def test_prediction_drift_detects_alert_rate_and_score_shift(tmp_path):
    from predictive_maintenance.monitor import prediction_drift

    rng = np.random.default_rng(1)
    reference = np.clip(rng.beta(0.3, 8, 4000), 0, 1)
    same = np.clip(rng.beta(0.3, 8, 500), 0, 1)
    shifted = np.clip(rng.beta(2, 8, 500), 0, 1)
    assert not prediction_drift(reference, 0.5, same)["drift_detected"]
    result = prediction_drift(reference, 0.2, shifted)
    assert result["drift_detected"] and result["current_alert_rate"] > result["reference_alert_rate"]


def test_compare_scores_batch_with_model_and_flags_prediction_drift(tmp_path):
    reference = _reference()
    current = _reference().sample(150, random_state=0)
    scores = np.full(300, 0.02)
    quiet = compare_with_model(tmp_path, reference, current, _ScoreModel(0.02), scores)
    assert quiet["predictions"]["drift_detected"] is False and quiet["model_version"] == "test-version"
    loud = compare_with_model(tmp_path, reference, current, _ScoreModel(0.9), scores)
    assert loud["status"] == "alert" and "prediction_scores" in loud["drifted_features"]


def compare_with_model(tmp_path, reference, current, model, scores):
    reference.to_csv(tmp_path / "r.csv", index=False)
    current.to_csv(tmp_path / "c.csv", index=False)
    return compare(tmp_path / "r.csv", tmp_path / "c.csv", tmp_path / "o.json", model=model, reference_scores=scores)


def test_monitoring_report_is_logged_to_mlflow(tmp_path):
    import mlflow

    from predictive_maintenance.monitor import log_to_mlflow

    report = compare_with_model(
        tmp_path, _reference(), _reference().sample(150, random_state=0), _ScoreModel(0.02), np.full(300, 0.02)
    )
    log_to_mlflow(report, tracking_uri=f"sqlite:///{tmp_path / 'm.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'm.db'}")
    runs = mlflow.search_runs(experiment_names=["monitoring"])
    assert len(runs) == 1 and runs.iloc[0]["tags.status"] == "ok"
    assert "metrics.psi_Torque Nm" in runs.columns


def test_cli_exits_with_status_2_on_alert_when_requested(tmp_path):
    import subprocess
    import sys

    reference = _reference()
    shifted = _reference().copy()
    shifted["Air temperature [K]"] += 8.0
    reference.to_csv(tmp_path / "r.csv", index=False)
    shifted.to_csv(tmp_path / "c.csv", index=False)
    base = [
        sys.executable,
        "-m",
        "predictive_maintenance.monitor",
        "--reference",
        str(tmp_path / "r.csv"),
        "--current",
        str(tmp_path / "c.csv"),
        "--output",
        str(tmp_path / "o.json"),
    ]
    assert subprocess.run(base, capture_output=True).returncode == 0
    assert subprocess.run([*base, "--fail-on-alert"], capture_output=True).returncode == 2
