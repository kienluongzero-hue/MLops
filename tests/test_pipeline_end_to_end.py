import json

from predictive_maintenance.monitor import compare
from predictive_maintenance.report import export
from predictive_maintenance.simulate import simulate


def test_simulate_monitor_and_report_agree_with_trained_model(trained, synthetic_frame, tmp_path):
    root, _ = trained
    data = tmp_path / "data.csv"
    synthetic_frame.to_csv(data, index=False)
    normal_csv = simulate(data, tmp_path / "normal.csv", rows=200)
    drift_csv = simulate(data, tmp_path / "drifted.csv", rows=200, drift=True)
    normal = compare(root / "reference.csv", normal_csv, tmp_path / "normal.json")
    shifted = compare(root / "reference.csv", drift_csv, tmp_path / "drifted.json")
    assert normal["status"] == "ok"
    assert shifted["status"] == "alert"
    assert {"Type", "Air temperature [K]", "Torque [Nm]"} <= set(shifted["drifted_features"])

    evidence = export(
        data,
        root / "model.joblib",
        root / "metrics.json",
        tmp_path / "normal.json",
        tmp_path / "drifted.json",
        tmp_path / "out",
    )
    assert (tmp_path / "out" / "evidence.md").is_file()
    assert json.loads((tmp_path / "out" / "evidence.json").read_text())["metrics"] == evidence["metrics"]
