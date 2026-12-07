import pandas as pd
import pytest

from predictive_maintenance.validate import validate


def _frame(failures, rows=200):
    frame = pd.DataFrame(
        {
            "Type": ["L"] * rows,
            "Air temperature [K]": 300.0,
            "Process temperature [K]": 310.0,
            "Rotational speed [rpm]": 1500,
            "Torque [Nm]": 40.0,
            "Tool wear [min]": 10,
            "Machine failure": 0,
        }
    )
    frame.loc[: failures - 1, "Machine failure"] = 1
    return frame


def test_valid_dataset_passes(tmp_path):
    _frame(6).to_csv(tmp_path / "d.csv", index=False)
    report = validate(tmp_path / "d.csv", tmp_path / "r.json")
    assert report["status"] == "ok"
    assert (tmp_path / "r.json").is_file()


def test_failure_rate_out_of_range_fails(tmp_path):
    _frame(100).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="failure rate"):
        validate(tmp_path / "d.csv", tmp_path / "r.json")
    assert '"failed"' in (tmp_path / "r.json").read_text()
