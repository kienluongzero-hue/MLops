"""Check the raw dataset before training and write a JSON report."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_params
from .features import FEATURES, NUMERIC_FEATURES, TARGET, select_features

DEFAULT_DATA = Path("data/raw/ai4i2020.csv")
DEFAULT_OUTPUT = Path("reports/data_validation.json")


def validate(data_path=DEFAULT_DATA, output_path=DEFAULT_OUTPUT):
    frame = pd.read_csv(data_path)
    x, y = select_features(frame)  # schema, nulls, Type values, binary target
    limits = load_params()["validate"]
    rate = float(y.mean())
    errors = []
    if not limits["min_failure_rate"] <= rate <= limits["max_failure_rate"]:
        errors.append(f"failure rate {rate:.4f} outside [{limits['min_failure_rate']}, {limits['max_failure_rate']}]")
    if (x[["Air temperature [K]", "Process temperature [K]"]] <= 0).any().any():
        errors.append("temperatures must be positive")
    if (x[["Torque [Nm]", "Tool wear [min]"]] < 0).any().any():
        errors.append("torque and tool wear must be non-negative")
    report = {
        "rows": len(frame),
        "duplicate_rows": int(frame.duplicated(subset=FEATURES + [TARGET]).sum()),
        "failure_rate": rate,
        "numeric_ranges": {c: [float(x[c].min()), float(x[c].max())] for c in NUMERIC_FEATURES},
        "errors": errors,
        "status": "failed" if errors else "ok",
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if errors:
        raise ValueError("Data validation failed: " + "; ".join(errors))
    print(json.dumps({"status": report["status"], "rows": report["rows"], "failure_rate": rate}))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    validate(args.data, args.output)


if __name__ == "__main__":
    main()
