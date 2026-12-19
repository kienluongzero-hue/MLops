"""Validate the raw CSV and assign one failure state per record."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .features import assign_failure_states

DEFAULT_RAW = Path("data/raw/ai4i2020.csv")
DEFAULT_OUTPUT = Path("data/processed/ai4i_failure_states.csv")
DEFAULT_SUMMARY = Path("artifacts/label_summary.json")


def prepare(raw_path=DEFAULT_RAW, output_path=DEFAULT_OUTPUT, summary_path=DEFAULT_SUMMARY):
    raw = pd.read_csv(raw_path)
    labelled, summary = assign_failure_states(raw)
    output_path, summary_path = Path(output_path), Path(summary_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    labelled.to_csv(output_path, index=False, lineterminator="\n")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps({key: summary[key] for key in ("labelled_rows", "state_counts")}, indent=2))
    return labelled, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.summary)


if __name__ == "__main__":
    main()
