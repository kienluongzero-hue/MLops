"""Batch prediction without HTTP: read a CSV of readings, write probabilities and decisions."""

import argparse
import os
from pathlib import Path

import pandas as pd

from .bundle import ModelBundle
from .features import FEATURES

DEFAULT_MODEL = Path("artifacts/model.joblib")


def predict_file(input_path, output_path, model_path=None):
    bundle = ModelBundle.load(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL))
    frame = pd.read_csv(input_path)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {missing}")
    if frame[FEATURES].isna().any().any():
        raise ValueError("Input contains missing values in required columns")
    probabilities = bundle.model.predict_proba(frame[FEATURES])[:, 1]
    result = frame.copy()
    result["failure_probability"] = probabilities
    result["predicted_failure"] = probabilities >= bundle.threshold
    result["model_version"] = bundle.version
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Scored {len(result)} rows ({int(result['predicted_failure'].sum())} alerts) -> {output_path}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()
    predict_file(args.input, args.output, args.model)


if __name__ == "__main__":
    main()
