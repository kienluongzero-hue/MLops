"""Write the model card: version, provenance, environment, input ranges and metrics."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from .config import load_params
from .features import FEATURES, NUMERIC_FEATURES
from .provenance import environment, file_md5, git_state, model_version

DEFAULT_DATA = Path("data/raw/ai4i2020.csv")
DEFAULT_MODEL = Path("artifacts/model.joblib")
DEFAULT_METRICS = Path("artifacts/metrics.json")
DEFAULT_REFERENCE = Path("artifacts/reference.csv")
DEFAULT_CARD = Path("artifacts/model_card.json")


def build_card(data_path, model_path, metrics_path, reference_path, params=None):
    params = params or load_params()
    bundle = joblib.load(model_path)
    if bundle["features"] != FEATURES:
        raise ValueError("Bundle features do not match the feature contract")
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    reference = pd.read_csv(reference_path)
    sha, dirty = git_state()
    data_md5 = file_md5(data_path)
    return {
        "model_version": model_version(sha, data_md5),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sha,
        "git_dirty": dirty,
        "data_md5": data_md5,
        "data_sha256": params["data"]["sha256"],
        "selected_model": metrics["selected_model"],
        "threshold": bundle["threshold"],
        "calibration": metrics["calibration"],
        "features": FEATURES,
        "input_ranges": {
            name: [float(reference[name].min()), float(reference[name].max())] for name in NUMERIC_FEATURES
        },
        "input_types": sorted(reference["Type"].unique().tolist()),
        "environment": environment(),
        "metrics": {
            "cv": {name: values["average_precision"] for name, values in metrics["validation"].items()},
            "test": {k: v for k, v in metrics["test"].items() if isinstance(v, (int, float))},
            "test_confidence_interval_95": metrics["test"].get("confidence_interval_95"),
        },
        "params": {key: params[key] for key in ("seed", "split", "cv", "threshold", "calibration")},
    }


def package(
    data_path=DEFAULT_DATA,
    model_path=DEFAULT_MODEL,
    metrics_path=DEFAULT_METRICS,
    reference_path=DEFAULT_REFERENCE,
    card_path=DEFAULT_CARD,
):
    card = build_card(data_path, model_path, metrics_path, reference_path)
    card_path = Path(card_path)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"Model card {card['model_version']} written to {card_path}")
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    args = parser.parse_args()
    package(args.data, args.model, args.metrics, args.reference, args.card)


if __name__ == "__main__":
    main()
