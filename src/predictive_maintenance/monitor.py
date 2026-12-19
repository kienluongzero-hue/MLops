"""Compare an incoming feature batch with the training reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import load_params
from .features import FEATURES, NUMERIC_FEATURES, PRODUCT_TYPES, STATES

DEFAULT_REFERENCE = Path("artifacts/reference.csv")
DEFAULT_OUTPUT = Path("artifacts/monitoring/report.json")
CATEGORIES = PRODUCT_TYPES
DEFAULT_THRESHOLDS = {"min_rows": 100, "ks_threshold": 0.20, "p_value_threshold": 0.01, "tv_threshold": 0.10}


def _thresholds(thresholds):
    if thresholds is not None:
        return {**DEFAULT_THRESHOLDS, **thresholds}
    try:
        return {**DEFAULT_THRESHOLDS, **load_params()["monitor"]}
    except FileNotFoundError:
        return dict(DEFAULT_THRESHOLDS)


def _read(path):
    """Read a CSV batch or the API prediction log (JSON lines)."""
    path = Path(path)
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def _prediction_summary(frame):
    """Share of each predicted state and of alerts, when the batch comes from the API log."""
    if "predicted_state" not in frame.columns:
        return None
    counts = frame["predicted_state"].value_counts()
    summary = {"state_share": {state: float(counts.get(state, 0) / len(frame)) for state in STATES}}
    if "alert" in frame.columns:
        summary["alert_rate"] = float(frame["alert"].astype(bool).mean())
    if "model_version" in frame.columns:
        summary["model_versions"] = sorted(frame["model_version"].astype(str).unique().tolist())
    return summary


def _read_features(path):
    frame = _read(path)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    if frame.empty:
        raise ValueError(f"No rows in {path}")
    return frame


def _valid_numeric(series):
    values = pd.to_numeric(series, errors="coerce")
    valid = values.notna() & np.isfinite(values)
    return values[valid].to_numpy(dtype=float), int((~valid).sum())


def compare(reference_path, current_path, output_path=DEFAULT_OUTPUT, thresholds=None):
    limits = _thresholds(thresholds)
    ks_threshold, p_value_threshold = limits["ks_threshold"], limits["p_value_threshold"]
    tv_threshold, min_rows = limits["tv_threshold"], limits["min_rows"]
    reference = _read_features(reference_path)[FEATURES]
    current_batch = _read_features(current_path)
    current = current_batch[FEATURES]
    features = {}
    quality_issues = {}
    drifted = []

    reference_types = reference["Type"]
    if not reference_types.isin(CATEGORIES).all():
        raise ValueError("Reference contains invalid Type values")
    current_types = current["Type"]
    invalid_types = int((~current_types.isin(CATEGORIES)).sum())
    if invalid_types:
        quality_issues["Type"] = invalid_types
    reference_frequencies = reference_types.value_counts(normalize=True)
    current_frequencies = current_types[current_types.isin(CATEGORIES)].value_counts(normalize=True)
    if current_frequencies.empty:
        tv_distance = None
        type_drift = False
    else:
        tv_distance = float(sum(
            abs(reference_frequencies.get(category, 0.0) - current_frequencies.get(category, 0.0))
            for category in CATEGORIES
        ) / 2)
        type_drift = tv_distance >= tv_threshold
    features["Type"] = {
        "method": "total_variation_distance",
        "statistic": tv_distance,
        "threshold": tv_threshold,
        "invalid_rows": invalid_types,
        "drift_detected": type_drift,
    }
    if type_drift:
        drifted.append("Type")

    for name in NUMERIC_FEATURES:
        baseline, bad_reference = _valid_numeric(reference[name])
        if bad_reference:
            raise ValueError(f"Reference contains invalid values in {name}")
        observed, invalid = _valid_numeric(current[name])
        if invalid:
            quality_issues[name] = invalid
        if len(observed) == 0:
            statistic = p_value = None
            feature_drift = False
            current_mean = None
        else:
            test = ks_2samp(baseline, observed, method="auto")
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
            feature_drift = statistic >= ks_threshold and p_value < p_value_threshold
            current_mean = float(observed.mean())
        features[name] = {
            "method": "kolmogorov_smirnov",
            "statistic": statistic,
            "p_value": p_value,
            "threshold": ks_threshold,
            "p_value_threshold": p_value_threshold,
            "reference_mean": float(baseline.mean()),
            "current_mean": current_mean,
            "invalid_rows": invalid,
            "drift_detected": feature_drift,
        }
        if feature_drift:
            drifted.append(name)

    if len(current) < min_rows:
        quality_issues["minimum_batch_rows"] = min_rows - len(current)
    report = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_detected": bool(drifted),
        "drifted_features": drifted,
        "data_quality_alert": bool(quality_issues),
        "quality_issues": quality_issues,
        "status": "alert" if drifted or quality_issues else "ok",
        "features": features,
    }
    predictions = _prediction_summary(current_batch)
    if predictions is not None:
        report["predictions"] = predictions
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    summary_keys = ("status", "current_rows", "drifted_features", "quality_issues")
    print(json.dumps({key: report[key] for key in summary_keys}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--current", type=Path, required=True, help="CSV batch or API log (.jsonl)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    compare(args.reference, args.current, args.output)


if __name__ == "__main__":
    main()
