"""Compare an incoming feature batch with the training reference."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .config import load_params
from .features import FEATURES, NUMERIC_FEATURES

DEFAULT_REFERENCE = Path("artifacts/reference.csv")
DEFAULT_OUTPUT = Path("artifacts/monitoring/report.json")
DEFAULT_SCORES = Path("artifacts/oof_scores.csv")
CATEGORIES = ("L", "M", "H")
_MONITOR = load_params()["monitor"]
MIN_ROWS = _MONITOR["min_rows"]
KS_THRESHOLD = _MONITOR["ks_threshold"]
P_VALUE_THRESHOLD = _MONITOR["p_value_threshold"]
TV_THRESHOLD = _MONITOR["tv_threshold"]
PSI_THRESHOLD = _MONITOR["psi_threshold"]
PSI_BINS = _MONITOR["psi_bins"]
ALERT_RATE_RATIO = _MONITOR["alert_rate_ratio"]
SCORE_BANDS = _MONITOR["score_bands"]


def _read_features(path):
    frame = pd.read_csv(path)
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    if frame.empty:
        raise ValueError(f"No rows in {path}")
    return frame[FEATURES]


def _valid_numeric(series):
    values = pd.to_numeric(series, errors="coerce")
    valid = values.notna() & np.isfinite(values)
    return values[valid].to_numpy(dtype=float), int((~valid).sum())


def psi(baseline, observed, bins=PSI_BINS, edges=None):
    """Population stability index; quantile bins of the baseline unless explicit edges are given."""
    if edges is None:
        edges = np.unique(np.quantile(baseline, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.asarray(edges, dtype=float)
    base = np.bincount(np.searchsorted(edges, baseline, side="right"), minlength=len(edges) + 1) / len(baseline)
    seen = np.bincount(np.searchsorted(edges, observed, side="right"), minlength=len(edges) + 1) / len(observed)
    base, seen = np.clip(base, 1e-4, None), np.clip(seen, 1e-4, None)
    return float(np.sum((seen - base) * np.log(seen / base)))


def prediction_drift(reference_scores, threshold, current_scores):
    """Compare the model's output distribution and alert rate with the out-of-fold reference."""
    reference_scores = np.asarray(reference_scores, dtype=float)
    current_scores = np.asarray(current_scores, dtype=float)
    test = ks_2samp(reference_scores, current_scores)
    reference_rate = float((reference_scores >= threshold).mean())
    current_rate = float((current_scores >= threshold).mean())
    low, high = reference_rate / ALERT_RATE_RATIO, reference_rate * ALERT_RATE_RATIO
    rate_drift = len(current_scores) >= MIN_ROWS and not low <= current_rate <= high
    band_psi = psi(reference_scores, current_scores, edges=SCORE_BANDS)
    score_drift = band_psi >= PSI_THRESHOLD
    return {
        "method": "banded_psi + alert_rate_ratio",
        "bands": list(SCORE_BANDS),
        "ks_statistic_info": float(test.statistic),
        "p_value": float(test.pvalue),
        "threshold": float(threshold),
        "reference_alert_rate": reference_rate,
        "current_alert_rate": current_rate,
        "alert_rate_bounds": [low, high],
        "psi": band_psi,
        "score_drift_detected": bool(score_drift),
        "alert_rate_drift_detected": bool(rate_drift),
        "drift_detected": bool(score_drift or rate_drift),
    }


def compare(reference_path, current_path, output_path=DEFAULT_OUTPUT, model=None, reference_scores=None):
    """Compare a batch with the training reference.

    model: optional ModelBundle used to score the batch for prediction-drift monitoring.
    reference_scores: out-of-fold probabilities (array or CSV path with a 'probability' column).
    """
    reference = _read_features(reference_path)
    current = _read_features(current_path)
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
        tv_distance = float(
            sum(
                abs(reference_frequencies.get(category, 0.0) - current_frequencies.get(category, 0.0))
                for category in CATEGORIES
            )
            / 2
        )
        type_drift = tv_distance >= TV_THRESHOLD
    features["Type"] = {
        "method": "total_variation_distance",
        "statistic": tv_distance,
        "threshold": TV_THRESHOLD,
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
            statistic = p_value = feature_psi = None
            feature_drift = False
            current_mean = None
        else:
            test = ks_2samp(baseline, observed, method="auto")
            statistic = float(test.statistic)
            p_value = float(test.pvalue)
            feature_psi = psi(baseline, observed)
            feature_drift = (statistic >= KS_THRESHOLD and p_value < P_VALUE_THRESHOLD) or feature_psi >= PSI_THRESHOLD
            current_mean = float(observed.mean())
        features[name] = {
            "method": "kolmogorov_smirnov",
            "statistic": statistic,
            "p_value": p_value,
            "threshold": KS_THRESHOLD,
            "p_value_threshold": P_VALUE_THRESHOLD,
            "psi": feature_psi,
            "psi_threshold": PSI_THRESHOLD,
            "reference_mean": float(baseline.mean()),
            "current_mean": current_mean,
            "invalid_rows": invalid,
            "drift_detected": feature_drift,
        }
        if feature_drift:
            drifted.append(name)

    if len(current) < MIN_ROWS:
        quality_issues["minimum_batch_rows"] = MIN_ROWS - len(current)
    predictions = None
    if model is not None and reference_scores is not None and not quality_issues.keys() - {"minimum_batch_rows"}:
        if not isinstance(reference_scores, np.ndarray | pd.Series | list):
            reference_scores = pd.read_csv(reference_scores)["probability"].to_numpy()
        scored = current.dropna()
        if len(scored):
            predictions = prediction_drift(reference_scores, model.threshold, model.model.predict_proba(scored)[:, 1])
            if predictions["drift_detected"]:
                drifted.append("prediction_scores")
    report = {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_detected": bool(drifted),
        "drifted_features": drifted,
        "data_quality_alert": bool(quality_issues),
        "quality_issues": quality_issues,
        "status": "alert" if drifted or quality_issues else "ok",
        "features": features,
        "predictions": predictions,
        "model_version": getattr(model, "version", None),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {key: report[key] for key in ("status", "current_rows", "drifted_features", "quality_issues")}, indent=2
        )
    )
    return report


def _metric_name(name):
    """MLflow metric names cannot contain brackets (column names like 'Torque [Nm]')."""
    return re.sub(r"[^A-Za-z0-9_.\- :/]", "", name).strip()


def log_to_mlflow(report, tracking_uri="sqlite:///mlflow.db"):
    """Keep a history of monitoring runs so drift can be followed over time."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("monitoring")
    with mlflow.start_run(run_name=report["status"]):
        mlflow.set_tags({"status": report["status"], "model_version": str(report.get("model_version"))})
        mlflow.log_metrics(
            {"current_rows": report["current_rows"], "drifted_features": len(report["drifted_features"])}
        )
        mlflow.log_metrics(
            {
                f"psi_{_metric_name(name)}": entry["psi"]
                for name, entry in report["features"].items()
                if entry.get("psi") is not None
            }
        )
        if report.get("predictions"):
            mlflow.log_metrics(
                {
                    "alert_rate": report["predictions"]["current_alert_rate"],
                    "score_ks": report["predictions"]["ks_statistic_info"],
                    "score_psi": report["predictions"]["psi"],
                }
            )
        mlflow.log_dict(report, "monitoring_report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", type=Path, default=None, help="model.joblib; enables prediction-drift monitoring")
    parser.add_argument("--reference-scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--log-mlflow", action="store_true", help="record the report in the 'monitoring' experiment")
    parser.add_argument("--fail-on-alert", action="store_true", help="exit with status 2 when status is 'alert'")
    args = parser.parse_args()
    model = None
    if args.model is not None:
        from .bundle import ModelBundle

        model = ModelBundle.load(args.model)
    scores = args.reference_scores if model is not None else None
    report = compare(args.reference, args.current, args.output, model=model, reference_scores=scores)
    if args.log_mlflow:
        log_to_mlflow(report)
    if args.fail_on_alert and report["status"] == "alert":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
