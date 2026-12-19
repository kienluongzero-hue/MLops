"""Train failure-state classifiers, record experiments, and export the selected model."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from .config import load_params
from .decision import decide, failure_probability
from .features import FEATURES, NUMERIC_FEATURES, STATES, select_features
from .splits import split_dataset

DEFAULT_DATA = Path("data/processed/ai4i_failure_states.csv")
DEFAULT_MODEL = Path("artifacts/model.joblib")
DEFAULT_METRICS = Path("artifacts/metrics.json")
DEFAULT_SCORES = Path("artifacts/scores.json")
DEFAULT_REFERENCE = Path("artifacts/reference.csv")
DEFAULT_PLOTS = Path("artifacts/plots")
LABELS = list(range(len(STATES)))
# Logistic Regression and Random Forest take class_weight; XGBoost needs per-row weights.
NEEDS_SAMPLE_WEIGHT = {"xgboost"}
MIN_RECORDS_PER_STATE = 10
# MLflow saves sklearn models with skops, which refuses types it cannot audit. These are the
# types each candidate needs; the models are produced by this pipeline, so they are trusted.
SKOPS_TRUSTED_TYPES = {
    "logistic_regression": [],
    "random_forest": ["sklearn.tree._tree.Tree"],
    "xgboost": ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"],
}


def make_pipeline(estimator):
    preprocess = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def candidates(params):
    seed = params["seed"]
    settings = params["train"]["models"]
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", random_state=seed, **settings["logistic_regression"]
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1, **settings["random_forest"]
        ),
        "xgboost": XGBClassifier(
            objective="multi:softprob", eval_metric="mlogloss", random_state=seed, n_jobs=-1,
            **settings["xgboost"],
        ),
    }


def threshold_grid(params):
    grid = params["train"]["threshold_grid"]
    return np.round(np.linspace(grid["start"], grid["stop"], grid["num"]), 4)


def threshold_curve(y_true, probabilities, params):
    """F-beta of the "any failure" alert for every threshold in the grid."""
    beta = params["train"]["alert_beta"]
    any_failure = np.asarray(y_true) != 0
    p_failure = failure_probability(probabilities)
    thresholds = threshold_grid(params)
    scores = [fbeta_score(any_failure, p_failure >= t, beta=beta, zero_division=0) for t in thresholds]
    return thresholds, np.asarray(scores)


def choose_threshold(y_true, probabilities, params):
    thresholds, scores = threshold_curve(y_true, probabilities, params)
    return float(thresholds[int(np.argmax(scores))])


def evaluate(y_true, probabilities, threshold, beta=2):
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    predicted = decide(probabilities, threshold)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predicted, labels=LABELS, zero_division=0
    )
    class_ap = [average_precision_score(y_true == label, probabilities[:, label]) for label in LABELS]

    any_failure = y_true != 0
    p_failure = failure_probability(probabilities)
    alert = p_failure >= threshold
    tn, fp, fn, tp = confusion_matrix(any_failure, alert, labels=[False, True]).ravel()
    return {
        "macro_f1": float(f1.mean()),
        "failure_mode_macro_f1": float(f1[1:].mean()),
        "weighted_f1": float(f1_score(y_true, predicted, labels=LABELS, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "macro_average_precision": float(np.mean(class_ap)),
        "per_class": {
            STATES[label]: {
                "precision": float(precision[label]),
                "recall": float(recall[label]),
                "f1": float(f1[label]),
                "average_precision": float(class_ap[label]),
                "support": int(support[label]),
            }
            for label in LABELS
        },
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=LABELS).tolist(),
        "alert": {
            "average_precision": float(average_precision_score(any_failure, p_failure)),
            "roc_auc": float(roc_auc_score(any_failure, p_failure)),
            "precision": float(precision_score(any_failure, alert, zero_division=0)),
            "recall": float(recall_score(any_failure, alert, zero_division=0)),
            "f1": float(f1_score(any_failure, alert, zero_division=0)),
            "f2": float(fbeta_score(any_failure, alert, beta=beta, zero_division=0)),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def flatten(prefix, metrics):
    """MLflow keeps scalar metrics only: keep the summary, alert and per-class scores."""
    flat = {f"{prefix}_{key}": value for key, value in metrics.items() if isinstance(value, float)}
    flat.update({f"{prefix}_alert_{key}": value for key, value in metrics["alert"].items()})
    for state, values in metrics["per_class"].items():
        name = state.lower().replace(" ", "_")
        for key in ("precision", "recall", "f1"):
            flat[f"{prefix}_{name}_{key}"] = values[key]
    return flat


def headline_scores(result):
    """A flat summary for `dvc metrics show/diff`; metrics.json keeps every detail."""
    test = result["test"]
    selected = result["validation"][result["selected_model"]]
    return {
        "threshold": result["threshold"],
        "validation_macro_f1": round(selected["macro_f1"], 4),
        "test_macro_f1": round(test["macro_f1"], 4),
        "test_failure_mode_macro_f1": round(test["failure_mode_macro_f1"], 4),
        "test_balanced_accuracy": round(test["balanced_accuracy"], 4),
        "test_macro_average_precision": round(test["macro_average_precision"], 4),
        "test_f1_by_state": {state: round(values["f1"], 4) for state, values in test["per_class"].items()},
        "test_alert": {key: round(test["alert"][key], 4) for key in ("precision", "recall", "f2", "average_precision")},
    }


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _register(best, x_example, test_metrics, params):
    """Log the selected pipeline as an MLflow model and point the registry alias at it."""
    settings = params["mlflow"]
    probabilities = best["model"].predict_proba(x_example)
    # Keep integer columns in the signature: they match the API contract, and MLflow refuses
    # to cast int input to a double schema. Its hint about missing integers does not apply here.
    warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer", category=UserWarning)
    info = mlflow.sklearn.log_model(
        best["model"],
        name="model",
        signature=infer_signature(x_example, probabilities),
        input_example=x_example.head(3),
        pyfunc_predict_fn="predict_proba",
        registered_model_name=settings["registered_model"],
        skops_trusted_types=SKOPS_TRUSTED_TYPES[best["name"]],
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    client.set_registered_model_alias(settings["registered_model"], settings["alias"], version)
    for key, value in {
        "threshold": best["threshold"],
        "states": ",".join(STATES),
        "test_macro_f1": round(test_metrics["macro_f1"], 4),
        "test_alert_recall": round(test_metrics["alert"]["recall"], 4),
    }.items():
        client.set_model_version_tag(settings["registered_model"], version, key, str(value))
    return version


def _write_plots(plots_dir, y_test, test_predicted, thresholds, scores):
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "actual": [STATES[i] for i in np.asarray(y_test)],
        "predicted": [STATES[i] for i in test_predicted],
    }).to_csv(plots_dir / "confusion_test.csv", index=False, lineterminator="\n")
    pd.DataFrame({"threshold": thresholds, "f_beta": np.round(scores, 6)}).to_csv(
        plots_dir / "threshold_validation.csv", index=False, lineterminator="\n"
    )


def train(data_path=DEFAULT_DATA, model_path=DEFAULT_MODEL, metrics_path=DEFAULT_METRICS,
          reference_path=DEFAULT_REFERENCE, plots_dir=DEFAULT_PLOTS, params=None, scores_path=None):
    params = params or load_params()
    data_path = Path(data_path)
    frame = pd.read_csv(data_path)
    x, y = select_features(frame)
    per_state = y.value_counts().reindex(LABELS, fill_value=0)
    if len(frame) < 100 or per_state.min() < MIN_RECORDS_PER_STATE:
        raise ValueError(f"Every failure state needs at least {MIN_RECORDS_PER_STATE} records: {per_state.tolist()}")

    x_train, x_validation, x_test, y_train, y_validation, y_test = split_dataset(x, y, params)
    beta = params["train"]["alert_beta"]
    selection_metric = params["train"]["selection_metric"]
    weights = compute_sample_weight("balanced", y_train)

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(params["mlflow"]["experiment"])
    tags = {
        "git_commit": _git_commit(),
        "dataset_md5": hashlib.md5(data_path.read_bytes()).hexdigest(),
        "task": "multiclass_failure_state",
    }
    best = None
    comparison = {}
    for name, estimator in candidates(params).items():
        model = make_pipeline(estimator)
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(tags)
            mlflow.log_params({
                "model": name,
                "seed": params["seed"],
                "train_rows": len(x_train),
                "validation_rows": len(x_validation),
                "selection_metric": selection_metric,
                "class_balancing": "sample_weight" if name in NEEDS_SAMPLE_WEIGHT else "class_weight",
                **{f"hp_{key}": value for key, value in params["train"]["models"][name].items()},
            })
            fit_kwargs = {"model__sample_weight": weights} if name in NEEDS_SAMPLE_WEIGHT else {}
            model.fit(x_train, y_train, **fit_kwargs)
            probabilities = model.predict_proba(x_validation)
            threshold = choose_threshold(y_validation, probabilities, params)
            metrics = evaluate(y_validation, probabilities, threshold, beta)
            mlflow.log_param("threshold", threshold)
            mlflow.log_metrics(flatten("validation", metrics))
            comparison[name] = {"threshold": threshold, **metrics}
            score = metrics[selection_metric]
            if best is None or score > best["score"]:
                best = {"name": name, "model": model, "threshold": threshold, "score": score,
                        "run_id": run.info.run_id, "validation_probabilities": probabilities}

    test_probabilities = best["model"].predict_proba(x_test)
    test_metrics = evaluate(y_test, test_probabilities, best["threshold"], beta)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics(flatten("test", test_metrics))
        mlflow.set_tag("selected", "true")
        version = _register(best, x_validation, test_metrics, params)

    model_version = f"{params['mlflow']['registered_model']}/{version}"
    result = {
        "task": "multiclass_failure_state",
        "states": STATES,
        "dataset_rows": len(frame),
        "state_counts": {STATES[label]: int(count) for label, count in per_state.items()},
        "split_rows": {"train": len(x_train), "validation": len(x_validation), "test": len(x_test)},
        "selection_metric": selection_metric,
        "selected_model": best["name"],
        "threshold": best["threshold"],
        "model_version": model_version,
        "mlflow_run_id": best["run_id"],
        "validation": comparison,
        "test": test_metrics,
    }
    model_path, metrics_path, reference_path = Path(model_path), Path(metrics_path), Path(reference_path)
    for path in (model_path, metrics_path, reference_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": best["model"],
        "threshold": best["threshold"],
        "states": STATES,
        "features": FEATURES,
        "model_name": best["name"],
        "model_version": model_version,
        "mlflow_run_id": best["run_id"],
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }, model_path)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8", newline="\n")
    scores_path = Path(scores_path) if scores_path else metrics_path.with_name("scores.json")
    scores_path.write_text(json.dumps(headline_scores(result), indent=2), encoding="utf-8", newline="\n")
    x_train.to_csv(reference_path, index=False, lineterminator="\n")
    thresholds, scores = threshold_curve(y_validation, best["validation_probabilities"], params)
    _write_plots(plots_dir, y_test, decide(test_probabilities, best["threshold"]), thresholds, scores)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_artifact(str(metrics_path), artifact_path="evaluation")
        mlflow.log_artifacts(str(plots_dir), artifact_path="evaluation")

    print(json.dumps({
        "selected_model": best["name"],
        "model_version": model_version,
        "threshold": best["threshold"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_per_class_f1": {state: round(v["f1"], 3) for state, v in test_metrics["per_class"].items()},
        "test_alert": {key: test_metrics["alert"][key] for key in ("precision", "recall", "average_precision")},
    }, indent=2))
    return result


def main():
    # MLflow prints emoji links for HTTP tracking servers; Windows consoles default to cp1252.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--plots", type=Path, default=DEFAULT_PLOTS)
    args = parser.parse_args()
    train(args.data, args.model, args.metrics, args.reference, args.plots, scores_path=args.scores)


if __name__ == "__main__":
    main()
