"""Train candidates with repeated CV, choose model and threshold out-of-fold, and export the result."""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import load_params
from .evaluate import bootstrap_ci, choose_threshold, cross_validate_oof, evaluate
from .features import DERIVED_FEATURES, FEATURES, NUMERIC_FEATURES, add_physical_features, select_features
from .provenance import file_md5, git_state
from .splits import develop_split

DEFAULT_DATA = Path("data/raw/ai4i2020.csv")
DEFAULT_MODEL = Path("artifacts/model.joblib")
DEFAULT_METRICS = Path("artifacts/metrics.json")
DEFAULT_REFERENCE = Path("artifacts/reference.csv")
DEFAULT_OOF = Path("artifacts/oof_scores.csv")

# Simplest to most complex: used by the one-standard-error selection rule.
REGISTERED_MODEL = "predictive-maintenance"
COMPLEXITY_ORDER = ["logistic_regression", "random_forest", "xgboost"]


def make_pipeline(estimator, physical=None):
    """Raw features in; optional physical features, encoding and scaling inside the pipeline.

    physical=None reads features.physical from params.yaml (set it to false for an ablation run).
    """
    if physical is None:
        physical = load_params().get("features", {}).get("physical", True)
    numeric = NUMERIC_FEATURES + (DERIVED_FEATURES if physical else [])
    preprocess = ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    steps = []
    if physical:
        steps.append(("derive", FunctionTransformer(add_physical_features, validate=False)))
    return Pipeline([*steps, ("preprocess", preprocess), ("model", estimator)])


def candidates(y_develop=None, params=None):
    params = params or load_params()
    seed = params["seed"]
    models = {name: dict(values) for name, values in params["models"].items()}
    xgb = models["xgboost"]
    if xgb.get("scale_pos_weight") == "auto":
        if y_develop is None:
            xgb.pop("scale_pos_weight")
        else:
            xgb["scale_pos_weight"] = float((y_develop == 0).sum() / max((y_develop == 1).sum(), 1))
    return {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", random_state=seed, **models["logistic_regression"]
        ),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1, **models["random_forest"]
        ),
        "xgboost": XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1, **xgb),
    }


def tune(pipeline, name, x, y, params):
    """Randomised search on the development data; models without a search space are returned as is."""
    space = params.get("search", {}).get("space", {}).get(name)
    if not space:
        return pipeline, {}
    search = RandomizedSearchCV(
        pipeline,
        {f"model__{key}": values for key, values in space.items()},
        n_iter=params["search"]["n_iter"],
        scoring="average_precision",
        cv=StratifiedKFold(params["search"]["cv_folds"], shuffle=True, random_state=params["seed"]),
        random_state=params["seed"],
        refit=False,
    )
    search.fit(x, y)
    best = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
    return pipeline.set_params(**{f"model__{key}": value for key, value in best.items()}), best


def select_model(summary, rule):
    """summary: name -> {"mean": float, "std": float, "n": int}."""
    best = max(summary, key=lambda name: summary[name]["mean"])
    if rule == "best":
        return best
    stderr = summary[best]["std"] / np.sqrt(summary[best]["n"])
    floor = summary[best]["mean"] - stderr
    for name in COMPLEXITY_ORDER:
        if name in summary and summary[name]["mean"] >= floor:
            return name
    return best


def flatten(mapping, prefix=""):
    flat = {}
    for key, value in mapping.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def _oof_probabilities(model, x, y, seed, folds):
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]


def calibrate(pipeline, x, y, params):
    """Return (final_model, oof_probabilities, report). Calibration is kept only if it lowers OOF Brier."""
    seed = params["seed"]
    cal = params["calibration"]
    folds = cal["folds"]
    raw_oof = _oof_probabilities(pipeline, x, y, seed, folds)
    raw_brier = float(brier_score_loss(y, raw_oof))
    calibrated = CalibratedClassifierCV(pipeline, method=cal["method"], cv=folds)
    cal_oof = _oof_probabilities(calibrated, x, y, seed, folds)
    cal_brier = float(brier_score_loss(y, cal_oof))
    applied = cal_brier < raw_brier
    report = {
        "method": cal["method"],
        "applied": applied,
        "brier_uncalibrated": raw_brier,
        "brier_calibrated": cal_brier,
    }
    if applied:
        return calibrated, cal_oof, report
    return pipeline, raw_oof, report


def train(
    data_path=DEFAULT_DATA,
    model_path=DEFAULT_MODEL,
    metrics_path=DEFAULT_METRICS,
    reference_path=DEFAULT_REFERENCE,
    params=None,
):
    params = params or load_params()
    seed = params["seed"]
    frame = pd.read_csv(data_path)
    x, y = select_features(frame)
    if len(frame) < 100 or y.sum() < 10:
        raise ValueError("Dataset is too small or contains too few failures")

    x_dev, x_test, y_dev, y_test = develop_split(x, y, params)
    folds, repeats = params["cv"]["folds"], params["cv"]["repeats"]
    beta, min_precision = params["threshold"]["beta"], params["threshold"]["min_precision"]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("predictive-maintenance-ai4i")
    sha, dirty = git_state()
    provenance = {"git_sha": sha, "git_dirty": str(dirty).lower(), "data_md5": file_md5(data_path)}
    pipelines, runs, comparison, summary = {}, {}, {}, {}
    for name, estimator in candidates(y_dev, params).items():
        pipeline, best_params = tune(make_pipeline(estimator), name, x_dev, y_dev, params)
        fold_scores, oof = cross_validate_oof(pipeline, x_dev, y_dev, seed, folds, repeats)
        threshold = choose_threshold(y_dev, oof, beta, min_precision)
        metrics = evaluate(y_dev, oof, threshold)
        metrics["average_precision"] = float(fold_scores.mean())  # mean per-fold AP, not pooled
        metrics["average_precision_std"] = float(fold_scores.std(ddof=1))
        summary[name] = {"mean": float(fold_scores.mean()), "std": float(fold_scores.std(ddof=1)), "n": folds}
        comparison[name] = {"threshold": threshold, "best_params": best_params, **metrics}
        pipelines[name] = pipeline
        with mlflow.start_run(run_name=name) as run:
            runs[name] = run.info.run_id
            mlflow.set_tags(provenance)
            mlflow.log_params({"model": name, "seed": seed, "develop_rows": len(x_dev), "cv": f"{folds}x{repeats}"})
            mlflow.log_params({f"best_{key}": value for key, value in best_params.items()})
            mlflow.log_metrics(
                {f"cv_{key}": value for key, value in metrics.items() if isinstance(value, float)}
                | {"cv_threshold": threshold}
            )

    selected = select_model(summary, params["selection"]["rule"])
    final_model, final_oof, calibration = calibrate(pipelines[selected], x_dev, y_dev, params)
    threshold = choose_threshold(y_dev, final_oof, beta, min_precision)
    final_model.fit(x_dev, y_dev)

    test_probabilities = final_model.predict_proba(x_test)[:, 1]
    test_metrics = evaluate(y_test, test_probabilities, threshold)
    test_metrics["confidence_interval_95"] = bootstrap_ci(
        y_test, test_probabilities, threshold, n=params["bootstrap"]["n"], seed=seed
    )
    result = {
        "dataset_rows": len(frame),
        "failure_rate": float(y.mean()),
        "split_rows": {"train": len(x_dev), "test": len(x_test)},
        "cv": {"folds": folds, "repeats": repeats, "selection_rule": params["selection"]["rule"]},
        "selected_model": selected,
        "threshold": threshold,
        "threshold_source": "out_of_fold",
        "calibration": calibration,
        "validation": comparison,
        "test": test_metrics,
    }
    model_path, metrics_path, reference_path = Path(model_path), Path(metrics_path), Path(reference_path)
    for path in (model_path, metrics_path, reference_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "threshold": threshold, "features": FEATURES}, model_path)
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    x_dev.to_csv(reference_path, index=False)
    oof_path = reference_path.parent / DEFAULT_OOF.name
    pd.DataFrame({"label": y_dev.to_numpy(), "probability": final_oof}).to_csv(oof_path, index=False)
    with mlflow.start_run(run_id=runs[selected]):
        mlflow.log_params({"selected": True, "calibrated": calibration["applied"]})
        mlflow.log_params({f"p.{k}": v for k, v in flatten(params).items() if not k.startswith(("search.", "data."))})
        mlflow.log_dict(comparison, "cv_comparison.json")
        info = mlflow.sklearn.log_model(
            final_model,
            name="model",
            signature=mlflow.models.infer_signature(x_dev.head(50), final_model.predict_proba(x_dev.head(50))[:, 1]),
            input_example=x_dev.head(3),
            registered_model_name=REGISTERED_MODEL,
            serialization_format="cloudpickle",
        )
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", info.registered_model_version)
        mlflow.log_metrics(
            {f"test_{key}": value for key, value in test_metrics.items() if isinstance(value, int | float)}
            | {
                "brier_uncalibrated": calibration["brier_uncalibrated"],
                "brier_calibrated": calibration["brier_calibrated"],
            }
        )
        mlflow.log_artifact(str(model_path), artifact_path="selected_model")
        mlflow.log_artifact(str(metrics_path), artifact_path="selected_model")
    print(json.dumps({"selected_model": selected, "threshold": threshold, "test": test_metrics}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = parser.parse_args()
    train(args.data, args.model, args.metrics, args.reference)


if __name__ == "__main__":
    main()
