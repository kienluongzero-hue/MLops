"""Metrics, threshold selection, out-of-fold predictions and bootstrap intervals."""

import warnings

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold


def evaluate(y_true, probabilities, threshold):
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def choose_threshold(y_true, probabilities, beta=2.0, min_precision=0.0):
    """Maximise F-beta, restricted to thresholds whose precision is at least min_precision.

    Falls back to the unrestricted F-beta maximiser (with a warning) if no threshold qualifies.
    """
    y_true = np.asarray(y_true)
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = np.array([fbeta_score(y_true, probabilities >= t, beta=beta, zero_division=0) for t in thresholds])
    precisions = np.array([precision_score(y_true, probabilities >= t, zero_division=0) for t in thresholds])
    allowed = precisions >= min_precision
    if not allowed.any():
        warnings.warn(f"No threshold reaches precision {min_precision}; ignoring the constraint", stacklevel=2)
        allowed = np.ones_like(allowed)
    return float(thresholds[int(np.argmax(np.where(allowed, scores, -1.0)))])


def cross_validate_oof(pipeline, x, y, seed, folds=5, repeats=3):
    """Repeated stratified CV. Returns per-fold average precision and mean OOF probabilities."""
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    total = np.zeros(len(y))
    fold_scores = []
    for train_idx, valid_idx in cv.split(x, y):
        fitted = clone(pipeline).fit(x.iloc[train_idx], y.iloc[train_idx])
        proba = fitted.predict_proba(x.iloc[valid_idx])[:, 1]
        total[valid_idx] += proba
        fold_scores.append(float(average_precision_score(y.iloc[valid_idx], proba)))
    return np.array(fold_scores), total / repeats


def bootstrap_ci(y_true, probabilities, threshold, n=1000, seed=42, level=0.95):
    """Percentile bootstrap intervals for the headline metrics on a fixed test set."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    rng = np.random.default_rng(seed)
    draws = {"average_precision": [], "precision": [], "recall": [], "f2": []}
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        predicted = probabilities[idx] >= threshold
        draws["average_precision"].append(average_precision_score(y_true[idx], probabilities[idx]))
        draws["precision"].append(precision_score(y_true[idx], predicted, zero_division=0))
        draws["recall"].append(recall_score(y_true[idx], predicted, zero_division=0))
        draws["f2"].append(fbeta_score(y_true[idx], predicted, beta=2, zero_division=0))
    low, high = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: [float(np.percentile(v, low)), float(np.percentile(v, high))] for k, v in draws.items()}
