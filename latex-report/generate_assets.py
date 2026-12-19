"""Create report figures and LaTeX table rows from verified project artifacts."""

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import confusion_matrix

from predictive_maintenance.config import load_params
from predictive_maintenance.decision import decide, failure_probability
from predictive_maintenance.features import (
    FAILURE_MODES,
    NUMERIC_FEATURES,
    STATE_DESCRIPTIONS,
    STATES,
    TARGET,
    select_features,
)
from predictive_maintenance.splits import split_dataset
from predictive_maintenance.train import threshold_curve

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
GENERATED = HERE / "generated"
RAW = ROOT / "data/raw/ai4i2020.csv"
DATA = ROOT / "data/processed/ai4i_failure_states.csv"
METRICS = ROOT / "artifacts/metrics.json"
MODEL = ROOT / "artifacts/model.joblib"
EVIDENCE = ROOT / "reports/evidence.json"
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}
STATE_COLORS = ["#5b9cad", "#a58bc9", "#d97c61", "#e0b04f", "#6fae7c"]
VI_DESCRIPTIONS = {
    "No Failure": "Không hỏng",
    "TWF": "Hỏng do mòn dụng cụ",
    "HDF": "Hỏng do tản nhiệt",
    "PWF": "Hỏng do công suất",
    "OSF": "Hỏng do quá tải",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "savefig.facecolor": "white",
})


def dec(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def write_rows(name, rows):
    (GENERATED / name).write_text("\n".join(row + r" \\" for row in rows) + "\n\\bottomrule\n",
                                  encoding="utf-8", newline="\n")


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=190)
    plt.close()


def box(axis, xy, label, color, width=2.1, height=0.78):
    patch = FancyBboxPatch(xy, width, height, boxstyle="round,pad=0.06,rounding_size=0.1",
                           linewidth=1.3, edgecolor="#294054", facecolor=color)
    axis.add_patch(patch)
    axis.text(xy[0] + width / 2, xy[1] + height / 2, label, ha="center", va="center",
              color="#142538", fontsize=9, fontweight="bold")


def arrow(axis, start, end):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                   linewidth=1.5, color="#4b647a"))


def architecture():
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    # Row 1: data and training pipeline (DVC stages).
    box(ax, (0.2, 4.2), "UCI AI4I CSV\n(download)", "#d9ebf6")
    box(ax, (2.7, 4.2), "Label failure states\n(prepare)", "#d9ebf6")
    box(ax, (5.2, 4.2), "Train 3 classifiers\n+ validation (train)", "#e8e2fb")
    box(ax, (7.7, 4.2), "MLflow tracking\n+ Model Registry", "#e8e2fb")
    box(ax, (10.2, 4.2), "params.yaml\n+ dvc.lock", "#eef0f2")
    # Row 2: serving.
    box(ax, (5.2, 2.5), "model.joblib\n(5-state bundle)", "#d8f0df")
    box(ax, (7.7, 2.5), "FastAPI + Docker\n/predict, /batch", "#d8f0df")
    box(ax, (10.2, 2.5), "Prediction log\n(JSON lines)", "#d8f0df")
    # Row 3: monitoring.
    box(ax, (2.7, 0.8), "Training reference\n(reference.csv)", "#fff0d5")
    box(ax, (5.2, 0.8), "Drift + prediction\nmonitor", "#fff0d5")
    box(ax, (7.7, 0.8), "JSON monitoring\nreport", "#fff0d5")
    box(ax, (10.2, 0.8), "Evidence + report\n(report stage)", "#fff0d5")
    arrow(ax, (2.35, 4.6), (2.64, 4.6))
    arrow(ax, (4.85, 4.6), (5.14, 4.6))
    arrow(ax, (7.35, 4.6), (7.64, 4.6))
    arrow(ax, (10.14, 4.6), (9.86, 4.6))
    arrow(ax, (6.25, 4.15), (6.25, 3.35))
    arrow(ax, (7.35, 2.9), (7.64, 2.9))
    arrow(ax, (9.85, 2.9), (10.14, 2.9))
    arrow(ax, (5.8, 4.15), (4.0, 1.65))
    arrow(ax, (4.85, 1.2), (5.14, 1.2))
    arrow(ax, (11.25, 2.45), (6.6, 1.65))
    arrow(ax, (7.35, 1.2), (7.64, 1.2))
    arrow(ax, (9.85, 1.2), (10.14, 1.2))
    ax.text(0.2, 0.15, "GitHub Actions: ruff lint, pytest (incl. a small training run with the registry), "
            "dvc dag and a Docker build on each push.", color="#4b647a", fontsize=9)
    save("architecture.png")


def generate():
    FIGURES.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    params = load_params(ROOT / "params.yaml")
    raw = pd.read_csv(RAW)
    frame = pd.read_csv(DATA)
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    labels = evidence["labels"]
    digest = hashlib.sha256(RAW.read_bytes()).hexdigest()
    if digest != evidence["dataset_sha256"]:
        raise ValueError("Dataset hash differs from report evidence")
    if metrics != evidence["metrics"]:
        raise ValueError("Metrics differ from report evidence")
    features, target = select_features(frame)
    train_x, validation_x, test_x, train_y, validation_y, test_y = split_dataset(features, target, params)
    bundle = joblib.load(MODEL)
    if len(train_x) != metrics["split_rows"]["train"]:
        raise ValueError("Split size differs from metrics")
    state_names = frame[TARGET]
    any_failure = state_names != STATES[0]

    # Table: state counts per split.
    split_rows = []
    for label, values in (("Train", train_y), ("Validation", validation_y), ("Test", test_y)):
        counts = values.value_counts().reindex(range(len(STATES)), fill_value=0)
        split_rows.append(f"{label} & {integer(len(values))} & " + " & ".join(integer(c) for c in counts))
    write_rows("split_rows.tex", split_rows)

    # Table: sensor summary.
    feature_labels = ["Air temperature (K)", "Process temperature (K)", "Rotational speed (rpm)",
                      "Torque (Nm)", "Tool wear (min)"]
    data_rows = []
    for column, label in zip(NUMERIC_FEATURES, feature_labels, strict=True):
        series = frame[column]
        data_rows.append(f"{label} & {dec(series.mean())} & {dec(series.std())} & "
                         f"{dec(series.min())} & {dec(series.max())}")
    write_rows("data_rows.tex", data_rows)

    # Table: failure states per product type.
    type_rows = []
    for category in ("L", "M", "H"):
        subset = frame[frame["Type"] == category]
        counts = subset[TARGET].value_counts()
        failures = int((subset[TARGET] != STATES[0]).sum())
        type_rows.append(f"{category} & {integer(len(subset))} & "
                         + " & ".join(integer(counts.get(state, 0)) for state in STATES[1:])
                         + f" & {dec(failures / len(subset) * 100)}\\%")
    write_rows("type_rows.tex", type_rows)

    # Table: raw flags (overlap possible).
    mode_rows = [f"{mode} & {integer(raw[mode].sum())}" for mode in FAILURE_MODES]
    write_rows("mode_rows.tex", mode_rows)

    # Table: labelling rules.
    label_rows = [
        f"Không có cờ nào, \\src{{Machine failure}} = 0 & \\src{{No Failure}} & "
        f"{integer(labels['state_counts']['No Failure'] - labels['rnf_only_rows_as_no_failure'])}",
        f"Đúng một cờ TWF/HDF/PWF/OSF & chế độ đó & "
        f"{integer(sum(labels['state_counts'][s] for s in STATES[1:]) - labels['multi_mode_rows'])}",
        f"Nhiều cờ TWF/HDF/PWF/OSF & chế độ ưu tiên cao nhất & {integer(labels['multi_mode_rows'])}",
        f"Chỉ có RNF (\\src{{Machine failure}} = 0) & \\src{{No Failure}} & "
        f"{integer(labels['rnf_only_rows_as_no_failure'])}",
        f"\\src{{Machine failure}} = 1, không có cờ & loại khỏi dữ liệu & "
        f"{integer(labels['excluded_unexplained_failures'])}",
    ]
    write_rows("label_rows.tex", label_rows)

    # Table: final states.
    state_rows = [f"\\src{{{state}}} & {VI_DESCRIPTIONS[state]} & {integer(labels['state_counts'][state])} & "
                  f"{dec(labels['state_counts'][state] / labels['labelled_rows'] * 100)}\\%" for state in STATES]
    write_rows("state_rows.tex", state_rows)

    # Table: model comparison on validation.
    validation_rows = []
    for key, value in metrics["validation"].items():
        validation_rows.append(f"{MODEL_LABELS[key]} & {dec(value['macro_f1'], 3)} & "
                               f"{dec(value['macro_average_precision'], 3)} & {dec(value['balanced_accuracy'], 3)} & "
                               f"{dec(value['alert']['recall'], 3)} & {dec(value['alert']['precision'], 3)} & "
                               f"{dec(value['threshold'], 2)}")
    write_rows("validation_rows.tex", validation_rows)

    # Verify the bundle reproduces the recorded test results before writing any test table.
    test_probability = bundle["model"].predict_proba(test_x)
    test_prediction = decide(test_probability, bundle["threshold"])
    matrix = confusion_matrix(test_y, test_prediction, labels=list(range(len(STATES))))
    if matrix.tolist() != metrics["test"]["confusion_matrix"]:
        raise ValueError("Model predictions differ from recorded test confusion matrix")

    class_rows = []
    for state, values in metrics["test"]["per_class"].items():
        class_rows.append(f"\\src{{{state}}} & {integer(values['support'])} & {dec(values['precision'], 3)} & "
                          f"{dec(values['recall'], 3)} & {dec(values['f1'], 3)} & "
                          f"{dec(values['average_precision'], 3)}")
    write_rows("class_rows.tex", class_rows)
    confusion_rows = [f"\\src{{{state}}} & " + " & ".join(integer(v) for v in row)
                      for state, row in zip(STATES, matrix, strict=True)]
    write_rows("confusion_rows.tex", confusion_rows)

    alert = metrics["test"]["alert"]
    alert_rows = [
        f"Không hỏng & {integer(alert['true_negative'])} (TN) & {integer(alert['false_positive'])} (FP)",
        f"Có hỏng & {integer(alert['false_negative'])} (FN) & {integer(alert['true_positive'])} (TP)",
    ]
    write_rows("alert_rows.tex", alert_rows)

    details = test_x.copy()
    details["actual"] = test_y.to_numpy()
    details["predicted"] = test_prediction
    details["p_failure"] = failure_probability(test_probability)
    subgroup_rows = []
    for category in ("L", "M", "H"):
        subset = details[details["Type"] == category]
        failed = subset["actual"] != 0
        exact = failed & (subset["predicted"] == subset["actual"])
        missed = failed & (subset["predicted"] == 0)
        false_alarm = (~failed) & (subset["predicted"] != 0)
        subgroup_rows.append(f"{category} & {integer(len(subset))} & {integer(failed.sum())} & {integer(exact.sum())} & "
                             f"{integer(missed.sum())} & {integer(false_alarm.sum())}")
    write_rows("subgroup_rows.tex", subgroup_rows)

    groups = (
        ("Hỏng, đúng trạng thái", (details["actual"] != 0) & (details["predicted"] == details["actual"])),
        ("Hỏng, sai chế độ", (details["actual"] != 0) & (details["predicted"] != 0)
         & (details["predicted"] != details["actual"])),
        ("Hỏng, bỏ sót", (details["actual"] != 0) & (details["predicted"] == 0)),
        ("Cảnh báo nhầm", (details["actual"] == 0) & (details["predicted"] != 0)),
        ("Không hỏng, đúng", (details["actual"] == 0) & (details["predicted"] == 0)),
    )
    error_rows = []
    for label, mask in groups:
        subset = details[mask]
        if subset.empty:
            error_rows.append(f"{label} & 0 & -- & -- & --")
            continue
        error_rows.append(f"{label} & {integer(len(subset))} & {dec(subset['p_failure'].mean(), 3)} & "
                          f"{dec(subset['Torque [Nm]'].mean())} & {dec(subset['Tool wear [min]'].mean())}")
    write_rows("error_rows.tex", error_rows)

    drift_rows = []
    normal = evidence["monitoring"]["normal"]
    shifted = evidence["monitoring"]["shifted"]
    drift_labels = ["Type", "Air temperature", "Process temperature", "Rotational speed", "Torque", "Tool wear"]
    for column, label in zip(["Type"] + NUMERIC_FEATURES, drift_labels, strict=True):
        a = normal["features"][column]
        b = shifted["features"][column]
        drift_rows.append(f"{label} & {dec(a['statistic'], 3)} & {dec(b['statistic'], 3)} & "
                          f"{dec(b['threshold'], 2)} & {'Có' if b['drift_detected'] else 'Không'}")
    write_rows("drift_rows.tex", drift_rows)

    # Figure: class balance (log scale so the failure states stay visible).
    counts = state_names.value_counts().reindex(STATES)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars = ax.bar(STATES, counts.values, color=STATE_COLORS)
    for bar, count in zip(bars, counts.values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15, integer(count), ha="center")
    ax.set_yscale("log")
    ax.set(ylabel="Number of records (log scale)", title="Failure-state distribution after labelling")
    ax.set_ylim(10, 30000)
    save("class_balance.png")

    # Figure: sensor distributions by state.
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    for ax, column, label in zip(axes.flat, NUMERIC_FEATURES, feature_labels, strict=False):
        data = [frame.loc[state_names == state, column] for state in STATES]
        parts = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, color in zip(parts["boxes"], STATE_COLORS, strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_xticks(range(1, len(STATES) + 1), ["None", "TWF", "HDF", "PWF", "OSF"])
        ax.set_title(label, fontsize=10)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.5, "Boxes: interquartile range by failure state.\nWhiskers: 1.5 IQR, outliers hidden.\n"
                       "None = No Failure.", fontsize=9, color="#4b647a", va="center")
    save("sensor_distributions.png")

    # Figure: failure-state rate by product type (stacked).
    fig, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(3)
    for state, color in zip(STATES[1:], STATE_COLORS[1:], strict=True):
        rate = np.array([(frame.loc[frame["Type"] == t, TARGET] == state).mean() * 100 for t in ("L", "M", "H")])
        ax.bar(["L", "M", "H"], rate, bottom=bottom, color=color, label=state)
        bottom += rate
    for index, total in enumerate(bottom):
        ax.text(index, total + 0.06, f"{total:.2f}%", ha="center")
    ax.set(xlabel="Product type", ylabel="Share of records (%)", title="Failure states by product type")
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.legend(ncol=4, fontsize=8, loc="upper center", frameon=False)
    save("type_failure_rate.png")

    # Figure: raw failure-mode flags.
    mode_counts = raw[FAILURE_MODES].sum()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(mode_counts.index, mode_counts.values, color="#789ab4")
    for bar, count in zip(bars, mode_counts.values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, str(int(count)), ha="center")
    ax.set(ylabel="Records with flag = 1", title="Raw failure-mode flags in the UCI file (overlap is possible)")
    ax.set_ylim(0, max(mode_counts.values) * 1.2)
    save("failure_modes.png")

    # Figure: validation comparison.
    names = [MODEL_LABELS[key] for key in metrics["validation"]]
    index = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for offset, key, label, color in ((-0.2, "macro_f1", "Macro-F1", "#277d8d"),
                                      (0.2, "macro_average_precision", "Macro PR-AUC", "#a6a8ad")):
        values = [metrics["validation"][k][key] for k in metrics["validation"]]
        bars = ax.bar(index + offset, values, 0.4, color=color, label=label)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012, f"{value:.3f}", ha="center", fontsize=9)
    ax.set_xticks(index, names)
    ax.set(ylabel="Validation score", title="Model selection on the validation set", ylim=(0, 1))
    ax.legend(fontsize=8, loc="upper left")
    save("validation_comparison.png")

    # Figure: threshold selection for the selected model.
    thresholds, scores = threshold_curve(validation_y, bundle["model"].predict_proba(validation_x), params)
    if abs(thresholds[int(np.argmax(scores))] - bundle["threshold"]) > 1e-10:
        raise ValueError("Saved alert threshold differs from validation optimum")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(thresholds, scores, color="#277d8d", linewidth=2)
    ax.axvline(bundle["threshold"], color="#d97c61", linestyle="--",
               label=f"Chosen threshold = {bundle['threshold']:.2f}")
    ax.set(xlabel="Threshold on P(any failure)", ylabel="Validation F2 of the alert",
           title="Alert threshold selection on validation set")
    ax.legend()
    save("threshold_f2.png")

    preprocess = bundle["model"].named_steps["preprocess"]
    estimator = bundle["model"].named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
        feature_names = preprocess.get_feature_names_out()
        order = np.argsort(importances)
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.barh(np.asarray(feature_names)[order], importances[order], color="#6e9eb0")
        ax.set(xlabel=f"{MODEL_LABELS[bundle['model_name']]} feature importance",
               title="Model-specific feature importance (not causal)")
        save("feature_importance.png")

    architecture()
    summary = {
        "dataset_sha256": digest,
        "raw_rows": len(raw),
        "labelled_rows": len(frame),
        "columns": list(raw.columns),
        "missing_values": int(raw.isna().sum().sum()),
        "failures": int(any_failure.sum()),
        "state_counts": {state: int(count) for state, count in counts.items()},
        "state_descriptions": STATE_DESCRIPTIONS,
        "type_counts": {key: int(value) for key, value in frame["Type"].value_counts().items()},
        "seed": params["seed"],
        "selected_model": metrics["selected_model"],
        "model_version": metrics["model_version"],
        "threshold": metrics["threshold"],
    }
    (GENERATED / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    print("Generated report figures and verified table rows")


if __name__ == "__main__":
    generate()
