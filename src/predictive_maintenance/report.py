"""Export reproducible report evidence and publication-ready figures."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .config import load_params
from .decision import decide
from .features import FEATURES, STATE_DESCRIPTIONS, STATES, select_features
from .splits import split_dataset

DATASET_URL = "https://archive.ics.uci.edu/dataset/601/ai4i"
DATASET_DOI = "10.24432/C5HS5C"
SHORT_NAMES = ["Type", "Air temp", "Process temp", "Rotation", "Torque", "Tool wear"]
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "xgboost": "XGBoost"}


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _evaluation_figure(matrix, per_class, output):
    matrix = np.asarray(matrix)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    axes[0].imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for row in range(len(STATES)):
        for column in range(len(STATES)):
            share = matrix[row, column] / matrix[row].sum()
            axes[0].text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=11,
                         color="white" if share > 0.5 else "#172638")
    ticks = range(len(STATES))
    axes[0].set(xticks=ticks, yticks=ticks, xticklabels=STATES, yticklabels=STATES,
                xlabel="Predicted state", ylabel="Actual state", title="Test confusion matrix (counts)")
    axes[0].tick_params(axis="x", labelrotation=30)

    index = np.arange(len(STATES))
    for offset, key, color in ((-0.27, "precision", "#6baaa5"), (0, "recall", "#277d8d"), (0.27, "f1", "#df8667")):
        axes[1].bar(index + offset, [per_class[state][key] for state in STATES], 0.27, color=color, label=key.capitalize())
    axes[1].set(xticks=index, xticklabels=STATES, ylim=(0, 1.18), ylabel="Score", title="Test scores by failure state")
    axes[1].legend(fontsize=8, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _drift_figure(normal, shifted, output):
    index = np.arange(len(FEATURES))
    normal_scores = [normal["features"][name]["statistic"] / normal["features"][name]["threshold"] for name in FEATURES]
    shifted_scores = [shifted["features"][name]["statistic"] / shifted["features"][name]["threshold"] for name in FEATURES]
    figure, axis = plt.subplots(figsize=(10, 4.6))
    axis.bar(index - 0.19, normal_scores, 0.38, color="#6baaa5", label="Unchanged demo batch")
    axis.bar(index + 0.19, shifted_scores, 0.38, color="#df8667", label="Shifted demo batch")
    axis.axhline(1, color="#374151", linestyle="--", linewidth=1, label="Alert threshold")
    axis.set(xticks=index, xticklabels=SHORT_NAMES, ylabel="Distance / alert threshold",
             title="Input distribution shift by feature")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _markdown(evidence):
    metrics = evidence["metrics"]
    labels = evidence["labels"]
    normal = evidence["monitoring"]["normal"]
    shifted = evidence["monitoring"]["shifted"]
    test = metrics["test"]
    alert = test["alert"]
    validation_rows = "\n".join(
        f"| {MODEL_LABELS[name]} | {values['macro_f1']:.3f} | {values['macro_average_precision']:.3f} | "
        f"{values['balanced_accuracy']:.3f} | {values['alert']['recall']:.3f} | {values['alert']['precision']:.3f} | "
        f"{values['threshold']:.2f} |"
        for name, values in metrics["validation"].items()
    )
    class_rows = "\n".join(
        f"| {state} ({STATE_DESCRIPTIONS[state]}) | {values['support']} | {values['precision']:.3f} | "
        f"{values['recall']:.3f} | {values['f1']:.3f} | {values['average_precision']:.3f} |"
        for state, values in test["per_class"].items()
    )
    matrix_rows = "\n".join(
        f"| **{state}** | " + " | ".join(str(value) for value in row) + " |"
        for state, row in zip(STATES, test["confusion_matrix"], strict=True)
    )
    state_rows = "\n".join(f"| {state} | {count:,} |" for state, count in labels["state_counts"].items())
    drift_rows = "\n".join(
        f"| {short} | {normal['features'][name]['statistic']:.3f} | "
        f"{shifted['features'][name]['statistic']:.3f} | {shifted['features'][name]['threshold']:.2f} | "
        f"{'Có' if shifted['features'][name]['drift_detected'] else 'Không'} |"
        for name, short in zip(FEATURES, SHORT_NAMES, strict=True)
    )
    versions = evidence["environment"]
    split = metrics["split_rows"]
    return f"""# Bằng chứng cho báo cáo project

Tệp này được tạo bằng `python -m predictive_maintenance.report` (stage `report` của `dvc repro`) từ dữ liệu, mô hình và báo cáo giám sát của project. Không sửa tay; chạy lại pipeline để cập nhật.

## Bài toán và dữ liệu

- Bài toán: **phân loại trạng thái hỏng máy** thành {len(STATES)} lớp: {", ".join(f"`{s}`" for s in STATES)}.
- Dataset: [AI4I 2020 Predictive Maintenance]({DATASET_URL}), DOI [{DATASET_DOI}](https://doi.org/{DATASET_DOI}), dữ liệu mô phỏng, giấy phép CC BY 4.0.
- SHA-256 của CSV gốc: `{evidence['dataset_sha256']}`.
- Chỉ dùng sáu đặc trưng đầu vào; `UDI`, `Product ID` và các cờ chế độ hỏng không bao giờ là đầu vào. Các cờ TWF/HDF/PWF/OSF chỉ dùng để tạo nhãn.

### Quy tắc gán nhãn

- Bản ghi có nhiều chế độ hỏng giữ chế độ đầu tiên theo thứ tự {" > ".join(labels["mode_priority"])}: **{labels['multi_mode_rows']}** bản ghi.
- Bản ghi chỉ có RNF (hỏng ngẫu nhiên, `Machine failure` = 0) được xếp vào `No Failure`: **{labels['rnf_only_rows_as_no_failure']}** bản ghi.
- Bản ghi `Machine failure` = 1 nhưng không có chế độ hỏng bị loại: **{labels['excluded_unexplained_failures']}** bản ghi (UDI {", ".join(str(u) for u in labels['excluded_udi'])}).
- Còn lại **{labels['labelled_rows']:,}** / {labels['raw_rows']:,} bản ghi.

| Trạng thái | Số bản ghi |
| --- | ---: |
{state_rows}

Chia stratified theo trạng thái, seed **{evidence['seed']}**: train **{split['train']:,}**, validation **{split['validation']:,}**, test **{split['test']:,}**.

## Quy tắc quyết định và lựa chọn mô hình

Mô hình trả xác suất cho năm trạng thái. Hệ thống cảnh báo khi P(hỏng) = 1 − P(No Failure) ≥ ngưỡng; khi cảnh báo, trạng thái dự đoán là chế độ hỏng có xác suất lớn nhất, ngược lại là `No Failure`. Ngưỡng được chọn trên validation để tối đa F2 của cảnh báo (ưu tiên recall). Mô hình được chọn theo **{metrics['selection_metric']}** trên validation; test chỉ dùng một lần cho mô hình đã chọn. Các lớp được cân bằng bằng `class_weight` (LR, RF) hoặc `sample_weight` (XGBoost).

| Mô hình | Macro-F1 | Macro PR-AUC | Balanced acc. | Recall cảnh báo | Precision cảnh báo | Ngưỡng |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{validation_rows}

## Kết quả mô hình được chọn trên test

Mô hình: **{MODEL_LABELS[metrics['selected_model']]}** (`{metrics['model_version']}` trong MLflow Model Registry), ngưỡng **{metrics['threshold']:.2f}**. Macro-F1 **{test['macro_f1']:.3f}**, macro-F1 của bốn chế độ hỏng **{test['failure_mode_macro_f1']:.3f}**, balanced accuracy **{test['balanced_accuracy']:.3f}**, macro PR-AUC **{test['macro_average_precision']:.3f}**.

| Trạng thái | Số mẫu test | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
{class_rows}

Ma trận nhầm lẫn (hàng: thực tế, cột: dự đoán):

| Thực tế \\ Dự đoán | {" | ".join(STATES)} |
| --- | {" | ".join("---:" for _ in STATES)} |
{matrix_rows}

Cảnh báo hỏng (gộp mọi chế độ): precision **{alert['precision']:.3f}**, recall **{alert['recall']:.3f}**, F2 **{alert['f2']:.3f}**, PR-AUC **{alert['average_precision']:.3f}**, ROC-AUC **{alert['roc_auc']:.3f}**; phát hiện {alert['true_positive']} lỗi, bỏ sót {alert['false_negative']}, cảnh báo nhầm {alert['false_positive']}.

![Ma trận nhầm lẫn và điểm theo trạng thái](figures/model_evaluation.png)

## Demo giám sát dữ liệu đầu vào

Mốc tham chiếu gồm **{normal['reference_rows']:,}** bản ghi train. Mỗi lô demo có **{normal['current_rows']}** bản ghi từ tập test. Lô dịch chuyển được tạo bằng cách cộng 5 K vào nhiệt độ không khí, cộng 10 Nm vào mô-men xoắn và đặt 60% bản ghi thành loại H.

| Đặc trưng | Lô bình thường | Lô dịch chuyển | Ngưỡng | Cảnh báo lô dịch chuyển |
| --- | ---: | ---: | ---: | --- |
{drift_rows}

Lô bình thường: **{normal['status']}**. Lô dịch chuyển: **{shifted['status']}** với các đặc trưng: **{', '.join(shifted['drifted_features'])}**. Giá trị là khoảng cách total variation cho `Type` và thống kê KS cho đặc trưng số; đặc trưng số còn phải có p-value < {shifted['features'][FEATURES[1]]['p_value_threshold']} mới cảnh báo.

![So sánh mức dịch chuyển đầu vào](figures/drift_scores.png)

## Môi trường và giới hạn

Python {versions['python']}; scikit-learn {versions['scikit-learn']}; XGBoost {versions['xgboost']}; MLflow {versions['mlflow']}.

AI4I là dữ liệu mô phỏng; nhãn mô tả trạng thái hỏng **tại bản ghi hiện tại**, không phải thời gian còn lại trước khi hỏng. Lớp TWF có rất ít mẫu và theo mô tả của bộ dữ liệu xảy ra ngẫu nhiên trong khoảng hao mòn 200–240 phút, nên khó phân biệt với `No Failure` từ sáu đặc trưng. Ngưỡng drift là ngưỡng demo; drift đầu vào không tự chứng minh hiệu năng đã giảm.
"""


def export(data_path, model_path, metrics_path, labels_path, normal_path, shifted_path, raw_path, output_dir):
    params = load_params()
    output_dir = Path(output_dir)
    metrics = _load_json(metrics_path)
    labels = _load_json(labels_path)
    normal = _load_json(normal_path)
    shifted = _load_json(shifted_path)
    bundle = joblib.load(model_path)
    features, target = select_features(pd.read_csv(data_path))
    _, _, test_x, _, _, test_y = split_dataset(features, target, params)
    if len(test_x) != metrics["split_rows"]["test"]:
        raise ValueError("Test split does not match metrics")
    predicted = decide(bundle["model"].predict_proba(test_x), bundle["threshold"])
    matrix = confusion_matrix(test_y, predicted, labels=list(range(len(STATES))))
    if matrix.tolist() != metrics["test"]["confusion_matrix"]:
        raise ValueError("Saved model and reported confusion matrix disagree")
    macro_f1 = f1_score(test_y, predicted, labels=list(range(len(STATES))), average="macro", zero_division=0)
    if abs(macro_f1 - metrics["test"]["macro_f1"]) > 1e-10:
        raise ValueError("Saved model and reported macro-F1 disagree")
    if bundle["model_version"] != metrics["model_version"]:
        raise ValueError("Model bundle and metrics refer to different registry versions")
    evidence = {
        "dataset_sha256": hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
        "dataset_source": DATASET_URL,
        "dataset_doi": DATASET_DOI,
        "seed": params["seed"],
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
            "mlflow": version("mlflow"),
        },
        "labels": labels,
        "metrics": metrics,
        "monitoring": {"normal": normal, "shifted": shifted},
    }
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _evaluation_figure(matrix, metrics["test"]["per_class"], figures / "model_evaluation.png")
    _drift_figure(normal, shifted, figures / "drift_scores.png")
    (output_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )
    (output_dir / "evidence.md").write_text(_markdown(evidence), encoding="utf-8", newline="\n")
    print(f"Verified metrics and wrote report evidence to {output_dir}")
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/ai4i_failure_states.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw/ai4i2020.csv"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--labels", type=Path, default=Path("artifacts/label_summary.json"))
    parser.add_argument("--normal", type=Path, default=Path("artifacts/monitoring/normal.json"))
    parser.add_argument("--shifted", type=Path, default=Path("artifacts/monitoring/drifted.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    export(args.data, args.model, args.metrics, args.labels, args.normal, args.shifted, args.raw, args.output_dir)


if __name__ == "__main__":
    main()
