"""Render metrics.json as a short Markdown report for pull-request comments."""

import argparse
import json
from pathlib import Path


def render(metrics):
    test = metrics["test"]
    ci = test.get("confidence_interval_95", {})
    calibration = metrics["calibration"]
    lines = [
        "## Model report (synthetic data, fast CI settings)",
        "",
        f"Selected model: **{metrics['selected_model']}**, threshold **{metrics['threshold']:.2f}** "
        f"({metrics['threshold_source']}). Calibration {'applied' if calibration['applied'] else 'not applied'} "
        f"(Brier {calibration['brier_uncalibrated']:.4f} -> {calibration['brier_calibrated']:.4f}).",
        "",
        "| Model | CV PR-AUC (mean ± std) | Precision | Recall | F2 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, v in metrics["validation"].items():
        lines.append(
            f"| {name} | {v['average_precision']:.3f} ± {v['average_precision_std']:.3f} | "
            f"{v['precision']:.3f} | {v['recall']:.3f} | {v['f2']:.3f} |"
        )
    interval = ci.get("average_precision")
    lines += [
        "",
        f"Test PR-AUC **{test['average_precision']:.3f}**"
        + (f" (95% CI {interval[0]:.3f}-{interval[1]:.3f})" if interval else "")
        + f", precision {test['precision']:.3f}, recall {test['recall']:.3f}.",
        "",
        "| | Predicted OK | Predicted failure |",
        "| --- | ---: | ---: |",
        f"| Actually OK | {test['true_negative']} | {test['false_positive']} |",
        f"| Actually failed | {test['false_negative']} | {test['true_positive']} |",
        "",
        "_Numbers come from synthetic data and reduced CV/search settings; they check the pipeline, "
        "not model quality. Run `dvc repro` for real results._",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("report.md"))
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.output.write_text(render(metrics), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
