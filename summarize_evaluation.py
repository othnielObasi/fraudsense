"""Verify and combine independent model runs made with one frozen protocol."""

import argparse
import json
import math
import shutil
from pathlib import Path

from inference_resources import BASE_DIR
from train import MODEL_SPECS, _write_json, file_sha256


def _validate_result_metadata(result, n_splits):
    """Validate every value needed for publication before creating reports."""
    try:
        metrics = result["holdout"]
        values = [metrics[name] for name in ("precision", "recall", "f1", "roc_auc", "average_precision")]
        values.extend((result["unique_vector_holdout"]["f1"],
                       result["cv_summary"]["average_precision"]["mean"],
                       result["cv_summary"]["average_precision"]["std"]))
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise ValueError("Invalid metric values")
        matrix = metrics["confusion_matrix"]
        if len(matrix) != 2 or any(len(row) != 2 for row in matrix):
            raise ValueError("Invalid confusion matrix shape")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for row in matrix for value in row):
            raise ValueError("Invalid confusion matrix counts")
        if len(result["cv_folds"]) != n_splits:
            raise ValueError("Cross-validation fold count disagrees with the protocol")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Incomplete or invalid evaluation result metadata") from exc


def summarize_runs(directory):
    directory = Path(directory).resolve()
    paths = sorted(path for path in directory.glob("*/evaluation_report.json"))
    if not paths:
        raise ValueError("No per-model evaluation reports were found.")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    first = reports[0]
    if any(report["status"] != "completed" for report in reports):
        raise ValueError("All model runs must complete before results are combined.")
    if first["split"]["duplicate_group_overlap"] != 0:
        raise ValueError("The holdout reports duplicate-group leakage.")
    protocol_keys = ("random_state", "cv_folds", "holdout_fraction_of_unique_groups", "thread_limit")
    models = {}
    for path, report in zip(paths, reports):
        if report["data"] != first["data"] or report["split"] != first["split"]:
            raise ValueError("Model runs used different datasets or holdout assignments.")
        if report["source_sha256"] != first["source_sha256"]:
            raise ValueError("Model runs used different training source revisions.")
        if any(report["configuration"][key] != first["configuration"][key] for key in protocol_keys):
            raise ValueError("Model runs used different evaluation protocols.")
        if report["environment"]["packages"] != first["environment"]["packages"]:
            raise ValueError("Model runs used different dependency versions.")
        if file_sha256(path.parent / "split_assignments.csv") != report["split"]["assignments_sha256"]:
            raise ValueError("Saved split assignments failed their integrity check.")
        for name, result in report["models"].items():
            if name in models:
                raise ValueError(f"Duplicate result for {name}.")
            _validate_result_metadata(result, first["configuration"]["cv_folds"])
            for key in ("artifact", "holdout_predictions"):
                record = result[key]
                if file_sha256(record["path"]) != record["sha256"]:
                    raise ValueError(f"{name} {key} failed its integrity check.")
            if any(fold["group_overlap"] or fold["duplicate_feature_overlap"] for fold in result["cv_folds"]):
                raise ValueError("A cross-validation fold reports duplicate leakage.")
            if result["scaler_fit_rows"] != first["split"]["train_rows"]:
                raise ValueError("The scaler was not fitted on exactly the original training rows.")
            models[name] = result
    if set(models) != set(MODEL_SPECS):
        raise ValueError("The comparison requires all three predefined model configurations.")
    # Preserve the exact source bytes used by this run, rather than merely a hash.
    source_dir = directory / "source"
    for name, expected in first["source_sha256"].items():
        source = BASE_DIR / name
        if file_sha256(source) != expected:
            raise ValueError(f"Training source changed before archival: {name}")
    combined = {
        **first,
        "configuration": {**first["configuration"], "models": list(MODEL_SPECS)},
        "models": {name: models[name] for name in MODEL_SPECS},
        "runs": [str(path) for path in paths],
        "source_archive": str(source_dir),
        "elapsed_seconds": None,
    }
    lines = [
        "# FraudSense grouped evaluation", "",
        f"Full dataset: {first['data']['rows']:,} rows; {first['data']['unique_feature_groups']:,} unique feature vectors.",
        f"Training: {first['split']['train_rows']:,} rows; untouched holdout: {first['split']['holdout_rows']:,} rows.",
        f"Seed {first['configuration']['random_state']}; {first['configuration']['cv_folds']}-fold stratified group cross-validation; one numerical thread per model.",
        "Identical feature vectors stay together across every split. Duplicate multiplicities remain within partitions.",
        "Scaling and resampling are fitted only inside each training fold. Final artifacts use training rows only.", "",
        "| Model | Holdout precision | Recall | F1 | ROC AUC | Average precision | CV AP mean ± SD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MODEL_SPECS:
        item = models[name]
        metrics = item["holdout"]
        average_precision = item["cv_summary"]["average_precision"]
        lines.append(f"| {name} | {metrics['precision']:.4%} | {metrics['recall']:.4%} | {metrics['f1']:.4%} "
                     f"| {metrics['roc_auc']:.6f} | {metrics['average_precision']:.6f} "
                     f"| {average_precision['mean']:.6f} ± {average_precision['std']:.6f} |")
    lines.extend(["", "## Holdout errors", "", "Matrices use actual/predicted class order [0, 1].", ""])
    for name in MODEL_SPECS:
        item = models[name]
        tn, fp = item["holdout"]["confusion_matrix"][0]
        fn, tp = item["holdout"]["confusion_matrix"][1]
        lines.append(f"- {name}: TN={tn:,}, FP={fp:,}, FN={fn:,}, TP={tp:,}; "
                     f"unique-vector F1={item['unique_vector_holdout']['f1']:.4%}.")
    lines.extend(["", "## Reproduce and inspect", "", "```bash",
                  "python train.py --folds 5 --seed 42 --output evaluation/repeat-seed42", "```", "",
                  "The CLI trains sequentially by default. This evaluation used separate per-model runs to overlap two single-thread workers.",
                  "The JSON report contains fold audits, full metrics, hyperparameters, package versions, hashes, warnings, and artifact paths.",
                  "Split assignments and per-model holdout predictions permit independent metric reconstruction.",
                  "The source directory preserves the exact training code and requirements used for this run.", "",
                  "## Interpretation limits", ""])
    lines.extend(f"- {limitation}" for limitation in first["limitations"])
    lines.extend(["", "## Artifacts", ""])
    for name in MODEL_SPECS:
        artifact = Path(models[name]["artifact"]["path"])
        lines.append(f"- {name}: [{artifact.name}]({artifact.relative_to(directory).as_posix()})")
    source_dir.mkdir(exist_ok=True)
    for name in first["source_sha256"]:
        shutil.copyfile(BASE_DIR / name, source_dir / name)
    _write_json(directory / "evaluation_report.json", combined)
    shutil.copyfile(paths[0].parent / "split_assignments.csv", directory / "split_assignments.csv")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize_runs(parser.parse_args().directory)
