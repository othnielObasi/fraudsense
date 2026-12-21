"""Reproduce grouped, fold-local training without replacing serving artifacts."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from inference_resources import BASE_DIR, DATA_PATH
from training_pipeline import (
    DEFAULT_SEED,
    MODEL_SPECS,
    build_model,
    compute_metrics,
    create_training_pipeline,
    cross_validate_training,
    grouped_train_test_split,
    prepare_training_data,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return repr(value)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_value, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _class_counts(labels):
    return {str(label): int(count) for label, count in labels.value_counts().sort_index().items()}


def _metric_summary(folds):
    names = [name for name, value in folds[0]["metrics"].items() if np.isscalar(value)]
    return {
        name: {
            "mean": float(np.mean([fold["metrics"][name] for fold in folds])),
            "std": float(np.std([fold["metrics"][name] for fold in folds], ddof=1)),
        }
        for name in names
    }


def run_training(
    data_path=DATA_PATH,
    output_dir=None,
    *,
    model_names=None,
    n_splits=5,
    test_size=0.2,
    random_state=DEFAULT_SEED,
):
    """Evaluate fixed model configurations on one untouched grouped holdout.

    Original duplicate multiplicities are retained within partitions. No model
    or hyperparameter is selected using holdout results. Artifacts remain in the
    report directory, separate from the models loaded by the serving app.
    """
    data_path = Path(data_path).resolve()
    selected = list(MODEL_SPECS) if model_names is None else list(model_names)
    if not selected or len(set(selected)) != len(selected) or any(name not in MODEL_SPECS for name in selected):
        raise ValueError("Select distinct supported model names.")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state < 2**32:
        raise ValueError("random_state must be an integer between 0 and 2**32 - 1.")
    output_dir = Path(output_dir or BASE_DIR / "evaluation" / f"grouped-seed{random_state}").resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty; existing results are preserved: {output_dir}")

    data = pd.read_csv(data_path).reset_index(drop=True)
    X, y, groups = prepare_training_data(data)
    X_train, X_test, y_train, y_test = grouped_train_test_split(
        X, y, test_size=test_size, random_state=random_state, groups=groups
    )
    train_groups, test_groups = groups.loc[X_train.index], groups.loc[X_test.index]
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        raise RuntimeError("Duplicate feature groups crossed the holdout boundary.")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.DataFrame({
        "row_position": X.index,
        "group_id": groups.to_numpy(),
        "isFraud": y.to_numpy(),
        "partition": np.where(X.index.isin(X_train.index), "train", "holdout"),
    })
    manifest.to_csv(output_dir / "split_assignments.csv", index=False)
    unique_test = X_test.loc[~X_test.duplicated()]
    source_files = ("train.py", "training_pipeline.py", "transaction_features.py", "requirements.txt")
    report = {
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "path": str(data_path), "sha256": file_sha256(data_path),
            "rows": len(data), "unique_feature_groups": int(groups.nunique()),
            "duplicate_excess_rows": int(len(data) - groups.nunique()),
            "class_counts": _class_counts(y), "features": X.columns.tolist(),
        },
        "configuration": {
            "random_state": random_state, "cv_folds": n_splits,
            "holdout_fraction_of_unique_groups": test_size,
            "grouping": "Exact equality of all eight model features; conflicting labels rejected.",
            "duplicate_policy": "Keep all identical feature rows in the same partition and fold; retain multiplicities.",
            "resampling": "StandardScaler, then sampler, then classifier; fitted independently inside each training fold.",
            "decision_rule": "Estimator predict() with its default decision rule; no holdout threshold tuning.",
            "thread_limit": 1, "models": selected,
        },
        "split": {
            "train_rows": len(X_train), "holdout_rows": len(X_test),
            "train_groups": int(train_groups.nunique()), "holdout_groups": int(test_groups.nunique()),
            "train_class_counts": _class_counts(y_train), "holdout_class_counts": _class_counts(y_test),
            "duplicate_group_overlap": len(overlap),
            "assignments_sha256": file_sha256(output_dir / "split_assignments.csv"),
        },
        "environment": {
            "python": sys.version, "platform": platform.platform(),
            "packages": dict(sorted((distribution.metadata["Name"], distribution.version)
                                    for distribution in importlib.metadata.distributions())),
            "threadpools": threadpool_info(),
        },
        "source_sha256": {name: file_sha256(BASE_DIR / name) for name in source_files},
        "limitations": [
            "Group isolation prevents identical-feature leakage; account/event identifiers are unavailable.",
            "This is a random grouped holdout, not temporal or external validation.",
            "Repeated test vectors retain multiplicity; unique-vector metrics are reported separately.",
            "Oversampling in engineered feature space does not establish probability calibration or causal validity.",
            "Serving models were preserved and were not selected or promoted by this run.",
            "Historical notebook metrics used a different, leakage-prone protocol and are not directly comparable.",
        ],
        "models": {},
    }
    report_path = output_dir / "evaluation_report.json"
    _write_json(report_path, report)
    print(f"Dataset: {len(data):,} rows; {groups.nunique():,} groups", flush=True)
    print(f"Train: {len(X_train):,}; untouched holdout: {len(X_test):,}; group overlap: {len(overlap)}", flush=True)
    started = time.perf_counter()
    try:
        for name in selected:
            spec = MODEL_SPECS[name]
            estimator = build_model(name, random_state=random_state)
            pipeline = create_training_pipeline(
                estimator, spec["sampling_technique"], random_state=random_state
            )
            model_start = time.perf_counter()
            print(f"{name}: starting {n_splits}-fold grouped cross-validation", flush=True)

            def progress(record):
                metrics = record["metrics"]
                print(f"{name}: fold {record['fold']}/{n_splits}: "
                      f"precision={metrics['precision']:.4f}, recall={metrics['recall']:.4f}, "
                      f"AP={metrics['average_precision']:.4f}; group overlap={record['group_overlap']}", flush=True)

            with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=1):
                warnings.simplefilter("always")
                folds = cross_validate_training(
                    pipeline, X_train, y_train, n_splits=n_splits,
                    random_state=random_state, groups=train_groups, progress_callback=progress,
                )
                print(f"{name}: fitting all original training rows (holdout excluded)", flush=True)
                pipeline.fit(X_train, y_train)
                holdout = compute_metrics(pipeline, X_test, y_test)
                unique_holdout = compute_metrics(pipeline, unique_test, y_test.loc[unique_test.index])
                predictions = pipeline.predict(X_test)
                fraud_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
                probabilities = pipeline.predict_proba(X_test)[:, fraud_index]
            model_path = output_dir / spec["artifact_filename"]
            joblib.dump(pipeline, model_path)
            prediction_path = output_dir / (model_path.stem + "_holdout.csv")
            pd.DataFrame({
                "row_position": X_test.index, "group_id": test_groups.to_numpy(),
                "isFraud": y_test.to_numpy(), "prediction": predictions,
                "fraud_probability": probabilities,
            }).to_csv(prediction_path, index=False, float_format="%.17g")
            item = {
                "sampling_technique": spec["sampling_technique"],
                "estimator_parameters": estimator.get_params(deep=False),
                "cv_folds": folds, "cv_summary": _metric_summary(folds),
                "holdout": holdout, "unique_vector_holdout": unique_holdout,
                "unique_vector_holdout_rows": len(unique_test),
                "scaler_fit_rows": int(pipeline.named_steps["scaler"].n_samples_seen_),
                "fit_iterations": getattr(pipeline.named_steps["model"], "n_iter_", None),
                "warnings": sorted(set(str(warning.message) for warning in captured)),
                "elapsed_seconds": time.perf_counter() - model_start,
                "artifact": {"path": str(model_path), "sha256": file_sha256(model_path)},
                "holdout_predictions": {"path": str(prediction_path), "sha256": file_sha256(prediction_path)},
            }
            report["models"][name] = item
            _write_json(output_dir / (model_path.stem + "_metrics.json"), item)
            _write_json(report_path, report)
            print(f"{name}: holdout precision={holdout['precision']:.4f}, recall={holdout['recall']:.4f}, "
                  f"F1={holdout['f1']:.4f}, AP={holdout['average_precision']:.4f}", flush=True)
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        _write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_SPECS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    run_training(args.data, args.output, model_names=args.models, n_splits=args.folds,
                 test_size=args.test_size, random_state=args.seed)


if __name__ == "__main__":
    main()
