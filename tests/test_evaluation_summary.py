"""Completed model runs must share one intact protocol before publication."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from inference_resources import BASE_DIR
from summarize_evaluation import summarize_runs
from train import file_sha256
from training_pipeline import MODEL_SPECS
from transaction_features import MODEL_FEATURES


SOURCE_FILES = ("train.py", "training_pipeline.py", "transaction_features.py", "requirements.txt")


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


@pytest.fixture
def completed_runs(tmp_path):
    directory = tmp_path / "evaluation"
    directory.mkdir()
    groups = list(range(18)) + [0, 4]
    assignments = "row_position,group_id,isFraud,partition\n" + "".join(
        f"{position},{group},{int(group % 3 == 0)},{'train' if group < 14 else 'holdout'}\n"
        for position, group in enumerate(groups)
    )
    source_hashes = {name: file_sha256(BASE_DIR / name) for name in SOURCE_FILES}
    metrics = {
        "precision": 1.0, "recall": 1.0, "f1": 1.0, "roc_auc": 1.0,
        "average_precision": 1.0, "accuracy": 1.0, "balanced_accuracy": 1.0,
        "confusion_matrix": [[3, 0], [0, 1]],
    }
    records = []
    for name, specification in MODEL_SPECS.items():
        child = directory / name.lower().replace(" ", "_")
        child.mkdir()
        manifest = child / "split_assignments.csv"
        manifest.write_text(assignments, encoding="utf-8")
        artifact = child / specification["artifact_filename"]
        # Deliberately not a valid pickle: summary integrity checking must never
        # require deserializing an estimator or executing its contents.
        artifact.write_bytes(f"harmless placeholder for {name}".encode())
        predictions = child / (artifact.stem + "_holdout.csv")
        predictions.write_text(
            "row_position,group_id,isFraud,prediction,fraud_probability\n"
            "14,14,0,0,0.1\n15,15,1,1,0.9\n16,16,0,0,0.1\n17,17,0,0,0.1\n",
            encoding="utf-8",
        )
        result = {
            "sampling_technique": specification["sampling_technique"],
            "artifact": {"path": str(artifact), "sha256": file_sha256(artifact)},
            "holdout_predictions": {"path": str(predictions), "sha256": file_sha256(predictions)},
            "scaler_fit_rows": 16,
            "cv_folds": [
                {"fold": fold, "train_rows": 8, "validation_rows": 8,
                 "train_groups": 7, "validation_groups": 7,
                 "group_overlap": 0, "duplicate_feature_overlap": 0,
                 "metrics": deepcopy(metrics)}
                for fold in (1, 2)
            ],
            "cv_summary": {
                metric: {"mean": value, "std": 0.0}
                for metric, value in metrics.items() if metric != "confusion_matrix"
            },
            "holdout": deepcopy(metrics),
            "unique_vector_holdout": deepcopy(metrics),
            "unique_vector_holdout_rows": 4,
        }
        report = {
            "status": "completed",
            "created_at_utc": "2026-12-21T00:00:00+00:00",
            "elapsed_seconds": 0.1,
            "data": {
                "path": "fixture-data.csv", "sha256": "a" * 64,
                "rows": 20, "unique_feature_groups": 18, "duplicate_excess_rows": 2,
                "features": list(MODEL_FEATURES), "class_counts": {"0": 13, "1": 7},
            },
            "configuration": {
                "random_state": 42, "cv_folds": 2,
                "holdout_fraction_of_unique_groups": 0.2,
                "thread_limit": 1, "models": [name],
            },
            "split": {
                "train_rows": 16, "holdout_rows": 4,
                "train_groups": 14, "holdout_groups": 4,
                "train_class_counts": {"0": 10, "1": 6},
                "holdout_class_counts": {"0": 3, "1": 1},
                "duplicate_group_overlap": 0,
                "assignments_sha256": file_sha256(manifest),
            },
            "environment": {"python": "3.11.15", "packages": {"numpy": "1.24.3", "scikit-learn": "1.2.2"}},
            "source_sha256": source_hashes.copy(),
            "limitations": ["Fixture evaluation is not a temporal validation."],
            "models": {name: result},
        }
        path = child / "evaluation_report.json"
        save_report(path, report)
        records.append((path, report, name))
    return directory, records


def assert_no_master(directory):
    assert not (directory / "evaluation_report.json").exists()
    assert not (directory / "summary.md").exists()


def test_completed_runs_combine_without_loading_placeholder_models(completed_runs, monkeypatch):
    import joblib

    def forbidden_load(*args, **kwargs):
        raise AssertionError("Combining reports must not deserialize models")

    monkeypatch.setattr(joblib, "load", forbidden_load)
    directory, records = completed_runs
    combined = summarize_runs(directory)

    assert combined["status"] == "completed"
    assert list(combined["models"]) == list(MODEL_SPECS)
    assert combined["configuration"]["models"] == list(MODEL_SPECS)
    assert len(combined["runs"]) == 3
    assert combined["elapsed_seconds"] is None
    assert json.loads((directory / "evaluation_report.json").read_text()) == combined
    assert (directory / "split_assignments.csv").read_bytes() == (records[0][0].parent / "split_assignments.csv").read_bytes()
    summary = (directory / "summary.md").read_text(encoding="utf-8")
    for name in MODEL_SPECS:
        assert name in summary
    assert "unique-vector F1=100.0000%" in summary
    for source in SOURCE_FILES:
        archived = Path(combined["source_archive"]) / source
        assert archived.read_bytes() == (BASE_DIR / source).read_bytes()
        assert file_sha256(archived) == combined["source_sha256"][source]


@pytest.mark.parametrize("section,key,value", (
    ("configuration", "random_state", 19),
    ("configuration", "cv_folds", 3),
    ("configuration", "holdout_fraction_of_unique_groups", 0.3),
    ("configuration", "thread_limit", 2),
    ("data", "sha256", "b" * 64),
    ("split", "train_rows", 15),
    ("source_sha256", "train.py", "c" * 64),
))
def test_incompatible_protocols_are_rejected_before_master_creation(completed_runs, section, key, value):
    directory, records = completed_runs
    path, report, _ = records[1]
    report[section][key] = value
    save_report(path, report)
    with pytest.raises(ValueError):
        summarize_runs(directory)
    assert_no_master(directory)


def test_different_package_versions_are_rejected(completed_runs):
    directory, records = completed_runs
    path, report, _ = records[1]
    report["environment"]["packages"]["numpy"] = "different-version"
    save_report(path, report)
    with pytest.raises(ValueError, match="dependency"):
        summarize_runs(directory)
    assert_no_master(directory)


@pytest.mark.parametrize("status", ("running", "failed"))
def test_unfinished_run_cannot_produce_a_master(completed_runs, status):
    directory, records = completed_runs
    path, report, _ = records[1]
    report["status"] = status
    save_report(path, report)
    with pytest.raises(ValueError, match="complete"):
        summarize_runs(directory)
    assert_no_master(directory)


@pytest.mark.parametrize("field", ("group_overlap", "duplicate_feature_overlap"))
def test_cross_validation_leakage_is_rejected(completed_runs, field):
    directory, records = completed_runs
    path, report, name = records[1]
    report["models"][name]["cv_folds"][0][field] = 1
    save_report(path, report)
    with pytest.raises(ValueError, match="leakage"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_consistently_reported_outer_holdout_leakage_is_rejected(completed_runs):
    directory, records = completed_runs
    # All reports agree, so protocol equality alone cannot catch this leak.
    for path, report, _ in records:
        report["split"]["duplicate_group_overlap"] = 1
        save_report(path, report)
    with pytest.raises(ValueError):
        summarize_runs(directory)
    assert_no_master(directory)


@pytest.mark.parametrize("section,key", (
    ("cv_summary", "average_precision"),
    ("holdout", "precision"),
    ("unique_vector_holdout", "f1"),
))
def test_missing_render_fields_cannot_leave_a_completed_master(completed_runs, section, key):
    directory, records = completed_runs
    path, report, name = records[1]
    del report["models"][name][section][key]
    save_report(path, report)
    with pytest.raises(ValueError):
        summarize_runs(directory)
    assert_no_master(directory)


@pytest.mark.parametrize("record_key", ("artifact", "holdout_predictions"))
def test_tampered_model_or_prediction_files_fail_integrity_checks(completed_runs, record_key):
    directory, records = completed_runs
    _, report, name = records[1]
    Path(report["models"][name][record_key]["path"]).write_bytes(b"modified fixture")
    with pytest.raises(ValueError, match="integrity"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_tampered_split_assignments_fail_integrity_checks(completed_runs):
    directory, records = completed_runs
    (records[1][0].parent / "split_assignments.csv").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_missing_model_result_is_rejected(completed_runs):
    directory, records = completed_runs
    path, report, _ = records[1]
    report["models"] = {}
    save_report(path, report)
    with pytest.raises(ValueError, match="all three"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_missing_model_artifact_is_rejected(completed_runs):
    directory, records = completed_runs
    _, report, name = records[1]
    Path(report["models"][name]["artifact"]["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        summarize_runs(directory)
    assert_no_master(directory)


def test_scaler_fitted_on_resampled_rows_is_rejected(completed_runs):
    directory, records = completed_runs
    path, report, name = records[1]
    report["models"][name]["scaler_fit_rows"] += 1
    save_report(path, report)
    with pytest.raises(ValueError, match="scaler"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_changed_source_cannot_be_archived_under_its_old_hash(completed_runs):
    directory, records = completed_runs
    for path, report, _ in records:
        report["source_sha256"]["train.py"] = "0" * 64
        save_report(path, report)
    with pytest.raises(ValueError, match="source changed"):
        summarize_runs(directory)
    assert_no_master(directory)


def test_empty_directory_has_no_completed_evaluation(tmp_path):
    with pytest.raises(ValueError, match="No per-model"):
        summarize_runs(tmp_path)
    assert_no_master(tmp_path)
