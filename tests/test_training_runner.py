"""The training command must preserve split lineage and reproducible results."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

import train
from training_pipeline import MODEL_SPECS
from transaction_features import MODEL_FEATURES


@pytest.fixture
def dataset(tmp_path):
    features, target = make_classification(
        n_samples=180,
        n_features=8,
        n_informative=4,
        n_redundant=0,
        weights=[0.7, 0.3],
        class_sep=0.7,
        random_state=19,
    )
    original = pd.DataFrame(features, columns=MODEL_FEATURES)
    original["isFraud"] = target
    # Retain multiplicity in the CSV; the runner must group duplicates itself.
    data = pd.concat(
        [original, original.iloc[:30], original.iloc[10:20]], ignore_index=True
    )
    path = tmp_path / "transactions.csv"
    data.to_csv(path, index=False)
    return path, pd.read_csv(path)


@pytest.fixture
def tiny_forest(monkeypatch):
    def model(model_name, random_state=42):
        assert model_name == "Random Forest"
        return RandomForestClassifier(
            n_estimators=4, max_depth=3, n_jobs=1, random_state=random_state
        )

    monkeypatch.setattr(train, "build_model", model)


def run_tiny(data_path, output_path):
    return train.run_training(
        data_path,
        output_path,
        model_names=["Random Forest"],
        n_splits=3,
        random_state=42,
    )


def test_runner_artifacts_and_predictions_match_the_untouched_holdout(
    dataset, tiny_forest, tmp_path
):
    path, data = dataset
    output = tmp_path / "evaluation"

    report = run_tiny(path, output)

    assert report["status"] == "completed"
    assert report["configuration"]["random_state"] == 42
    assert report["configuration"]["thread_limit"] == 1
    assert report["data"]["sha256"] == train.file_sha256(path)
    assert report["data"]["rows"] == len(data)
    assert report["data"]["unique_feature_groups"] == 180
    assert report["data"]["duplicate_excess_rows"] == 40
    assert report["split"]["duplicate_group_overlap"] == 0
    manifest_path = output / "split_assignments.csv"
    manifest = pd.read_csv(manifest_path)
    np.testing.assert_array_equal(manifest["row_position"], np.arange(len(data)))
    np.testing.assert_array_equal(manifest["isFraud"], data["isFraud"])
    assert manifest.groupby("group_id")["partition"].nunique().max() == 1
    assert report["split"]["assignments_sha256"] == train.file_sha256(manifest_path)

    training_rows = manifest.loc[
        manifest.partition == "train", "row_position"
    ].to_numpy()
    holdout_rows = manifest.loc[
        manifest.partition == "holdout", "row_position"
    ].to_numpy()
    assert len(training_rows) == report["split"]["train_rows"]
    assert len(holdout_rows) == report["split"]["holdout_rows"]
    assert set(training_rows).isdisjoint(holdout_rows)
    training_features = data.loc[training_rows, list(MODEL_FEATURES)]
    holdout_features = data.loc[holdout_rows, list(MODEL_FEATURES)]
    assert not set(map(tuple, training_features.to_numpy())) & set(
        map(tuple, holdout_features.to_numpy())
    )

    item = report["models"]["Random Forest"]
    artifact_path = Path(item["artifact"]["path"])
    assert artifact_path.parent == output
    assert artifact_path.name == MODEL_SPECS["Random Forest"]["artifact_filename"]
    assert item["artifact"]["sha256"] == train.file_sha256(artifact_path)
    fitted = joblib.load(artifact_path)
    assert list(fitted.named_steps) == ["scaler", "sampler", "model"]
    assert fitted.named_steps["model"].random_state == 42
    assert item["scaler_fit_rows"] == len(training_rows)
    assert fitted.named_steps["scaler"].n_samples_seen_ == len(training_rows)
    np.testing.assert_allclose(
        fitted.named_steps["scaler"].mean_, training_features.mean(axis=0)
    )

    prediction_path = Path(item["holdout_predictions"]["path"])
    predictions = pd.read_csv(prediction_path)
    assert item["holdout_predictions"]["sha256"] == train.file_sha256(prediction_path)
    np.testing.assert_array_equal(predictions.row_position, holdout_rows)
    np.testing.assert_array_equal(
        predictions.isFraud, data.loc[holdout_rows, "isFraud"]
    )
    np.testing.assert_array_equal(
        predictions.prediction, fitted.predict(holdout_features)
    )
    np.testing.assert_allclose(
        predictions.fraud_probability, fitted.predict_proba(holdout_features)[:, 1]
    )
    assert item["holdout"] == train.compute_metrics(
        fitted, holdout_features, data.loc[holdout_rows, "isFraud"]
    )
    unique = holdout_features.loc[~holdout_features.duplicated()]
    assert item["unique_vector_holdout_rows"] == len(unique)
    assert item["unique_vector_holdout"] == train.compute_metrics(
        fitted, unique, data.loc[unique.index, "isFraud"]
    )
    for fold in item["cv_folds"]:
        assert fold["group_overlap"] == fold["duplicate_feature_overlap"] == 0
        assert fold["train_rows"] + fold["validation_rows"] == len(training_rows)
        assert (
            fold["train_groups"] + fold["validation_groups"]
            == report["split"]["train_groups"]
        )
    assert (
        json.loads((output / "evaluation_report.json").read_text())["status"]
        == "completed"
    )


def test_repeated_seed_reproduces_splits_metrics_and_artifact_predictions(
    dataset, tiny_forest, tmp_path
):
    path, data = dataset
    first = run_tiny(path, tmp_path / "first")
    second = run_tiny(path, tmp_path / "second")
    assert first["data"] == second["data"]
    assert first["configuration"] == second["configuration"]
    assert first["split"] == second["split"]
    assert first["source_sha256"] == second["source_sha256"]
    first_model = first["models"]["Random Forest"]
    second_model = second["models"]["Random Forest"]
    for key in (
        "estimator_parameters",
        "cv_folds",
        "cv_summary",
        "holdout",
        "unique_vector_holdout",
        "warnings",
    ):
        assert first_model[key] == second_model[key]
    pd.testing.assert_frame_equal(
        pd.read_csv(first_model["holdout_predictions"]["path"]),
        pd.read_csv(second_model["holdout_predictions"]["path"]),
    )
    first_fitted = joblib.load(first_model["artifact"]["path"])
    second_fitted = joblib.load(second_model["artifact"]["path"])
    np.testing.assert_array_equal(
        first_fitted.predict_proba(data.loc[:, list(MODEL_FEATURES)]),
        second_fitted.predict_proba(data.loc[:, list(MODEL_FEATURES)]),
    )


def test_nonempty_output_is_preserved_without_loading_data(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "existing-artifact.txt"
    marker.write_text("preserve this result", encoding="utf-8")
    monkeypatch.setattr(
        train.pd,
        "read_csv",
        lambda *args, **kwargs: pytest.fail("Do not load data after refusing output"),
    )

    with pytest.raises(ValueError, match="empty"):
        train.run_training(tmp_path / "absent.csv", output)

    assert marker.read_text(encoding="utf-8") == "preserve this result"
    assert list(output.iterdir()) == [marker]


@pytest.mark.parametrize(
    "models", ([], ["Unknown"], ["Random Forest", "Random Forest"])
)
def test_invalid_model_selection_creates_no_output(tmp_path, models):
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="supported model"):
        train.run_training(tmp_path / "absent.csv", output, model_names=models)
    assert not output.exists()


@pytest.mark.parametrize("seed", (None, True, 1.5, "42", -1, 2**32))
def test_invalid_seed_creates_no_output(tmp_path, seed):
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="random_state"):
        train.run_training(tmp_path / "absent.csv", output, random_state=seed)
    assert not output.exists()
