"""The notebook-facing helpers must use the same leakage-safe training path."""

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import ADASYN
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline as PlainPipeline
from sklearn.preprocessing import StandardScaler

import fraud_utils
from training_pipeline import grouped_cv_splits, grouped_train_test_split, prepare_training_data
from transaction_features import MODEL_FEATURES, generate_transaction_features


@pytest.fixture
def dataset():
    random = np.random.RandomState(17)
    amount = random.uniform(1, 500, 150)
    balances = random.uniform(100, 1000, 150)
    frame = pd.DataFrame({
        "step": random.randint(1, 744, 150),
        "type": 1,
        "amount": amount,
        "oldbalanceOrg": balances,
        "newbalanceOrig": np.maximum(0, balances - amount),
    })
    generate_transaction_features(frame, drop_newbalance=True)
    frame["isFraud"] = random.binomial(1, 0.35, 150)
    # Repeated feature vectors are separate observations but must stay together.
    return pd.concat([frame, frame.iloc[:20]], ignore_index=True)


def raw_split(dataset, strategy="adasyn"):
    with pytest.warns(DeprecationWarning, match="unresampled"):
        return fraud_utils.split_and_sample_data(dataset, "isFraud", strategy)


def vectors(frame):
    return set(frame.loc[:, list(MODEL_FEATURES)].itertuples(index=False, name=None))


@pytest.mark.parametrize("strategy", ("adasyn", "smote", "smotetomek"))
def test_legacy_split_returns_only_original_group_isolated_rows(dataset, strategy, monkeypatch):
    def should_not_sample(*args, **kwargs):
        raise AssertionError("Splitting must not synthesize rows")

    monkeypatch.setattr(ADASYN, "fit_resample", should_not_sample)
    X_train, X_test, y_train, y_test = raw_split(dataset, strategy)

    assert len(X_train) + len(X_test) == len(dataset)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert not vectors(X_train).intersection(vectors(X_test))
    original = dataset.drop(columns="isFraud")
    pd.testing.assert_frame_equal(X_train, original.loc[X_train.index])
    pd.testing.assert_frame_equal(X_test, original.loc[X_test.index])
    pd.testing.assert_series_equal(y_train, dataset.loc[X_train.index, "isFraud"])
    pd.testing.assert_series_equal(y_test, dataset.loc[X_test.index, "isFraud"])
    assert X_train.attrs["sampling_technique"] == strategy
    assert X_train.attrs["training_data_provenance"] == "unresampled"


def test_pipeline_clones_and_seeds_model_without_mutating_caller():
    model = RandomForestClassifier(n_estimators=5, random_state=None)
    pipeline = fraud_utils.create_pipeline(model, sampling_technique="smote", random_state=19)
    assert isinstance(pipeline, ResamplingPipeline)
    assert [name for name, _ in pipeline.steps] == ["scaler", "sampler", "model"]
    assert model.random_state is None
    assert pipeline.named_steps["model"] is not model
    assert pipeline.named_steps["model"].random_state == 19
    assert pipeline.named_steps["model"].n_jobs == 1
    assert pipeline.named_steps["sampler"].random_state == 19


def test_cross_validation_only_resamples_fold_training_rows_and_preserves_pipeline(dataset, monkeypatch):
    X_train, _, y_train, _ = raw_split(dataset)
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=5, max_depth=3))
    sample_sizes = []
    original = ADASYN.fit_resample

    def record_sampler(self, X, y):
        sample_sizes.append(len(X))
        return original(self, X, y)

    monkeypatch.setattr(ADASYN, "fit_resample", record_sampler)
    metrics = fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)
    assert len(sample_sizes) == 3
    assert all(size < len(X_train) for size in sample_sizes)
    assert not hasattr(pipeline.named_steps["scaler"], "mean_")
    assert not hasattr(pipeline.named_steps["model"], "estimators_")
    assert list(metrics.index) == [0, 1, 2, "Mean", "Std"]
    for fold in metrics.attrs["fold_audit"]:
        assert fold["group_overlap"] == fold["duplicate_feature_overlap"] == 0

    second = fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)
    pd.testing.assert_frame_equal(metrics, second)


def test_cv_summary_standard_deviation_uses_folds_only(dataset, monkeypatch):
    X_train, _, y_train, _ = raw_split(dataset)
    values = [0.2, 0.5, 0.9]
    keys = ("precision", "recall", "f1", "roc_auc", "accuracy", "average_precision", "balanced_accuracy")
    records = [{"metrics": dict.fromkeys(keys, value)} for value in values]
    monkeypatch.setattr(fraud_utils, "cross_validate_training", lambda *args, **kwargs: records)
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=3))
    result = fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)
    assert result.loc["Mean", "Precision"] == pytest.approx(np.mean(values))
    assert result.loc["Std", "Precision"] == pytest.approx(np.std(values, ddof=1))


@pytest.mark.parametrize("operation", ("cv", "tune"))
def test_marker_mismatch_is_explicit(dataset, operation):
    X_train, _, y_train, _ = raw_split(dataset, "smote")
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=3))
    with pytest.raises(ValueError, match="disagrees"):
        if operation == "cv":
            fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)
        else:
            fraud_utils.tune_and_retrain_pipeline(pipeline, {}, X_train, y_train, n_splits=3)


@pytest.mark.parametrize("operation", ("cv", "tune"))
def test_plain_nonresampling_pipeline_is_rejected(dataset, operation):
    X_train, _, y_train, _ = raw_split(dataset)
    pipeline = PlainPipeline([("scaler", StandardScaler()), ("model", RandomForestClassifier(n_estimators=3))])
    with pytest.raises(ValueError, match="imbalanced-learn"):
        if operation == "cv":
            fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)
        else:
            fraud_utils.tune_and_retrain_pipeline(pipeline, {}, X_train, y_train, n_splits=3)


@pytest.mark.parametrize("marker", ("resampled", "sampling_applied"))
def test_pre_resampled_training_is_rejected(dataset, marker):
    X_train, _, y_train, _ = raw_split(dataset)
    X_train.attrs[marker] = True
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=3))
    with pytest.raises(ValueError, match="unresampled"):
        fraud_utils.cross_validation(pipeline, X_train, y_train, n_splits=3)


def test_grid_search_uses_original_grouped_folds_and_refits_once(dataset, monkeypatch):
    X_train, _, y_train, _ = raw_split(dataset)
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=3))
    planned_folds = grouped_cv_splits(X_train, y_train, n_splits=3)
    planned_indices = {
        frozenset(X_train.iloc[train].index)
        for train, _ in planned_folds
    }
    fitted_indices = []
    original_fit = StandardScaler.fit

    def record_fit(self, X, y=None, sample_weight=None):
        fitted_indices.append(frozenset(X.index))
        return original_fit(self, X, y, sample_weight=sample_weight)

    monkeypatch.setattr(StandardScaler, "fit", record_fit)
    fitted, parameters = fraud_utils.tune_and_retrain_pipeline(
        pipeline, {"model__max_depth": [2, 3]}, X_train, y_train, n_splits=3
    )
    assert len(fitted_indices) == 7  # two candidates × three folds + one refit
    assert all(indices in planned_indices for indices in fitted_indices[:-1])
    assert fitted_indices[-1] == frozenset(X_train.index)
    assert fitted is not pipeline
    assert parameters["model__max_depth"] in (2, 3)
    assert pipeline.named_steps["model"].max_depth is None
    assert not hasattr(pipeline.named_steps["model"], "estimators_")
    assert hasattr(fitted.named_steps["model"], "estimators_")
    assert fitted.named_steps["model"].random_state == 42


@pytest.mark.parametrize("grid", (
    {"model__random_state": [None]},
    {"sampler": ["passthrough"]},
    {"model__n_jobs": [-1]},
))
def test_tuning_cannot_disable_sampling_or_reproducibility(dataset, grid):
    X_train, _, y_train, _ = raw_split(dataset)
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(n_estimators=3))
    with pytest.raises(ValueError):
        fraud_utils.tune_and_retrain_pipeline(pipeline, grid, X_train, y_train, n_splits=3)


def test_reference_loader_returns_raw_training_copies_without_sampling(dataset, monkeypatch):
    monkeypatch.setattr(fraud_utils.pd, "read_csv", lambda path: dataset.copy())

    def should_not_sample(*args, **kwargs):
        raise AssertionError("Serving reference loading must not resample or train")

    monkeypatch.setattr(fraud_utils, "split_and_sample_data", should_not_sample)
    monkeypatch.setattr(ADASYN, "fit_resample", should_not_sample)
    result = fraud_utils.get_data("fixture.csv")
    X, y, groups = prepare_training_data(dataset)
    expected_X, _, expected_y, _ = grouped_train_test_split(X, y, groups=groups)
    assert len(result) == 6
    for offset in range(0, 6, 2):
        pd.testing.assert_frame_equal(result[offset], expected_X)
        pd.testing.assert_series_equal(result[offset + 1], expected_y)
    assert result[0] is not result[2] and result[1] is not result[3]
    result[0].iloc[0, 0] = -999
    assert result[2].iloc[0, 0] != -999
