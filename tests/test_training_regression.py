"""Training boundaries, fitted preprocessing, and RNG state must stay isolated."""

import numpy as np
import pandas as pd
import pytest
from imblearn.base import BaseSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from training_pipeline import (
    build_model,
    create_training_pipeline,
    cross_validate_training,
    grouped_cv_splits,
    grouped_train_test_split,
    prepare_training_data,
)
from transaction_features import MODEL_FEATURES


@pytest.fixture
def transactions():
    position = np.arange(72)
    amount = position.astype(float) + 20
    balance = 200 + position.astype(float) * 3
    frame = pd.DataFrame({
        "step": position + 1,
        "type": 1,
        "amount": amount,
        "oldbalanceOrg": balance,
        "bal_chg": -amount,
        "orig_zero": 0,
        "amt_bal_ratio": amount / balance,
        "chg_amt_ratio": -1.0,
        "isFraud": (position % 3 == 0).astype(int),
    })
    # Duplicate complete feature vectors, then remove the uniqueness of the
    # DataFrame index as well. Leakage checks must depend on features, not ids.
    duplicated = frame.iloc[np.r_[np.arange(72), np.arange(24), np.arange(24)]].copy()
    duplicated.index = np.arange(len(duplicated)) % 7
    return duplicated


def feature_vectors(frame):
    return set(map(tuple, frame.loc[:, list(MODEL_FEATURES)].to_numpy()))


def test_duplicate_groups_are_disjoint_at_outer_and_inner_boundaries(transactions):
    features, labels, _ = prepare_training_data(transactions)
    train, holdout, train_labels, holdout_labels = grouped_train_test_split(
        features, labels, random_state=42
    )

    assert not feature_vectors(train) & feature_vectors(holdout)
    assert len(train) + len(holdout) == len(transactions)
    assert len(train) > len(feature_vectors(train))
    assert train.index.equals(train_labels.index)
    assert holdout.index.equals(holdout_labels.index)
    assert set(train_labels) == set(holdout_labels) == {0, 1}
    validation_positions = []
    for train_positions, validation in grouped_cv_splits(
        train, train_labels, n_splits=3, random_state=42
    ):
        assert not feature_vectors(train.iloc[train_positions]) & feature_vectors(train.iloc[validation])
        assert not feature_vectors(train.iloc[train_positions]) & feature_vectors(holdout)
        assert not feature_vectors(train.iloc[validation]) & feature_vectors(holdout)
        validation_positions.extend(validation)
    np.testing.assert_array_equal(np.sort(validation_positions), np.arange(len(train)))


@pytest.mark.parametrize("shuffle_seed", (1, 19))
def test_group_isolation_does_not_depend_on_source_order_or_index(transactions, shuffle_seed):
    shuffled = transactions.sample(frac=1, random_state=shuffle_seed)
    features, labels, _ = prepare_training_data(shuffled)
    first = grouped_train_test_split(features, labels, random_state=42)
    second = grouped_train_test_split(features, labels, random_state=42)
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])
    assert not feature_vectors(first[0]) & feature_vectors(first[1])
    first_folds = grouped_cv_splits(features, labels, n_splits=3, random_state=42)
    second_folds = grouped_cv_splits(features, labels, n_splits=3, random_state=42)
    for (train, valid), (again_train, again_valid) in zip(first_folds, second_folds):
        np.testing.assert_array_equal(train, again_train)
        np.testing.assert_array_equal(valid, again_valid)
        assert not feature_vectors(features.iloc[train]) & feature_vectors(features.iloc[valid])


def test_identical_features_with_conflicting_labels_are_rejected(transactions):
    conflicting = transactions.iloc[[0]].copy()
    conflicting["isFraud"] = 1 - conflicting["isFraud"]
    with pytest.raises(ValueError):
        prepare_training_data(pd.concat([transactions, conflicting]))


@pytest.mark.parametrize("splitter", (grouped_train_test_split, grouped_cv_splits))
def test_explicit_row_ids_cannot_override_duplicate_feature_isolation(transactions, splitter):
    features, labels, _ = prepare_training_data(transactions)
    with pytest.raises(ValueError, match="Identical feature rows"):
        splitter(features, labels, groups=np.arange(len(features)), random_state=42)


class RecordingScaler(StandardScaler):
    observations = []

    def fit(self, X, y=None, sample_weight=None):
        self.observations.append((self, X.copy(), np.asarray(y).copy()))
        return super().fit(X, y, sample_weight=sample_weight)


class RecordingSampler(BaseSampler):
    _sampling_type = "over-sampling"
    observations = []

    def __init__(self, random_state=None):
        super().__init__(sampling_strategy="auto")
        self.random_state = random_state

    def _fit_resample(self, X, y):
        self.observations.append((self, np.asarray(X).copy(), np.asarray(y).copy()))
        return X, y


class RecordingClassifier(LogisticRegression):
    observations = []

    def fit(self, X, y, sample_weight=None):
        self.observations.append((self, np.asarray(X).copy(), np.asarray(y).copy()))
        return super().fit(X, y, sample_weight=sample_weight)


def test_only_fold_training_rows_fit_scaler_sampler_and_classifier(transactions):
    features, labels, _ = prepare_training_data(transactions)
    expected_folds = grouped_cv_splits(features, labels, n_splits=3, random_state=42)
    original = Pipeline([
        ("scaler", RecordingScaler()),
        ("sampler", RecordingSampler()),
        ("model", RecordingClassifier(max_iter=200)),
    ])
    recorders = (RecordingScaler, RecordingSampler, RecordingClassifier)
    for recorder in recorders:
        recorder.observations.clear()
    try:
        records = cross_validate_training(original, features, labels, n_splits=3, random_state=42)
        assert len(records) == len(expected_folds) == 3
        assert all(len(recorder.observations) == 3 for recorder in recorders)
        for index, (train, validation) in enumerate(expected_folds):
            scaler, raw_values, scaler_labels = RecordingScaler.observations[index]
            sampler, sampled_values, sampler_labels = RecordingSampler.observations[index]
            classifier, fitted_values, classifier_labels = RecordingClassifier.observations[index]
            pd.testing.assert_frame_equal(raw_values, features.iloc[train])
            np.testing.assert_array_equal(scaler_labels, labels.iloc[train])
            expected_scaler = StandardScaler().fit(features.iloc[train])
            np.testing.assert_allclose(scaler.mean_, expected_scaler.mean_)
            expected_values = expected_scaler.transform(features.iloc[train])
            np.testing.assert_allclose(sampled_values, expected_values)
            np.testing.assert_allclose(fitted_values, expected_values)
            np.testing.assert_array_equal(sampler_labels, labels.iloc[train])
            np.testing.assert_array_equal(classifier_labels, labels.iloc[train])
            assert len(sampled_values) == len(train)
            assert sampler.random_state == classifier.random_state == 42
            assert scaler is not original.named_steps["scaler"]
            assert sampler is not original.named_steps["sampler"]
            assert classifier is not original.named_steps["model"]
            assert records[index]["validation_rows"] == len(validation)
            assert records[index]["group_overlap"] == records[index]["duplicate_feature_overlap"] == 0
        for recorder in recorders:
            assert len({id(record[0]) for record in recorder.observations}) == 3
        assert not hasattr(original.named_steps["scaler"], "mean_")
        assert not hasattr(original.named_steps["model"], "classes_")
        assert original.named_steps["sampler"].random_state is None
    finally:
        for recorder in recorders:
            recorder.observations.clear()


def test_pipeline_training_is_repeatable_and_does_not_seed_the_callers_model(transactions):
    features, labels, _ = prepare_training_data(transactions)
    model = RandomForestClassifier(n_estimators=7, max_depth=3, random_state=None)
    first = create_training_pipeline(model, "smote", random_state=17)
    second = create_training_pipeline(model, "smote", random_state=17)
    first.fit(features, labels)
    second.fit(features, labels)

    np.testing.assert_array_equal(first.predict_proba(features), second.predict_proba(features))
    assert model.random_state is None and not hasattr(model, "classes_")
    assert first.named_steps["model"].random_state == second.named_steps["model"].random_state == 17
    assert first.named_steps["sampler"].random_state == second.named_steps["sampler"].random_state == 17


def test_all_active_model_builders_include_explicit_random_seeds():
    for name in ("Random Forest", "Gradient Boost", "Neural Network"):
        first = build_model(name, random_state=29)
        second = build_model(name, random_state=29)
        assert first is not second
        assert first.get_params() == second.get_params()
        assert first.random_state == 29
