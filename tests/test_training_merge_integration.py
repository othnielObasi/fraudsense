"""The nine-candidate notebook must retain the grouped training contract."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier

import fraud_utils
from training_pipeline import (
    grouped_cv_splits,
    grouped_train_test_split,
    prepare_training_data,
)
from transaction_features import MODEL_FEATURES


@pytest.fixture
def transactions():
    positions = np.arange(72)
    amount = positions.astype(float) + 20
    balances = 200 + positions.astype(float) * 3
    frame = pd.DataFrame({
        "step": positions + 1,
        "type": 1,
        "amount": amount,
        "oldbalanceOrg": balances,
        "bal_chg": -amount,
        "orig_zero": 0,
        "amt_bal_ratio": amount / balances,
        "chg_amt_ratio": -1.0,
        "isFraud": (positions % 3 == 0).astype(int),
    })
    repeated = frame.iloc[np.r_[positions, positions[:24], positions[:24]]].copy()
    # Row index labels cannot be used to distinguish observations or groups.
    repeated.index = np.arange(len(repeated)) % 7
    return repeated


def feature_vectors(frame):
    return set(frame.loc[:, list(MODEL_FEATURES)].itertuples(index=False, name=None))


@pytest.mark.parametrize("seed", (42, 19))
def test_shared_split_matches_grouped_core_and_preserves_observations(transactions, seed):
    X, y, groups = prepare_training_data(transactions)
    expected = grouped_train_test_split(X, y, random_state=seed, groups=groups)
    result = fraud_utils.split_fraud_data(transactions, "isFraud", random_state=seed)
    repeated = fraud_utils.split_fraud_data(transactions, "isFraud", random_state=seed)

    for actual, core, again in zip(result, expected, repeated):
        if isinstance(actual, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, core)
            pd.testing.assert_frame_equal(actual, again)
        else:
            pd.testing.assert_series_equal(actual, core)
            pd.testing.assert_series_equal(actual, again)
        assert actual.attrs["training_data_provenance"] == "unresampled"
        assert "sampling_technique" not in actual.attrs

    X_train, X_test, y_train, y_test = result
    assert not feature_vectors(X_train) & feature_vectors(X_test)
    assert X_train.index.equals(y_train.index)
    assert X_test.index.equals(y_test.index)
    assert len(X_train) + len(X_test) == len(transactions)
    restored = pd.concat([
        X_train.assign(isFraud=y_train.to_numpy()),
        X_test.assign(isFraud=y_test.to_numpy()),
    ])
    assert Counter(restored.itertuples(index=False, name=None)) == Counter(
        transactions.itertuples(index=False, name=None)
    )


def test_shared_split_clears_inherited_sampler_strategy_without_mutating_input(transactions):
    transactions.attrs["sampling_technique"] = "adasyn"
    result = fraud_utils.split_fraud_data(transactions, "isFraud")
    assert all("sampling_technique" not in values.attrs for values in result)
    assert transactions.attrs["sampling_technique"] == "adasyn"


def test_all_nine_candidates_accept_the_same_original_split_and_folds(transactions, monkeypatch):
    X_train, _, y_train, _ = fraud_utils.split_fraud_data(transactions, "isFraud")
    folds = grouped_cv_splits(X_train, y_train, n_splits=10, random_state=42)
    calls = []
    metric_keys = (
        "precision", "recall", "f1", "roc_auc", "accuracy",
        "average_precision", "balanced_accuracy",
    )

    def inspect_cv(pipeline, X, y, *, n_splits, random_state, groups):
        assert X is X_train and y is y_train
        actual_folds = grouped_cv_splits(
            X, y, n_splits=n_splits, random_state=random_state, groups=groups
        )
        for (train, valid), (expected_train, expected_valid) in zip(actual_folds, folds):
            np.testing.assert_array_equal(train, expected_train)
            np.testing.assert_array_equal(valid, expected_valid)
        calls.append(pipeline)
        # Exercise the public compatibility/summary path without fitting models.
        return [{"metrics": dict.fromkeys(metric_keys, 0.5)} for _ in actual_folds]

    monkeypatch.setattr(fraud_utils, "cross_validate_training", inspect_cv)
    models = (
        RandomForestClassifier(random_state=42),
        GradientBoostingClassifier(random_state=42),
        MLPClassifier(max_iter=1000, random_state=42),
    )
    for sampler in ("adasyn", "smote", "smotetomek"):
        for model in models:
            pipeline = fraud_utils.create_pipeline(model, sampler, random_state=42)
            scores = fraud_utils.cross_validation(
                pipeline, X_train, y_train, n_splits=10, random_state=42
            )
            assert scores.loc["Mean", "Average Precision"] == 0.5
            assert not hasattr(pipeline.named_steps["scaler"], "mean_")
    assert len(calls) == 9


@pytest.mark.parametrize("alias", ("borderline-smote", "Borderline-SMOTE"))
def test_remote_sampler_alias_preserves_pipeline_and_legacy_split(transactions, alias):
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier(), alias)
    assert isinstance(pipeline.named_steps["sampler"], BorderlineSMOTE)
    with pytest.warns(DeprecationWarning, match="unresampled"):
        X_train, _, y_train, _ = fraud_utils.split_and_sample_data(
            transactions, "isFraud", alias
        )
    assert X_train.attrs["sampling_technique"] == "smote"
    assert y_train.attrs["sampling_technique"] == "smote"


@pytest.mark.parametrize("operation", ("shared_split", "legacy_split"))
def test_remote_resampled_marker_is_rejected_before_splitting(transactions, monkeypatch, operation):
    transactions.attrs["fraudsense_resampled"] = True

    def must_not_prepare(*args, **kwargs):
        raise AssertionError("Marked synthetic rows must be rejected before preparation")

    monkeypatch.setattr(fraud_utils, "prepare_training_data", must_not_prepare)
    with pytest.raises(ValueError, match="original, unresampled"):
        if operation == "shared_split":
            fraud_utils.split_fraud_data(transactions, "isFraud")
        else:
            fraud_utils.split_and_sample_data(transactions, "isFraud", "adasyn")


@pytest.mark.parametrize("operation", ("cv", "tune"))
@pytest.mark.parametrize("marked_input", ("features", "labels"))
def test_remote_marker_is_rejected_on_each_training_input_before_delegating(
    transactions, monkeypatch, operation, marked_input
):
    X_train, _, y_train, _ = fraud_utils.split_fraud_data(transactions, "isFraud")
    (X_train if marked_input == "features" else y_train).attrs["fraudsense_resampled"] = True
    pipeline = fraud_utils.create_pipeline(RandomForestClassifier())

    def must_not_delegate(*args, **kwargs):
        raise AssertionError("Marked synthetic rows must be rejected before validation or tuning")

    monkeypatch.setattr(fraud_utils, "cross_validate_training", must_not_delegate)
    monkeypatch.setattr(fraud_utils, "grouped_cv_splits", must_not_delegate)
    with pytest.raises(ValueError, match="original, unresampled"):
        if operation == "cv":
            fraud_utils.cross_validation(pipeline, X_train, y_train)
        else:
            fraud_utils.tune_and_retrain_pipeline(pipeline, {}, X_train, y_train)
