"""Run with python -m unittest -v test_cross_validation from the repository root."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from fraud_utils import (
    create_pipeline, cross_validation, split_fraud_data,
)
from training_pipeline import grouped_cv_splits
from transaction_features import MODEL_FEATURES


def feature_vectors(frame):
    return set(frame.itertuples(index=False, name=None))


class FraudValidationTests(unittest.TestCase):
    def setUp(self):
        features, labels = make_classification(
            n_samples=500, n_features=8, weights=[0.9, 0.1], class_sep=0.7, random_state=7
        )
        original = pd.DataFrame(features, columns=MODEL_FEATURES)
        original["isFraud"] = labels
        self.df = pd.concat([original, original.iloc[:40]], ignore_index=True)
        self.X, self.holdout, self.y, self.y_holdout = split_fraud_data(self.df, "isFraud")

    def test_split_keeps_natural_class_balance_and_original_rows(self):
        original_features = self.df.drop(columns="isFraud")
        self.assertGreater(len(self.df), len(feature_vectors(original_features)))
        self.assertEqual(len(self.X) + len(self.holdout), len(self.df))
        self.assertFalse(feature_vectors(self.X) & feature_vectors(self.holdout))
        for X, labels in [(self.X, self.y), (self.holdout, self.y_holdout)]:
            raw = self.df.loc[X.index]
            pd.testing.assert_frame_equal(X, raw.drop(columns="isFraud"))
            pd.testing.assert_series_equal(labels, raw["isFraud"])
            self.assertAlmostEqual(labels.mean(), self.df["isFraud"].mean(), delta=0.03)
        restored = pd.concat([
            self.X.assign(isFraud=self.y.to_numpy()),
            self.holdout.assign(isFraud=self.y_holdout.to_numpy()),
        ])
        self.assertEqual(
            Counter(restored.itertuples(index=False, name=None)),
            Counter(self.df.itertuples(index=False, name=None)),
        )

    def test_previously_resampled_reference_data_is_rejected(self):
        # Earlier helpers returned synthetic explanation reference rows. The
        # current legacy helper correctly returns original grouped rows instead.
        X, y = ADASYN(random_state=42).fit_resample(self.X, self.y)
        X.attrs["fraudsense_resampled"] = True
        y.attrs["fraudsense_resampled"] = True
        with self.assertRaisesRegex(ValueError, "split_fraud_data"):
            cross_validation(create_pipeline(LogisticRegression()), X, y, n_splits=4)

    def test_each_scaler_and_sampler_fit_only_on_training_rows(self):
        samplers = {"adasyn": ADASYN, "smote": BorderlineSMOTE, "smotetomek": SMOTETomek}
        for name, sampler in samplers.items():
            with self.subTest(sampler=name):
                self.check_folds(name, sampler)

    def check_folds(self, name, sampler):
        pipeline = create_pipeline(LogisticRegression(), sampling_technique=name)
        folds = grouped_cv_splits(self.X, self.y, n_splits=4, random_state=42)
        validation_positions = []
        for train, val in folds:
            self.assertFalse(feature_vectors(self.X.iloc[train]) & feature_vectors(self.X.iloc[val]))
            self.assertFalse(feature_vectors(self.X.iloc[train]) & feature_vectors(self.holdout))
            self.assertFalse(feature_vectors(self.X.iloc[val]) & feature_vectors(self.holdout))
            validation_positions.extend(val)
        np.testing.assert_array_equal(np.sort(validation_positions), np.arange(len(self.X)))
        expected_scaled = [StandardScaler().fit_transform(self.X.iloc[train]) for train, _ in folds]
        original_scaler_fit = StandardScaler.fit
        original_fit_resample = sampler.fit_resample
        seen = []
        seen_scalers = []

        def audit_scaler_fit(instance, X, y=None, **kwargs):
            train, _ = folds[len(seen_scalers)]
            pd.testing.assert_frame_equal(X, self.X.iloc[train])
            pd.testing.assert_series_equal(y, self.y.iloc[train])
            seen_scalers.append(instance)
            return original_scaler_fit(instance, X, y, **kwargs)

        def audit_fit_resample(instance, X, y, **kwargs):
            # Compare every row to a scaler fitted exclusively on this training fold.
            train, _ = folds[len(seen)]
            np.testing.assert_allclose(X, expected_scaled[len(seen)])
            np.testing.assert_array_equal(y, self.y.iloc[train])
            seen.append(instance)
            return original_fit_resample(instance, X, y, **kwargs)

        with (
            patch.object(StandardScaler, "fit", audit_scaler_fit),
            patch.object(sampler, "fit_resample", audit_fit_resample),
        ):
            scores = cross_validation(pipeline, self.X, self.y, n_splits=4)

        self.assertEqual(len(seen), len(folds))
        self.assertEqual(len({id(obj) for obj in seen}), len(folds))
        self.assertEqual(len(seen_scalers), len(folds))
        self.assertEqual(len({id(obj) for obj in seen_scalers}), len(folds))
        self.assertFalse(hasattr(pipeline.named_steps["scaler"], "mean_"))
        self.assertFalse(hasattr(pipeline.named_steps["model"], "classes_"))
        for i, (train, val) in enumerate(folds):
            fitted = clone(pipeline).fit(self.X.iloc[train], self.y.iloc[train])
            X_val, y_val = self.X.iloc[val], self.y.iloc[val]
            probs = fitted.predict_proba(X_val)[:, 1]
            accuracy = accuracy_score(y_val, fitted.predict(X_val))
            avg_precision = average_precision_score(y_val, probs)
            self.assertAlmostEqual(scores.loc[i, "Accuracy"], accuracy)
            self.assertAlmostEqual(scores.loc[i, "ROC AUC"], roc_auc_score(y_val, probs))
            self.assertAlmostEqual(scores.loc[i, "Average Precision"], avg_precision)

        raw = scores.iloc[:len(folds)]
        np.testing.assert_allclose(scores.loc["Mean"], raw.mean())
        np.testing.assert_allclose(scores.loc["Std"], raw.std(ddof=1))
        pipeline.fit(self.X, self.y)
        self.assertEqual(pipeline.predict_proba(self.holdout).shape, (len(self.y_holdout), 2))


if __name__ == "__main__":
    unittest.main()
