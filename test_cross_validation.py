"""Run with python -m unittest -v test_cross_validation from the repository root."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from fraud_utils import (
    create_pipeline, cross_validation, split_and_sample_data, split_fraud_data,
)


class FraudValidationTests(unittest.TestCase):
    def setUp(self):
        features, labels = make_classification(
            n_samples=500, n_features=6, weights=[0.9, 0.1], class_sep=0.7, random_state=7
        )
        self.df = pd.DataFrame(features, columns=list("abcdef"))
        self.df["isFraud"] = labels
        self.X, self.holdout, self.y, self.y_holdout = split_fraud_data(self.df, "isFraud")

    def test_split_keeps_natural_class_balance_and_original_rows(self):
        y = self.df["isFraud"]
        train, test = train_test_split(self.df, test_size=0.2, stratify=y, random_state=42)
        for X, labels, raw in [(self.X, self.y, train), (self.holdout, self.y_holdout, test)]:
            pd.testing.assert_frame_equal(X, raw.drop(columns="isFraud"))
            pd.testing.assert_series_equal(labels, raw["isFraud"])

    def test_previously_resampled_reference_data_is_rejected(self):
        X, _, y, _ = split_and_sample_data(self.df, "isFraud", "adasyn", random_state=42)
        with self.assertRaisesRegex(ValueError, "split_fraud_data"):
            cross_validation(create_pipeline(LogisticRegression()), X, y, n_splits=4)

    def test_each_scaler_and_sampler_fit_only_on_training_rows(self):
        samplers = {"adasyn": ADASYN, "smote": BorderlineSMOTE, "smotetomek": SMOTETomek}
        for name, sampler in samplers.items():
            with self.subTest(sampler=name):
                self.check_folds(name, sampler)

    def check_folds(self, name, sampler):
        pipeline = create_pipeline(LogisticRegression(), sampling_technique=name)
        folds = list(StratifiedKFold(4, shuffle=True, random_state=42).split(self.X, self.y))
        original_fit_resample = sampler.fit_resample
        seen = []

        def audit_fit_resample(instance, X, y, **kwargs):
            # Compare every row to a scaler fitted exclusively on this training fold.
            train, _ = folds[len(seen)]
            expected = StandardScaler().fit_transform(self.X.iloc[train])
            np.testing.assert_allclose(X, expected)
            np.testing.assert_array_equal(y, self.y.iloc[train])
            seen.append(instance)
            return original_fit_resample(instance, X, y, **kwargs)

        with patch.object(sampler, "fit_resample", audit_fit_resample):
            scores = cross_validation(pipeline, self.X, self.y, n_splits=4)

        self.assertEqual(len(seen), len(folds))
        self.assertEqual(len({id(obj) for obj in seen}), len(folds))
        self.assertFalse(hasattr(pipeline.named_steps["scaler"], "mean_"))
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
