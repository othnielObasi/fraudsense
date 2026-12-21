"""Independently reload the staged models and reconstruct their reported metrics."""

import json
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from train import file_sha256  # noqa: E402
from training_pipeline import compute_metrics  # noqa: E402
from transaction_features import MODEL_FEATURES  # noqa: E402


def verify():
    directory = Path(__file__).resolve().parent
    report = json.loads((directory / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert file_sha256(report["data"]["path"]) == report["data"]["sha256"]
    data = pd.read_csv(report["data"]["path"])
    verification = {"status": "passed", "models": {}}
    with threadpool_limits(limits=1):
        for name, result in report["models"].items():
            assert file_sha256(result["artifact"]["path"]) == result["artifact"]["sha256"]
            assert file_sha256(result["holdout_predictions"]["path"]) == result["holdout_predictions"]["sha256"]
            saved = pd.read_csv(result["holdout_predictions"]["path"])
            X = data.loc[saved["row_position"], list(MODEL_FEATURES)]
            y = data.loc[saved["row_position"], "isFraud"]
            model = joblib.load(result["artifact"]["path"])
            assert tuple(model.feature_names_in_) == MODEL_FEATURES
            assert int(model.named_steps["scaler"].n_samples_seen_) == report["split"]["train_rows"]
            np.testing.assert_array_equal(model.predict(X), saved["prediction"])
            np.testing.assert_array_equal(y.to_numpy(), saved["isFraud"])
            fraud_index = int(np.flatnonzero(model.classes_ == 1)[0])
            np.testing.assert_allclose(
                model.predict_proba(X)[:, fraud_index], saved["fraud_probability"], atol=1e-14, rtol=1e-12
            )
            unique = X.loc[~X.duplicated()]
            for label, features, labels in (
                ("holdout", X, y),
                ("unique_vector_holdout", unique, y.loc[unique.index]),
            ):
                recalculated = compute_metrics(model, features, labels)
                for key, value in recalculated.items():
                    if key == "confusion_matrix":
                        assert value == result[label][key]
                    else:
                        np.testing.assert_allclose(value, result[label][key], atol=1e-12, rtol=1e-12)
            verification["models"][name] = {
                "holdout_rows": len(X), "unique_feature_vectors": len(unique),
                "artifact_reloaded": True, "saved_predictions_match": True,
                "saved_probabilities_match": True, "all_metrics_recomputed": True,
            }
    (directory / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(verification, indent=2))
    return verification


if __name__ == "__main__":
    verify()
