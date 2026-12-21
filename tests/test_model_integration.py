"""Check the production resource loader and fitted models against stored rows."""

import numpy as np
import pandas as pd
import pytest

from app import create_app
from inference_resources import DATA_PATH, load_resources
from transaction_features import (
    MODEL_FEATURES,
    build_transaction_features,
    validate_prediction_request,
)


pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def resources():
    return load_resources()


@pytest.fixture(scope="module")
def stored_rows():
    data = pd.read_csv(DATA_PATH)
    return pd.concat([data.head(5), data.loc[data.isFraud == 1].head(3)])


@pytest.mark.parametrize("model_name", ("Random Forest", "Gradient Boost", "Neural Network"))
def test_real_pipeline_preserves_predictions_for_rebuilt_training_features(
    resources, stored_rows, model_name
):
    pipeline, features, labels = resources[model_name]
    assert tuple(features.columns) == MODEL_FEATURES
    assert len(features) == len(labels) > 0
    rebuilt = []
    for _, row in stored_rows.iterrows():
        payload = {
            "selected_model": model_name,
            "selected_interpretability_method": "LIME",
            "step": int(row.step),
            "transaction_type": "TRANSFER",
            "amount": float(row.amount),
            "oldbalanceOrg": float(row.oldbalanceOrg),
            # Reconstruct the observed balance from the stored delta. Clamp only
            # floating-point cancellation at zero; do not assume a full debit.
            "newbalanceOrig": max(0.0, float(row.oldbalanceOrg + row.bal_chg)),
        }
        rebuilt.append(build_transaction_features(validate_prediction_request(payload)))
    rebuilt = pd.concat(rebuilt, ignore_index=True)
    original = stored_rows.loc[:, list(MODEL_FEATURES)].reset_index(drop=True)
    np.testing.assert_allclose(rebuilt.to_numpy(), original.to_numpy(), atol=1e-8, rtol=1e-10)
    np.testing.assert_array_equal(pipeline.predict(rebuilt), pipeline.predict(original))
    assert np.isfinite(pipeline.predict_proba(rebuilt)).all()


def test_http_request_uses_real_resources_with_observed_features(resources):
    # XAI behavior is tested separately; this exercises real model inference
    # through HTTP without stochastic explanation/counterfactual searches.
    application = create_app(
        resource_loader=lambda: resources,
        explanation_runner=lambda *args: {"model_explanation": "integration fixture"},
    )
    response = application.test_client().post(
        "/predict_and_explain",
        json={
            "selected_model": "Random Forest",
            "selected_interpretability_method": "LIME",
            "step": 210,
            "transaction_type": "Transfer",
            "amount": 42916.71,
            "oldbalanceOrg": 67903,
            "newbalanceOrig": 24986.29,
        },
    )
    assert response.status_code == 200
    assert response.get_json()["prediction_text"] in {
        "Not Fraudulent", "Fraudulent Transaction Suspected!"
    }


@pytest.mark.parametrize(
    "model_name,method",
    (("Random Forest", "SHAP"), ("Gradient Boost", "SHAP"),
     ("Neural Network", "SHAP"), ("Random Forest", "LIME")),
)
def test_saved_models_run_the_complete_explanation_flow(resources, model_name, method):
    payload = {
        "selected_model": model_name,
        "selected_interpretability_method": method,
        "step": 181,
        "transaction_type": "Transfer",
        "amount": 2500,
        "oldbalanceOrg": 5000,
        "newbalanceOrig": 2500,
    }
    model = resources[model_name][0]
    frame = build_transaction_features(validate_prediction_request(payload))
    application = create_app(resource_loader=lambda: resources)
    response = application.test_client().post("/predict_and_explain", json=payload)
    assert response.status_code == 200
    result = response.get_json()
    metadata = result["explanation_metadata"]
    fraud_index = int(np.flatnonzero(model.classes_ == 1)[0])
    assert metadata["fraud_probability"] == pytest.approx(model.predict_proba(frame)[0, fraud_index])
    assert metadata["target_class"] == 1
    assert metadata["output_scale"] == "probability"
    assert sum(metadata["direction_percentages"].values()) == pytest.approx(100)
    assert all(feature["magnitude_share_percent"] >= 0 for feature in metadata["features"])
    if method == "SHAP":
        assert abs(metadata["additivity_residual"]) < 1e-6
        if model_name != "Neural Network":
            interactions = result["interaction_metadata"]
            assert interactions["status"] == "available"
            assert interactions["output_scale"] == "probability"
            assert abs(interactions["reconstruction_error"]) < 1e-6
            pairs = [(item["feature1"], item["feature2"]) for item in interactions["pairs"]]
            assert all(first != second for first, second in pairs)
            assert len({frozenset(pair) for pair in pairs}) == len(pairs)
    counterfactual = result["counterfactual"]
    assert counterfactual["status"] in ("found", "not_found")
    if counterfactual["status"] == "found":
        raw = counterfactual["counterfactual_transaction"]
        assert raw["step"] == payload["step"] and raw["type"] == 1
        assert raw["amount"] > 0 and 0 <= raw["newbalanceOrig"] <= raw["oldbalanceOrg"]
        assert raw["oldbalanceOrg"] - raw["newbalanceOrig"] - raw["amount"] <= 0.01 + 1e-8
        rebuilt = build_transaction_features(validate_prediction_request({**payload, **raw}))
        assert model.predict(rebuilt)[0] == counterfactual["counterfactual_label"]
        assert counterfactual["counterfactual_label"] != counterfactual["original_label"]
        for name, value in rebuilt.iloc[0].items():
            assert counterfactual["counterfactual_features"][name] == pytest.approx(value)
