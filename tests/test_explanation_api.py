"""Exercise real explanation engines through the public HTTP analysis route."""

import json

import numpy as np
import pandas as pd
import pytest

from app import create_app
import ml_explainability_utils
from transaction_counterfactuals import CounterfactualResult
from transaction_features import (
    MODEL_FEATURES,
    build_transaction_features,
    validate_prediction_request,
)


class ProbabilityPipeline:
    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(MODEL_FEATURES)

    def predict_proba(self, frame):
        probability = 1 / (1 + np.exp(-(frame["amount"].to_numpy() - 200) / 100))
        return np.column_stack((1 - probability, probability))

    def predict(self, frame):
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


@pytest.fixture
def payload():
    return {
        "selected_model": "Random Forest",
        "selected_interpretability_method": "LIME",
        "step": 181,
        "transaction_type": "Transfer",
        "amount": 250,
        "oldbalanceOrg": 1000,
        "newbalanceOrig": 750,
    }


@pytest.fixture
def explanation_service(payload):
    pipeline = ProbabilityPipeline()
    frames = [
        build_transaction_features(validate_prediction_request({
            **payload, "amount": amount, "newbalanceOrig": 1000 - amount,
        }))
        for amount in np.linspace(20, 400, 40)
    ]
    reference = pd.concat(frames, ignore_index=True)
    labels = pd.Series(pipeline.predict(reference), name="isFraud")
    resources = {
        name: (pipeline, reference, labels)
        for name in ("Random Forest", "Gradient Boost", "Neural Network")
    }
    application = create_app(resource_loader=lambda: resources)
    application.config["TESTING"] = True
    return application.test_client(), pipeline


def assert_local_probability_evidence(body, method):
    metadata = body["explanation_metadata"]
    assert metadata["method"] == method
    assert metadata["target_class"] == 1
    assert metadata["output_scale"] == "probability"
    assert metadata["fraud_probability"] == pytest.approx(1 / (1 + np.exp(-0.5)))
    assert sum(metadata["direction_counts"].values()) == metadata["feature_count"]
    assert sum(metadata["direction_percentages"].values()) == pytest.approx(100)
    assert sum(record["magnitude_share_percent"] for record in metadata["features"]) == pytest.approx(100)
    assert all(record["magnitude_share_percent"] >= 0 for record in metadata["features"])
    assert "not percentage-point changes" in body["features_influence"]
    assert json.loads(body["mod_plot"])["data"]
    if method == "SHAP":
        assert metadata["baseline_probability"] + metadata["attribution_sum"] == pytest.approx(
            metadata["fraud_probability"], abs=1e-8
        )
        assert metadata["additivity_residual"] == pytest.approx(0, abs=1e-8)
        interactions = body["interaction_metadata"]
        assert interactions["status"] == "available"
        assert interactions["target_label"] == 1
        assert interactions["output_scale"] == "probability"
        assert interactions["baseline"] == pytest.approx(metadata["baseline_probability"])
        assert interactions["explained_output"] == pytest.approx(metadata["fraud_probability"])
        assert interactions["reconstruction_error"] == pytest.approx(0, abs=1e-8)
        pairs = [frozenset((pair["feature1"], pair["feature2"])) for pair in interactions["pairs"]]
        assert all(len(pair) == 2 for pair in pairs)
        assert len(pairs) == len(set(pairs))
    else:
        assert np.isfinite(metadata["surrogate_prediction"])
        assert np.isfinite(metadata["surrogate_fidelity"])
        assert body["interaction_metadata"]["status"] == "not_requested"


@pytest.mark.parametrize("method", ("LIME", "SHAP"))
def test_real_explanations_return_probability_evidence_and_valid_counterfactual(
    explanation_service, payload, method
):
    client, pipeline = explanation_service
    payload["selected_interpretability_method"] = method

    response = client.post("/predict_and_explain", json=payload)

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["prediction_text"] == "Fraudulent Transaction Suspected!"
    assert_local_probability_evidence(body, method)
    alternative = body["counterfactual"]
    assert alternative["status"] == "found", alternative["message"]
    assert alternative["original_label"] == 1
    assert alternative["counterfactual_label"] == 0
    assert alternative["minimum_change_guaranteed"] is False
    assert alternative["constraints"]["immutable_features"] == ["step", "type"]
    original = alternative["original_transaction"]
    raw = alternative["counterfactual_transaction"]
    assert raw["step"] == original["step"] == payload["step"]
    assert raw["type"] == original["type"] == 1
    assert raw["amount"] > 0
    assert 0 <= raw["newbalanceOrig"] <= raw["oldbalanceOrg"]
    rebuilt = build_transaction_features(validate_prediction_request({
        **payload,
        **{field: raw[field] for field in ("step", "amount", "oldbalanceOrg", "newbalanceOrig")},
    }))
    np.testing.assert_allclose(
        rebuilt.iloc[0].to_numpy(),
        [alternative["counterfactual_features"][name] for name in MODEL_FEATURES],
        atol=1e-10,
        rtol=1e-10,
    )
    assert int(pipeline.predict(rebuilt)[0]) == 0
    assert alternative["counterfactual_fraud_probability"] == pytest.approx(
        pipeline.predict_proba(rebuilt)[0, 1]
    )
    assert json.loads(body["radial_plot"])["data"]
    assert json.loads(body["bar_chart"])["data"]
    assert "Hypothetical model comparison" in body["narrative"]


@pytest.mark.parametrize("method", ("LIME", "SHAP"))
@pytest.mark.parametrize("status", ("not_found", "unavailable"))
def test_missing_counterfactual_preserves_prediction_and_explanations(
    explanation_service, payload, monkeypatch, method, status
):
    client, pipeline = explanation_service
    payload["selected_interpretability_method"] = method

    def no_counterfactual(pipeline, X_train, y_train, live_df, model_name, total_CFs):
        return CounterfactualResult(
            status=status,
            message=f"Counterfactual {status} fixture; original evidence retained.",
            original_transaction={
                "step": 181, "type": 1, "amount": 250,
                "oldbalanceOrg": 1000, "newbalanceOrig": 750,
            },
            original_features=live_df.iloc[0].to_dict(),
            original_label=1,
            original_fraud_probability=float(pipeline.predict_proba(live_df)[0, 1]),
        )

    monkeypatch.setattr(ml_explainability_utils, "generate_transaction_counterfactual", no_counterfactual)
    response = client.post("/predict_and_explain", json=payload)

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["prediction_text"] == "Fraudulent Transaction Suspected!"
    assert_local_probability_evidence(body, method)
    assert body["counterfactual"]["status"] == status
    assert body["counterfactual"]["counterfactual_transaction"] is None
    assert json.loads(body["radial_plot"]) is None
    assert json.loads(body["bar_chart"]) is None
    assert status in body["narrative"]


def test_legacy_imports_resolve_to_maintained_explanations():
    from explanation_attributions import SHAPVisualizer
    from explanation_visualizations import visualize_counterfactuals_plotly_v1
    from pred_utils_v1 import cf_explanations, visualize_counterfactuals_plotly_v1 as legacy_plot
    from transaction_counterfactuals import cf_explanations as maintained_counterfactual

    assert ml_explainability_utils.SHAPVisualizer is SHAPVisualizer
    assert cf_explanations is maintained_counterfactual
    assert legacy_plot is visualize_counterfactuals_plotly_v1


def test_observed_query_outside_counterfactual_policy_keeps_its_explanation(
    explanation_service, payload
):
    client, _ = explanation_service
    payload["newbalanceOrig"] = 0
    response = client.post("/predict_and_explain", json=payload)
    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction_text"] == "Fraudulent Transaction Suspected!"
    assert body["explanation_metadata"]["output_scale"] == "probability"
    assert body["counterfactual"]["status"] == "unavailable"
    assert "debit policy" in body["narrative"]
    assert body["counterfactual"]["original_transaction"]["newbalanceOrig"] == 0
    assert json.loads(body["bar_chart"]) is None
