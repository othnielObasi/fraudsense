"""HTTP regression tests using injected models instead of loading ML artifacts."""

import json

import numpy as np
import pandas as pd
import pytest

from app import create_app
from transaction_features import MODEL_FEATURES


MODEL_NAMES = ("Random Forest", "Gradient Boost", "Neural Network")


class RecordingPipeline:
    def __init__(self, prediction=0):
        self.prediction = prediction
        self.calls = []

    def predict(self, frame):
        self.calls.append(frame.copy())
        return np.array([self.prediction])


@pytest.fixture
def payload():
    return {
        "selected_model": "Random Forest",
        "selected_interpretability_method": "LIME",
        "step": 181,
        "transaction_type": "Transfer",
        "amount": 2500,
        "oldbalanceOrg": 5000,
        "newbalanceOrig": 2500,
    }


@pytest.fixture
def harness():
    pipelines = {name: RecordingPipeline() for name in MODEL_NAMES}
    reference = pd.DataFrame([[1, 1, 10, 20, -10, 0, 0.5, -1]], columns=MODEL_FEATURES)
    labels = pd.Series([0], name="isFraud")
    resources = {name: (pipeline, reference, labels) for name, pipeline in pipelines.items()}
    explanation_calls = []
    loader_calls = []

    def resource_loader():
        loader_calls.append(True)
        return resources

    def explanation_runner(pipeline, X_train, y_train, live_df, model_name, technique_name):
        explanation_calls.append(
            (pipeline, X_train, y_train, live_df.copy(), model_name, technique_name)
        )
        return {
            "model_explanation": "Fixture explanation",
            "mod_plot": "null",
            "features_influence": "Fixture influence",
            "network_graph": "null",
            "network_explainer": None,
            "top_main_effect": None,
            "top_interaction": None,
            "radial_plot": "null",
            "bar_chart": "null",
            "narrative": "Fixture counterfactual",
        }

    application = create_app(
        resource_loader=resource_loader, explanation_runner=explanation_runner
    )
    application.config["TESTING"] = True
    return {
        "client": application.test_client(),
        "pipelines": pipelines,
        "reference": reference,
        "labels": labels,
        "explanation_calls": explanation_calls,
        "loader_calls": loader_calls,
    }


def assert_no_inference(harness):
    assert not any(pipeline.calls for pipeline in harness["pipelines"].values())
    assert not harness["explanation_calls"]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("technique_name", ("LIME", "SHAP"))
def test_valid_request_routes_selected_model_and_training_features(
    harness, payload, model_name, technique_name
):
    payload.update(selected_model=model_name, selected_interpretability_method=technique_name)

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 200
    assert response.get_json()["prediction_text"] == "Not Fraudulent"
    assert response.get_json()["model_explanation"] == "Fixture explanation"
    pipeline = harness["pipelines"][model_name]
    assert len(pipeline.calls) == 1
    frame = pipeline.calls[0]
    assert tuple(frame.columns) == MODEL_FEATURES
    np.testing.assert_allclose(
        frame.iloc[0].to_numpy(dtype=float), [181, 1, 2500, 5000, -2500, 0, 0.5, -1]
    )
    assert np.isfinite(frame.to_numpy(dtype=float)).all()
    assert len(harness["explanation_calls"]) == 1
    call = harness["explanation_calls"][0]
    assert call[0] is pipeline
    assert call[1] is harness["reference"]
    assert call[2] is harness["labels"]
    pd.testing.assert_frame_equal(call[3], frame)
    assert call[4:] == (model_name, technique_name)
    assert all(
        not other.calls
        for name, other in harness["pipelines"].items()
        if name != model_name
    )


def test_fraud_label_is_returned(harness, payload):
    harness["pipelines"]["Random Forest"].prediction = 1

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 200
    assert response.get_json()["prediction_text"] == "Fraudulent Transaction Suspected!"


def test_observed_balance_is_used_instead_of_assuming_full_debit(harness, payload):
    payload["newbalanceOrig"] = 4000

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 200
    row = harness["pipelines"]["Random Forest"].calls[0].iloc[0]
    assert row["bal_chg"] == -1000
    assert row["chg_amt_ratio"] == -0.4


def test_zero_starting_balance_has_finite_features(harness, payload):
    payload.update(oldbalanceOrg=0, newbalanceOrig=0)

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 200
    frame = harness["pipelines"]["Random Forest"].calls[0]
    assert frame.iloc[0]["orig_zero"] == 1
    assert frame.iloc[0]["amt_bal_ratio"] == 0
    assert frame.iloc[0]["chg_amt_ratio"] == 0
    assert np.isfinite(frame.to_numpy(dtype=float)).all()


@pytest.mark.parametrize("missing_field", (
    "selected_model", "selected_interpretability_method", "step", "transaction_type",
    "amount", "oldbalanceOrg", "newbalanceOrig",
))
def test_missing_fields_are_client_errors_before_inference(harness, payload, missing_field):
    del payload[missing_field]

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 400
    body = response.get_json()
    assert isinstance(body["error"], str)
    assert missing_field in body["details"]
    assert_no_inference(harness)


@pytest.mark.parametrize("field,value", (
    ("selected_model", "Unknown model"),
    ("selected_model", ["Random Forest"]),
    ("selected_interpretability_method", "ELI5"),
    ("selected_interpretability_method", None),
    ("transaction_type", "Payment"),
    ("transaction_type", "Cash In"),
    ("transaction_type", "DEBIT"),
    ("transaction_type", 1),
    ("step", 0),
    ("step", -1),
    ("step", 1.5),
    ("step", True),
    ("step", "181"),
    ("amount", 0),
    ("amount", -1),
    ("amount", True),
    ("amount", "2500"),
    ("amount", None),
    ("amount", [2500]),
    ("oldbalanceOrg", -1),
    ("oldbalanceOrg", False),
    ("oldbalanceOrg", "5000"),
    ("newbalanceOrig", -1),
    ("newbalanceOrig", 5001),
    ("newbalanceOrig", True),
    ("newbalanceOrig", "2500"),
))
def test_invalid_values_are_field_errors_before_inference(harness, payload, field, value):
    payload[field] = value

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 400
    assert field in response.get_json()["details"]
    assert_no_inference(harness)


@pytest.mark.parametrize("field", ("step", "amount", "oldbalanceOrg", "newbalanceOrig"))
@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_nonfinite_values_are_rejected(harness, payload, field, value):
    payload[field] = value

    response = harness["client"].post(
        "/predict_and_explain", data=json.dumps(payload), content_type="application/json"
    )

    assert response.status_code == 400
    assert_no_inference(harness)


def test_ratio_overflow_is_rejected_before_inference(harness, payload):
    payload.update(amount=1e308, oldbalanceOrg=1e-308, newbalanceOrig=0)

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 400
    assert_no_inference(harness)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_nonfinite_fitted_scaling_is_rejected_before_prediction(harness, payload, model_name):
    class OverflowingScaler:
        def transform(self, frame):
            return np.full(frame.shape, np.inf)

    harness["pipelines"][model_name].named_steps = {"scaler": OverflowingScaler()}
    payload["selected_model"] = model_name
    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 400
    assert "features" in response.get_json()["details"]
    assert_no_inference(harness)


@pytest.mark.parametrize("model_name", ("Random Forest", "Gradient Boost"))
def test_fitted_scaling_cannot_overflow_tree_float32_range(harness, payload, model_name):
    class LargeScaler:
        def transform(self, frame):
            return np.full(frame.shape, 1e40)

    harness["pipelines"][model_name].named_steps = {"scaler": LargeScaler()}
    payload["selected_model"] = model_name
    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 400
    assert "features" in response.get_json()["details"]
    assert_no_inference(harness)


@pytest.mark.parametrize("body", (None, [], "transaction", 12))
def test_body_must_be_a_json_object(harness, body):
    response = harness["client"].post(
        "/predict_and_explain", data=json.dumps(body), content_type="application/json"
    )

    assert response.status_code == 400
    assert isinstance(response.get_json()["error"], str)
    assert_no_inference(harness)


def test_malformed_json_is_a_client_error(harness):
    response = harness["client"].post(
        "/predict_and_explain", data='{"amount":', content_type="application/json"
    )

    assert response.status_code == 400
    assert isinstance(response.get_json()["error"], str)
    assert_no_inference(harness)


def test_non_json_body_is_unsupported_media(harness):
    response = harness["client"].post("/predict_and_explain", data="amount=2500")

    assert response.status_code == 415
    assert isinstance(response.get_json()["error"], str)
    assert_no_inference(harness)


def test_prediction_route_accepts_post_only(harness):
    response = harness["client"].get("/predict_and_explain")

    assert response.status_code == 405
    assert_no_inference(harness)


def test_resources_are_loaded_once_at_app_creation(harness, payload):
    for _ in range(2):
        assert harness["client"].post("/predict_and_explain", json=payload).status_code == 200

    assert len(harness["loader_calls"]) == 1


def test_resource_failure_prevents_app_startup():
    def missing_resources():
        raise RuntimeError("Required model is missing")

    with pytest.raises(RuntimeError, match="missing"):
        create_app(resource_loader=missing_resources)


def test_prediction_failure_returns_server_error_without_exposing_exception(harness, payload):
    def broken_predict(frame):
        raise RuntimeError("private model failure details")

    harness["pipelines"]["Random Forest"].predict = broken_predict

    response = harness["client"].post("/predict_and_explain", json=payload)

    assert response.status_code == 500
    assert isinstance(response.get_json()["error"], str)
    assert "private model failure details" not in response.get_data(as_text=True)
    assert not harness["explanation_calls"]
