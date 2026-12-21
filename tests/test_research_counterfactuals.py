"""Historical notebook entry points must use the constrained transaction search."""

from types import SimpleNamespace

import dice_ml
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier

import ml_explainability as research
from transaction_counterfactuals import CounterfactualResult
from transaction_features import build_transaction_features, validate_prediction_request


HELPERS = (
    (research.counterfactual_Explainer1, 3),
    (research.counterfactual_Mlexplainer, 2),
)


def features(amount):
    return build_transaction_features(validate_prediction_request({
        "selected_model": "Random Forest",
        "selected_interpretability_method": "LIME",
        "step": 181,
        "transaction_type": "Transfer",
        "amount": amount,
        "oldbalanceOrg": 1000,
        "newbalanceOrig": 1000 - amount,
    }))


def counterfactual_result(query, status="found"):
    row = query.iloc[0]
    return CounterfactualResult(
        status=status,
        message="Verified constrained comparison." if status == "found" else "No verified alternative.",
        original_transaction={
            "step": 181, "type": 1, "amount": float(row.amount),
            "oldbalanceOrg": 1000, "newbalanceOrig": float(1000 - row.amount),
        },
        original_features=row.to_dict(),
        original_label=1,
        original_fraud_probability=0.8,
        counterfactual_transaction={
            "step": 181, "type": 1, "amount": 150,
            "oldbalanceOrg": 1000, "newbalanceOrig": 850,
        } if status == "found" else None,
        counterfactual_features=features(150).iloc[0].to_dict() if status == "found" else None,
        counterfactual_label=0 if status == "found" else None,
        counterfactual_fraud_probability=0.2 if status == "found" else None,
    )


class ForbiddenScaler:
    def transform(self, frame):
        raise AssertionError("Notebook wrappers must not independently scale/search derived features.")


@pytest.mark.parametrize("helper,proposal_count", HELPERS)
@pytest.mark.parametrize("estimator_type,canonical_name", (
    (RandomForestClassifier, "Random Forest"),
    (GradientBoostingClassifier, "Gradient Boost"),
    (MLPClassifier, "Neural Network"),
))
def test_notebook_helpers_delegate_raw_features_and_resolve_actual_model_family(
    monkeypatch, capsys, helper, proposal_count, estimator_type, canonical_name
):
    pipeline = SimpleNamespace(named_steps={"model": estimator_type(), "scaler": ForbiddenScaler()})
    reference = pd.concat([features(100), features(300)], ignore_index=True)
    queries = pd.concat([features(100), features(250)], ignore_index=True)
    labels = pd.Series([0, 1], name="isFraud")
    original_reference = reference.copy()
    original_queries = queries.copy()
    expected = counterfactual_result(queries.iloc[[1]])
    calls = []
    displayed = []

    def constrained_search(model, X_train, y_train, live_instance, model_name, total_CFs):
        calls.append((model, X_train, y_train, live_instance.copy(), model_name, total_CFs))
        return expected

    def forbidden_dice(*args, **kwargs):
        raise AssertionError("Legacy wrappers must not create their own unconstrained DiCE search.")

    monkeypatch.setattr(research, "generate_transaction_counterfactual", constrained_search)
    monkeypatch.setattr(research, "display", displayed.append)
    monkeypatch.setattr(dice_ml, "Data", forbidden_dice)
    monkeypatch.setattr(dice_ml, "Dice", forbidden_dice)

    result = helper(pipeline, reference, queries, labels, 1, "Stale notebook model label")

    assert result is expected
    assert len(calls) == 1
    model, actual_reference, actual_labels, actual_query, name, count = calls[0]
    assert model is pipeline
    assert actual_reference is reference
    assert actual_labels is labels
    pd.testing.assert_frame_equal(actual_query, queries.iloc[[1]])
    assert name == canonical_name
    assert count == proposal_count
    pd.testing.assert_frame_equal(reference, original_reference)
    pd.testing.assert_frame_equal(queries, original_queries)
    assert displayed[0].index.tolist() == ["Original", "Hypothetical"]
    assert "newbalanceOrig" in displayed[0].columns
    assert "bal_chg" not in displayed[0].columns
    assert displayed[0].loc["Hypothetical", "predicted_class"] == 0
    assert canonical_name in capsys.readouterr().out


@pytest.mark.parametrize("helper,proposal_count", HELPERS)
@pytest.mark.parametrize("status", ("not_found", "unavailable"))
def test_notebook_helpers_display_no_manufactured_alternative(monkeypatch, helper, proposal_count, status):
    query = features(250)
    expected = counterfactual_result(query, status)
    pipeline = SimpleNamespace(named_steps={"model": MLPClassifier()})
    displayed = []
    monkeypatch.setattr(research, "generate_transaction_counterfactual", lambda *args, **kwargs: expected)
    monkeypatch.setattr(research, "display", displayed.append)

    result = helper(pipeline, query, query, pd.Series([1]), 0, "MLP Classifier")

    assert result is expected
    assert displayed[0].index.tolist() == ["Original"]
    assert result.counterfactual_transaction is None


@pytest.mark.parametrize("index", (-1, 1, 1.5, True))
def test_notebook_helpers_reject_invalid_instance_index(monkeypatch, index):
    def should_not_search(*args, **kwargs):
        raise AssertionError("Invalid row selection must be rejected before searching.")

    query = features(250)
    pipeline = SimpleNamespace(named_steps={"model": RandomForestClassifier()})
    monkeypatch.setattr(research, "generate_transaction_counterfactual", should_not_search)
    with pytest.raises(ValueError, match="instance_index"):
        research.counterfactual_Explainer1(pipeline, query, query, pd.Series([1]), index, "RFC")


def test_model_family_cannot_be_faked_with_a_legacy_label(monkeypatch):
    query = features(250)
    with pytest.raises(ValueError, match="classifier"):
        research.counterfactual_Mlexplainer(
            SimpleNamespace(named_steps={"model": object()}), query, query, pd.Series([1]), 0,
            "Random Forest",
        )
