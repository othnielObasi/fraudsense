"""Regression coverage for the fitted models' transaction feature contract."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from transaction_features import (
    MODEL_FEATURES,
    RequestValidationError,
    build_transaction_features,
    generate_transaction_features,
    validate_prediction_request,
)


@pytest.fixture
def valid_payload():
    return {
        "selected_model": "Random Forest",
        "selected_interpretability_method": "LIME",
        "step": 181,
        "transaction_type": "Transfer",
        "amount": 2500,
        "oldbalanceOrg": 5000,
        "newbalanceOrig": 2500,
    }


@pytest.mark.parametrize(
    "transaction_type,canonical",
    [
        ("Transfer", "Transfer"),
        ("TRANSFER", "Transfer"),
        ("Cash Out", "Cash Out"),
        ("CASH_OUT", "Cash Out"),
    ],
)
def test_supported_transaction_types_share_training_encoding(
    valid_payload, transaction_type, canonical
):
    valid_payload["transaction_type"] = transaction_type
    validated = validate_prediction_request(valid_payload)
    assert validated["transaction_type"] == canonical
    assert build_transaction_features(validated).iloc[0]["type"] == 1


@pytest.mark.parametrize("payload", [None, [], "transaction", 12, True])
def test_body_must_be_an_object(payload):
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(payload)
    assert "body" in exc.value.errors


@pytest.mark.parametrize(
    "field",
    [
        "selected_model",
        "selected_interpretability_method",
        "step",
        "transaction_type",
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
    ],
)
def test_all_fields_are_required(valid_payload, field):
    valid_payload.pop(field)
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert field in exc.value.errors


@pytest.mark.parametrize(
    "field,value",
    [
        ("selected_model", "Unknown"),
        ("selected_model", []),
        ("selected_interpretability_method", "ELI5"),
        ("selected_interpretability_method", None),
        ("transaction_type", "Payment"),
        ("transaction_type", "Cash In"),
        ("transaction_type", "DEBIT"),
        ("transaction_type", 1),
        ("transaction_type", None),
    ],
)
def test_unsupported_choices_are_rejected(valid_payload, field, value):
    valid_payload[field] = value
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert field in exc.value.errors


@pytest.mark.parametrize("field", ["step", "amount", "oldbalanceOrg", "newbalanceOrig"])
@pytest.mark.parametrize(
    "value", [True, "100", None, float("nan"), float("inf"), float("-inf"), 10**1000]
)
def test_numeric_fields_reject_coercions_and_nonfinite_values(
    valid_payload, field, value
):
    valid_payload[field] = value
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert field in exc.value.errors


@pytest.mark.parametrize("step", [0, -1, 1.5])
def test_step_must_be_a_positive_integer(valid_payload, step):
    valid_payload["step"] = step
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert "step" in exc.value.errors


def test_integral_numeric_step_is_normalized(valid_payload):
    valid_payload["step"] = 181.0
    assert validate_prediction_request(valid_payload)["step"] == 181
    assert isinstance(validate_prediction_request(valid_payload)["step"], int)


@pytest.mark.parametrize(
    "field,value",
    [("amount", 0), ("amount", -1), ("oldbalanceOrg", -1), ("newbalanceOrig", -1)],
)
def test_invalid_amount_and_balance_ranges(valid_payload, field, value):
    valid_payload[field] = value
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert field in exc.value.errors


def test_outgoing_balance_cannot_increase(valid_payload):
    valid_payload["newbalanceOrig"] = valid_payload["oldbalanceOrg"] + 1
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert "newbalanceOrig" in exc.value.errors


@pytest.mark.parametrize("amount,balance", [(1e30, 1e-308), (1e-308, 1e30)])
def test_finite_inputs_that_overflow_ratios_are_rejected(
    valid_payload, amount, balance
):
    valid_payload.update(amount=amount, oldbalanceOrg=balance, newbalanceOrig=0)
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert "features" in exc.value.errors


@pytest.mark.parametrize("field", ["step", "amount", "oldbalanceOrg", "newbalanceOrig"])
def test_finite_numeric_fields_must_fit_tree_input_range(valid_payload, field):
    valid_payload.update(oldbalanceOrg=0, newbalanceOrig=0)
    valid_payload[field] = 1e308
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert field in exc.value.errors


def test_finite_ratios_must_fit_tree_input_range(valid_payload):
    valid_payload.update(amount=1e20, oldbalanceOrg=1e-20, newbalanceOrig=0)
    with pytest.raises(RequestValidationError) as exc:
        validate_prediction_request(valid_payload)
    assert "features" in exc.value.errors


def test_feature_schema_and_observed_ending_balance(valid_payload):
    # The measured change deliberately differs from the transaction amount.
    valid_payload["newbalanceOrig"] = 3000
    frame = build_transaction_features(validate_prediction_request(valid_payload))
    assert tuple(frame.columns) == MODEL_FEATURES
    assert frame.shape == (1, 8)
    assert frame.iloc[0].to_dict() == {
        "step": 181,
        "type": 1,
        "amount": 2500,
        "oldbalanceOrg": 5000,
        "bal_chg": -2000,
        "orig_zero": 0,
        "amt_bal_ratio": 0.5,
        "chg_amt_ratio": -0.8,
    }


def test_zero_balance_remains_finite_and_matches_training_convention(valid_payload):
    valid_payload.update(oldbalanceOrg=0, newbalanceOrig=0)
    frame = build_transaction_features(validate_prediction_request(valid_payload))
    assert frame.iloc[0]["orig_zero"] == 1
    assert frame.iloc[0]["amt_bal_ratio"] == 0
    assert frame.iloc[0]["chg_amt_ratio"] == 0
    assert np.isfinite(frame.to_numpy()).all()


def test_amount_can_exceed_available_balance(valid_payload):
    valid_payload.update(amount=10000, oldbalanceOrg=5000, newbalanceOrig=0)
    frame = build_transaction_features(validate_prediction_request(valid_payload))
    assert frame.iloc[0]["bal_chg"] == -5000
    assert frame.iloc[0]["chg_amt_ratio"] == -0.5


def test_request_cannot_override_derived_features(valid_payload):
    valid_payload.update(type=0, bal_chg=2500, orig_zero=1, amt_bal_ratio=999)
    frame = build_transaction_features(validate_prediction_request(valid_payload))
    assert frame.iloc[0]["type"] == 1
    assert frame.iloc[0]["bal_chg"] == -2500
    assert frame.iloc[0]["orig_zero"] == 0
    assert frame.iloc[0]["amt_bal_ratio"] == 0.5


def test_shared_helper_preserves_training_columns_and_handles_zero_division():
    frame = pd.DataFrame(
        {
            "amount": [0, 25],
            "oldbalanceOrg": [0, 100],
            "newbalanceOrig": [0, 75],
            "isFraud": [0, 1],
        }
    )
    result = generate_transaction_features(frame)
    assert result is frame
    assert result["isFraud"].tolist() == [0, 1]
    assert result["newbalanceOrig"].tolist() == [0, 75]
    assert result["amt_bal_ratio"].tolist() == [0, 0.25]
    assert result["chg_amt_ratio"].tolist() == [0, -1]
    assert np.isfinite(result.to_numpy()).all()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_shared_helper_rejects_nonfinite_source_values(value):
    frame = pd.DataFrame(
        {"amount": [25], "oldbalanceOrg": [value], "newbalanceOrig": [0]}
    )
    with pytest.raises(ValueError, match="finite"):
        generate_transaction_features(frame)


def test_engineering_reproduces_stored_training_rows(valid_payload):
    path = Path(__file__).resolve().parents[1] / "data" / "fraud_data.csv"
    stored = pd.read_csv(path, nrows=200)
    # Recover the observed ending balance from its stored change, rather than
    # estimating it from the amount. This includes depleted and zero balances.
    rebuilt = []
    for _, row in stored.iterrows():
        payload = {
            **valid_payload,
            "step": int(row["step"]),
            "amount": row["amount"],
            "oldbalanceOrg": row["oldbalanceOrg"],
            "newbalanceOrig": row["oldbalanceOrg"] + row["bal_chg"],
        }
        rebuilt.append(build_transaction_features(validate_prediction_request(payload)))
    actual = pd.concat(rebuilt, ignore_index=True)
    np.testing.assert_allclose(
        actual.to_numpy(),
        stored.loc[:, list(MODEL_FEATURES)].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
    )
