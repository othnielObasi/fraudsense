"""Shared request validation and transaction features for the fitted fraud models.

The models were trained on outgoing TRANSFER/CASH_OUT transactions. Balance
features must come from the observed starting and ending balances; inferring an
ending balance from the amount changes the meaning of the training features.
"""

import math
from numbers import Real

import numpy as np
import pandas as pd

MODEL_FEATURES = (
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "bal_chg",
    "orig_zero",
    "amt_bal_ratio",
    "chg_amt_ratio",
)
SUPPORTED_MODELS = ("Random Forest", "Gradient Boost", "Neural Network")
SUPPORTED_METHODS = ("LIME", "SHAP")
# The tree classifiers convert inputs to float32. Use their finite upper bound
# for the common API contract without clipping or downcasting feature values.
_MODEL_MAX_ABS = float(np.finfo(np.float32).max)
_TRANSACTION_TYPES = {"TRANSFER": "Transfer", "CASH OUT": "Cash Out"}
_REQUIRED_FIELDS = (
    "selected_model",
    "selected_interpretability_method",
    "step",
    "transaction_type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
)


class RequestValidationError(ValueError):
    """Invalid prediction input, with messages keyed by request field."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__("Invalid prediction request.")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def validate_prediction_request(payload):
    """Validate JSON input and return canonical names and numeric values.

    Only the transaction types represented by the fitted models are accepted.
    ``newbalanceOrig`` is the observed ending balance and is required even when
    the transaction amount is greater than the starting balance.

    Numeric fields and engineered features must fit the finite float32 range
    used by the tree models. Values retain their original computation precision;
    this range check does not cast or round them to float32.
    """
    if not isinstance(payload, dict):
        raise RequestValidationError({"body": "Expected a JSON object."})

    errors = {
        field: "This field is required."
        for field in _REQUIRED_FIELDS
        if field not in payload
    }
    normalized = {}

    for field, choices in (
        ("selected_model", SUPPORTED_MODELS),
        ("selected_interpretability_method", SUPPORTED_METHODS),
    ):
        if field in payload:
            if not isinstance(payload[field], str) or payload[field] not in choices:
                errors[field] = "Choose one of: " + ", ".join(choices) + "."
            else:
                normalized[field] = payload[field]

    if "transaction_type" in payload:
        value = payload["transaction_type"]
        key = (
            " ".join(value.replace("_", " ").split()).upper()
            if isinstance(value, str)
            else ""
        )
        if key not in _TRANSACTION_TYPES:
            errors["transaction_type"] = (
                "Only Transfer and Cash Out are supported by the trained models."
            )
        else:
            normalized["transaction_type"] = _TRANSACTION_TYPES[key]

    if "step" in payload:
        step = payload["step"]
        if not _finite_number(step) or step < 1 or step != int(step):
            errors["step"] = "Must be a finite integer greater than or equal to 1."
        elif step > _MODEL_MAX_ABS:
            errors["step"] = "Exceeds the supported model numeric range."
        else:
            normalized["step"] = int(step)

    for field, allow_zero in (
        ("amount", False),
        ("oldbalanceOrg", True),
        ("newbalanceOrig", True),
    ):
        if field in payload:
            value = payload[field]
            if (
                not _finite_number(value)
                or value < 0
                or (not allow_zero and value == 0)
            ):
                bound = "greater than or equal to 0" if allow_zero else "greater than 0"
                errors[field] = f"Must be a finite number {bound}."
            elif value > _MODEL_MAX_ABS:
                errors[field] = "Exceeds the supported model numeric range."
            else:
                normalized[field] = float(value)

    if "oldbalanceOrg" in normalized and "newbalanceOrig" in normalized:
        if normalized["newbalanceOrig"] > normalized["oldbalanceOrg"]:
            errors["newbalanceOrig"] = (
                "Must not exceed oldbalanceOrg for an outgoing transaction."
            )

    if errors:
        raise RequestValidationError(errors)

    # Finite inputs can still overflow during division. Reject them before any
    # model or explanation work, rather than passing infinities to a pipeline.
    old_balance = normalized["oldbalanceOrg"]
    amount = normalized["amount"]
    balance_change = normalized["newbalanceOrig"] - old_balance
    ratios = (
        amount / old_balance if old_balance else 0.0,
        balance_change / amount,
    )
    if not all(math.isfinite(value) for value in ratios):
        raise RequestValidationError(
            {"features": "Amount and balances must produce finite transaction ratios."}
        )
    if any(abs(value) > _MODEL_MAX_ABS for value in (balance_change, *ratios)):
        raise RequestValidationError(
            {"features": "Transaction features exceed the supported model numeric range."}
        )
    return normalized


def generate_transaction_features(df, *, drop_newbalance=False):
    """Add the training feature formulas to ``df`` and return that same frame.

    Zero denominators have the training convention of a zero ratio. Missing or
    non-finite inputs and overflowing derived values are rejected. Extra columns
    are retained for research/training callers; inference can drop the ending
    balance after deriving its features.
    """
    required = ["amount", "oldbalanceOrg", "newbalanceOrig"]
    try:
        numeric = df.loc[:, required].to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Amounts and balances must be finite numbers.") from exc
    if not np.isfinite(numeric).all():
        raise ValueError("Amounts and balances must be finite numbers.")

    amount, old_balance, new_balance = numeric.T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        balance_change = new_balance - old_balance
        amount_balance_ratio = np.divide(
            amount, old_balance, out=np.zeros_like(amount), where=old_balance != 0
        )
        change_amount_ratio = np.divide(
            balance_change, amount, out=np.zeros_like(amount), where=amount != 0
        )
    if not all(
        np.isfinite(values).all()
        for values in (balance_change, amount_balance_ratio, change_amount_ratio)
    ):
        raise ValueError(
            "Amounts and balances must produce finite transaction features."
        )

    df["bal_chg"] = balance_change
    df["orig_zero"] = (old_balance == 0).astype(int)
    df["amt_bal_ratio"] = amount_balance_ratio
    df["chg_amt_ratio"] = change_amount_ratio
    if drop_newbalance:
        del df["newbalanceOrig"]
    return df


def build_transaction_features(payload):
    """Build a finite, ordered model row from a validated prediction request."""
    frame = pd.DataFrame(
        [
            {
                "step": payload["step"],
                "type": 1,
                "amount": payload["amount"],
                "oldbalanceOrg": payload["oldbalanceOrg"],
                "newbalanceOrig": payload["newbalanceOrig"],
            }
        ]
    )
    try:
        generate_transaction_features(frame, drop_newbalance=True)
    except ValueError as exc:
        raise RequestValidationError({"features": str(exc)}) from exc
    result = frame.loc[:, list(MODEL_FEATURES)]
    # Preserve the observed ending balance for explanation comparisons. It can
    # lose precision if reconstructed later from a large balance and its delta.
    result.attrs["transaction"] = {
        "step": payload["step"],
        "type": 1,
        "amount": payload["amount"],
        "oldbalanceOrg": payload["oldbalanceOrg"],
        "newbalanceOrig": payload["newbalanceOrig"],
    }
    return result
