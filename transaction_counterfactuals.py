"""Bounded, model-conditional counterfactuals over valid raw transactions.

Only amount and observed balances may vary. Time and the outgoing transaction
type are immutable; model features are recomputed for every candidate. A result
is a hypothetical comparison, not a minimum-change or real-world guarantee.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from inference_resources import validate_pipeline_input
from transaction_features import (
    MODEL_FEATURES,
    RequestValidationError,
    build_transaction_features,
    validate_prediction_request,
)


RAW_FEATURES = ("step", "type", "amount", "oldbalanceOrg", "newbalanceOrig")
MUTABLE_FEATURES = ("amount", "oldbalanceOrg", "newbalanceOrig")
IMMUTABLE_FEATURES = ("step", "type")
_DERIVED_FEATURES = ("bal_chg", "orig_zero", "amt_bal_ratio", "chg_amt_ratio")
# The stored monetary values have two decimals. All observed debit excesses
# fit one cent, plus tiny floating-point subtraction error (audited on the CSV).
DEBIT_ROUNDING_TOLERANCE = 0.01
DEBIT_FLOAT_TOLERANCE = 1e-8


class CounterfactualSearchBudgetExceeded(RuntimeError):
    """The bounded proposal/evaluation budget has been exhausted."""


@dataclass
class CounterfactualResult:
    status: str
    message: str
    original_transaction: dict
    original_features: dict
    original_label: int
    original_fraud_probability: float
    counterfactual_transaction: dict | None = None
    counterfactual_features: dict | None = None
    counterfactual_label: int | None = None
    counterfactual_fraud_probability: float | None = None
    candidates_checked: int = 0

    def to_dict(self):
        result = asdict(self)
        result["constraints"] = {
            "immutable_features": list(IMMUTABLE_FEATURES),
            "mutable_features": list(MUTABLE_FEATURES),
            "recomputed_features": list(_DERIVED_FEATURES),
            "positive_amount": True,
            "nonnegative_balances": True,
            "ending_balance_not_above_starting": True,
            "debit_not_above_amount_except_rounding": True,
            "debit_rounding_tolerance": DEBIT_ROUNDING_TOLERANCE,
            "debit_float_tolerance": DEBIT_FLOAT_TOLERANCE,
            "reference_ranges_enforced": True,
        }
        result["minimum_change_guaranteed"] = False
        return result


def _canonical_probabilities(pipeline, features):
    classes = np.asarray(pipeline.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Counterfactuals require binary classes 0 and 1.")
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=float)
    if (
        probabilities.shape != (len(features), 2)
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("The model returned invalid class probabilities.")
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("The model returned probabilities outside [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("The model class probabilities do not sum to 1.")
    return probabilities[:, [int(np.where(classes == label)[0][0]) for label in (0, 1)]]


def _debit_within_amount(transaction):
    debit = transaction["oldbalanceOrg"] - transaction["newbalanceOrig"]
    return (
        debit - transaction["amount"]
        <= DEBIT_ROUNDING_TOLERANCE + DEBIT_FLOAT_TOLERANCE
    )


def _raw_to_features(
    raw, model_name, immutable=None, permitted_ranges=None, *, enforce_debit_limit=True
):
    """Normalize DiCE raw categories and apply the serving transaction contract."""
    try:
        row = {name: raw[name] for name in RAW_FEATURES}
    except (KeyError, TypeError) as exc:
        raise ValueError("A raw transaction must contain all five fields.") from exc
    # DiCE serializes categorical integers as strings. Accept only the exact
    # outgoing category representation, never a different transaction category.
    if isinstance(row["type"], (bool, np.bool_)) or row["type"] not in (1, "1"):
        raise ValueError("The transaction type must remain the outgoing category 1.")
    row["type"] = 1
    payload = validate_prediction_request(
        {
            "selected_model": model_name,
            "selected_interpretability_method": "LIME",
            "transaction_type": "Transfer",
            **{name: row[name] for name in RAW_FEATURES if name != "type"},
        }
    )
    row = {name: payload[name] for name in RAW_FEATURES if name != "type"}
    row["type"] = 1
    row = {name: row[name] for name in RAW_FEATURES}
    if immutable is not None and any(
        row[name] != immutable[name] for name in IMMUTABLE_FEATURES
    ):
        raise ValueError("Time and transaction type must remain unchanged.")
    if enforce_debit_limit and not _debit_within_amount(row):
        raise ValueError(
            "Balance debit cannot exceed the amount beyond the one-cent rounding tolerance."
        )
    if permitted_ranges is not None:
        for name in MUTABLE_FEATURES:
            low, high = permitted_ranges[name]
            if not low <= row[name] <= high:
                raise ValueError("Candidate lies outside the searched reference range.")
    return row, build_transaction_features(payload)


def _original_transaction(live_instance, model_name):
    if isinstance(live_instance, pd.Series):
        frame = live_instance.to_frame().T
    elif isinstance(live_instance, dict):
        frame = pd.DataFrame([live_instance])
    else:
        frame = live_instance
    if not isinstance(frame, pd.DataFrame) or len(frame) != 1:
        raise ValueError("Counterfactuals require exactly one transaction.")
    if not set(MODEL_FEATURES).issubset(frame.columns):
        raise ValueError("The query does not contain the model feature schema.")
    if "transaction" in frame.attrs:
        # Serving preserves the observed raw values. Reconstructing an ending
        # balance from a large starting balance and its delta can lose it, even
        # when the original ending balance is a positive, valid number.
        raw = frame.attrs["transaction"]
        if not isinstance(raw, dict) or set(raw) != set(RAW_FEATURES):
            raise ValueError(
                "Observed transaction metadata must contain the five raw fields."
            )
    else:
        # Historical notebook instances contain only the engineered row.
        original = frame.iloc[0]
        ending = float(original["oldbalanceOrg"] + original["bal_chg"])
        # Stored balance subtraction can lose a few floating-point bits at zero.
        if -1e-8 <= ending < 0:
            ending = 0.0
        raw = {
            name: original[name] for name in RAW_FEATURES if name != "newbalanceOrig"
        }
        raw["newbalanceOrig"] = ending
    # The inference API permits observed balance deltas that do not satisfy the
    # stricter counterfactual debit policy. Preserve that observation for the
    # original prediction, then return unavailable without searching below.
    normalized, rebuilt = _raw_to_features(raw, model_name, enforce_debit_limit=False)
    if not np.allclose(
        frame.loc[:, list(MODEL_FEATURES)].to_numpy(dtype=float),
        rebuilt.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError(
            "The query contains inconsistent derived transaction features."
        )
    return normalized, rebuilt


class RawTransactionModel:
    """DiCE adapter: invalid proposals never reach the fitted fraud pipeline."""

    classes_ = np.array([0, 1])

    def __init__(
        self,
        pipeline,
        original_transaction,
        original_label,
        model_name,
        permitted_ranges=None,
        evaluation_budget=None,
    ):
        self.pipeline = pipeline
        self.original_transaction = original_transaction
        self.original_label = int(original_label)
        self.model_name = model_name
        self.permitted_ranges = permitted_ranges
        self.evaluation_budget = evaluation_budget
        self.evaluations = 0

    def prepare(self, raw):
        transaction, features = _raw_to_features(
            raw, self.model_name, self.original_transaction, self.permitted_ranges
        )
        validate_pipeline_input(self.pipeline, features, self.model_name)
        return transaction, features

    def _valid_batch(self, inputs):
        frame = (
            inputs
            if isinstance(inputs, pd.DataFrame)
            else pd.DataFrame(inputs, columns=RAW_FEATURES)
        )
        if (
            self.evaluation_budget is not None
            and self.evaluations + len(frame) > self.evaluation_budget
        ):
            raise CounterfactualSearchBudgetExceeded(
                "Counterfactual evaluation budget exhausted."
            )
        self.evaluations += len(frame)
        valid_indices, valid_features = [], []
        for index, (_, row) in enumerate(frame.iterrows()):
            try:
                _, features = self.prepare(row)
            except (RequestValidationError, ValueError, TypeError, OverflowError):
                continue
            valid_indices.append(index)
            valid_features.append(features)
        features = (
            pd.concat(valid_features, ignore_index=True) if valid_features else None
        )
        return len(frame), valid_indices, features

    def predict_proba(self, inputs):
        count, indices, features = self._valid_batch(inputs)
        probabilities = np.zeros((count, 2))
        probabilities[:, self.original_label] = 1.0
        if features is not None:
            probabilities[indices] = _canonical_probabilities(self.pipeline, features)
        return probabilities

    def predict(self, inputs):
        count, indices, features = self._valid_batch(inputs)
        labels = np.full(count, self.original_label)
        if features is not None:
            labels[indices] = self.pipeline.predict(features)
        return labels


def _reference_data(X_train, pipeline, original, model_name, random_seed, max_rows):
    if not isinstance(X_train, pd.DataFrame) or not set(MODEL_FEATURES).issubset(
        X_train.columns
    ):
        raise ValueError("Reference data must contain the fitted feature schema.")
    sampled = X_train.sample(n=min(len(X_train), max_rows), random_state=random_seed)
    records = []
    for _, row in sampled.iterrows():
        ending = float(row["oldbalanceOrg"] + row["bal_chg"])
        if -1e-8 <= ending < 0:
            ending = 0.0
        raw = {name: row[name] for name in RAW_FEATURES if name != "newbalanceOrig"}
        raw["newbalanceOrig"] = ending
        try:
            transaction, features = _raw_to_features(raw, model_name)
            validate_pipeline_input(pipeline, features, model_name)
        except (RequestValidationError, ValueError, TypeError, OverflowError):
            continue
        # Background time is fixed to the query as well; it supplies ranges,
        # not a way for search to modify the original transaction timestamp.
        transaction["step"] = original["step"]
        records.append(transaction)
    records.append(original.copy())
    reference = pd.DataFrame.from_records(
        records, columns=RAW_FEATURES
    ).drop_duplicates()
    # Labels describe the model after constrained feature reconstruction, not
    # potentially inconsistent synthetic feature/label pairs from resampling.
    adapter = RawTransactionModel(pipeline, original, 0, model_name)
    reference["isFraud"] = adapter.predict(reference)
    return reference


def _independent_random_explainer(data, model):
    """Keep DiCE's bounded random search, with separate feature RNG streams.

    DiCE 0.11 restarts every continuous feature at the identical seed. That
    produces identical quantiles for amount and balances and can exclude whole
    feasible regions under debit constraints. SeedSequence child states remove
    that correlation while preserving DiCE's rounding, search and seed behavior.
    The subclass is local to this explainer; no package/global monkeypatching.
    """
    from dice_ml.explainer_interfaces.dice_random import DiceRandom

    class IndependentFeatureDiceRandom(DiceRandom):
        def get_samples(
            self,
            fixed_features_values,
            feature_range,
            sampling_random_seed,
            sampling_size,
        ):
            self._continuous_child_states = iter(
                np.random.SeedSequence(sampling_random_seed).spawn(
                    len(self.data_interface.continuous_feature_names)
                )
            )
            return super().get_samples(
                fixed_features_values,
                feature_range,
                sampling_random_seed,
                sampling_size,
            )

        def get_continuous_samples(self, low, high, precision, size=1000, seed=None):
            child_state = next(self._continuous_child_states).generate_state(4)
            return super().get_continuous_samples(
                low, high, precision, size=size, seed=child_state
            )

    return IndependentFeatureDiceRandom(data, model)


def _dice_candidates(adapter, reference, query, *, total_CFs, sample_size, random_seed):
    import dice_ml
    from raiutils.exceptions import UserConfigValidationException

    data = dice_ml.Data(
        dataframe=reference,
        continuous_features=[name for name in RAW_FEATURES if name != "type"],
        outcome_name="isFraud",
    )
    model = dice_ml.Model(model=adapter, backend="sklearn")
    explainer = _independent_random_explainer(data, model)
    try:
        result = explainer.generate_counterfactuals(
            query,
            total_CFs=total_CFs,
            desired_class=1 - adapter.original_label,
            features_to_vary=list(MUTABLE_FEATURES),
            permitted_range=adapter.permitted_ranges,
            sample_size=sample_size,
            random_seed=random_seed,
            # Post-hoc sparsity changes raw coordinates without enforcing balance
            # dependencies. Search is already bounded and final candidates verified.
            posthoc_sparsity_param=0,
            verbose=False,
        )
    except UserConfigValidationException as exc:
        # DiCE 0.11 raises its generic configuration exception for a completed
        # zero-result search. Other configuration failures remain unavailable.
        if str(exc).startswith("No counterfactuals found for any of the query points!"):
            return None
        raise
    examples = getattr(result, "cf_examples_list", None)
    return getattr(examples[0], "final_cfs_df", None) if examples else None


def generate_transaction_counterfactual(
    pipeline,
    X_train,
    y_train,
    live_instance,
    model_name,
    total_CFs=1,
    *,
    random_seed=42,
    sample_size=1000,
    max_reference_rows=1000,
    candidate_generator=None,
):
    """Return the first verified alternative, or an explicit no-result status.

    The search varies raw amount/balances inside the validated reference ranges.
    It never changes time/type or independently optimizes engineered features.
    ``y_train`` remains accepted for compatibility; model-consistent background
    labels are recomputed after rebuilding transaction features.
    """
    del y_train
    if (
        not isinstance(total_CFs, int)
        or isinstance(total_CFs, bool)
        or not 1 <= total_CFs <= 10
    ):
        raise ValueError("total_CFs must be an integer between 1 and 10.")
    for name, value in (
        ("sample_size", sample_size),
        ("max_reference_rows", max_reference_rows),
    ):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or not 1 <= value <= 5000
        ):
            raise ValueError(f"{name} must be an integer between 1 and 5000.")

    original, original_features = _original_transaction(live_instance, model_name)
    validate_pipeline_input(pipeline, original_features, model_name)
    label = int(pipeline.predict(original_features)[0])
    if label not in (0, 1):
        raise ValueError("The model must predict binary class labels 0 and 1.")
    probabilities = _canonical_probabilities(pipeline, original_features)
    result = CounterfactualResult(
        status="not_found",
        message="No valid opposite-class transaction was found within the bounded search; this does not prove none exists.",
        original_transaction=original,
        original_features=original_features.iloc[0].to_dict(),
        original_label=label,
        original_fraud_probability=float(probabilities[0, 1]),
    )
    if not _debit_within_amount(original):
        result.status = "unavailable"
        result.message = "The observed transaction does not satisfy the counterfactual debit policy; no alternatives were searched."
        return result
    try:
        reference = _reference_data(
            X_train, pipeline, original, model_name, random_seed, max_reference_rows
        )
        ranges = {
            name: [float(reference[name].min()), float(reference[name].max())]
            for name in MUTABLE_FEATURES
        }
        # Random DiCE varies at most three raw coordinates. Independently bound
        # evaluations so a dependency/proposal-generator change cannot introduce
        # an unbounded search; allow small fixed setup/final-scoring overhead.
        adapter = RawTransactionModel(
            pipeline,
            original,
            label,
            model_name,
            ranges,
            evaluation_budget=len(MUTABLE_FEATURES) * sample_size + total_CFs + 16,
        )
        proposals = (candidate_generator or _dice_candidates)(
            adapter,
            reference,
            pd.DataFrame([original], columns=RAW_FEATURES),
            total_CFs=total_CFs,
            sample_size=sample_size,
            random_seed=random_seed,
        )
    except CounterfactualSearchBudgetExceeded:
        result.message = "The bounded counterfactual search exhausted its evaluation budget without a verified alternative."
        return result
    except Exception:
        result.status = "unavailable"
        result.message = "Counterfactual search was unavailable; the prediction and other explanations remain valid."
        return result
    if proposals is None:
        return result
    try:
        if not isinstance(proposals, pd.DataFrame):
            proposals = pd.DataFrame(proposals)
        for _, proposed in proposals.head(sample_size).iterrows():
            result.candidates_checked += 1
            try:
                transaction, features = adapter.prepare(proposed)
            except (RequestValidationError, ValueError, TypeError, OverflowError):
                # Individual malformed/infeasible candidates are ordinary
                # search misses. A model/backend scoring failure below is not.
                continue
            candidate_label = int(pipeline.predict(features)[0])
            candidate_probabilities = _canonical_probabilities(pipeline, features)
            if candidate_label != 1 - label:
                continue
            result.status = "found"
            result.message = "A valid hypothetical transaction changes the model's class within the searched reference ranges; this is not a minimum-change or real-world outcome guarantee."
            result.counterfactual_transaction = transaction
            result.counterfactual_features = features.iloc[0].to_dict()
            result.counterfactual_label = candidate_label
            result.counterfactual_fraud_probability = float(
                candidate_probabilities[0, 1]
            )
            return result
    except Exception:
        result.status = "unavailable"
        result.message = "Counterfactual verification was unavailable; the original prediction is preserved."
    return result


def cf_explanations(pipeline, X_train, y_train, live_instance, model_name, total_CFs=1):
    """Compatibility tuple; a missing counterfactual is explicitly ``None``."""
    result = generate_transaction_counterfactual(
        pipeline, X_train, y_train, live_instance, model_name, total_CFs
    )
    return result.counterfactual_features, result.original_features


def explain_counterfactual_percentage(original_instance, cf_as_dict):
    """Describe a hypothetical numerical comparison without action advice."""
    if cf_as_dict is None:
        return (
            "No valid opposite-class transaction was found within the bounded search."
        )
    lines = [
        "Hypothetical model comparison (no real-world outcome or minimum-change guarantee):"
    ]
    for feature, new_value in cf_as_dict.items():
        old_value = original_instance[feature]
        if np.isclose(new_value, old_value, rtol=1e-10, atol=1e-12):
            continue
        if feature in IMMUTABLE_FEATURES:
            raise ValueError(
                "Counterfactual narrative cannot change immutable features."
            )
        if feature == "orig_zero" or old_value == 0:
            lines.append(f"- {feature}: {old_value:g} to {new_value:g}.")
        else:
            change = (new_value - old_value) / abs(old_value) * 100
            if np.isfinite(change):
                lines.append(
                    f"- {feature}: {old_value:g} to {new_value:g} ({change:+.2f}% relative change)."
                )
            else:
                lines.append(
                    f"- {feature}: {old_value:g} to {new_value:g} (relative change exceeds numeric range)."
                )
    return "\n".join(lines)
