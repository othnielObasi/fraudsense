"""Every counterfactual sent to a fraud model must represent a valid transaction."""

import numpy as np
import pandas as pd
import pytest

from transaction_counterfactuals import (
    CounterfactualSearchBudgetExceeded,
    IMMUTABLE_FEATURES,
    RAW_FEATURES,
    RawTransactionModel,
    _independent_random_explainer,
    explain_counterfactual_percentage,
    generate_transaction_counterfactual,
)
from transaction_features import (
    MODEL_FEATURES,
    build_transaction_features,
    validate_prediction_request,
)


def features(amount=20, old_balance=100, new_balance=80, step=181):
    return build_transaction_features(
        validate_prediction_request(
            {
                "selected_model": "Random Forest",
                "selected_interpretability_method": "LIME",
                "transaction_type": "Transfer",
                "step": step,
                "amount": amount,
                "oldbalanceOrg": old_balance,
                "newbalanceOrig": new_balance,
            }
        )
    )


def raw(amount=75, old_balance=100, new_balance=25, step=181, transaction_type=1):
    return dict(
        zip(RAW_FEATURES, (step, transaction_type, amount, old_balance, new_balance))
    )


class RecordingPipeline:
    def __init__(self, classes=(0, 1)):
        self.classes_ = np.array(classes)
        self.calls = []

    def predict(self, frame):
        self.calls.append(frame.copy())
        return (frame["amount"].to_numpy() >= 50).astype(int)

    def predict_proba(self, frame):
        self.calls.append(frame.copy())
        probability = np.clip(frame["amount"].to_numpy() / 100, 0.01, 0.99)
        canonical = np.column_stack([1 - probability, probability])
        return canonical[:, self.classes_]


@pytest.fixture
def reference():
    return pd.concat(
        [
            features(10, 100, 90),
            features(20, 100, 80),
            features(75, 100, 25),
            features(100, 200, 100),
        ],
        ignore_index=True,
    )


def run_search(pipeline, reference, proposals, live_instance=None, **kwargs):
    def candidate_generator(adapter, background, query, **search_options):
        assert list(query.columns) == list(RAW_FEATURES)
        assert "bal_chg" not in background.columns
        assert "orig_zero" not in background.columns
        assert search_options["random_seed"] == 42
        assert query.iloc[0]["step"] == 181
        return proposals

    return generate_transaction_counterfactual(
        pipeline,
        reference,
        None,
        features() if live_instance is None else live_instance,
        "Random Forest",
        candidate_generator=candidate_generator,
        **kwargs,
    )


def assert_valid_model_inputs(pipeline):
    for frame in pipeline.calls:
        assert tuple(frame.columns) == MODEL_FEATURES
        assert np.isfinite(frame.to_numpy()).all()
        assert (frame["step"] == 181).all()
        assert (frame["type"] == 1).all()
        assert (frame["amount"] > 0).all()
        assert (frame["oldbalanceOrg"] >= 0).all()
        assert (frame["bal_chg"] <= 0).all()
        assert (frame["oldbalanceOrg"] + frame["bal_chg"] >= -1e-8).all()
        np.testing.assert_array_equal(
            frame["orig_zero"], (frame["oldbalanceOrg"] == 0).astype(int)
        )
        expected_ratio = np.divide(
            frame["amount"],
            frame["oldbalanceOrg"],
            out=np.zeros(len(frame)),
            where=frame["oldbalanceOrg"] != 0,
        )
        np.testing.assert_allclose(frame["amt_bal_ratio"], expected_ratio)
        np.testing.assert_allclose(
            frame["chg_amt_ratio"], frame["bal_chg"] / frame["amount"]
        )


def test_returned_counterfactual_is_rebuilt_and_verified(reference):
    pipeline = RecordingPipeline()
    proposal = {
        **raw(),
        "bal_chg": 9999,
        "orig_zero": 1,
        "amt_bal_ratio": 999,
        "isFraud": 1,
    }
    result = run_search(pipeline, reference, pd.DataFrame([proposal]))

    assert result.status == "found"
    assert result.original_label == 0
    assert result.counterfactual_label == 1
    assert result.original_fraud_probability == pytest.approx(0.2)
    assert result.counterfactual_fraud_probability == pytest.approx(0.75)
    assert result.counterfactual_features["bal_chg"] == -75
    assert result.counterfactual_features["orig_zero"] == 0
    assert result.counterfactual_features["amt_bal_ratio"] == 0.75
    assert result.counterfactual_transaction == raw()
    for name in IMMUTABLE_FEATURES:
        assert (
            result.counterfactual_transaction[name] == result.original_transaction[name]
        )
    assert result.to_dict()["minimum_change_guaranteed"] is False
    assert_valid_model_inputs(pipeline)


@pytest.mark.parametrize(
    "changes",
    (
        {"step": 182},
        {"step": 181.1},
        {"type": 0},
        {"type": True},
        {"type": "2"},
        {"amount": 0},
        {"amount": -1},
        {"amount": True},
        {"amount": float("inf")},
        {"amount": float("nan")},
        {"oldbalanceOrg": -1},
        {"newbalanceOrig": -1},
        {"newbalanceOrig": 101},
        {"amount": 101},
        {"oldbalanceOrg": 1e-308, "newbalanceOrig": 0},
    ),
)
def test_invalid_or_out_of_range_candidates_are_never_returned(reference, changes):
    pipeline = RecordingPipeline()
    result = run_search(pipeline, reference, pd.DataFrame([{**raw(), **changes}]))

    assert result.status == "not_found"
    assert result.counterfactual_features is None
    assert result.counterfactual_transaction is None
    assert result.candidates_checked == 1
    assert_valid_model_inputs(pipeline)


def test_final_model_prediction_must_flip_even_if_proposal_claims_fraud(reference):
    result = run_search(
        RecordingPipeline(), reference, pd.DataFrame([{**raw(amount=30), "isFraud": 1}])
    )
    assert result.status == "not_found"


def test_invalid_proposals_cannot_reach_pipeline_or_look_opposite_class():
    pipeline = RecordingPipeline()
    adapter = RawTransactionModel(
        pipeline, raw(amount=20, new_balance=80), 0, "Random Forest"
    )
    invalid = pd.DataFrame(
        [raw(amount=75, new_balance=200), raw(step=182), raw(transaction_type=0)]
    )

    np.testing.assert_array_equal(
        adapter.predict_proba(invalid), [[1, 0], [1, 0], [1, 0]]
    )
    np.testing.assert_array_equal(adapter.predict(invalid), [0, 0, 0])
    assert not pipeline.calls


def test_valid_batch_rebuilds_features_and_maps_underlying_class_order():
    pipeline = RecordingPipeline(classes=(1, 0))
    adapter = RawTransactionModel(
        pipeline, raw(amount=20, new_balance=80), 0, "Random Forest"
    )
    batch = pd.DataFrame([raw(transaction_type="1"), raw(new_balance=200)])

    np.testing.assert_allclose(adapter.predict_proba(batch), [[0.25, 0.75], [1, 0]])
    assert len(pipeline.calls) == 1
    assert len(pipeline.calls[0]) == 1
    assert_valid_model_inputs(pipeline)


def test_balance_debit_cannot_exceed_amount_for_alternative():
    pipeline = RecordingPipeline()
    adapter = RawTransactionModel(
        pipeline, raw(amount=20, new_balance=80), 0, "Random Forest"
    )
    np.testing.assert_array_equal(
        adapter.predict_proba(
            pd.DataFrame([raw(amount=1, old_balance=1000, new_balance=0)])
        ),
        [[1, 0]],
    )
    assert not pipeline.calls


@pytest.mark.parametrize(
    "excess,accepted", [(0.01, True), (0.0100000002, True), (0.0101, False), (1, False)]
)
def test_debit_amount_policy_allows_only_training_rounding_tolerance(excess, accepted):
    pipeline = RecordingPipeline()
    adapter = RawTransactionModel(
        pipeline, raw(amount=20, new_balance=80), 0, "Random Forest"
    )
    candidate = raw(amount=75, new_balance=25 - excess)
    probability = adapter.predict_proba(pd.DataFrame([candidate]))
    if accepted:
        np.testing.assert_allclose(probability, [[0.25, 0.75]])
        assert pipeline.calls
    else:
        np.testing.assert_array_equal(probability, [[1, 0]])
        assert not pipeline.calls


def test_invalid_candidate_preserves_original_fraud_class():
    pipeline = RecordingPipeline()
    adapter = RawTransactionModel(pipeline, raw(), 1, "Random Forest")
    np.testing.assert_array_equal(
        adapter.predict_proba(pd.DataFrame([raw(amount=0)])), [[0, 1]]
    )
    assert not pipeline.calls


def test_adapter_evaluation_budget_stops_repeated_search_calls():
    pipeline = RecordingPipeline()
    adapter = RawTransactionModel(
        pipeline,
        raw(amount=20, new_balance=80),
        0,
        "Random Forest",
        evaluation_budget=2,
    )
    adapter.predict_proba(pd.DataFrame([raw(), raw()]))
    calls_before = len(pipeline.calls)
    with pytest.raises(CounterfactualSearchBudgetExceeded):
        adapter.predict_proba(pd.DataFrame([raw()]))
    assert len(pipeline.calls) == calls_before


def test_budget_exhaustion_is_no_result_not_a_server_failure(reference):
    def excessive_search(adapter, background, query, **kwargs):
        for _ in range(100):
            adapter.predict_proba(query)

    result = generate_transaction_counterfactual(
        RecordingPipeline(),
        reference,
        None,
        features(),
        "Random Forest",
        sample_size=1,
        candidate_generator=excessive_search,
    )
    assert result.status == "not_found"
    assert "evaluation budget" in result.message


def test_report_uses_fraud_probability_from_reversed_classes(reference):
    result = run_search(
        RecordingPipeline(classes=(1, 0)), reference, pd.DataFrame([raw()])
    )
    assert result.status == "found"
    assert result.counterfactual_fraud_probability == pytest.approx(0.75)


def test_zero_balance_candidate_uses_zero_ratio_convention():
    reference = pd.concat([features(20, 0, 0), features(75, 0, 0)], ignore_index=True)
    pipeline = RecordingPipeline()
    result = run_search(
        pipeline,
        reference,
        pd.DataFrame([raw(old_balance=0, new_balance=0)]),
        live_instance=features(20, 0, 0),
    )
    assert result.status == "found"
    assert result.counterfactual_features["orig_zero"] == 1
    assert result.counterfactual_features["amt_bal_ratio"] == 0
    assert result.counterfactual_features["chg_amt_ratio"] == 0
    assert_valid_model_inputs(pipeline)


@pytest.mark.parametrize(
    "proposals", [None, pd.DataFrame(), pd.DataFrame([{"amount": 75}])]
)
def test_no_result_is_explicit_without_dropping_original_prediction(
    reference, proposals
):
    result = run_search(RecordingPipeline(), reference, proposals)
    assert result.status == "not_found"
    assert result.original_label == 0
    assert result.original_fraud_probability == 0.2
    assert "does not prove none exists" in result.message


def test_search_exception_is_an_explicit_unavailable_result(reference):
    def failed_search(*args, **kwargs):
        raise RuntimeError("private search failure")

    result = generate_transaction_counterfactual(
        RecordingPipeline(),
        reference,
        None,
        features(),
        "Random Forest",
        candidate_generator=failed_search,
    )
    assert result.status == "unavailable"
    assert result.original_label == 0
    assert "private" not in result.message
    assert result.counterfactual_features is None


def test_malformed_final_proposal_container_preserves_prediction(reference):
    result = run_search(RecordingPipeline(), reference, object())
    assert result.status == "unavailable"
    assert result.original_label == 0
    assert result.original_fraud_probability == 0.2
    assert "verification" in result.message


@pytest.mark.parametrize("failing_method", ["predict", "predict_proba"])
def test_unexpected_final_scoring_error_preserves_prediction(reference, failing_method):
    pipeline = RecordingPipeline()

    def candidate_generator(*args, **kwargs):
        def fail(*args, **kwargs):
            raise RuntimeError("private verification backend failure")

        setattr(pipeline, failing_method, fail)
        return pd.DataFrame([raw()])

    result = generate_transaction_counterfactual(
        pipeline,
        reference,
        None,
        features(),
        "Random Forest",
        candidate_generator=candidate_generator,
    )
    assert result.status == "unavailable"
    assert result.candidates_checked == 1
    assert result.original_label == 0
    assert result.counterfactual_features is None
    assert "private" not in result.message


def test_inconsistent_original_derived_features_are_rejected(reference):
    original = features()
    original["orig_zero"] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        run_search(RecordingPipeline(), reference, None, live_instance=original)


def test_observed_ending_balance_survives_large_balance_cancellation(reference):
    original = features(amount=20, old_balance=1e20, new_balance=1)
    assert original.iloc[0]["oldbalanceOrg"] + original.iloc[0]["bal_chg"] == 0
    pipeline = RecordingPipeline()

    result = run_search(pipeline, reference, None, live_instance=original)

    assert result.original_transaction["newbalanceOrig"] == 1
    assert result.original_transaction["oldbalanceOrg"] == 1e20
    assert result.original_features == original.iloc[0].to_dict()
    assert result.status == "unavailable"
    assert "debit policy" in result.message
    assert_valid_model_inputs(pipeline)


def test_original_outside_counterfactual_debit_policy_does_not_fail_inference(
    reference,
):
    original = features(amount=1, old_balance=1000, new_balance=0)

    def must_not_search(*args, **kwargs):
        raise AssertionError("Infeasible original must not trigger a search")

    result = generate_transaction_counterfactual(
        RecordingPipeline(),
        reference,
        None,
        original,
        "Random Forest",
        candidate_generator=must_not_search,
    )
    assert result.status == "unavailable"
    assert result.original_label == 0
    assert result.original_transaction["oldbalanceOrg"] == 1000
    assert result.original_transaction["newbalanceOrig"] == 0
    assert result.to_dict()["constraints"]["debit_rounding_tolerance"] == 0.01


def test_legacy_engineered_queries_without_metadata_still_work(reference):
    original = features()
    original.attrs.clear()
    result = run_search(RecordingPipeline(), reference, None, live_instance=original)
    assert result.original_transaction == raw(amount=20, new_balance=80)


@pytest.mark.parametrize(
    "changes",
    [
        {"amount": 75},
        {"oldbalanceOrg": 150},
        {"newbalanceOrig": 70},
        {"step": 182},
        {"type": 0},
        {"amount": float("nan")},
    ],
)
def test_tampered_observed_metadata_cannot_override_model_features(reference, changes):
    original = features()
    original.attrs["transaction"].update(changes)
    pipeline = RecordingPipeline()
    with pytest.raises(ValueError):
        run_search(pipeline, reference, None, live_instance=original)
    assert not pipeline.calls


@pytest.mark.parametrize("metadata", [None, [], {"amount": 20}])
def test_malformed_observed_metadata_is_rejected_instead_of_ignored(
    reference, metadata
):
    original = features()
    original.attrs["transaction"] = metadata
    pipeline = RecordingPipeline()
    with pytest.raises(ValueError, match="metadata"):
        run_search(pipeline, reference, None, live_instance=original)
    assert not pipeline.calls


def test_synthetic_reference_features_are_rebuilt_instead_of_trusted(reference):
    reference = reference.copy()
    reference["orig_zero"] = 0.123
    reference["amt_bal_ratio"] = 10000
    pipeline = RecordingPipeline()
    assert run_search(pipeline, reference, pd.DataFrame([raw()])).status == "found"
    assert_valid_model_inputs(pipeline)


@pytest.mark.parametrize(
    "argument,value",
    [
        ("sample_size", 0),
        ("sample_size", 5001),
        ("max_reference_rows", True),
        ("total_CFs", 0),
    ],
)
def test_search_budgets_are_bounded(reference, argument, value):
    with pytest.raises(ValueError):
        run_search(RecordingPipeline(), reference, None, **{argument: value})


def test_narrative_is_model_conditional_and_handles_zero_and_negative_values():
    text = explain_counterfactual_percentage(
        {"step": 181, "type": 1, "amount": 20, "bal_chg": -20, "orig_zero": 0},
        {"step": 181, "type": 1, "amount": 75, "bal_chg": -75, "orig_zero": 1},
    )
    assert "Hypothetical model comparison" in text
    assert "minimum-change guarantee" in text
    assert "-275.00%" in text
    assert "orig_zero: 0 to 1." in text
    assert "consider" not in text
    assert "No valid" in explain_counterfactual_percentage({}, None)


def test_narrative_refuses_changed_immutable_features():
    with pytest.raises(ValueError, match="immutable"):
        explain_counterfactual_percentage({"step": 181}, {"step": 182})


@pytest.mark.integration
def test_real_dice_search_is_seeded_and_valid(reference):
    first = generate_transaction_counterfactual(
        RecordingPipeline(),
        reference,
        None,
        features(),
        "Random Forest",
        sample_size=100,
    )
    second = generate_transaction_counterfactual(
        RecordingPipeline(),
        reference,
        None,
        features(),
        "Random Forest",
        sample_size=100,
    )
    assert first.status == "found", first.message
    assert second.status == "found", second.message
    assert first.counterfactual_transaction == second.counterfactual_transaction
    assert first.counterfactual_label == 1
    assert first.counterfactual_fraud_probability >= 0.5


@pytest.mark.integration
def test_real_dice_no_counterfactual_exception_becomes_not_found(reference):
    class ConstantPipeline(RecordingPipeline):
        def predict(self, frame):
            self.calls.append(frame.copy())
            return np.zeros(len(frame), dtype=int)

        def predict_proba(self, frame):
            self.calls.append(frame.copy())
            return np.tile([0.8, 0.2], (len(frame), 1))

    result = generate_transaction_counterfactual(
        ConstantPipeline(),
        reference,
        None,
        features(),
        "Random Forest",
        sample_size=20,
    )
    assert result.status == "not_found", result.message
    assert result.counterfactual_features is None
    assert "does not prove none exists" in result.message


@pytest.mark.integration
def test_real_dice_uses_reproducible_independent_feature_streams():
    import dice_ml

    reference = pd.DataFrame(
        [
            {**raw(amount=20, old_balance=1000, new_balance=980), "isFraud": 0},
            {**raw(amount=400, old_balance=1000, new_balance=600), "isFraud": 1},
        ]
    )
    adapter = RawTransactionModel(
        RecordingPipeline(),
        raw(amount=250, old_balance=1000, new_balance=750),
        1,
        "Random Forest",
    )
    data = dice_ml.Data(
        dataframe=reference,
        continuous_features=[name for name in RAW_FEATURES if name != "type"],
        outcome_name="isFraud",
    )
    model = dice_ml.Model(model=adapter, backend="sklearn")
    explainer = _independent_random_explainer(data, model)
    ranges = {
        "step": [181, 181],
        "type": [1],
        "amount": [20, 400],
        "oldbalanceOrg": [1000, 1000],
        "newbalanceOrig": [600, 980],
    }
    first = explainer.get_samples({"step": 181, "type": 1}, ranges, 42, 512)
    second = explainer.get_samples({"step": 181, "type": 1}, ranges, 42, 512)
    pd.testing.assert_frame_equal(first, second)
    amount_quantile = (first.amount.to_numpy() - 20) / 380
    ending_quantile = (first.newbalanceOrig.to_numpy() - 600) / 380
    assert not np.allclose(amount_quantile, ending_quantile)
    assert abs(np.corrcoef(amount_quantile, ending_quantile)[0, 1]) < 0.2
    assert (first.step == 181).all()
    assert (first.type.astype(int) == 1).all()


@pytest.mark.integration
def test_real_dice_finds_valid_fraud_to_legitimate_flip_with_balance_constraints():
    class SmoothProbabilityPipeline(RecordingPipeline):
        def predict_proba(self, frame):
            self.calls.append(frame.copy())
            probability = 1 / (1 + np.exp(-(frame.amount.to_numpy() - 200) / 100))
            return np.column_stack([1 - probability, probability])

        def predict(self, frame):
            self.calls.append(frame.copy())
            return (frame.amount.to_numpy() >= 200).astype(int)

    reference = pd.concat(
        [
            features(float(amount), 1000, 1000 - float(amount))
            for amount in np.linspace(20, 400, 40)
        ],
        ignore_index=True,
    )
    original = features(250, 1000, 750)
    first_model, second_model = SmoothProbabilityPipeline(), SmoothProbabilityPipeline()
    first = generate_transaction_counterfactual(
        first_model,
        reference,
        None,
        original,
        "Random Forest",
        sample_size=1000,
    )
    second = generate_transaction_counterfactual(
        second_model,
        reference,
        None,
        original,
        "Random Forest",
        sample_size=1000,
    )
    assert first.status == second.status == "found", first.message
    assert first.original_label == 1
    assert first.counterfactual_label == 0
    assert first.counterfactual_fraud_probability < 0.5
    assert first.counterfactual_transaction == second.counterfactual_transaction
    alternative = first.counterfactual_transaction
    assert (
        alternative["oldbalanceOrg"] - alternative["newbalanceOrig"]
        <= alternative["amount"] + 0.01000001
    )
    assert_valid_model_inputs(first_model)
    assert_valid_model_inputs(second_model)
