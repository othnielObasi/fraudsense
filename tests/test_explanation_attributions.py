"""Regression tests for fraud-probability targets and signed influence semantics."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import explanation_attributions as attributions
from explanation_attributions import (
    LIMEModelInterpreter,
    SHAPVisualizer,
    fraud_class_index,
    fraud_probabilities,
    summarize_influence,
)


class LinearProbabilityModel:
    """Known additive probability function with a deliberately constant label."""
    classes_ = np.array([0, 1])

    def predict_proba(self, data):
        values = np.asarray(data, dtype=float)
        fraud = 0.1 + values[:, 0] * 0.2 + values[:, 1] * 0.1
        return np.column_stack((1 - fraud, fraud))

    def predict(self, data):
        return np.zeros(len(data), dtype=int)


class ReversedClassesModel(LinearProbabilityModel):
    classes_ = np.array([1, 0])

    def predict_proba(self, data):
        return super().predict_proba(data)[:, ::-1]


@pytest.fixture
def frames():
    background = pd.DataFrame({"amount": [0.0, 1.0, 0.0, 1.0], "balance": [0.0, 0.0, 1.0, 1.0]})
    instance = pd.DataFrame({"amount": [1.0], "balance": [1.0]})
    return background, instance


def test_magnitude_shares_are_nonnegative_and_direction_counts_share_one_denominator():
    result = summarize_influence(["positive", "negative", "zero"], [0.3, -0.1, 0])

    np.testing.assert_allclose(
        [record["magnitude_share_percent"] for record in result["features"]], [75, 25, 0]
    )
    assert [record["direction"] for record in result["features"]] == ["positive", "negative", "zero"]
    assert result["direction_counts"] == {"positive": 1, "negative": 1, "zero": 1}
    assert sum(result["direction_percentages"].values()) == pytest.approx(100)
    assert result["features"][1]["attribution"] == -0.1


@pytest.mark.parametrize("weights", ([0, 0, 0], []))
def test_zero_and_empty_influence_sets_remain_finite(weights):
    result = summarize_influence([str(index) for index in range(len(weights))], weights)

    assert all(record["magnitude_share_percent"] == 0 for record in result["features"])
    assert result["direction_counts"]["zero"] == len(weights)
    assert all(np.isfinite(value) for value in result["direction_percentages"].values())


def test_negligible_direction_preserves_raw_attribution_and_magnitude():
    result = summarize_influence(["small", "large"], [1e-13, -1])

    assert result["features"][0]["direction"] == "zero"
    assert result["features"][0]["attribution"] == 1e-13
    assert result["features"][0]["magnitude_share_percent"] > 0
    assert sum(record["magnitude_share_percent"] for record in result["features"]) == pytest.approx(100)


def test_large_finite_weights_do_not_overflow_share_denominator():
    result = summarize_influence(["a", "b"], [1e308, -1e308])
    assert [record["magnitude_share_percent"] for record in result["features"]] == [50, 50]


@pytest.mark.parametrize("weights", ([float("nan")], [float("inf")], [-float("inf")]))
def test_nonfinite_influence_is_rejected(weights):
    with pytest.raises(ValueError, match="finite"):
        summarize_influence(["a"], weights)


def test_lime_preserves_two_sided_conditions_and_reports_all_feature_directions():
    text = LIMEModelInterpreter.interpret_lime_results(
        [("100 < amount <= 1000", 0.3), ("balance <= 10", -0.1), ("type=1", 0)],
        prediction=0,
        num_features=8,
    )
    assert "Condition '100 < amount <= 1000'" in text
    assert "Positive: 1/3, 33.33%" in text
    assert "Negative: 1/3, 33.33%" in text
    assert "Zero or negligible: 1/3, 33.33%" in text
    assert "50.00%" not in text


def test_lime_influence_describes_magnitude_separately_from_sign():
    text = LIMEModelInterpreter.calculate_and_print_feature_influence([("a", 3), ("b", -1)])
    assert "'b': 25.00% of total absolute attribution" in text
    assert "supports a lower fraud probability" in text
    assert "not percentage-point changes" in text


@pytest.mark.parametrize("model_type", [LinearProbabilityModel, ReversedClassesModel])
def test_real_shap_explains_probability_with_known_baseline_and_additivity(frames, model_type):
    background, instance = frames
    visualizer = SHAPVisualizer(model_type(), instance, background)
    metadata = visualizer.explanation_metadata()

    # The hard classifier always predicts zero; an explanation of predict()
    # would incorrectly yield all-zero values here.
    assert metadata["target_class"] == 1
    assert metadata["output_scale"] == "probability"
    assert metadata["fraud_probability"] == pytest.approx(0.4)
    assert metadata["baseline_probability"] == pytest.approx(0.25)
    values = {record["feature"]: record["attribution"] for record in metadata["features"]}
    assert values == pytest.approx({"amount": 0.1, "balance": 0.05})
    assert metadata["additivity_residual"] == pytest.approx(0, abs=1e-10)
    assert metadata["baseline_probability"] + metadata["attribution_sum"] == pytest.approx(0.4)


def test_shap_reuses_one_computation_and_metadata_is_not_mutable_cache(frames, monkeypatch):
    background, instance = frames
    calls = []

    class FakeKernel:
        def __init__(self, model, data, link):
            assert model(instance)[0] == pytest.approx(0.4)
            self.expected_value = 0.25

        def shap_values(self, data, **kwargs):
            calls.append(data.copy())
            return np.array([[0.1, 0.05]])

    monkeypatch.setattr(attributions.shap, "KernelExplainer", FakeKernel)
    visualizer = SHAPVisualizer(LinearProbabilityModel(), instance, background)
    visualizer.shap_feature_influence_percentage()
    visualizer.shap_exp_plot()
    visualizer.shap_feature_influence()
    visualizer.shap_values()
    first_metadata = visualizer.explanation_metadata()
    first_metadata["features"][0]["attribution"] = 99

    assert len(calls) == 1
    assert visualizer.explanation_metadata()["features"][0]["attribution"] == pytest.approx(0.1)


def test_shap_background_is_deterministic_and_bounded(frames):
    _, instance = frames
    background = pd.DataFrame({"amount": np.linspace(0, 1, 200), "balance": np.linspace(0, 1, 200)})
    first = SHAPVisualizer(LinearProbabilityModel(), instance, background)
    second = SHAPVisualizer(LinearProbabilityModel(), instance, background)
    assert len(first.background) == 100
    pd.testing.assert_frame_equal(first.background, second.background)


def test_lime_explicitly_targets_fraud_class_even_with_reversed_probability_columns(frames, monkeypatch):
    background, instance = frames
    calls = []

    class FakeLime:
        def __init__(self, **kwargs):
            assert kwargs["class_names"] == ["Fraudulent", "Legitimate"]

        def explain_instance(self, row, predict, **kwargs):
            calls.append(kwargs)
            assert kwargs["labels"] == (0,)
            assert predict(np.array([row]))[0, 0] == pytest.approx(0.4)

            def as_list(label):
                assert label == 0
                return [("amount > 0.5", 0.1), ("balance > 0.5", 0.05)]

            return SimpleNamespace(as_list=as_list, local_pred=np.array([0.39]), score=0.95)

    monkeypatch.setattr(attributions, "LimeTabularExplainer", FakeLime)
    interpreter = LIMEModelInterpreter(ReversedClassesModel(), background, instance, "fixture")
    explanation, prediction = interpreter.limeExplainer_live()
    assert prediction == 0
    assert interpreter.lime_feature_extraction(explanation)[0] == ("amount > 0.5", 0.1)
    metadata = interpreter.explanation_metadata()
    assert len(calls) == 1
    assert metadata["fraud_probability"] == pytest.approx(0.4)
    assert metadata["surrogate_prediction"] == pytest.approx(0.39)
    assert metadata["surrogate_fidelity"] == pytest.approx(0.95)


def test_probability_class_mapping_and_missing_target_are_explicit(frames):
    _, instance = frames
    model = ReversedClassesModel()
    assert fraud_class_index(model) == 0
    assert fraud_probabilities(model, instance)[0] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="labelled 1"):
        fraud_class_index(SimpleNamespace(classes_=np.array([0, 2])))


@pytest.mark.parametrize("instance_kind", ["multiple", "reordered", "nonfinite"])
def test_shap_rejects_ambiguous_or_invalid_instances(frames, instance_kind):
    background, instance = frames
    if instance_kind == "multiple":
        instance = pd.concat([instance, instance])
    elif instance_kind == "reordered":
        instance = instance.loc[:, ["balance", "amount"]]
    else:
        instance.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        SHAPVisualizer(LinearProbabilityModel(), instance, background)
