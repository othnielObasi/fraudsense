import pytest

from explanation_visualizations import (
    explain_counterfactual_percentage,
    visualize_counterfactuals_plotly,
    visualize_counterfactuals_radar_plotly,
)


def test_changed_bars_preserve_feature_value_alignment():
    original = {"step": 181, "amount": 100, "oldbalanceOrg": 200, "newbalanceOrig": 100}
    alternative = {"step": 181, "amount": 50, "oldbalanceOrg": 200, "newbalanceOrig": 150}
    figure = visualize_counterfactuals_plotly(original, alternative)
    assert list(figure.data[0].x) == ["amount", "newbalanceOrig"]
    assert list(figure.data[0].y) == [100, 100]
    assert list(figure.data[1].y) == [50, 150]


def test_radar_compares_the_same_axes_and_preserves_raw_hover_values():
    original = {"amount": 100, "oldbalanceOrg": 0, "newbalanceOrig": 0}
    alternative = {"amount": 50, "oldbalanceOrg": 0, "newbalanceOrig": 0}
    figure = visualize_counterfactuals_radar_plotly(original, alternative)
    assert list(figure.data[0].theta) == list(figure.data[1].theta) == list(original)
    assert list(figure.data[0].r) == [1, 0, 0]
    assert list(figure.data[1].r) == [0.5, 0, 0]
    assert list(figure.data[0].customdata) == [100, 0, 0]
    assert list(figure.data[1].customdata) == [50, 0, 0]


def test_counterfactual_text_handles_zero_and_signed_originals():
    text = explain_counterfactual_percentage({"zero": 0, "negative": -10}, {"zero": 5, "negative": -5})
    assert "zero: 0 to 5" in text
    assert "+50.00%" in text
    assert "Hypothetical model comparison" in text
    assert "no real-world outcome or minimum-change guarantee" in text


@pytest.mark.parametrize("renderer", (visualize_counterfactuals_plotly, visualize_counterfactuals_radar_plotly))
def test_no_counterfactual_does_not_fail_plotting(renderer):
    figure = renderer({"amount": 100}, None)
    assert figure is not None


def test_no_counterfactual_text_is_explicit():
    assert "No valid" in explain_counterfactual_percentage({"amount": 100}, None)
