"""Consistent presentation of hypothetical transaction comparisons."""

import math
from numbers import Real

import plotly.graph_objects as go

from transaction_counterfactuals import explain_counterfactual_percentage as explain_counterfactual_percentage


def _numeric_pairs(original, alternative):
    if alternative is None:
        return []
    return [
        (name, float(original[name]), float(value))
        for name, value in alternative.items()
        if name in original
        and isinstance(value, Real)
        and isinstance(original[name], Real)
        and math.isfinite(value)
        and math.isfinite(original[name])
    ]


def visualize_counterfactuals_plotly(original_instance, cf_as_dict):
    """Compare changed numeric fields with correctly aligned labels and values."""
    changed = [pair for pair in _numeric_pairs(original_instance, cf_as_dict) if pair[1] != pair[2]]
    names = [pair[0] for pair in changed]
    figure = go.Figure([
        go.Bar(name="Original", x=names, y=[pair[1] for pair in changed]),
        go.Bar(name="Hypothetical", x=names, y=[pair[2] for pair in changed]),
    ])
    figure.update_layout(
        title="Validated hypothetical transaction: changed values",
        barmode="group", xaxis_title="Feature", yaxis_title="Value",
    )
    return figure


def visualize_counterfactuals_radar_plotly(original_instance, cf_as_dict):
    """Use the same axes for both records, scaled independently by feature."""
    pairs = _numeric_pairs(original_instance, cf_as_dict)
    names = [pair[0] for pair in pairs]
    scales = [max(abs(old), abs(new)) or 1.0 for _, old, new in pairs]
    figure = go.Figure()
    for index, name in ((1, "Original"), (2, "Hypothetical")):
        raw = [pair[index] for pair in pairs]
        figure.add_trace(go.Scatterpolar(
            r=[value / scale for value, scale in zip(raw, scales)],
            theta=names, customdata=raw, name=name, fill="toself",
            hovertemplate="%{theta}: %{customdata}<extra>%{fullData.name}</extra>",
        ))
    has_negative = any(min(old, new) < 0 for _, old, new in pairs)
    figure.update_layout(
        title="Hypothetical comparison (each axis scaled independently)",
        polar={"radialaxis": {"visible": True, "range": [-1 if has_negative else 0, 1]}},
        showlegend=True,
    )
    return figure


# Both historical naming variants now use the same aligned comparisons.
visualize_counterfactuals_plotly_v1 = visualize_counterfactuals_plotly
visualize_counterfactuals_radar_plotly_v1 = visualize_counterfactuals_radar_plotly
