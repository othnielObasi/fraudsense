"""Compatibility exports for the maintained explanation implementations."""

from explanation_attributions import LIMEModelInterpreter, SHAPVisualizer
from explanation_interactions import ModelExplainer, networkx_exp
from explanation_visualizations import (
    visualize_counterfactuals_plotly,
    visualize_counterfactuals_radar_plotly,
)
from transaction_counterfactuals import (
    cf_explanations,
    explain_counterfactual_percentage,
    generate_transaction_counterfactual,
)
from transaction_features import generate_transaction_features as _generate_transaction_features

__all__ = [
    "LIMEModelInterpreter", "SHAPVisualizer", "ModelExplainer", "networkx_exp",
    "cf_explanations", "generate_transaction_counterfactual",
    "explain_counterfactual_percentage", "generate_transaction_features", "get_data",
    "visualize_counterfactuals_plotly", "visualize_counterfactuals_radar_plotly",
]


def generate_transaction_features(df):
    """Use the shared training formulas and remove the raw ending balance."""
    return _generate_transaction_features(df, drop_newbalance=True)


def get_data(data_path=None):
    from fraud_utils import get_data as load_reference_data

    return load_reference_data() if data_path is None else load_reference_data(data_path)
