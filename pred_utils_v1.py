"""Procedural compatibility helpers for the maintained explanation modules."""

from explanation_attributions import LIMEModelInterpreter
from explanation_visualizations import (
    visualize_counterfactuals_plotly,
    visualize_counterfactuals_plotly_v1,
    visualize_counterfactuals_radar_plotly,
    visualize_counterfactuals_radar_plotly_v1,
)
from transaction_counterfactuals import cf_explanations, explain_counterfactual_percentage
from transaction_features import generate_transaction_features as _generate_transaction_features

__all__ = [
    "limeExplainer_live", "interpret_lime_results", "generate_transaction_features", "get_data",
    "cf_explanations", "explain_counterfactual_percentage", "visualize_counterfactuals_plotly",
    "visualize_counterfactuals_plotly_v1", "visualize_counterfactuals_radar_plotly",
    "visualize_counterfactuals_radar_plotly_v1",
]


def limeExplainer_live(pipeline, X_train, live_instance, model_name):
    interpreter = LIMEModelInterpreter(pipeline, X_train, live_instance, model_name)
    explanation, _ = interpreter.limeExplainer_live()
    return interpreter.lime_feature_extraction(explanation)


def interpret_lime_results(pipeline, X_train, live_instance, model_name):
    interpreter = LIMEModelInterpreter(pipeline, X_train, live_instance, model_name)
    explanation, prediction = interpreter.limeExplainer_live()
    return interpreter.interpret_lime_results(
        interpreter.lime_feature_extraction(explanation), prediction
    )


def generate_transaction_features(df):
    return _generate_transaction_features(df, drop_newbalance=True)


def get_data(data_path=None):
    from fraud_utils import get_data as load_reference_data

    return load_reference_data() if data_path is None else load_reference_data(data_path)
