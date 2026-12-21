#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import json
import os

from flask import Flask, jsonify, render_template_string, request
from flask_cors import CORS
from werkzeug.exceptions import BadRequest

from inference_resources import load_resources, validate_pipeline_input
from transaction_features import (
    RequestValidationError,
    build_transaction_features,
    validate_prediction_request,
)

# Utility function to convert plotly figures to JSON
def convert_plotly_figure_to_json(fig):
    import plotly

    return json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)


# Utility function to convert network graph to image
def plot_networkx_graph(model_name, technique_name, explainer):
    from ml_explainability_utils import networkx_exp

    # Initialize return variables
    network_graph, network_explainer, top_main_effect, top_interaction = None, None, None, None

    try:
        if model_name == "Random Forest" and technique_name == "SHAP":
            network_graph = explainer.network_graph_interaction_strength()
            network_explainer = networkx_exp()
            top_main_effect, top_interaction = explainer.features_interaction_v2()

        elif model_name == "Gradient Boost" and technique_name == "SHAP":
            network_graph = explainer.network_graph_interaction_strength_gbc()
            network_explainer = networkx_exp()
            top_main_effect, top_interaction = explainer.features_interaction_gbc_v2()
        
    except Exception as e:
        print(f"An error occurred while generating the network graph: {e}")
  
    if network_graph is None:
        print("Network Graph Not Available.")

    return network_graph, network_explainer, top_main_effect, top_interaction


# Function to select the model interpretability technique- Options: LIME, 
def choose_model_interpretability(technique_name, feature_explanations, interpreter,visualizer, prediction):
    if technique_name == 'LIME':
        model_explanation = interpreter.interpret_lime_results(feature_explanations, prediction)
        mod_plot = interpreter.plot_lime_explanation(feature_explanations)
        features_influence = interpreter.calculate_and_print_feature_influence(feature_explanations)
    elif technique_name == 'SHAP':
        model_explanation = visualizer.shap_feature_influence_percentage()
        mod_plot = visualizer.shap_exp_plot()
        features_influence = visualizer.shap_feature_influence()
    else:
        raise ValueError("Invalid technique name")
    return model_explanation, mod_plot, features_influence



# Function to select the model and corresponding training data based on name
def choose_model_and_data(model_name, resources):
    return resources[model_name]


def index():
    return render_template_string("""
    <html>
        <head>
            <title>FraudSenseXAI</title>
            <style>
                body {
                    font-family: 'Arial', sans-serif;
                    margin: 0;
                    padding: 0 0 100px; /* Adjust bottom padding */
                    background-color: #f4f4f4;
                    color: #333;
                    line-height: 1.6;
                }
                .container {
                    width: 80%;
                    margin: auto;
                    overflow: hidden;
                    padding-bottom: 120px; /* Additional padding to push content up */
                }
                h1, h2 {
                    color: #0056b3;
                }
                h1 {
                    font-size: 2.5em;
                    margin-bottom: 10px;
                }
                h2 {
                    font-size: 1.8em;
                    margin-top: 30px;
                }
                p {
                    font-size: 1.1em;
                }
                ul {
                    list-style-type: none;
                    padding: 0;
                }
                ul li {
                    background: #e9ecef;
                    padding: 10px;
                    margin-bottom: 10px;
                    border-radius: 5px;
                }
                ul li strong {
                    color: #007bff;
                }
                footer {
                    background-color: #333;
                    color: #fff;
                    text-align: center;
                    padding: 10px;
                    position: fixed;
                    left: 0;
                    bottom: 0;
                    width: 100%;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>FraudSenseXAI</h1>
                <h2>Overview</h2>
                <p><strong>FraudSenseXAI</strong> is an innovative Machine Learning (ML) and Explainable Artificial Intelligence (XAI) application, developed as a part of an MSc final project by Othniel Obasi. This application is dedicated to detecting and analyzing fraudulent activities, with a strong emphasis on the interpretability and transparency of its AI models.</p>
                <h2>Key Features</h2>
                <ul>
                    <li><strong>Robust Fraud Detection:</strong> Utilizes advanced ML techniques to identify fraudulent transactions accurately.</li>
                    <li><strong>Explainable AI Elements:</strong> Employs XAI approaches to provide clear insights into the decision-making processes of the AI.</li>
                    <li><strong>Interactive Web Interface:</strong> Features a user-friendly web application for easy access and interpretation of results.</li>
                    <li><strong>Dynamic Visualizations:</strong> Integrates Plotly for interactive and insightful data visualizations.</li>
                    <li><strong>Applicability Across Sectors:</strong> Suitable for use in finance, e-commerce, digital banking, and other sectors.</li>
                </ul>
                <h2>About the Author</h2>
                <p>This project is an MSc Dissertation on the XAI Application of Fraud Detection, authored by Othniel Obasi. It represents a significant contribution to the field of AI, offering practical solutions and valuable insights for the detection of fraudulent activities using AI. For more information, visit the <a href="https://huggingface.co/spaces/Othniel74/Fraudsense-v1" target="_blank">project page</a>  </p>
            
            </div>
            <footer>
                <p>FraudSenseXAI © 2024</p>
            </footer>
        </body>
    </html>
    """)



def explain_transaction(pipeline, X_train, y_train, live_df, model_name, technique_name):
    """Keep optional XAI imports out of app construction and validation."""
    from ml_explainability_utils import (
        LIMEModelInterpreter,
        ModelExplainer,
        SHAPVisualizer,
        explain_counterfactual_percentage,
        generate_transaction_counterfactual,
    )
    from explanation_visualizations import (
        visualize_counterfactuals_plotly,
        visualize_counterfactuals_radar_plotly,
    )

    interpreter = visualizer = None
    feature_explanations = prediction = None
    if technique_name == "LIME":
        interpreter = LIMEModelInterpreter(pipeline, X_train, live_df, model_name)
        lime_explanation, prediction = interpreter.limeExplainer_live()
        feature_explanations = interpreter.lime_feature_extraction(lime_explanation)
    else:
        visualizer = SHAPVisualizer(pipeline, live_df, X_train)

    model_explanation, mod_plot, features_influence = choose_model_interpretability(
        technique_name, feature_explanations, interpreter, visualizer, prediction
    )
    local_metadata = (interpreter or visualizer).explanation_metadata()
    network_graph = network_explainer = top_main_effect = top_interaction = None
    interaction_metadata = {"status": "not_requested"}
    if technique_name == "SHAP" and model_name in ("Random Forest", "Gradient Boost"):
        explainer = ModelExplainer(pipeline, live_df, X_train=X_train)
        network_graph, network_explainer, top_main_effect, top_interaction = plot_networkx_graph(
            model_name, technique_name, explainer
        )
        if network_graph is not None:
            interaction_metadata = {"status": "available", **explainer.interaction_metadata()}
        else:
            interaction_metadata = {"status": "unavailable"}
    elif technique_name == "SHAP":
        interaction_metadata = {"status": "not_available_for_selected_model"}

    counterfactual = generate_transaction_counterfactual(
        pipeline, X_train, y_train, live_df, model_name, total_CFs=1
    )
    radial_plot = bar_chart = None
    narrative = counterfactual.message
    if counterfactual.status == "found":
        original = counterfactual.original_transaction
        alternative = counterfactual.counterfactual_transaction
        radial_plot = visualize_counterfactuals_radar_plotly(original, alternative)
        bar_chart = visualize_counterfactuals_plotly(original, alternative)
        narrative = explain_counterfactual_percentage(original, alternative)
    return {
        "model_explanation": model_explanation,
        "mod_plot": convert_plotly_figure_to_json(mod_plot),
        "features_influence": features_influence,
        "network_graph": convert_plotly_figure_to_json(network_graph),
        "network_explainer": network_explainer,
        "top_main_effect": top_main_effect,
        "top_interaction": top_interaction,
        "radial_plot": convert_plotly_figure_to_json(radial_plot),
        "bar_chart": convert_plotly_figure_to_json(bar_chart),
        "narrative": narrative,
        "explanation_metadata": local_metadata,
        "interaction_metadata": interaction_metadata,
        "counterfactual": counterfactual.to_dict(),
    }


def create_app(resource_loader=None, explanation_runner=None):
    """Initialize a service only when its models and reference data are usable."""
    application = Flask(__name__)
    CORS(application)
    resources = (resource_loader or load_resources)()
    runner = explanation_runner or explain_transaction
    application.add_url_rule("/", view_func=index)

    @application.post("/predict_and_explain")
    def predict_and_explain():
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json."}), 415
        try:
            data = request.get_json()
        except BadRequest:
            return jsonify({"error": "Request body must contain valid JSON."}), 400

        try:
            data = validate_prediction_request(data)
            live_df = build_transaction_features(data)
        except RequestValidationError as exc:
            return jsonify({"error": "Invalid prediction request.", "details": exc.errors}), 400

        try:
            model_name = data["selected_model"]
            technique_name = data["selected_interpretability_method"]
            pipeline, X_train, y_train = choose_model_and_data(model_name, resources)
            validate_pipeline_input(pipeline, live_df, model_name)
            prediction = pipeline.predict(live_df)[0]
            result = runner(pipeline, X_train, y_train, live_df, model_name, technique_name)
            result["prediction_text"] = (
                "Fraudulent Transaction Suspected!" if prediction == 1 else "Not Fraudulent"
            )
            return jsonify(result)
        except RequestValidationError as exc:
            return jsonify({"error": "Invalid prediction request.", "details": exc.errors}), 400
        except Exception:
            application.logger.exception("Error in predict_and_explain")
            return jsonify({"error": "An error occurred during processing."}), 500

    return application




if __name__ == "__main__":
    # Set debug to False in a production environment
    debug_mode = os.environ.get("DEBUG", "False") == "True"
    port = int(os.environ.get("PORT", 5000))
    create_app().run(host="0.0.0.0", port=port, debug=debug_mode)




# In[ ]:





# In[ ]:





# In[ ]:




