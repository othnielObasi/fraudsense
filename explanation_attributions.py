"""Probability-targeted local explanations and explicitly signed influence summaries."""

from copy import deepcopy

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from lime.lime_tabular import LimeTabularExplainer
import shap


ZERO_TOLERANCE = 1e-12


def fraud_class_index(pipeline):
    """Find fraud label 1 in the estimator's actual probability-column order."""
    classes = np.asarray(getattr(pipeline, "classes_", []))
    if classes.ndim != 1:
        raise ValueError("The classifier must expose a one-dimensional class order.")
    matches = [index for index, label in enumerate(classes) if label == 1]
    if len(matches) != 1:
        raise ValueError("The classifier must expose exactly one fraud class labelled 1.")
    return matches[0]


def fraud_probabilities(pipeline, frame):
    """Return finite probabilities for fraud label 1, without changing preprocessing."""
    index = fraud_class_index(pipeline)
    probabilities = np.asarray(pipeline.predict_proba(frame), dtype=float)
    if probabilities.shape != (len(frame), len(pipeline.classes_)):
        raise ValueError("predict_proba must return one column for each classifier class.")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("predict_proba must return finite probabilities between 0 and 1.")
    return probabilities[:, index]


def summarize_influence(names, weights, zero_tolerance=ZERO_TOLERANCE):
    """Keep absolute attribution shares separate from signed direction counts.

    A magnitude share is ``abs(weight) / sum(abs(weights)) * 100``. It is not
    a change in probability. Near-zero tolerance affects direction counts only;
    raw attribution values and their relative magnitudes remain available.
    """
    names = list(names)
    values = np.asarray(list(weights), dtype=float)
    if values.ndim != 1 or len(names) != len(values):
        raise ValueError("Feature names and one-dimensional weights must align.")
    if not np.isfinite(values).all():
        raise ValueError("Attribution weights must be finite.")
    if not np.isfinite(zero_tolerance) or zero_tolerance < 0:
        raise ValueError("The zero tolerance must be finite and nonnegative.")

    magnitudes = np.abs(values)
    largest = float(magnitudes.max()) if len(values) else 0.0
    # Scaling first avoids overflow in the denominator for finite large weights.
    scaled = magnitudes / largest if largest else np.zeros_like(values)
    shares = scaled / scaled.sum() * 100 if largest else np.zeros_like(values)
    counts = {"positive": 0, "negative": 0, "zero": 0}
    records = []
    for name, weight, share in zip(names, values, shares):
        direction = (
            "positive" if weight > zero_tolerance
            else "negative" if weight < -zero_tolerance
            else "zero"
        )
        counts[direction] += 1
        records.append({
            "feature": str(name),
            "attribution": float(weight),
            "magnitude_share_percent": float(share),
            "direction": direction,
        })
    total = len(records)
    return {
        "features": records,
        "feature_count": total,
        "direction_counts": counts,
        "direction_percentages": {
            direction: 100 * count / total if total else 0.0
            for direction, count in counts.items()
        },
        "zero_tolerance": float(zero_tolerance),
    }


def _direction_text(summary):
    percentages = summary["direction_percentages"]
    counts = summary["direction_counts"]
    total = summary["feature_count"]
    return "\n".join([
        f"Feature-direction counts among {total} explained features (not fraud probabilities):",
        f"Positive: {counts['positive']}/{total}, {percentages['positive']:.2f}%.",
        f"Negative: {counts['negative']}/{total}, {percentages['negative']:.2f}%.",
        f"Zero or negligible: {counts['zero']}/{total}, {percentages['zero']:.2f}%.",
    ])


def _influence_text(summary, explanation_name):
    lines = [
        "Relative attribution magnitude shares; these are not percentage-point changes "
        "in fraud probability."
    ]
    if not summary["features"]:
        lines.append("No features were explained.")
    for record in summary["features"]:
        direction = {
            "positive": "supports a higher fraud probability",
            "negative": "supports a lower fraud probability",
            "zero": "has zero or negligible signed attribution",
        }[record["direction"]]
        lines.append(
            f"'{record['feature']}': {record['magnitude_share_percent']:.2f}% of total "
            f"absolute attribution; {direction} in the {explanation_name} "
            f"(signed attribution {record['attribution']:+.6g})."
        )
    return "\n".join(lines)


def _frames(X_train, live_instance):
    if not isinstance(X_train, pd.DataFrame) or X_train.empty or not X_train.columns.is_unique:
        raise ValueError("Reference data must be a nonempty DataFrame with unique feature names.")
    if (
        not isinstance(live_instance, pd.DataFrame)
        or len(live_instance) != 1
        or list(live_instance.columns) != list(X_train.columns)
    ):
        raise ValueError("Explain exactly one instance with the reference feature order.")
    if not np.isfinite(X_train.to_numpy(dtype=float)).all() or not np.isfinite(
        live_instance.to_numpy(dtype=float)
    ).all():
        raise ValueError("Explanation features must be finite.")
    return X_train.columns.tolist(), live_instance.copy()


def _attribution_plot(names, weights, title, xaxis_title):
    summary = summarize_influence(names, weights)
    records = sorted(summary["features"], key=lambda record: record["attribution"])
    colors = {"positive": "orange", "negative": "blue", "zero": "gray"}
    figure = go.Figure(go.Bar(
        x=[record["attribution"] for record in records],
        y=[record["feature"] for record in records],
        orientation="h",
        marker_color=[colors[record["direction"]] for record in records],
    ))
    figure.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title="Feature or condition",
        margin=dict(l=200, r=40, t=60, b=50),
    )
    return figure


class LIMEModelInterpreter:
    def __init__(self, pipeline, X_train, live_instance, model_name):
        self.pipeline = pipeline
        self.X_train = X_train
        self.features, self.live_instance = _frames(X_train, live_instance)
        self.model_name = model_name
        self.fraud_index = fraud_class_index(pipeline)
        self._lime_explanation = None
        self._prediction = None

    def _predict_probabilities(self, data):
        frame = pd.DataFrame(data, columns=self.features)
        probabilities = np.asarray(self.pipeline.predict_proba(frame), dtype=float)
        if probabilities.shape != (len(frame), len(self.pipeline.classes_)):
            raise ValueError("predict_proba columns must match classifier classes.")
        if not np.isfinite(probabilities).all() or (
            (probabilities < 0) | (probabilities > 1)
        ).any():
            raise ValueError("predict_proba must return finite probabilities between 0 and 1.")
        return probabilities

    def limeExplainer_live(self):
        if self._lime_explanation is None:
            explainer = LimeTabularExplainer(
                training_data=self.X_train.to_numpy(),
                feature_names=self.features,
                categorical_features=[
                    self.features.index(name)
                    for name in ("type", "orig_zero") if name in self.features
                ],
                class_names=[
                    "Fraudulent" if label == 1 else "Legitimate" if label == 0 else str(label)
                    for label in self.pipeline.classes_
                ],
                verbose=False,
                mode="classification",
                kernel_width=3,
                random_state=42,
            )
            explanation = explainer.explain_instance(
                self.live_instance.iloc[0].to_numpy(),
                self._predict_probabilities,
                labels=(self.fraud_index,),
                num_features=len(self.features),
            )
            # Preserve the static extraction API while making its target explicit.
            explanation._fraud_class_index = self.fraud_index
            self._lime_explanation = explanation
            self._prediction = self.pipeline.predict(self.live_instance)[0]
        return self._lime_explanation, self._prediction

    @staticmethod
    def lime_feature_extraction(lime_explanation):
        label = getattr(lime_explanation, "_fraud_class_index", 1)
        return [
            (condition, float(weight))
            for condition, weight in lime_explanation.as_list(label=label)
            if condition not in ("Intercept", "Prediction_local", "Right")
        ]

    def lime_explanation_visualisation(self, lime_explanation, prediction):
        print(f"LIME fraud-probability explanation for {self.model_name}; predicted class: {prediction}")
        lime_explanation.show_in_notebook(
            labels=(self.fraud_index,), show_table=True, show_all=False
        )

    @staticmethod
    def interpret_lime_results(feature_explanations, prediction, num_features=8):
        explanations = list(feature_explanations)[:num_features]
        summary = summarize_influence(
            [condition for condition, _ in explanations],
            [weight for _, weight in explanations],
        )
        lines = ["LIME is a local surrogate approximation of fraud probability."]
        for record in summary["features"]:
            direction = {
                "positive": "supports a higher fraud probability",
                "negative": "supports a lower fraud probability",
                "zero": "has zero or negligible weight",
            }[record["direction"]]
            # Preserve the actual condition, including both sides of intervals.
            lines.append(f"Condition '{record['feature']}' {direction} in the local surrogate.")
        lines.append(_direction_text(summary))
        return "\n".join(lines)

    @staticmethod
    def plot_lime_explanation(feature_explanations):
        explanations = list(feature_explanations)
        return _attribution_plot(
            [name for name, _ in explanations],
            [value for _, value in explanations],
            "LIME weights for fraud probability",
            "Local surrogate weight (probability units)",
        )

    @staticmethod
    def calculate_and_print_feature_influence(feature_explanations):
        explanations = list(feature_explanations)
        return _influence_text(
            summarize_influence(
                [name for name, _ in explanations], [value for _, value in explanations]
            ),
            "LIME local surrogate",
        )

    def explanation_metadata(self):
        explanation, _ = self.limeExplainer_live()
        pairs = self.lime_feature_extraction(explanation)
        summary = summarize_influence([name for name, _ in pairs], [value for _, value in pairs])
        local_value = np.asarray(explanation.local_pred, dtype=float).reshape(-1)
        score = float(explanation.score)
        return {
            "method": "LIME",
            "target_class": 1,
            "output_scale": "probability",
            "fraud_probability": float(fraud_probabilities(self.pipeline, self.live_instance)[0]),
            "surrogate_prediction": float(local_value[0]) if len(local_value) == 1 else None,
            "surrogate_fidelity": score if np.isfinite(score) else None,
            **summary,
        }


class SHAPVisualizer:
    def __init__(self, pipeline, live_instance, X_train):
        self.pipeline = pipeline
        self.features, self.live_instance = _frames(X_train, live_instance)
        fraud_class_index(pipeline)
        self.background = X_train.sample(n=min(len(X_train), 100), random_state=42).reset_index(drop=True)
        self.explainer = shap.KernelExplainer(
            self._predict_fraud_probability, data=self.background, link="identity"
        )
        self._cached_values = None
        self._cached_metadata = None

    def _predict_fraud_probability(self, data):
        return fraud_probabilities(self.pipeline, pd.DataFrame(data, columns=self.features))

    def _prepare_instance(self):
        return self.live_instance.copy()

    def _compute(self):
        if self._cached_values is None:
            values = np.asarray(
                self.explainer.shap_values(self._prepare_instance(), silent=True), dtype=float
            )
            if values.shape == (1, len(self.features)):
                values = values[0]
            if values.shape != (len(self.features),) or not np.isfinite(values).all():
                raise ValueError("Unexpected SHAP shape for the scalar fraud-probability output.")
            expected = np.asarray(self.explainer.expected_value, dtype=float).reshape(-1)
            if len(expected) != 1 or not np.isfinite(expected).all() or not 0 <= expected[0] <= 1:
                raise ValueError("Expected one finite SHAP baseline fraud probability.")
            probability = float(self._predict_fraud_probability(self.live_instance)[0])
            attribution_sum = float(values.sum())
            self._cached_metadata = {
                "method": "SHAP",
                "target_class": 1,
                "output_scale": "probability",
                "baseline_probability": float(expected[0]),
                "fraud_probability": probability,
                "attribution_sum": attribution_sum,
                "additivity_residual": probability - float(expected[0]) - attribution_sum,
                **summarize_influence(self.features, values),
            }
            self._cached_values = values.copy()
        return self._cached_values

    def shap_exp_plot(self):
        return _attribution_plot(
            self.features,
            self._compute(),
            "SHAP contributions to fraud probability",
            "Contribution to fraud probability (probability units)",
        )

    def shap_values(self):
        pairs = sorted(zip(self.features, self._compute()), key=lambda pair: pair[1])
        return tuple(name for name, _ in pairs), tuple(float(value) for _, value in pairs)

    def shap_feature_influence(self):
        self._compute()
        return _influence_text(self._cached_metadata, "SHAP explanation")

    def shap_feature_influence_percentage(self):
        self._compute()
        return _direction_text(self._cached_metadata)

    def explanation_metadata(self):
        self._compute()
        return deepcopy(self._cached_metadata)
