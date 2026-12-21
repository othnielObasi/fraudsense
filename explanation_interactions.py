"""Local probability/Tree SHAP interactions with explicit targets and signed pairs."""

import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go


ZERO_TOLERANCE = 1e-12


def select_interaction_matrix(values, n_features, fraud_index, n_classes=2, *, scalar_output=False):
    """Select one row's fraud output without guessing or manufacturing axes.

    SHAP 0.43 returns a list of class arrays for forests and a single array for
    binary gradient boosting. Newer SHAP arrays place the output axis last.
    Single-output binary scores describe classes_[1]; callers orient their sign.
    """
    if isinstance(values, (list, tuple)):
        if scalar_output and len(values) == 1:
            matrix = np.asarray(values[0], dtype=float)
        elif not scalar_output and len(values) == n_classes:
            matrix = np.asarray(values[fraud_index], dtype=float)
        else:
            raise ValueError("Unexpected SHAP interaction output count")
    else:
        matrix = np.asarray(values, dtype=float)
        if not scalar_output:
            if matrix.shape == (1, n_features, n_features, n_classes):
                matrix = matrix[0, :, :, fraud_index]
            elif matrix.shape == (n_features, n_features, n_classes):
                matrix = matrix[:, :, fraud_index]
            else:
                raise ValueError("Class-specific SHAP interactions require an explicit output axis")
    if matrix.shape == (1, n_features, n_features):
        matrix = matrix[0]
    if matrix.shape != (n_features, n_features):
        raise ValueError("SHAP interactions must contain one square feature matrix")
    _check_matrix(matrix)
    return matrix


def _check_matrix(matrix):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Interaction matrix must be square")
    if not np.isfinite(matrix).all():
        raise ValueError("Interaction matrix must be finite")
    if not np.allclose(matrix, matrix.T, rtol=1e-7, atol=1e-10):
        raise ValueError("Interaction matrix must be symmetric")


def _frame_values(frame):
    if not isinstance(frame, pd.DataFrame) or not frame.index.equals(frame.columns):
        raise ValueError("Interaction rows and columns must have matching feature labels")
    if not frame.columns.is_unique:
        raise ValueError("Interaction feature labels must be unique")
    values = frame.to_numpy(dtype=float)
    _check_matrix(values)
    return values


def ranked_interactions(frame, limit=4, *, zero_tolerance=ZERO_TOLERANCE):
    """Rank unique pairs by their total signed contribution; ties use column order.

    Each unordered pair contributes both symmetric off-diagonal entries to the
    SHAP decomposition. Their sum, rather than either half alone, is reported.
    """
    values = _frame_values(frame)
    pairs = []
    for first in range(len(frame.columns)):
        for second in range(first + 1, len(frame.columns)):
            value = float(values[first, second] + values[second, first])
            if abs(value) > zero_tolerance:
                pairs.append((first, second, value))
    pairs.sort(key=lambda item: (-abs(item[2]), item[0], item[1]))
    if limit is not None:
        pairs = pairs[:limit]
    return [
        {"feature1": str(frame.columns[first]), "feature2": str(frame.columns[second]),
         "value": value, "magnitude": abs(value)}
        for first, second, value in pairs
    ]


def ranked_main_effects(frame, limit=4):
    """Rank signed diagonal main effects independently of feature pairs."""
    values = _frame_values(frame)
    indices = sorted(range(len(frame.columns)), key=lambda index: (-abs(values[index, index]), index))
    if limit is not None:
        indices = indices[:limit]
    return [{"feature": str(frame.columns[index]), "value": float(values[index, index])} for index in indices]


def _normalized_strengths(strengths):
    if not strengths:
        return {}
    minimum, maximum = min(strengths.values()), max(strengths.values())
    if maximum == minimum:
        return {node: 1.0 if maximum > 0 else 0.0 for node in strengths}
    return {node: (value - minimum) / (maximum - minimum) for node, value in strengths.items()}


class ModelExplainer:
    def __init__(self, pipeline, live_df, X_train=None):
        if not isinstance(live_df, pd.DataFrame) or len(live_df) != 1 or live_df.empty:
            raise ValueError("Tree interactions require exactly one transaction")
        if not live_df.columns.is_unique:
            raise ValueError("Feature names must be unique")
        self.pipeline = pipeline
        self.live_df = live_df.copy()
        self._interaction_df = None
        self._metadata = None
        self._background = None
        if X_train is not None:
            if not isinstance(X_train, pd.DataFrame) or X_train.empty:
                raise ValueError("Probability interactions require a nonempty reference DataFrame")
            if not X_train.columns.equals(live_df.columns):
                raise ValueError("Reference and transaction feature order must match")
            if len(live_df.columns) > 12:
                raise ValueError("Exact probability interactions support at most 12 features")
            self._background = X_train.sample(n=min(100, len(X_train)), random_state=42).copy()
            if not np.isfinite(self._background.to_numpy(dtype=float)).all():
                raise ValueError("Probability interaction background must be finite")

    def _store_interactions(self, matrix, baseline, output, *, output_scale, method):
        error = baseline + float(matrix.sum()) - output
        if not np.isfinite([baseline, output, error]).all():
            raise ValueError("Interaction baseline and output must be finite")
        if not np.isclose(error, 0.0, rtol=0.0, atol=1e-6):
            raise ValueError("SHAP interaction values do not reconstruct the target model output")
        self._interaction_df = pd.DataFrame(matrix, index=self.live_df.columns, columns=self.live_df.columns)
        self._metadata = {
            "target_label": 1,
            "scope": "local",
            "method": method,
            "output_scale": output_scale,
            "baseline": baseline,
            "explained_output": output,
            "reconstruction_error": error,
            "pair_value_definition": "sum of the two symmetric off-diagonal SHAP matrix entries",
            "zero_tolerance": ZERO_TOLERANCE,
        }

    def _compute_probability_interactions(self):
        import shap

        classes = np.asarray(self.pipeline.classes_)
        fraud_indices = np.flatnonzero(classes == 1)
        if len(classes) != 2 or len(fraud_indices) != 1:
            raise ValueError("Probability interactions require binary classes including fraud label 1")
        fraud_index = int(fraud_indices[0])

        def fraud_probability(data):
            frame = pd.DataFrame(data, columns=self.live_df.columns)
            probabilities = np.asarray(self.pipeline.predict_proba(frame), dtype=float)
            if probabilities.shape != (len(frame), len(classes)):
                raise ValueError("Unexpected predict_proba output shape")
            values = probabilities[:, fraud_index]
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError("Fraud probabilities must be finite and between zero and one")
            return values

        output = float(fraud_probability(self.live_df)[0])
        # SHAP 0.43's order-two accumulator addresses varying inputs by their
        # contiguous positions. Project exact invariant columns out of the game
        # first so a constant feature in the middle cannot shift pair labels.
        # Reinsert only their mathematically zero rows/columns afterwards.
        active = np.flatnonzero(np.any(
            self._background.to_numpy() != self.live_df.to_numpy()[0], axis=0
        ))
        matrix = np.zeros((len(self.live_df.columns), len(self.live_df.columns)))
        if len(active):
            active_columns = self.live_df.columns[active]

            def projected_probability(data):
                frame = pd.DataFrame(
                    np.repeat(self.live_df.to_numpy(), len(data), axis=0), columns=self.live_df.columns
                )
                frame.loc[:, active_columns] = np.asarray(data)
                return fraud_probability(frame)

            class StrictIndependent(shap.maskers.Independent):
                def invariants(self, values):
                    return self.data == values

            masker = StrictIndependent(self._background.loc[:, active_columns], max_samples=100)
            explainer = shap.explainers.Exact(projected_probability, masker)
            explanation = explainer(self.live_df.loc[:, active_columns], interactions=2)
            matrix[np.ix_(active, active)] = select_interaction_matrix(
                explanation.values, len(active), fraud_index, scalar_output=True
            )
            baseline = float(np.asarray(explanation.base_values).reshape(-1)[0])
        else:
            baseline = output
        self._store_interactions(
            matrix, baseline, output, output_scale="probability", method="Shapley-Taylor order 2"
        )
        self._metadata["background_size"] = len(self._background)
        self._metadata["invariant_features"] = [
            str(feature) for index, feature in enumerate(self.live_df.columns) if index not in active
        ]

    def _compute_interactions(self):
        if self._interaction_df is not None:
            return
        if self._background is not None:
            self._compute_probability_interactions()
            return
        import shap

        model = self.pipeline.named_steps["model"]
        scaler = self.pipeline.named_steps["scaler"]
        classes = np.asarray(model.classes_)
        fraud_indices = np.flatnonzero(classes == 1)
        if len(classes) != 2 or len(fraud_indices) != 1:
            raise ValueError("Tree interactions require binary classes including fraud label 1")
        fraud_index = int(fraud_indices[0])
        scaled = scaler.transform(self.live_df.copy())
        explainer = shap.TreeExplainer(model)
        tree_output = explainer.model.tree_output
        if tree_output not in ("probability", "log_odds"):
            raise ValueError("Unsupported Tree SHAP interaction output scale")
        scalar_output = tree_output == "log_odds"
        values = explainer.shap_interaction_values(scaled)
        matrix = select_interaction_matrix(
            values, len(self.live_df.columns), fraud_index, len(classes), scalar_output=scalar_output
        )
        if scalar_output:
            orientation = 1.0 if fraud_index == 1 else -1.0
            matrix = matrix * orientation
            baseline = float(np.asarray(explainer.expected_value).reshape(-1)[0]) * orientation
            output = float(np.asarray(model.decision_function(scaled)).reshape(-1)[0]) * orientation
        else:
            baseline = float(np.asarray(explainer.expected_value).reshape(-1)[fraud_index])
            output = float(model.predict_proba(scaled)[0, fraud_index])
        self._store_interactions(
            matrix, baseline, output, output_scale="log_odds" if scalar_output else "probability",
            method="Tree SHAP",
        )

    def shap_interactions(self):
        self._compute_interactions()
        return self._interaction_df.copy()

    def shap_interactions_gbc(self):
        return self.shap_interactions()

    def interaction_metadata(self):
        self._compute_interactions()
        return {
            **self._metadata,
            "main_effects": ranked_main_effects(self._interaction_df, limit=None),
            "pairs": ranked_interactions(self._interaction_df, limit=None),
        }

    def _ranked_text(self, main_limit=4, pair_limit=4):
        frame = self.shap_interactions()
        units = "fraud log-odds" if self._metadata["output_scale"] == "log_odds" else "fraud probability"
        main = [f"Top {main_limit} Main Effects ({units}; signed contributions):"]
        for index, item in enumerate(ranked_main_effects(frame, main_limit), start=1):
            main.append(f"{index}. {item['feature']}: {item['value']:+.6f}")
        pairs = [f"Top {pair_limit} Unique Feature Interactions ({units}; signed pair contributions):"]
        for index, item in enumerate(ranked_interactions(frame, pair_limit), start=1):
            pairs.append(f"{index}. {item['feature1']} & {item['feature2']}: {item['value']:+.6f}")
        if len(pairs) == 1:
            pairs.append("No nonzero pair interactions.")
        return "\n".join(main), "\n".join(pairs)

    def features_interaction(self):
        return self._ranked_text(main_limit=3)

    def features_interaction_v2(self):
        return self._ranked_text()

    def features_interaction_gbc(self):
        return self._ranked_text()

    def features_interaction_gbc_v2(self):
        return self._ranked_text()

    def prepare_interaction_data_for_graph(self):
        pairs = ranked_interactions(self.shap_interactions(), limit=None)
        return pd.DataFrame(
            [(pair["feature1"], pair["feature2"], pair["value"]) for pair in pairs],
            columns=["Feature1", "Feature2", "Interaction"],
        )

    def prepare_interaction_data_for_graph_gbc(self):
        return self.prepare_interaction_data_for_graph()

    def _graph(self):
        graph = nx.Graph()
        graph.add_nodes_from(str(feature) for feature in self.live_df.columns)
        for first, second, value in self.prepare_interaction_data_for_graph().itertuples(index=False, name=None):
            graph.add_edge(first, second, weight=abs(value), contribution=value)
        return graph

    def network_graph_interaction_strength(self):
        graph = self._graph()
        positions = nx.spring_layout(graph, seed=42, weight="weight")
        units = "fraud log-odds" if self._metadata["output_scale"] == "log_odds" else "fraud probability"
        strengths = dict(graph.degree(weight="weight"))
        normalized = _normalized_strengths(strengths)
        maximum = max((data["weight"] for _, _, data in graph.edges(data=True)), default=1.0)
        traces = []
        seen_signs = set()
        for first, second, data in graph.edges(data=True):
            sign = "Positive pair contribution" if data["contribution"] > 0 else "Negative pair contribution"
            hover = f"{first} & {second}: {data['contribution']:+.6g} ({units})"
            traces.append(go.Scatter(
                x=[positions[first][0], positions[second][0], None],
                y=[positions[first][1], positions[second][1], None],
                text=[hover, hover, None], hoverinfo="text", mode="lines",
                line={"width": 1 + 7 * data["weight"] / maximum,
                      "color": "#c53030" if data["contribution"] > 0 else "#2b6cb0"},
                name=sign, legendgroup=sign, showlegend=sign not in seen_signs,
            ))
            seen_signs.add(sign)
        traces.append(go.Scatter(
            x=[positions[node][0] for node in graph], y=[positions[node][1] for node in graph],
            text=list(graph), mode="markers+text", showlegend=False,
            customdata=[strengths[node] for node in graph],
            hovertemplate="%{text}<br>Absolute pair strength: %{customdata:.6g}<extra></extra>",
            marker={"size": [12 + 3 * graph.degree(node) for node in graph],
                    "color": [normalized[node] for node in graph], "cmin": 0, "cmax": 1,
                    "colorscale": "Plasma", "showscale": True,
                    "colorbar": {"title": "Absolute pair strength (scaled)"}},
        ))
        figure = go.Figure(traces)
        figure.update_layout(
            title=f"Local Feature Interactions ({units})", hovermode="closest",
            xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
            meta=self.interaction_metadata(),
        )
        if not graph.edges:
            figure.add_annotation(text="No nonzero pair interactions", x=0.5, y=1,
                                  xref="paper", yref="paper", showarrow=False)
        return figure

    def network_graph_interaction_strength_gbc(self):
        return self.network_graph_interaction_strength()

    def create_network_graph_with_communities(self):
        import community as community_louvain
        import matplotlib.pyplot as plt

        graph = self._graph()
        if graph.number_of_edges():
            partition = community_louvain.best_partition(graph, weight="weight", random_state=42)
        else:
            partition = {node: index for index, node in enumerate(graph)}
        positions = nx.spring_layout(graph, seed=42, weight="weight")
        figure, axes = plt.subplots(figsize=(11, 8))
        nx.draw_networkx_nodes(graph, positions, ax=axes,
                              node_color=[partition[node] for node in graph], cmap=plt.cm.tab20,
                              node_size=500)
        maximum = max((data["weight"] for _, _, data in graph.edges(data=True)), default=1.0)
        nx.draw_networkx_edges(
            graph, positions, ax=axes,
            width=[1 + 7 * data["weight"] / maximum for _, _, data in graph.edges(data=True)],
            edge_color=["#c53030" if data["contribution"] > 0 else "#2b6cb0"
                        for _, _, data in graph.edges(data=True)],
        )
        nx.draw_networkx_labels(graph, positions, ax=axes, font_size=8)
        units = "fraud log-odds" if self._metadata["output_scale"] == "log_odds" else "fraud probability"
        axes.set_title(f"Local Feature Interactions with Louvain Communities ({units})")
        axes.axis("off")
        return figure, axes

    def create_network_graph_with_communities_gbc(self):
        return self.create_network_graph_with_communities()

    def explain_prediction(self):
        """Preserve the legacy ELI5 entry point using its supported text formatter."""
        import eli5

        model = self.pipeline.named_steps["model"]
        values = self.pipeline.named_steps["scaler"].transform(self.live_df.copy())
        explanation = eli5.explain_prediction(model, values[0], feature_names=self.live_df.columns.tolist())
        return eli5.format_as_text(explanation)


def networkx_exp():
    return (
        "Nodes are input features; node color measures absolute pair-interaction strength. "
        "Edges represent unique pairs of different features, with width proportional to magnitude. "
        "Red edges have positive and blue edges negative contributions to the fraud output. "
        "Main effects are reported separately. These are local model associations, not causal links. "
        "The graph title and metadata identify probability or log-odds units."
    )
