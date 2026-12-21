"""Regression tests for interaction targets, unique pairs, and graph evidence."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from explanation_interactions import (
    ModelExplainer,
    ranked_interactions,
    ranked_main_effects,
    select_interaction_matrix,
)


def interaction_frame():
    return pd.DataFrame(
        [[20, -0.3, 0.2], [-0.3, -10, 0.1], [0.2, 0.1, 5]],
        columns=["a", "b", "c"], index=["a", "b", "c"],
    )


def test_unique_pairs_exclude_diagonal_and_reversed_duplicates():
    pairs = ranked_interactions(interaction_frame(), limit=None)
    assert [(item["feature1"], item["feature2"]) for item in pairs] == [
        ("a", "b"), ("a", "c"), ("b", "c")
    ]
    assert [item["value"] for item in pairs] == [-0.6, 0.4, 0.2]
    assert [item["magnitude"] for item in pairs] == [0.6, 0.4, 0.2]


def test_main_effects_keep_sign_and_are_separate_from_pairs():
    main = ranked_main_effects(interaction_frame(), limit=2)
    assert main == [{"feature": "a", "value": 20}, {"feature": "b", "value": -10}]


def test_pairs_and_main_effects_reconstruct_matrix_sum():
    frame = interaction_frame()
    contributions = [item["value"] for item in ranked_interactions(frame, limit=None)]
    contributions += [item["value"] for item in ranked_main_effects(frame, limit=None)]
    assert sum(contributions) == pytest.approx(frame.to_numpy().sum())


def test_tied_pairs_use_feature_column_order():
    frame = pd.DataFrame(
        [[0, 1, -1], [1, 0, 1], [-1, 1, 0]], columns=["z", "a", "b"], index=["z", "a", "b"]
    )
    pairs = ranked_interactions(frame, limit=2)
    assert [(item["feature1"], item["feature2"]) for item in pairs] == [("z", "a"), ("z", "b")]


def test_zero_pairs_are_not_ranked():
    frame = pd.DataFrame(np.diag([1, -2]), columns=["a", "b"], index=["a", "b"])
    assert ranked_interactions(frame) == []


@pytest.mark.parametrize("bad", (
    np.ones((2, 1)),
    np.array([[0, 1], [0, 0]]),
    np.array([[0, np.inf], [np.inf, 0]]),
    np.array([[0, np.nan], [np.nan, 0]]),
))
def test_malformed_interactions_are_rejected_without_tiling(bad):
    with pytest.raises(ValueError):
        select_interaction_matrix(bad, 2, 1, scalar_output=True)


@pytest.mark.parametrize("fraud_index", (0, 1))
def test_class_array_selection_uses_fraud_index(fraud_index):
    matrices = [np.eye(2)[None] * 0.2, np.eye(2)[None] * -0.2]
    result = select_interaction_matrix(matrices, 2, fraud_index)
    np.testing.assert_array_equal(result, matrices[fraud_index][0])


@pytest.mark.parametrize("with_sample_axis", (False, True))
def test_class_last_arrays_are_selected_explicitly(with_sample_axis):
    values = np.stack([np.eye(2), -np.eye(2)], axis=-1)
    if with_sample_axis:
        values = values[None]
    np.testing.assert_array_equal(select_interaction_matrix(values, 2, 1), -np.eye(2))


def test_scalar_matrix_is_not_interpreted_as_an_unlabelled_class_axis():
    with pytest.raises(ValueError, match="output axis"):
        select_interaction_matrix(np.eye(2), 2, 1)


class IdentityScaler:
    def transform(self, frame):
        return frame.to_numpy(dtype=float)


@pytest.mark.parametrize("classes", ([0, 1], [1, 0]))
def test_legacy_forest_targets_fraud_class_and_caches_matrix(monkeypatch, classes):
    import shap

    matrix = np.array([[0.1, 0.05], [0.05, 0.2]])
    fraud_index = classes.index(1)
    values = [-matrix, -matrix]
    values[fraud_index] = matrix
    calls = []

    class Forest:
        classes_ = np.array(classes)

        def predict(self, frame):
            raise AssertionError("The predicted class must not choose the explained output")

        def predict_proba(self, frame):
            probabilities = [0.4, 0.4]
            probabilities[fraud_index] = 0.6
            return np.array([probabilities])

    def shap_interactions(frame):
        calls.append(True)
        return [value[None] for value in values]

    baselines = [0.8, 0.8]
    baselines[fraud_index] = 0.2
    tree = SimpleNamespace(
        model=SimpleNamespace(tree_output="probability"), expected_value=np.array(baselines),
        shap_interaction_values=shap_interactions,
    )
    monkeypatch.setattr(shap, "TreeExplainer", lambda model: tree)
    pipeline = SimpleNamespace(named_steps={"scaler": IdentityScaler(), "model": Forest()})
    explainer = ModelExplainer(pipeline, pd.DataFrame([[1, 1]], columns=["a", "b"]))

    np.testing.assert_allclose(explainer.shap_interactions(), matrix)
    explainer.features_interaction_v2()
    figure = explainer.network_graph_interaction_strength()
    metadata = explainer.interaction_metadata()
    assert len(calls) == 1
    assert metadata["target_label"] == 1
    assert metadata["output_scale"] == "probability"
    assert metadata["explained_output"] == pytest.approx(0.6)
    assert metadata["reconstruction_error"] == pytest.approx(0)
    assert metadata["pairs"][0]["value"] == pytest.approx(0.1)
    assert np.isfinite(figure.data[-1].marker.color).all()
    assert len(figure.data) == 2


@pytest.mark.parametrize("classes,orientation", (([0, 1], 1), ([1, 0], -1)))
def test_legacy_boosting_scalar_matrix_is_not_indexed_by_predicted_class(monkeypatch, classes, orientation):
    import shap

    matrix = np.array([[0.1, 0.05], [0.05, 0.2]])
    tree = SimpleNamespace(
        model=SimpleNamespace(tree_output="log_odds"), expected_value=-0.2,
        shap_interaction_values=lambda frame: matrix[None],
    )
    monkeypatch.setattr(shap, "TreeExplainer", lambda model: tree)
    model = SimpleNamespace(classes_=np.array(classes), decision_function=lambda frame: np.array([0.2]))
    pipeline = SimpleNamespace(named_steps={"scaler": IdentityScaler(), "model": model})
    explainer = ModelExplainer(pipeline, pd.DataFrame([[1, 1]], columns=["a", "b"]))

    np.testing.assert_allclose(explainer.shap_interactions_gbc(), orientation * matrix)
    metadata = explainer.interaction_metadata()
    assert metadata["output_scale"] == "log_odds"
    assert metadata["baseline"] == pytest.approx(-0.2 * orientation)
    assert metadata["explained_output"] == pytest.approx(0.2 * orientation)
    assert "fraud log-odds" in explainer.features_interaction_gbc_v2()[1]


def test_graph_has_unique_signed_edges_and_no_self_loops():
    explainer = ModelExplainer(SimpleNamespace(), pd.DataFrame([[1, 1, 1]], columns=["a", "b", "c"]))
    explainer._interaction_df = interaction_frame()
    explainer._metadata = {"output_scale": "probability"}
    graph = explainer._graph()
    assert list(graph.edges) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert graph["a"]["b"]["contribution"] == -0.6
    assert graph["a"]["b"]["weight"] == 0.6
    figure = explainer.network_graph_interaction_strength()
    assert figure.data[0].line.color == "#2b6cb0"
    assert figure.data[1].line.color == "#c53030"


@pytest.mark.parametrize("matrix", (np.zeros((2, 2)), np.array([[0, 0.2], [0.2, 0]])))
def test_empty_and_equal_strength_graphs_have_finite_deterministic_positions(matrix):
    explainer = ModelExplainer(SimpleNamespace(), pd.DataFrame([[1, 1]], columns=["a", "b"]))
    explainer._interaction_df = pd.DataFrame(matrix, columns=["a", "b"], index=["a", "b"])
    explainer._metadata = {"output_scale": "probability"}
    first = explainer.network_graph_interaction_strength()
    second = explainer.network_graph_interaction_strength()
    np.testing.assert_array_equal(first.data[-1].x, second.data[-1].x)
    assert np.isfinite(first.data[-1].marker.color).all()
    assert np.isfinite(first.data[-1].x).all()
    assert np.isfinite(first.data[-1].y).all()
    if not matrix.any():
        assert first.layout.annotations[0].text == "No nonzero pair interactions"


class ProbabilityPipeline:
    def __init__(self, classes=(0, 1)):
        self.classes_ = np.array(classes)
        self.calls = 0

    def predict(self, frame):
        raise AssertionError("Probability interactions must never explain hard labels")

    def predict_proba(self, frame):
        self.calls += 1
        fraud = 0.1 + 0.2 * frame["a"].to_numpy() + 0.3 * frame["b"].to_numpy()
        fraud += 0.1 * frame["a"].to_numpy() * frame["b"].to_numpy()
        return np.column_stack([fraud if label == 1 else 1 - fraud for label in self.classes_])


@pytest.mark.integration
@pytest.mark.parametrize("classes", ((0, 1), (1, 0)))
def test_exact_probability_pairs_with_invariant_middle_feature(classes):
    pipeline = ProbabilityPipeline(classes)
    background = pd.DataFrame([[0, 1, 0]] * 4, columns=["a", "type", "b"])
    live = pd.DataFrame([[1, 1, 1]], columns=background.columns)
    explainer = ModelExplainer(pipeline, live, background)
    matrix = explainer.shap_interactions()
    np.testing.assert_allclose(matrix.to_numpy(), [[0.2, 0, 0.05], [0, 0, 0], [0.05, 0, 0.3]], atol=1e-12)
    metadata = explainer.interaction_metadata()
    assert metadata["method"] == "Shapley-Taylor order 2"
    assert metadata["output_scale"] == "probability"
    assert metadata["baseline"] == pytest.approx(0.1)
    assert metadata["explained_output"] == pytest.approx(0.7)
    assert metadata["invariant_features"] == ["type"]
    assert metadata["pairs"] == [{"feature1": "a", "feature2": "b", "value": pytest.approx(0.1), "magnitude": pytest.approx(0.1)}]
    calls = pipeline.calls
    explainer.network_graph_interaction_strength()
    explainer.features_interaction_gbc_v2()
    explainer.interaction_metadata()
    assert pipeline.calls == calls


@pytest.mark.integration
def test_all_invariant_probability_features_return_zero_matrix():
    pipeline = ProbabilityPipeline()
    background = pd.DataFrame([[0, 1, 0]] * 4, columns=["a", "type", "b"])
    explainer = ModelExplainer(pipeline, background.head(1), background)
    np.testing.assert_array_equal(explainer.shap_interactions(), np.zeros((3, 3)))
    metadata = explainer.interaction_metadata()
    assert metadata["baseline"] == metadata["explained_output"] == pytest.approx(0.1)
    assert metadata["pairs"] == []


@pytest.mark.integration
def test_tiny_varying_feature_is_not_mistaken_for_an_invariant():
    class ThresholdPipeline:
        classes_ = np.array([0, 1])

        def predict_proba(self, frame):
            probability = np.where(frame["x"].to_numpy() > 0, 0.8, 0.2)
            return np.column_stack([1 - probability, probability])

    background = pd.DataFrame({"x": [0.0]})
    live = pd.DataFrame({"x": [1e-9]})
    explainer = ModelExplainer(ThresholdPipeline(), live, background)
    assert explainer.shap_interactions().iloc[0, 0] == pytest.approx(0.6)
    assert explainer.interaction_metadata()["invariant_features"] == []


def test_probability_interaction_background_schema_and_work_are_bounded():
    live = pd.DataFrame([[0, 1]], columns=["a", "b"])
    with pytest.raises(ValueError, match="order"):
        ModelExplainer(SimpleNamespace(), live, live.loc[:, ["b", "a"]])
    with pytest.raises(ValueError, match="nonempty"):
        ModelExplainer(SimpleNamespace(), live, live.head(0))
    too_wide = pd.DataFrame(np.zeros((1, 13)))
    with pytest.raises(ValueError, match="12 features"):
        ModelExplainer(SimpleNamespace(), too_wide, too_wide)
