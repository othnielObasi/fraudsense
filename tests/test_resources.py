"""Resource loading must follow repository paths and fail before partial startup."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from inference_resources import BASE_DIR, DATA_PATH, MODEL_DIR, MODEL_FILES, load_resources
from transaction_features import MODEL_FEATURES


def fake_model(feature_names=MODEL_FEATURES):
    return SimpleNamespace(feature_names_in_=np.array(feature_names))


def training_data():
    frame = pd.DataFrame([[1, 1, 10, 20, -10, 0, 0.5, -1]], columns=MODEL_FEATURES)
    labels = pd.Series([0], name="isFraud")
    return frame, labels, frame.copy(), labels.copy(), frame.copy(), labels.copy()


@pytest.fixture
def resource_paths(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    for filename in MODEL_FILES.values():
        (model_dir / filename).write_bytes(b"fixture; never unpickled")
    data_path = tmp_path / "data" / "fraud_data.csv"
    data_path.parent.mkdir()
    data_path.write_text("fixture; never parsed", encoding="utf-8")
    return model_dir, data_path


def test_default_resource_paths_are_independent_of_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    model_paths = []
    data_paths = []
    samples = training_data()

    def model_loader(path):
        model_paths.append(Path(path))
        return fake_model()

    def data_loader(path):
        data_paths.append(Path(path))
        return samples

    resources = load_resources(model_loader=model_loader, data_loader=data_loader)

    assert BASE_DIR.is_absolute()
    assert MODEL_DIR == BASE_DIR / "model"
    assert DATA_PATH == BASE_DIR / "data" / "fraud_data.csv"
    assert set(model_paths) == {MODEL_DIR / filename for filename in MODEL_FILES.values()}
    assert data_paths == [DATA_PATH]
    assert set(resources) == {"Random Forest", "Gradient Boost", "Neural Network"}
    assert resources["Random Forest"][1] is samples[0]
    assert resources["Random Forest"][2] is samples[1]
    assert resources["Gradient Boost"][1] is samples[2]
    assert resources["Gradient Boost"][2] is samples[3]
    assert resources["Neural Network"][1] is samples[4]
    assert resources["Neural Network"][2] is samples[5]


@pytest.mark.parametrize("missing_name", tuple(MODEL_FILES.values()) + ("fraud_data.csv",))
def test_missing_files_fail_before_any_artifact_is_loaded(resource_paths, missing_name):
    model_dir, data_path = resource_paths
    missing_path = data_path if missing_name == data_path.name else model_dir / missing_name
    missing_path.unlink()
    calls = []

    def should_not_load(path):
        calls.append(path)
        raise AssertionError("Resources must be checked before loading")

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=should_not_load, data_loader=should_not_load,
        )

    assert not calls


@pytest.mark.parametrize("feature_names", (
    tuple(reversed(MODEL_FEATURES)),
    MODEL_FEATURES[:-1],
    ("unexpected_feature",) + MODEL_FEATURES[1:],
))
def test_artifact_feature_schema_must_match(resource_paths, feature_names):
    model_dir, data_path = resource_paths

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: fake_model(feature_names),
            data_loader=lambda path: training_data(),
        )


def test_artifact_feature_metadata_is_required(resource_paths):
    model_dir, data_path = resource_paths

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: SimpleNamespace(),
            data_loader=lambda path: training_data(),
        )


def test_reference_feature_schema_must_match(resource_paths):
    model_dir, data_path = resource_paths
    samples = list(training_data())
    samples[2] = samples[2].loc[:, list(reversed(MODEL_FEATURES))]

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: fake_model(), data_loader=lambda path: samples,
        )


@pytest.mark.parametrize("empty", (True, False))
def test_reference_data_must_be_nonempty_and_aligned(resource_paths, empty):
    model_dir, data_path = resource_paths
    samples = list(training_data())
    if empty:
        samples[0], samples[1] = samples[0].iloc[:0], samples[1].iloc[:0]
    else:
        samples[1] = pd.Series([0, 1], name="isFraud")

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: fake_model(), data_loader=lambda path: samples,
        )


def test_reference_loader_must_return_three_pairs(resource_paths):
    model_dir, data_path = resource_paths

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: fake_model(),
            data_loader=lambda path: training_data()[:4],
        )


def test_model_deserialization_failure_has_resource_context(resource_paths):
    model_dir, data_path = resource_paths

    def broken_model(path):
        raise ValueError("incompatible serialized model")

    with pytest.raises(RuntimeError) as caught:
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=broken_model, data_loader=lambda path: training_data(),
        )

    assert caught.value.__cause__ is not None


def test_data_loading_failure_prevents_partial_initialization(resource_paths):
    model_dir, data_path = resource_paths

    def broken_data(path):
        raise ValueError("invalid training CSV")

    with pytest.raises(RuntimeError):
        load_resources(
            model_dir=model_dir, data_path=data_path,
            model_loader=lambda path: fake_model(), data_loader=broken_data,
        )
