"""Resolve and validate the fitted models and their explanation reference data."""

from pathlib import Path

import numpy as np

from transaction_features import MODEL_FEATURES, RequestValidationError


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DATA_PATH = BASE_DIR / "data" / "fraud_data.csv"
MODEL_FILES = {
    "Random Forest": "rfc_adasyn_pipeline.pkl",
    "Gradient Boost": "gbc_smote_pipeline.pkl",
    "Neural Network": "mlp_smotetomek_pipeline.pkl",
}


def validate_pipeline_input(pipeline, frame, model_name):
    """Reject numerical overflow after fitted preprocessing, before prediction.

    Tree estimators convert their input to float32. A finite raw feature can
    still overflow that representation after the pipeline's fitted scaling.
    """
    scaler = getattr(pipeline, "named_steps", {}).get("scaler")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = scaler.transform(frame) if scaler is not None else frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RequestValidationError({"features": "Values overflow the fitted model's preprocessing."})
    if model_name in ("Random Forest", "Gradient Boost"):
        if (np.abs(values) > np.finfo(np.float32).max).any():
            raise RequestValidationError({"features": "Values exceed the fitted model's numeric range."})


def load_resources(
    model_loader=None,
    data_loader=None,
    *,
    model_dir=MODEL_DIR,
    data_path=DATA_PATH,
):
    """Load all inference resources once, failing startup on missing/incompatible data.

    Loader injection permits testing resource handling without deserializing models
    or rebuilding the resampled explanation backgrounds.
    """
    model_dir = Path(model_dir).resolve()
    data_path = Path(data_path).resolve()
    model_paths = {name: model_dir / filename for name, filename in MODEL_FILES.items()}
    missing = [path for path in [*model_paths.values(), data_path] if not path.is_file()]
    if missing:
        raise RuntimeError(
            "Missing inference resources: " + ", ".join(str(path) for path in missing)
        )

    if model_loader is None:
        import joblib

        model_loader = joblib.load
    if data_loader is None:
        from fraud_utils import get_data

        data_loader = get_data

    try:
        models = {name: model_loader(path) for name, path in model_paths.items()}
        for name, model in models.items():
            names = getattr(model, "feature_names_in_", None)
            if names is None or tuple(names) != MODEL_FEATURES:
                raise ValueError(f"{name} model does not match the expected feature schema")

        training_data = data_loader(data_path)
        if len(training_data) != 6:
            raise ValueError("The data loader must return three feature/label pairs")
        resources = {}
        for index, (name, model) in enumerate(models.items()):
            features, labels = training_data[2 * index : 2 * index + 2]
            if tuple(features.columns) != MODEL_FEATURES:
                raise ValueError(f"{name} reference data does not match the expected feature schema")
            if len(features) == 0 or len(features) != len(labels):
                raise ValueError(f"{name} reference features and labels must be nonempty and aligned")
            resources[name] = (model, features, labels)
        return resources
    except Exception as exc:
        raise RuntimeError(f"Failed to load inference resources: {exc}") from exc
