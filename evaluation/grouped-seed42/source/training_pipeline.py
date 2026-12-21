"""Reproducible, duplicate-isolated training and evaluation primitives.

Splits stratify exact feature-vector groups, not individual rows. Duplicate
observations retain their multiplicity within a partition, but can never occur
on opposite sides of a holdout or cross-validation split. ``test_size`` is the
fraction of unique groups, so the resulting row fraction may differ slightly.
"""

from numbers import Integral, Real
import warnings

from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE
from imblearn.pipeline import Pipeline
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from transaction_features import MODEL_FEATURES


DEFAULT_SEED = 42
MODEL_SPECS = {
    "Random Forest": {
        "sampling_technique": "adasyn",
        "artifact_filename": "rfc_adasyn_pipeline.pkl",
    },
    "Gradient Boost": {
        "sampling_technique": "smote",
        "artifact_filename": "gbc_smote_pipeline.pkl",
    },
    "Neural Network": {
        "sampling_technique": "smotetomek",
        "artifact_filename": "mlp_smotetomek_pipeline.pkl",
    },
}


def _seed(random_state):
    if isinstance(random_state, bool) or not isinstance(random_state, Integral):
        raise ValueError("random_state must be an explicit integer seed.")
    value = int(random_state)
    if not 0 <= value < 2**32:
        raise ValueError("random_state must be between 0 and 2**32 - 1.")
    return value


def seeded_clone(estimator, random_state=DEFAULT_SEED):
    """Clone an estimator and seed every configurable nested random generator."""
    seed = _seed(random_state)
    result = clone(estimator)
    updates = {}
    for name in result.get_params(deep=True):
        if name.split("__")[-1] == "random_state":
            updates[name] = seed
        elif name.split("__")[-1] == "n_jobs":
            updates[name] = 1
    return result.set_params(**updates)


def build_model(model_name, random_state=DEFAULT_SEED):
    """Construct the three baseline architectures with explicit deterministic seeds."""
    seed = _seed(random_state)
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    if model_name == "Gradient Boost":
        return GradientBoostingClassifier(n_estimators=100, random_state=seed)
    if model_name == "Neural Network":
        return MLPClassifier(
            hidden_layer_sizes=(100,), max_iter=1000, random_state=seed
        )
    raise ValueError(f"Unknown model name: {model_name!r}")


def _sampler(sampling_technique, random_state):
    if not isinstance(sampling_technique, str):
        raise ValueError("sampling_technique must name a supported sampler.")
    name = sampling_technique.lower()
    if name == "adasyn":
        return ADASYN(sampling_strategy="minority", random_state=random_state)
    if name in ("smote", "borderline_smote", "borderlinesmote"):
        return BorderlineSMOTE(random_state=random_state)
    if name in ("smotetomek", "smote_tomek"):
        return SMOTETomek(random_state=random_state)
    raise ValueError("Choose adasyn, smote (BorderlineSMOTE), or smotetomek.")


def create_training_pipeline(model, sampling_technique, random_state=DEFAULT_SEED):
    """Fit scaling and resampling inside each training fold, never on validation data."""
    seed = _seed(random_state)
    return seeded_clone(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("sampler", _sampler(sampling_technique, seed)),
                ("model", seeded_clone(model, seed)),
            ]
        ),
        seed,
    )


def _reject_presampled(value):
    attrs = getattr(value, "attrs", {})
    if attrs.get("resampled") or attrs.get("sampling_applied"):
        raise ValueError(
            "Pass original, unresampled rows; resampling belongs inside each fold."
        )
    provenance = attrs.get("training_data_provenance")
    if provenance not in (None, "original", "unresampled"):
        raise ValueError(
            "Cross-validation requires original, unresampled training data."
        )


def _validate_xy(X, y, *, require_both_classes=True):
    _reject_presampled(X)
    _reject_presampled(y)
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("Training features must be a nonempty DataFrame.")
    if tuple(X.columns) != MODEL_FEATURES:
        raise ValueError(
            "Training columns must match the fitted eight-feature schema and order."
        )
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise ValueError("Training features must be numeric.")
    try:
        values = X.to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Training features must be finite numbers.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Training features must be finite numbers.")
    if isinstance(y, pd.Series):
        if not X.index.equals(y.index):
            raise ValueError(
                "Feature and label indices must align in the same row order."
            )
        labels = y.copy()
    else:
        values = np.asarray(y)
        if values.ndim != 1:
            raise ValueError("Training labels must be one-dimensional.")
        labels = pd.Series(values, index=X.index, name="isFraud")
    if len(X) != len(labels) or labels.isna().any():
        raise ValueError(
            "Features and nonmissing labels must have matching row counts."
        )
    unique = set(labels.unique().tolist())
    if not unique.issubset({0, 1}) or (require_both_classes and unique != {0, 1}):
        raise ValueError("Training labels must contain binary classes 0 and 1.")
    return labels.astype(int)


def feature_groups(X):
    """Return exact-vector equality groups independently of row-index labels."""
    if not isinstance(X, pd.DataFrame) or tuple(X.columns) != MODEL_FEATURES:
        raise ValueError("Grouping requires the ordered training feature schema.")
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(X), sort=False)
    return pd.Series(codes, index=X.index, name="feature_group", dtype=np.int64)


def _groups_and_labels(X, y, groups=None):
    labels = _validate_xy(X, y)
    exact = feature_groups(X)
    if groups is None:
        group_ids = exact
    else:
        if isinstance(groups, pd.Series) and not X.index.equals(groups.index):
            raise ValueError("Group indices must align with feature row order.")
        values = np.asarray(groups)
        if values.ndim != 1 or len(values) != len(X) or pd.isna(values).any():
            raise ValueError("Every row requires a nonmissing group identifier.")
        codes, _ = pd.factorize(values, sort=False)
        group_ids = pd.Series(
            codes, index=X.index, name="feature_group", dtype=np.int64
        )
        membership = pd.DataFrame(
            {"exact": exact.to_numpy(), "supplied": group_ids.to_numpy()}
        )
        if membership.groupby("exact", sort=False)["supplied"].nunique().gt(1).any():
            raise ValueError("Identical feature rows must belong to the same group.")
    grouped = pd.DataFrame({"group": group_ids.to_numpy(), "label": labels.to_numpy()})
    if grouped.groupby("group", sort=False)["label"].nunique().gt(1).any():
        raise ValueError(
            "Identical or supplied feature groups have conflicting fraud labels."
        )
    group_labels = grouped.groupby("group", sort=False)["label"].first()
    return labels, group_ids, group_labels


def prepare_training_data(df, target_column="isFraud"):
    """Validate the engineered dataset and attach exact-feature duplicate groups."""
    if not isinstance(target_column, str) or target_column in MODEL_FEATURES:
        raise ValueError("The target column must be distinct from the model features.")
    if not isinstance(df, pd.DataFrame) or not df.columns.is_unique:
        raise ValueError("Training data must be a DataFrame with unique column names.")
    if set(df.columns) != {*MODEL_FEATURES, target_column}:
        raise ValueError(
            "Dataset columns must contain the eight model features and target only."
        )
    _reject_presampled(df)
    X = df.loc[:, list(MODEL_FEATURES)].copy()
    labels, groups, _ = _groups_and_labels(X, df[target_column])
    return X, labels, groups


def grouped_train_test_split(
    X, y, test_size=0.2, random_state=DEFAULT_SEED, groups=None
):
    """Stratify unique groups then expand to original rows without dropping repeats."""
    seed = _seed(random_state)
    if (
        isinstance(test_size, bool)
        or not isinstance(test_size, Real)
        or not 0 < test_size < 1
    ):
        raise ValueError("test_size must be a fraction strictly between zero and one.")
    labels, group_ids, group_labels = _groups_and_labels(X, y, groups)
    train_groups, test_groups = train_test_split(
        group_labels.index.to_numpy(),
        test_size=float(test_size),
        random_state=seed,
        stratify=group_labels.to_numpy(),
        shuffle=True,
    )
    train_positions = np.flatnonzero(group_ids.isin(train_groups).to_numpy())
    test_positions = np.flatnonzero(group_ids.isin(test_groups).to_numpy())
    return (
        X.iloc[train_positions].copy(),
        X.iloc[test_positions].copy(),
        labels.iloc[train_positions].copy(),
        labels.iloc[test_positions].copy(),
    )


def grouped_cv_splits(X, y, n_splits=5, random_state=DEFAULT_SEED, groups=None):
    """Return positional folds with every repeated feature vector kept together."""
    seed = _seed(random_state)
    if isinstance(n_splits, bool) or not isinstance(n_splits, Integral) or n_splits < 2:
        raise ValueError("n_splits must be an integer of at least two.")
    labels, group_ids, group_labels = _groups_and_labels(X, y, groups)
    del labels
    if group_labels.value_counts().min() < n_splits:
        raise ValueError("Each class needs at least n_splits distinct feature groups.")
    splitter = StratifiedKFold(n_splits=int(n_splits), shuffle=True, random_state=seed)
    unique_groups = group_labels.index.to_numpy()
    result = []
    for train, validation in splitter.split(unique_groups, group_labels.to_numpy()):
        result.append(
            (
                np.flatnonzero(group_ids.isin(unique_groups[train]).to_numpy()),
                np.flatnonzero(group_ids.isin(unique_groups[validation]).to_numpy()),
            )
        )
    return result


def compute_metrics(estimator, X, y):
    """Evaluate fraud-class predictions and probabilities on untouched rows."""
    labels = _validate_xy(X, y)
    predictions = np.asarray(estimator.predict(X))
    if predictions.shape != (len(X),) or not set(np.unique(predictions)).issubset(
        {0, 1}
    ):
        raise ValueError("The classifier must predict one binary label per row.")
    classes = np.asarray(estimator.classes_)
    matches = np.flatnonzero(classes == 1)
    probabilities = np.asarray(estimator.predict_proba(X), dtype=float)
    if classes.ndim != 1 or len(classes) != 2 or len(matches) != 1:
        raise ValueError(
            "The classifier must expose binary classes including fraud label 1."
        )
    if probabilities.shape != (len(X), 2) or not np.isfinite(probabilities).all():
        raise ValueError(
            "The classifier must produce finite probabilities for each class."
        )
    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1)
    ):
        raise ValueError("Classifier probabilities must be in [0, 1] and sum to one.")
    fraud_probability = probabilities[:, int(matches[0])]
    return {
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, fraud_probability)),
        "average_precision": float(average_precision_score(labels, fraud_probability)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
    }


def validate_training_pipeline(pipeline):
    """Require an imbalanced-learn fit-only sampler between scaler and classifier."""
    if not isinstance(pipeline, Pipeline):
        raise ValueError(
            "Training requires an imbalanced-learn pipeline with in-fold resampling."
        )
    names = [name for name, _ in pipeline.steps]
    if names != ["scaler", "sampler", "model"]:
        raise ValueError("Training steps must be scaler, sampler, then model.")
    if not callable(getattr(pipeline.named_steps["sampler"], "fit_resample", None)):
        raise ValueError("The sampler must implement fit_resample inside the pipeline.")


def cross_validate_training(
    pipeline,
    X,
    y,
    n_splits=5,
    random_state=DEFAULT_SEED,
    groups=None,
    *,
    progress_callback=None,
):
    """Fit a fresh seeded pipeline per fold and report group isolation evidence."""
    seed = _seed(random_state)
    validate_training_pipeline(pipeline)
    labels, group_ids, _ = _groups_and_labels(X, y, groups)
    exact = feature_groups(X)
    folds = grouped_cv_splits(
        X, labels, n_splits=n_splits, random_state=seed, groups=group_ids
    )
    records = []
    for fold, (train, validation) in enumerate(folds, start=1):
        fitted = seeded_clone(pipeline, seed)
        with (
            warnings.catch_warnings(record=True) as caught,
            threadpool_limits(limits=1),
        ):
            warnings.simplefilter("always")
            fitted.fit(X.iloc[train], labels.iloc[train])
            metrics = compute_metrics(
                fitted, X.iloc[validation], labels.iloc[validation]
            )
        record = {
            "fold": fold,
            "metrics": metrics,
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "train_groups": int(group_ids.iloc[train].nunique()),
            "validation_groups": int(group_ids.iloc[validation].nunique()),
            "group_overlap": int(
                len(set(group_ids.iloc[train]) & set(group_ids.iloc[validation]))
            ),
            "duplicate_feature_overlap": int(
                len(set(exact.iloc[train]) & set(exact.iloc[validation]))
            ),
            "warnings": [
                {"category": type(note.message).__name__, "message": str(note.message)}
                for note in caught
            ],
        }
        if record["group_overlap"] or record["duplicate_feature_overlap"]:
            raise RuntimeError(
                "Duplicate groups leaked across a cross-validation fold."
            )
        records.append(record)
        if progress_callback is not None:
            progress_callback(record)
    return records
