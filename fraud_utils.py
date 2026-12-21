#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[11]:


import warnings

import pandas as pd
from imblearn.over_sampling import ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek
from sklearn.base import clone
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve, precision_recall_curve
import numpy as np
from sklearn.model_selection import GridSearchCV, ParameterGrid
from yellowbrick.classifier import ClassificationReport, ClassPredictionError, ROCAUC
from threadpoolctl import threadpool_limits
from inference_resources import DATA_PATH
from training_pipeline import (
    DEFAULT_SEED,
    compute_metrics,
    create_training_pipeline,
    cross_validate_training,
    grouped_cv_splits,
    grouped_train_test_split,
    prepare_training_data,
    seeded_clone,
    validate_training_pipeline,
)


def load_fraud_data(file_path):
    """
    Loads fraud data from a CSV file into a Pandas DataFrame.

    Parameters:
    - file_path (str): The path to the CSV file.

    Returns:
    - pandas.DataFrame: DataFrame containing the loaded data.
    """
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return None
    
    


def _sampling_name(sampling_technique):
    aliases = {
        "adasyn": "adasyn",
        "smote": "smote",
        "borderlinesmote": "smote",
        "borderline_smote": "smote",
        "borderline-smote": "smote",
        "smotetomek": "smotetomek",
        "smote_tomek": "smotetomek",
    }
    if not isinstance(sampling_technique, str) or sampling_technique.lower() not in aliases:
        raise ValueError("Choose 'adasyn', 'smote' (BorderlineSMOTE), or 'smotetomek'.")
    return aliases[sampling_technique.lower()]


def _require_original_rows(X, y=None):
    """Reject the resampling provenance marker used by earlier notebook helpers."""
    if any(getattr(values, "attrs", {}).get("fraudsense_resampled") for values in (X, y)):
        raise ValueError(
            "Use original, unresampled rows from split_fraud_data. "
            "Pass sampling_technique to create_pipeline instead."
        )


def split_fraud_data(df, target_column, random_state=DEFAULT_SEED):
    """Reserve a duplicate-isolated holdout shared by all sampler candidates.

    All outputs preserve original observations. Twenty percent of distinct
    feature groups are reserved, so the exact held-out row fraction can vary.
    """
    _require_original_rows(df)
    X, y, groups = prepare_training_data(df, target_column=target_column)
    result = grouped_train_test_split(
        X, y, test_size=0.2, random_state=random_state, groups=groups
    )
    for values in result:
        values.attrs["training_data_provenance"] = "unresampled"
        values.attrs.pop("sampling_technique", None)
    return result


def split_and_sample_data(df, target_column, sampling_technique, random_state=DEFAULT_SEED):
    """Return original rows in a duplicate-group-safe holdout split.

    Despite its historical name, this helper no longer resamples. Resampling
    belongs inside ``create_pipeline`` and is fitted within each CV fold. The
    strategy marker makes accidental sampler mismatches explicit for callers.
    """
    _require_original_rows(df)
    strategy = _sampling_name(sampling_technique)
    warnings.warn(
        "split_and_sample_data now returns unresampled rows. Pass sampling_technique "
        "to create_pipeline so resampling is fitted inside cross-validation.",
        DeprecationWarning,
        stacklevel=2,
    )
    result = split_fraud_data(df, target_column, random_state=random_state)
    X_train, X_test, y_train, y_test = result
    for values in (X_train, y_train):
        values.attrs["training_data_provenance"] = "unresampled"
        values.attrs["sampling_technique"] = strategy
    for values in (X_test, y_test):
        values.attrs["training_data_provenance"] = "unresampled"
    return X_train, X_test, y_train, y_test



def create_pipeline(model, sampling_technique="adasyn", random_state=DEFAULT_SEED):
    """Build a seeded scaler → sampler → model pipeline, without fitting data."""
    return create_training_pipeline(model, _sampling_name(sampling_technique), random_state=random_state)


def _check_training_pipeline(pipeline, X_train):
    validate_training_pipeline(pipeline)
    sampler = pipeline.named_steps.get("sampler")
    marker = X_train.attrs.get("sampling_technique") if isinstance(X_train, pd.DataFrame) else None
    if marker is not None:
        expected_type = {"adasyn": ADASYN, "smote": BorderlineSMOTE, "smotetomek": SMOTETomek}[_sampling_name(marker)]
        if not isinstance(sampler, expected_type):
            raise ValueError(
                "Training split sampler strategy disagrees with the pipeline. "
                "Pass the split's sampling_technique explicitly to create_pipeline."
            )


def _seeded_training_clone(pipeline, random_state):
    return seeded_clone(pipeline, random_state=random_state)




def cross_validation(pipeline, X_train, y_train, n_splits=10, random_state=DEFAULT_SEED, groups=None):
    """Evaluate cloned in-fold sampling pipelines on duplicate-safe raw folds."""
    _require_original_rows(X_train, y_train)
    _check_training_pipeline(pipeline, X_train)
    records = cross_validate_training(
        pipeline, X_train, y_train, n_splits=n_splits, random_state=random_state, groups=groups
    )
    names = {
        "Precision": "precision", "Recall": "recall", "F1 Score": "f1",
        "ROC AUC": "roc_auc", "Accuracy": "accuracy", "Average Precision": "average_precision",
        "Balanced Accuracy": "balanced_accuracy",
    }
    folds = pd.DataFrame([{label: record["metrics"][key] for label, key in names.items()} for record in records])
    metrics_df = folds.copy()
    metrics_df.loc["Mean"] = folds.mean()
    metrics_df.loc["Std"] = folds.std(ddof=1)
    metrics_df.attrs["fold_audit"] = records
    return metrics_df



def plot_confusion_matrix(pipeline, X_test, y_test):
    """
    Generates a heatmap for the confusion matrix of the given true labels and predictions.

    Parameters:
    - y_true: Array-like, true labels.
    - y_pred: Array-like, predicted labels.
    - title: Title for the confusion matrix plot.
    - xticklabels: Labels for the x-axis (default is ["Fraud", "Legit"]).
    - yticklabels: Labels for the y-axis (default is ["Fraud", "Legit"]).
    - figsize: Tuple, size of the figure (default is (8, 6)).
    - cmap: Colormap for the heatmap (default is 'Blues').
    """
    # Calculate the confusion matrix
    y_pred = pipeline.predict(X_test)
    conf_matrix = confusion_matrix(y_test, y_pred)

    # Create a heatmap of the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='RdPu', cbar=True,
                xticklabels=["Legit", " Fraud"], yticklabels=["Legit", " Fraud"])
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')
    plt.title('Confusion Matrix')
    plt.show()





def evaluate_model(pipeline, X_test, y_test):
    """
    Make predictions on the test set using the given model and evaluate its performance.

    Parameters:
    - model: The trained machine learning model.
    - X_test: Test features.
    - y_test: True labels for the test data.

    Returns:
    - classification_report_output: Classification report as a string.
    - roc_auc: ROC AUC score.
    """

    # Predictions on the test set
    y_pred = pipeline.predict(X_test)
    classification_report_output = classification_report(
        y_test, y_pred, labels=[0, 1], target_names=["Class 0", "Class 1"], zero_division=0
    )
    roc_auc_output = compute_metrics(pipeline, X_test, y_test)["roc_auc"]

    # Print the classification report and ROC AUC score
    print("Classification Report:")
    print(classification_report_output)
    print("ROC AUC Score:", round(roc_auc_output, 6) if roc_auc_output is not None else "undefined")

    return classification_report_output, roc_auc_output




def plot_roc_curve(pipeline, X_test, y_test):
    """
    Plots the ROC curve for a binary classification model.

    Parameters:
    - y_true: Array-like, true binary labels (0 or 1).
    - y_pred_proba: Array-like, predicted probabilities for the positive class.

    Returns:
    - None (displays the ROC curve plot).
    """
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    #lt.grid(True)
    plt.show()
    

def plot_precision_recall_curve(pipeline, X_test, y_test):
    """
    Plots the Precision-Recall curve for a binary classification model.

    Parameters:
    - y_true: Array-like, true binary labels (0 or 1).
    - y_pred_proba: Array-like, predicted probabilities for the positive class.

    Returns:
    - None (displays the Precision-Recall curve plot).
    """
    
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    plt.show()

def plot_precision_recall_vs_threshold(pipeline, X_test, y_test):
    """
    Plots Precision and Recall versus Threshold for a binary classification model.

    Parameters:
    - y_true: Array-like, true binary labels (0 or 1).
    - y_pred_proba: Array-like, predicted probabilities for the positive class.

    Returns:
    - None (displays the Precision and Recall versus Threshold plot).
    """
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, precision[:-1],"b--", label='Precision')
    plt.plot(thresholds, recall[:-1],"g-", label='Recall', linewidth=2)
    plt.xlabel('Threshold')
    plt.legend(loc='best')
    plt.title('Precision and Recall vs Threshold')
    plt.grid(True)
    plt.show()





def plot_precision_recall_vs_threshold_with_tradeoff(y_true, y_pred_proba):
    """
    Plots Precision and Recall versus Threshold for a binary classification model and marks the trade-off point.

    Parameters:
    - y_true: Array-like, true binary labels (0 or 1).
    - y_pred_proba: Array-like, predicted probabilities for the positive class.

    Returns:
    - None (displays the Precision and Recall versus Threshold plot with the trade-off point marked).
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall)  # Calculate F1 scores

    # Find the threshold with the highest F1 score (trade-off point)
    tradeoff_precision = precision[np.argmax(f1_scores)]
    tradeoff_recall = recall[np.argmax(f1_scores)]

    plt.figure(figsize=(8, 6))
    plt.plot(precision, recall, linewidth=2)
    plt.xlabel('Precision')
    plt.ylabel('Recall')
    plt.title('Precision vs Recall')

    # Mark the trade-off point
    plt.scatter([tradeoff_precision], [tradeoff_recall], c='red', marker='o', s=100, label='Trade-off Point')

    # Add dotted lines from both sides to the trade-off point
    plt.axvline(tradeoff_precision, color='gray', linestyle='--')
    plt.axhline(tradeoff_recall, color='gray', linestyle='--')

    plt.grid(True)
    plt.legend()
    plt.show()




def display_precision_recall_plot_with_tradeoff(y_true, y_pred_proba):
    """
    Displays the Precision vs Recall plot with the trade-off point marked.

    Parameters:
    - y_true: Array-like, true binary labels (0 or 1).
    - y_pred_proba: Array-like, predicted probabilities for the positive class.

    Returns:
    - None (displays the Precision vs Recall plot with the trade-off point).
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall)  # Calculate F1 scores

    # Find the threshold with the highest F1 score (trade-off point)
    tradeoff_precision = precision[np.argmax(f1_scores)]
    tradeoff_recall = recall[np.argmax(f1_scores)]

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision vs Recall')

    # Mark the trade-off point
    plt.scatter([tradeoff_recall], [tradeoff_precision], c='red', marker='o', s=100, label='Trade-off Point')

    plt.grid(True)
    plt.legend()
    plt.show()


def tune_and_retrain_pipeline(
    pipeline, param_grid, X_train, y_train, n_splits=5, random_state=DEFAULT_SEED, groups=None
):
    """
    Fine-tunes a pipeline using GridSearchCV and retrains it with the best parameters.

    Parameters:
    - pipeline: sklearn.pipeline.Pipeline
        The pipeline to be fine-tuned and retrained.
    - param_grid: dict
        The parameter grid for GridSearchCV.
    - X_train: pandas.DataFrame or numpy.array
        Training feature data.
    - y_train: pandas.Series or numpy.array
        Training target data.

    Returns:
    - tuple (sklearn.pipeline.Pipeline, dict)
        A tuple containing the retrained pipeline and the best parameters.
    """

    _require_original_rows(X_train, y_train)
    _check_training_pipeline(pipeline, X_train)
    splits = grouped_cv_splits(
        X_train, y_train, n_splits=n_splits, random_state=random_state, groups=groups
    )
    estimator = _seeded_training_clone(pipeline, random_state)
    grids = [param_grid] if isinstance(param_grid, dict) else param_grid
    for grid in grids:
        for name, choices in grid.items():
            if name.rsplit("__", 1)[-1] == "random_state" and any(
                isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                for value in choices
            ):
                raise ValueError("Tuning random_state values must be fixed integer seeds.")
    for parameters in ParameterGrid(param_grid):
        candidate = clone(estimator).set_params(**parameters)
        _check_training_pipeline(candidate, X_train)
        for name, value in candidate.get_params(deep=True).items():
            parameter = name.rsplit("__", 1)[-1]
            if parameter == "random_state" and (
                isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            ):
                raise ValueError("Every tuned random_state must remain a fixed integer seed.")
            if parameter == "n_jobs" and value != 1:
                raise ValueError("Tuning uses n_jobs=1 for reproducible execution.")
    grid_search = GridSearchCV(
        estimator, param_grid, cv=splits, scoring="roc_auc", n_jobs=1,
        error_score="raise", refit=True,
    )
    with threadpool_limits(limits=1):
        grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_, grid_search.best_params_



def plot_classification_report(pipeline, X_train, y_train, X_test, y_test, title="Classification Report"):
    """
    Create and display the Classification Report visualizer.

    Parameters:
    - model: Trained classifier model.
    - X_train: Training feature data.
    - y_train: Training target data.
    - X_test: Test feature data.
    - y_test: Test target data.
    - title: str, optional
        Custom title for the visualization. Default is "Classification Report".
    """
    visualizer = ClassificationReport(pipeline, support=True, title=title, fmt='2f')
    visualizer.fit(X_train, y_train)
    visualizer.score(X_test, y_test)
    
    visualizer.poof()

def plot_class_prediction_error(pipeline, X_train, y_train, X_test, y_test, title="Class Prediction Error"):
    """
    Create and display the Class Prediction Error visualizer.

    Parameters:
    - model: Trained classifier model.
    - X_train: Training feature data.
    - y_train: Training target data.
    - X_test: Test feature data.
    - y_test: Test target data.
    - title: str, optional
        Custom title for the visualization. Default is "Class Prediction Error".
    """
    visualizer = ClassPredictionError(pipeline)
    visualizer.fit(X_train, y_train)
    visualizer.score(X_test, y_test)
    visualizer.poof()

def plot_roc_auc(pipeline, X_train, y_train, X_test, y_test):
    """
    Create and display the ROCAUC visualizer.

    Parameters:
    - model: Trained classifier model.
    - X_train: Training feature data.
    - y_train: Training target data.
    - X_test: Test feature data.
    - y_test: Test target data.
    - title: str, optional
        Custom title for the visualization. Default is "ROC-AUC Curve".
    """
    visualizer = ROCAUC(pipeline)
    visualizer.fit(X_train, y_train)
    visualizer.score(X_test, y_test)
    visualizer.poof()


def get_data(data_path=DATA_PATH):
    """Supply original grouped-training rows as serving explanation references.

    The three pairs retain the historical loader interface. No sampler/model is
    fitted at service startup, and the held-out feature groups are excluded.
    """
    X, y, groups = prepare_training_data(pd.read_csv(data_path))
    X_train, _, y_train, _ = grouped_train_test_split(
        X, y, test_size=0.2, random_state=DEFAULT_SEED, groups=groups
    )
    return tuple(value.copy(deep=True) for _ in range(3) for value in (X_train, y_train))






