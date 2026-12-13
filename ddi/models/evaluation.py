"""
evaluation.py

Measures how well a model performs on a table of data, and how much worse
(or better) it performs in a monitoring window than on the reference holdout.

Main (primary) metric per task type - used by DDI dimension D4:
    classification  ROC-AUC  (how well the model ranks risky cases above safe ones;
                              0.5 = guessing, 1.0 = perfect; NOT affected by how
                              many positive cases there are, unlike F1)
    regression      RMSE     (root mean squared error, in target units;
                              lower is better)

Extra metrics are also stored so the report can show them:
    classification  F1 score, accuracy
    regression      MAE (mean absolute error), R-squared
"""

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)

PRIMARY_METRIC_BY_TASK = {
    "classification": "roc_auc",
    "regression": "rmse",
}

HIGHER_IS_BETTER_BY_METRIC = {
    "roc_auc": True,
    "f1": True,
    "accuracy": True,
    "rmse": False,
    "mae": False,
    "r2": True,
}

CLASSIFICATION_DECISION_THRESHOLD = 0.5


def calculate_classification_metrics(true_labels, positive_class_probabilities):
    """Return ROC-AUC, F1 and accuracy for one table of classification predictions."""
    true_labels = np.asarray(true_labels)
    positive_class_probabilities = np.asarray(positive_class_probabilities)
    predicted_labels = (positive_class_probabilities >= CLASSIFICATION_DECISION_THRESHOLD).astype(int)

    # ROC-AUC is only defined when both classes (0 and 1) are present
    number_of_classes_present = len(np.unique(true_labels))
    if number_of_classes_present < 2:
        roc_auc_value = float("nan")
    else:
        roc_auc_value = roc_auc_score(true_labels, positive_class_probabilities)

    metrics = {
        "roc_auc": float(roc_auc_value),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
    }
    return metrics


def calculate_regression_metrics(true_values, predicted_values):
    """Return RMSE, MAE and R-squared for one table of regression predictions."""
    true_values = np.asarray(true_values, dtype=float)
    predicted_values = np.asarray(predicted_values, dtype=float)

    mean_squared_error_value = mean_squared_error(true_values, predicted_values)
    metrics = {
        "rmse": float(math.sqrt(mean_squared_error_value)),
        "mae": float(mean_absolute_error(true_values, predicted_values)),
        "r2": float(r2_score(true_values, predicted_values)),
    }
    return metrics


def calculate_metrics(task_type, true_target_values, prediction_outputs):
    """
    Calculate all metrics for one table.
    prediction_outputs is the dictionary returned by trainer.get_prediction_outputs().
    """
    if task_type == "classification":
        return calculate_classification_metrics(true_target_values,
                                                prediction_outputs["positive_class_probabilities"])
    return calculate_regression_metrics(true_target_values, prediction_outputs["predicted_values"])


def calculate_relative_performance_drop(reference_score, window_score, metric_name):
    """
    How much worse the model is in the window than on the reference holdout,
    as a share of the reference score.

        positive value  -> performance got WORSE   (e.g. 0.20 = 20% worse)
        zero            -> no change
        negative value  -> performance got better

    Works the same way whether a higher or a lower metric value is better.
    """
    if reference_score is None or window_score is None:
        return float("nan")
    if math.isnan(reference_score) or math.isnan(window_score):
        return float("nan")
    if reference_score == 0:
        return float("nan")

    if HIGHER_IS_BETTER_BY_METRIC[metric_name]:
        drop = (reference_score - window_score) / abs(reference_score)
    else:
        drop = (window_score - reference_score) / abs(reference_score)
    return float(drop)


def is_true_decay(relative_drop, configuration):
    """True when the performance drop is at least the threshold set in the config (10%)."""
    if relative_drop is None or math.isnan(relative_drop):
        return False
    threshold = configuration["true_decay_performance_drop"]
    return relative_drop >= threshold
