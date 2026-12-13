"""
d4_performance.py

D4 - Predictive performance degradation: is the model actually making worse predictions?

Needs:  the trained model AND the true labels of the window.

Method: the model's primary metric on the window is compared with its score on the
normal data (reference holdout):
    classification -> ROC-AUC (higher is better)
    regression     -> RMSE    (lower is better)

Main raw score:  relative performance drop
    0.00 = same performance as on normal data
    0.20 = 20% worse
    negative = better than normal

This is the most direct evidence of decay, but in real life it usually arrives LATE,
because true labels (e.g. whether a customer really defaulted) take weeks or months.
That is why DDI also uses the label-free dimensions D1 and D5.
"""

from ddi.dimensions.common import (
    TARGET_COLUMN_NAME,
    create_dimension_result,
    create_unavailable_result,
    has_both_classes,
)
from ddi.models.evaluation import (
    PRIMARY_METRIC_BY_TASK,
    calculate_metrics,
    calculate_relative_performance_drop,
)

DIMENSION_NAME = "D4_performance"


def prepare_d4_reference(task_type, holdout_table, holdout_prediction_outputs):
    """The model's metrics on the normal data (calculated once)."""
    reference_metrics = calculate_metrics(task_type, holdout_table[TARGET_COLUMN_NAME],
                                          holdout_prediction_outputs)
    return {"reference_metrics": reference_metrics}


def measure_d4_performance(d4_reference, task_type, window_table, window_prediction_outputs,
                           labels_available):
    """Compare the model's performance in the window with its normal performance."""
    if not labels_available:
        return create_unavailable_result(DIMENSION_NAME, "True labels for this window are not available yet.")

    if task_type == "classification":
        if not has_both_classes(window_table[TARGET_COLUMN_NAME]):
            return create_unavailable_result(DIMENSION_NAME, "The window contains only one class.")

    primary_metric = PRIMARY_METRIC_BY_TASK[task_type]
    reference_metrics = d4_reference["reference_metrics"]
    window_metrics = calculate_metrics(task_type, window_table[TARGET_COLUMN_NAME],
                                       window_prediction_outputs)

    relative_drop = calculate_relative_performance_drop(reference_metrics[primary_metric],
                                                        window_metrics[primary_metric],
                                                        primary_metric)

    per_metric_results = {}
    for metric_name in window_metrics:
        per_metric_results[metric_name] = {
            "reference": reference_metrics[metric_name],
            "window": window_metrics[metric_name],
            "relative_drop": calculate_relative_performance_drop(reference_metrics[metric_name],
                                                                 window_metrics[metric_name],
                                                                 metric_name),
        }

    details = {
        "primary_metric": primary_metric,
        "reference_score": reference_metrics[primary_metric],
        "window_score": window_metrics[primary_metric],
        "relative_performance_drop": relative_drop,
        "per_metric": per_metric_results,
    }
    # Performance is about the whole model, so there are no feature-level contributors
    return create_dimension_result(DIMENSION_NAME, relative_drop, details, [])
