"""
d3_feature_target.py

D3 - Feature-target relationship change: has the link between the inputs and
the target itself changed? (This is the data's point of view - no model needed.)

Needs:  the true labels of the window (no model).

Method: mutual information
    Mutual information (MI) measures how much knowing a feature tells you about
    the target. 0 = the feature says nothing about the target; larger = more.
    Unlike correlation it also catches curved (non-linear) relationships.

    MI is calculated for every feature on the normal data and on the window.

Main raw score:  relative change in mutual information
        sum over features of |MI in window - MI in reference|  /  sum of MI in reference
    0 = every feature tells us exactly as much about the target as before
    1 = the total amount of change equals all the information there was originally

Difference from D2: D2 asks "does the MODEL still use the features the same way?",
D3 asks "does the DATA still link features and target the same way?".
"""

import numpy as np
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from ddi.dimensions.common import (
    MAXIMUM_ROWS_FOR_SLOW_METHODS,
    TARGET_COLUMN_NAME,
    create_dimension_result,
    create_unavailable_result,
    has_both_classes,
    sort_contributors,
    take_row_sample,
)

DIMENSION_NAME = "D3_feature_target"


def calculate_mutual_information(data_table, feature_names, task_type, fill_values, seed):
    """Mutual information between every feature and the target."""
    # Remove exact duplicate rows first. The mutual-information estimator looks at the
    # distance to the nearest rows; an exact duplicate sits at distance zero and makes
    # the estimate far too large. (Real windows almost never contain exact duplicates,
    # but the resampled "no-change" windows used for calibration do.)
    unique_table = data_table.drop_duplicates()
    sampled_table = take_row_sample(unique_table, MAXIMUM_ROWS_FOR_SLOW_METHODS, seed)
    features = sampled_table[feature_names].copy()

    # Mutual information cannot handle missing values: fill them with the normal median
    for feature_name in feature_names:
        features[feature_name] = features[feature_name].fillna(fill_values[feature_name])

    target = sampled_table[TARGET_COLUMN_NAME].to_numpy()

    if task_type == "classification":
        information_values = mutual_info_classif(features, target, random_state=seed)
    else:
        information_values = mutual_info_regression(features, target, random_state=seed)

    information_by_feature = {}
    position = 0
    for feature_name in feature_names:
        information_by_feature[feature_name] = float(information_values[position])
        position = position + 1
    return information_by_feature


def prepare_d3_reference(holdout_table, feature_names, task_type, seed):
    """Mutual information on the normal data (calculated once)."""
    fill_values = {}
    for feature_name in feature_names:
        fill_values[feature_name] = float(holdout_table[feature_name].median())

    reference_information = calculate_mutual_information(holdout_table, feature_names,
                                                         task_type, fill_values, seed)
    return {"fill_values": fill_values, "reference_information": reference_information}


def measure_d3_feature_target(d3_reference, window_table, feature_names, task_type,
                              labels_available, seed):
    """Compare how much each feature tells us about the target, normal vs window."""
    if not labels_available:
        return create_unavailable_result(DIMENSION_NAME, "True labels for this window are not available yet.")

    if task_type == "classification":
        if not has_both_classes(window_table[TARGET_COLUMN_NAME]):
            return create_unavailable_result(DIMENSION_NAME, "The window contains only one class.")

    window_information = calculate_mutual_information(window_table, feature_names, task_type,
                                                      d3_reference["fill_values"], seed)
    reference_information = d3_reference["reference_information"]

    total_reference_information = 0.0
    total_absolute_change = 0.0
    change_by_feature = {}
    per_feature_results = {}

    for feature_name in feature_names:
        reference_value = reference_information[feature_name]
        window_value = window_information[feature_name]
        change = window_value - reference_value

        total_reference_information = total_reference_information + reference_value
        total_absolute_change = total_absolute_change + abs(change)
        change_by_feature[feature_name] = abs(change)

        per_feature_results[feature_name] = {
            "reference_mutual_information": reference_value,
            "window_mutual_information": window_value,
            "change": change,
        }

    if total_reference_information > 0:
        relative_change = total_absolute_change / total_reference_information
    else:
        relative_change = float("nan")

    details = {
        "relative_information_change": relative_change,
        "total_reference_information": total_reference_information,
        "total_window_information": float(np.sum(list(window_information.values()))),
        "per_feature": per_feature_results,
    }
    top_contributors = sort_contributors(change_by_feature)
    return create_dimension_result(DIMENSION_NAME, relative_change, details, top_contributors)
