"""
d2_feature_relevance.py

D2 - Feature relevance change: does the model still rely on the same features?

Needs:  the trained model AND the true labels of the window.

Method: permutation importance
    For one feature at a time, the values in that column are randomly shuffled,
    which breaks its link with the target. If the model's score falls a lot,
    the model really relies on that feature. If the score barely changes,
    the feature is unimportant (for this data).

    We calculate this on the normal data and on the window, turn both into
    "importance shares" that add up to 1, and compare the two patterns.

Main raw score:  total variation distance between the two importance patterns
    0 = the model relies on the features in exactly the same way
    1 = a completely different pattern

Why this matters: after concept drift, a feature the model depends on can
stop being useful - D2 shows that even when the input values look normal.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from ddi.dimensions.common import (
    MAXIMUM_ROWS_FOR_SLOW_METHODS,
    TARGET_COLUMN_NAME,
    create_dimension_result,
    create_unavailable_result,
    has_both_classes,
    sort_contributors,
    take_row_sample,
    total_variation_distance,
    turn_values_into_shares,
)

DIMENSION_NAME = "D2_feature_relevance"
NUMBER_OF_SHUFFLES_PER_FEATURE = 3

SCORING_RULE_BY_TASK = {
    "classification": "roc_auc",
    "regression": "neg_root_mean_squared_error",
}


def calculate_importance_shares(model_bundle, data_table, seed):
    """Permutation importance of every feature, turned into shares that add up to 1."""
    sampled_table = take_row_sample(data_table, MAXIMUM_ROWS_FOR_SLOW_METHODS, seed)
    features = sampled_table[model_bundle["feature_names"]]
    target = sampled_table[TARGET_COLUMN_NAME]

    importance_result = permutation_importance(
        model_bundle["pipeline"],
        features,
        target,
        scoring=SCORING_RULE_BY_TASK[model_bundle["task_type"]],
        n_repeats=NUMBER_OF_SHUFFLES_PER_FEATURE,
        random_state=seed,
        n_jobs=1,
    )

    raw_importance_by_feature = {}
    position = 0
    for feature_name in model_bundle["feature_names"]:
        raw_importance_by_feature[feature_name] = float(importance_result.importances_mean[position])
        position = position + 1

    importance_shares = turn_values_into_shares(raw_importance_by_feature)
    return importance_shares, raw_importance_by_feature


def prepare_d2_reference(model_bundle, holdout_table, seed):
    """Importance pattern on the normal data (calculated once)."""
    reference_shares, reference_raw = calculate_importance_shares(model_bundle, holdout_table, seed)
    return {"reference_shares": reference_shares, "reference_raw_importance": reference_raw}


def measure_d2_feature_relevance(d2_reference, model_bundle, window_table, labels_available, seed):
    """Compare the importance pattern in the window with the normal pattern."""
    if not labels_available:
        return create_unavailable_result(DIMENSION_NAME, "True labels for this window are not available yet.")

    if model_bundle["task_type"] == "classification":
        if not has_both_classes(window_table[TARGET_COLUMN_NAME]):
            return create_unavailable_result(DIMENSION_NAME, "The window contains only one class.")

    window_shares, window_raw = calculate_importance_shares(model_bundle, window_table, seed)
    reference_shares = d2_reference["reference_shares"]

    relevance_shift = total_variation_distance(reference_shares, window_shares)

    # Spearman rank correlation: do the features keep the same ORDER of importance?
    reference_list = []
    window_list = []
    for feature_name in model_bundle["feature_names"]:
        reference_list.append(reference_shares[feature_name])
        window_list.append(window_shares[feature_name])
    if np.std(reference_list) > 0 and np.std(window_list) > 0:
        rank_correlation = float(spearmanr(reference_list, window_list).statistic)
    else:
        rank_correlation = float("nan")

    change_by_feature = {}
    per_feature_results = {}
    for feature_name in model_bundle["feature_names"]:
        change = window_shares[feature_name] - reference_shares[feature_name]
        change_by_feature[feature_name] = abs(change)
        per_feature_results[feature_name] = {
            "reference_share": reference_shares[feature_name],
            "window_share": window_shares[feature_name],
            "share_change": change,
        }

    window_total_importance = 0.0
    for raw_value in window_raw.values():
        window_total_importance = window_total_importance + max(0.0, raw_value)

    details = {
        "importance_pattern_shift": relevance_shift,
        "rank_correlation_with_reference": rank_correlation,
        "model_still_uses_features": window_total_importance > 0,
        "per_feature": per_feature_results,
    }
    top_contributors = sort_contributors(change_by_feature)
    return create_dimension_result(DIMENSION_NAME, relevance_shift, details, top_contributors)
