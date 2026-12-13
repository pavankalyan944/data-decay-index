"""
common.py

Shared building blocks for the five DDI dimensions (D1 to D5).

Every dimension returns its result in the SAME shape (a "dimension result"):

    {
        "dimension_name":     e.g. "D1_distribution"
        "is_available":       True / False
        "unavailable_reason": why it could not be measured (empty if available)
        "raw_score":          the main measurement; higher = more decay.
                              It is NOT yet on the 0-100 scale - that happens
                              in Section 4 (scoring).
        "details":            extra measurements shown in the app and report
        "top_contributors":   features that caused most of the change, largest first
    }

Using one shape for all five makes the scoring engine and the app much simpler.
"""

import math

import numpy as np

DIMENSION_NAMES = [
    "D1_distribution",
    "D2_feature_relevance",
    "D3_feature_target",
    "D4_performance",
    "D5_uncertainty",
]

DIMENSION_DISPLAY_NAMES = {
    "D1_distribution": "D1 Distribution change",
    "D2_feature_relevance": "D2 Feature relevance change",
    "D3_feature_target": "D3 Feature-target relationship change",
    "D4_performance": "D4 Predictive performance degradation",
    "D5_uncertainty": "D5 Prediction uncertainty change",
}

# Below this many rows a window is too small to measure anything reliably
MINIMUM_ROWS_FOR_MEASUREMENT = 30

# Below this many rows results are shown, but with a warning
SMALL_SAMPLE_WARNING_ROWS = 200

# Slow methods (permutation importance, mutual information) use at most this
# many randomly chosen rows, so large windows stay fast
MAXIMUM_ROWS_FOR_SLOW_METHODS = 2000

TARGET_COLUMN_NAME = "target"


def create_dimension_result(dimension_name, raw_score, details, top_contributors):
    """Build a result for a dimension that WAS measured."""
    result = {
        "dimension_name": dimension_name,
        "is_available": True,
        "unavailable_reason": "",
        "raw_score": float(raw_score),
        "details": details,
        "top_contributors": top_contributors,
    }
    return result


def create_unavailable_result(dimension_name, reason):
    """Build a result for a dimension that could NOT be measured. Never scored as zero."""
    result = {
        "dimension_name": dimension_name,
        "is_available": False,
        "unavailable_reason": reason,
        "raw_score": float("nan"),
        "details": {},
        "top_contributors": [],
    }
    return result


def take_row_sample(data_table, maximum_rows, seed):
    """Return at most maximum_rows randomly chosen rows (the same rows for the same seed)."""
    if len(data_table) <= maximum_rows:
        return data_table
    sampled_table = data_table.sample(n=maximum_rows, random_state=seed)
    return sampled_table


def sort_contributors(value_by_feature, number_to_keep=3):
    """
    Turn {"feature_a": 0.4, "feature_b": 1.2} into a list sorted from largest to smallest:
        [{"feature": "feature_b", "value": 1.2}, {"feature": "feature_a", "value": 0.4}]
    """
    pairs = []
    for feature_name, value in value_by_feature.items():
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        pairs.append({"feature": feature_name, "value": float(value)})

    pairs.sort(key=get_contributor_value, reverse=True)
    return pairs[:number_to_keep]


def get_contributor_value(contributor):
    """Used for sorting: returns the number stored in one contributor entry."""
    return contributor["value"]


def total_variation_distance(first_shares, second_shares):
    """
    How different two sets of shares are (each set adds up to 1).
        0 = exactly the same pattern, 1 = completely different.
    Calculated as half of the sum of absolute differences.
    """
    total_difference = 0.0
    for feature_name in first_shares:
        total_difference = total_difference + abs(first_shares[feature_name] - second_shares[feature_name])
    return 0.5 * total_difference


def turn_values_into_shares(value_by_feature):
    """
    Turn raw values into shares that add up to 1 (negative values count as 0).
    If every value is 0, every share is 0.
    """
    positive_values = {}
    total = 0.0
    for feature_name, value in value_by_feature.items():
        positive_value = max(0.0, float(value))
        positive_values[feature_name] = positive_value
        total = total + positive_value

    shares = {}
    for feature_name, positive_value in positive_values.items():
        if total > 0:
            shares[feature_name] = positive_value / total
        else:
            shares[feature_name] = 0.0
    return shares


def has_both_classes(target_values):
    """True when a classification target contains both 0s and 1s."""
    return len(np.unique(np.asarray(target_values))) >= 2
