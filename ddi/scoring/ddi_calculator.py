"""
ddi_calculator.py

Combines the five dimension scores into the composite Data Decay Index (DDI).

    1. Every available dimension's raw score is converted to 0-100 (normalisation.py).
    2. Only AVAILABLE dimensions are combined. Their weights are re-scaled so they
       add up to 1 again:

            DDI = sum over available dimensions of ( w_i / sum of available w ) x S_i

       Example: without labels only D1 and D5 are available. With equal weights
       (0.2 each) they each get 0.2 / 0.4 = 0.5, so DDI = average of D1 and D5.
       An unavailable dimension is NEVER treated as a score of 0.

    3. Evidence coverage = share of the total weight that could be measured
       (5 of 5 dimensions = 100%, only D1 and D5 = 40%).

    4. DDI level:  below 25 = STABLE,  25 to 49 = WATCH,  50 or more = ALERT
"""

import math

from ddi.dimensions.common import DIMENSION_NAMES
from ddi.scoring.explanations import (
    DIAGNOSES,
    MISSING_VALUE_WARNING_SHARE,
    build_explanation_lines,
    diagnose_decay_type,
    get_largest_missing_share,
)
from ddi.scoring.normalisation import normalise_raw_score


def get_ddi_level(ddi_score, configuration):
    if ddi_score is None or math.isnan(ddi_score):
        return "NOT AVAILABLE"
    if ddi_score >= configuration["ddi_alert_threshold"]:
        return "ALERT"
    if ddi_score >= configuration["ddi_watch_threshold"]:
        return "WATCH"
    return "STABLE"


def calculate_dimension_scores(measurement, calibration_summary, configuration):
    """Convert every available raw score to the 0-100 scale."""
    dimension_scores = {}
    dimension_available = {}

    for dimension_name in DIMENSION_NAMES:
        result = measurement["dimension_results"][dimension_name]
        is_available = result["is_available"] and not math.isnan(result["raw_score"])
        dimension_available[dimension_name] = is_available

        if is_available:
            noise_level = calibration_summary[dimension_name]["null_p95"]
            anchor = configuration["severity_anchors"][dimension_name]
            dimension_scores[dimension_name] = normalise_raw_score(result["raw_score"], noise_level, anchor)
        else:
            dimension_scores[dimension_name] = float("nan")

    return dimension_scores, dimension_available


def combine_dimension_scores(dimension_scores, dimension_available, weights):
    """
    Weighted average over the AVAILABLE dimensions only.
    Returns (ddi_score, used_weights, evidence_coverage).
    """
    total_weight = 0.0
    available_weight = 0.0
    for dimension_name in DIMENSION_NAMES:
        total_weight = total_weight + weights[dimension_name]
        if dimension_available[dimension_name]:
            available_weight = available_weight + weights[dimension_name]

    used_weights = {}
    if available_weight == 0:
        for dimension_name in DIMENSION_NAMES:
            used_weights[dimension_name] = 0.0
        return float("nan"), used_weights, 0.0

    ddi_score = 0.0
    for dimension_name in DIMENSION_NAMES:
        if dimension_available[dimension_name]:
            rescaled_weight = weights[dimension_name] / available_weight
            used_weights[dimension_name] = rescaled_weight
            ddi_score = ddi_score + rescaled_weight * dimension_scores[dimension_name]
        else:
            used_weights[dimension_name] = 0.0

    evidence_coverage = available_weight / total_weight
    return float(ddi_score), used_weights, float(evidence_coverage)


def find_biggest_mover(dimension_scores, previous_dimension_scores):
    """The dimension whose score changed most since the previous window."""
    biggest_change = -1.0
    biggest_mover = ""
    for dimension_name in DIMENSION_NAMES:
        current = dimension_scores[dimension_name]
        previous = previous_dimension_scores.get(dimension_name, float("nan"))
        if math.isnan(current) or math.isnan(previous):
            continue
        change = abs(current - previous)
        if change > biggest_change:
            biggest_change = change
            biggest_mover = dimension_name
    return biggest_mover


def score_window(measurement, calibration, configuration, weights=None, previous_score_result=None):
    """
    Calculate the full DDI result for one window.

    weights: optional {dimension_name: weight}; if not given, the config weights are used.
             (Section 5 passes different weights for the ablation experiments.)
    previous_score_result: the result of the previous window, to report the change.
    """
    if weights is None:
        weights = configuration["dimension_weights"]

    dimension_scores, dimension_available = calculate_dimension_scores(
        measurement, calibration["summary"], configuration)
    ddi_score, used_weights, evidence_coverage = combine_dimension_scores(
        dimension_scores, dimension_available, weights)

    data_quality_warning = ""
    largest_missing_share = get_largest_missing_share(measurement)
    if largest_missing_share >= MISSING_VALUE_WARNING_SHARE:
        data_quality_warning = f"Up to {largest_missing_share:.0%} of values are missing in some features."

    change_from_previous = float("nan")
    biggest_mover = ""
    if previous_score_result is not None and not math.isnan(previous_score_result["ddi_score"]):
        if not math.isnan(ddi_score):
            change_from_previous = ddi_score - previous_score_result["ddi_score"]
        biggest_mover = find_biggest_mover(dimension_scores, previous_score_result["dimension_scores"])

    diagnosis_code = diagnose_decay_type(dimension_scores, dimension_available, measurement,
                                         ddi_score=ddi_score,
                                         watch_threshold=configuration["ddi_watch_threshold"])

    unavailable_reasons = {}
    for dimension_name in DIMENSION_NAMES:
        if not dimension_available[dimension_name]:
            unavailable_reasons[dimension_name] = measurement["dimension_results"][dimension_name]["unavailable_reason"]

    score_result = {
        "ddi_score": ddi_score,
        "ddi_level": get_ddi_level(ddi_score, configuration),
        "dimension_scores": dimension_scores,
        "dimension_available": dimension_available,
        "used_weights": used_weights,
        "evidence_coverage": evidence_coverage,
        "unavailable_reasons": unavailable_reasons,
        "labels_available": measurement["labels_available"],
        "window_rows": measurement["window_rows"],
        "sample_size_warning": measurement["sample_size_warning"],
        "data_quality_warning": data_quality_warning,
        "diagnosis_code": diagnosis_code,
        "diagnosis_title": DIAGNOSES[diagnosis_code]["title"],
        "recommended_action": DIAGNOSES[diagnosis_code]["action"],
        "change_from_previous": change_from_previous,
        "biggest_mover": biggest_mover,
    }
    score_result["explanation_lines"] = build_explanation_lines(score_result, measurement)
    return score_result


def flatten_score_result(score_result, extra_columns):
    """One flat table row with the DDI, level, coverage, diagnosis and the five 0-100 scores."""
    row = {}
    for column_name, value in extra_columns.items():
        row[column_name] = value

    row["ddi_score"] = score_result["ddi_score"]
    row["ddi_level"] = score_result["ddi_level"]
    row["evidence_coverage"] = score_result["evidence_coverage"]
    row["labels_available"] = score_result["labels_available"]
    row["diagnosis_code"] = score_result["diagnosis_code"]

    for dimension_name in DIMENSION_NAMES:
        row[f"{dimension_name}_score"] = score_result["dimension_scores"][dimension_name]
    return row
