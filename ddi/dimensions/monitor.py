"""
monitor.py

Runs all five DDI dimensions together for one model and one monitoring window.

Two steps:
    1. build_reference_context(...)  - once per model: learns everything about the
                                       NORMAL data that the dimensions need
    2. measure_all_dimensions(...)   - for every new window: compares the window
                                       with that reference and returns D1..D5

labels_available=False simulates real life before the true outcomes are known:
    D1 (distribution) and D5 (uncertainty) can still be measured,
    D2, D3 and D4 are marked "unavailable" (never counted as zero).
"""

import math

from ddi.dimensions.common import (
    DIMENSION_NAMES,
    MINIMUM_ROWS_FOR_MEASUREMENT,
    SMALL_SAMPLE_WARNING_ROWS,
    create_unavailable_result,
)
from ddi.dimensions.d1_distribution import measure_d1_distribution, prepare_d1_reference
from ddi.dimensions.d2_feature_relevance import measure_d2_feature_relevance, prepare_d2_reference
from ddi.dimensions.d3_feature_target import measure_d3_feature_target, prepare_d3_reference
from ddi.dimensions.d4_performance import measure_d4_performance, prepare_d4_reference
from ddi.dimensions.d5_uncertainty import measure_d5_uncertainty, prepare_d5_reference
from ddi.models.trainer import get_prediction_outputs


def build_reference_context(model_bundle, holdout_table, seed):
    """Prepare everything the five dimensions need from the normal data (reference holdout)."""
    if seed is None:
        seed = 0

    feature_names = model_bundle["feature_names"]
    task_type = model_bundle["task_type"]
    holdout_prediction_outputs = get_prediction_outputs(model_bundle, holdout_table)

    reference_context = {
        "model_bundle": model_bundle,
        "feature_names": feature_names,
        "task_type": task_type,
        "seed": seed,
        "reference_rows": len(holdout_table),
        "d1": prepare_d1_reference(holdout_table, feature_names),
        "d2": prepare_d2_reference(model_bundle, holdout_table, seed),
        "d3": prepare_d3_reference(holdout_table, feature_names, task_type, seed),
        "d4": prepare_d4_reference(task_type, holdout_table, holdout_prediction_outputs),
        "d5": prepare_d5_reference(task_type, holdout_table, holdout_prediction_outputs),
    }
    return reference_context


def measure_all_dimensions(reference_context, window_table, labels_available=True):
    """Measure D1..D5 for one window. Returns a dictionary with all five results."""
    number_of_rows = len(window_table)

    # Too few rows: nothing can be measured reliably
    if number_of_rows < MINIMUM_ROWS_FOR_MEASUREMENT:
        reason = f"Only {number_of_rows} rows (at least {MINIMUM_ROWS_FOR_MEASUREMENT} are needed)."
        dimension_results = {}
        for dimension_name in DIMENSION_NAMES:
            dimension_results[dimension_name] = create_unavailable_result(dimension_name, reason)
        return {
            "window_rows": number_of_rows,
            "labels_available": labels_available,
            "sample_size_warning": reason,
            "dimension_results": dimension_results,
        }

    sample_size_warning = ""
    if number_of_rows < SMALL_SAMPLE_WARNING_ROWS:
        sample_size_warning = (f"Small window ({number_of_rows} rows): results are less reliable "
                               f"(at least {SMALL_SAMPLE_WARNING_ROWS} recommended).")

    model_bundle = reference_context["model_bundle"]
    feature_names = reference_context["feature_names"]
    task_type = reference_context["task_type"]
    seed = reference_context["seed"]

    window_prediction_outputs = get_prediction_outputs(model_bundle, window_table)

    dimension_results = {
        "D1_distribution": measure_d1_distribution(
            reference_context["d1"], window_table, feature_names),
        "D2_feature_relevance": measure_d2_feature_relevance(
            reference_context["d2"], model_bundle, window_table, labels_available, seed),
        "D3_feature_target": measure_d3_feature_target(
            reference_context["d3"], window_table, feature_names, task_type, labels_available, seed),
        "D4_performance": measure_d4_performance(
            reference_context["d4"], task_type, window_table, window_prediction_outputs, labels_available),
        "D5_uncertainty": measure_d5_uncertainty(
            reference_context["d5"], task_type, window_table, window_prediction_outputs, labels_available),
    }

    return {
        "window_rows": number_of_rows,
        "labels_available": labels_available,
        "sample_size_warning": sample_size_warning,
        "dimension_results": dimension_results,
    }


def flatten_measurement(measurement, extra_columns):
    """
    Turn one measurement into a single flat table row, e.g.
        {profile_name, scenario_name, ..., D1_distribution_raw, D1_distribution_available, ...}
    """
    row = {}
    for column_name, value in extra_columns.items():
        row[column_name] = value

    row["window_rows"] = measurement["window_rows"]
    row["labels_available"] = measurement["labels_available"]

    for dimension_name in DIMENSION_NAMES:
        result = measurement["dimension_results"][dimension_name]
        row[f"{dimension_name}_raw"] = result["raw_score"]
        row[f"{dimension_name}_available"] = result["is_available"]

        top_feature = ""
        if len(result["top_contributors"]) > 0:
            top_feature = result["top_contributors"][0]["feature"]
        row[f"{dimension_name}_top_feature"] = top_feature

    return row


def count_available_dimensions(measurement):
    """How many of the five dimensions could be measured."""
    count = 0
    for dimension_name in DIMENSION_NAMES:
        result = measurement["dimension_results"][dimension_name]
        if result["is_available"] and not math.isnan(result["raw_score"]):
            count = count + 1
    return count
