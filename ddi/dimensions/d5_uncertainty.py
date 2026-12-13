"""
d5_uncertainty.py

D5 - Prediction uncertainty change: is the model behaving differently - more unsure,
or suspiciously over-confident - on the new data?

Needs:  the trained model only (no labels) -> available as soon as new data arrives.

How uncertainty is measured for each row:
    classification -> prediction entropy of the predicted probability
                      0 = completely sure (probability 0 or 1)
                      1 = completely unsure (probability 0.5)
    regression     -> how much the 5 bootstrap copies of the model disagree (their std)

Main raw score:  relative change in average uncertainty
        |average uncertainty in window - average in reference|  /  average in reference

Why the change is counted in BOTH directions:
    * more uncertainty  -> the model is meeting data it does not recognise
    * less uncertainty  -> can be dangerous: when inputs drift far outside the normal
                           range, many models become MORE confident while being wrong
    Either way the model behaves differently than on normal data, so it is evidence.

Extra (classification, only when labels are available): calibration error (ECE),
which checks whether predicted probabilities still match reality
(e.g. of all customers given 70% risk, do about 70% actually default?).
"""

import numpy as np

from ddi.dimensions.common import (
    TARGET_COLUMN_NAME,
    create_dimension_result,
    has_both_classes,
)

DIMENSION_NAME = "D5_uncertainty"
NUMBER_OF_CALIBRATION_BINS = 10
SMALLEST_PROBABILITY = 1e-12


def calculate_binary_entropy(probabilities):
    """Entropy (in bits) of a yes/no prediction: 0 = sure, 1 = completely unsure."""
    probabilities = np.clip(np.asarray(probabilities, dtype=float), SMALLEST_PROBABILITY,
                            1 - SMALLEST_PROBABILITY)
    entropy_values = -(probabilities * np.log2(probabilities)
                       + (1 - probabilities) * np.log2(1 - probabilities))
    return entropy_values


def calculate_expected_calibration_error(true_labels, probabilities):
    """
    Expected Calibration Error: groups predictions into 10 probability bands and
    compares the average predicted probability with the real share of 1s in each band.
    0 = perfectly calibrated.
    """
    true_labels = np.asarray(true_labels, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    band_edges = np.linspace(0, 1, NUMBER_OF_CALIBRATION_BINS + 1)
    total_rows = len(probabilities)
    calibration_error = 0.0

    for band_number in range(NUMBER_OF_CALIBRATION_BINS):
        lower_edge = band_edges[band_number]
        upper_edge = band_edges[band_number + 1]
        if band_number == NUMBER_OF_CALIBRATION_BINS - 1:
            in_band = (probabilities >= lower_edge) & (probabilities <= upper_edge)
        else:
            in_band = (probabilities >= lower_edge) & (probabilities < upper_edge)

        rows_in_band = in_band.sum()
        if rows_in_band == 0:
            continue

        average_prediction = probabilities[in_band].mean()
        real_share_of_ones = true_labels[in_band].mean()
        band_weight = rows_in_band / total_rows
        calibration_error = calibration_error + band_weight * abs(average_prediction - real_share_of_ones)

    return float(calibration_error)


def calculate_row_uncertainty(task_type, prediction_outputs):
    """Uncertainty of every single prediction."""
    if task_type == "classification":
        return calculate_binary_entropy(prediction_outputs["positive_class_probabilities"])
    return np.asarray(prediction_outputs["bootstrap_prediction_std"], dtype=float)


def prepare_d5_reference(task_type, holdout_table, holdout_prediction_outputs):
    """Average uncertainty (and calibration) on the normal data (calculated once)."""
    row_uncertainty = calculate_row_uncertainty(task_type, holdout_prediction_outputs)
    reference = {"reference_mean_uncertainty": float(np.mean(row_uncertainty))}

    if task_type == "classification":
        reference["reference_calibration_error"] = calculate_expected_calibration_error(
            holdout_table[TARGET_COLUMN_NAME], holdout_prediction_outputs["positive_class_probabilities"])
    return reference


def measure_d5_uncertainty(d5_reference, task_type, window_table, window_prediction_outputs,
                           labels_available):
    """Compare the model's uncertainty in the window with its normal uncertainty."""
    row_uncertainty = calculate_row_uncertainty(task_type, window_prediction_outputs)
    window_mean_uncertainty = float(np.mean(row_uncertainty))
    reference_mean_uncertainty = d5_reference["reference_mean_uncertainty"]

    if reference_mean_uncertainty > 0:
        signed_relative_change = (window_mean_uncertainty - reference_mean_uncertainty) / reference_mean_uncertainty
    else:
        signed_relative_change = 0.0
    absolute_relative_change = abs(signed_relative_change)

    if signed_relative_change > 0:
        direction_text = "more uncertain than normal"
    elif signed_relative_change < 0:
        direction_text = "more confident than normal (possible over-confidence)"
    else:
        direction_text = "unchanged"

    if task_type == "classification":
        uncertainty_measure_name = "prediction entropy"
    else:
        uncertainty_measure_name = "bootstrap disagreement (std)"

    details = {
        "reference_mean_uncertainty": reference_mean_uncertainty,
        "window_mean_uncertainty": window_mean_uncertainty,
        "signed_relative_change": signed_relative_change,
        "direction": direction_text,
        "uncertainty_measure": uncertainty_measure_name,
    }

    # Calibration is an extra check, only possible for classification with labels
    if task_type == "classification" and labels_available:
        if has_both_classes(window_table[TARGET_COLUMN_NAME]):
            window_calibration_error = calculate_expected_calibration_error(
                window_table[TARGET_COLUMN_NAME], window_prediction_outputs["positive_class_probabilities"])
            details["reference_calibration_error"] = d5_reference["reference_calibration_error"]
            details["window_calibration_error"] = window_calibration_error

    return create_dimension_result(DIMENSION_NAME, absolute_relative_change, details, [])
