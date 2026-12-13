"""
calibration.py

Learns the NORMAL noise level of every dimension, so that small random
differences are not mistaken for decay.

Why this is needed:
    Even when nothing has changed, two samples of data are never identical.
    D1 will never be exactly 0, D3's mutual-information estimate wobbles, etc.
    Every dimension has its own normal "wobble" - and it depends on the
    window size (smaller windows wobble more).

How it works ("bootstrap null distribution"):
    1. Take a random resample of the reference holdout, the same size as a
       monitoring window. This is a window where, by construction, NOTHING has
       changed (a "null window").
    2. Measure D1..D5 on it, exactly like a real window.
    3. Repeat 30 times (development) or 50 times (final).
    4. Keep, for every dimension, the median and the 95th percentile.

The 95th percentile becomes the "zero point" of the 0-100 score:
a raw value below what 95% of no-change windows produce counts as normal noise.
"""

import math

import numpy as np

from ddi.dimensions.common import DIMENSION_NAMES
from ddi.dimensions.monitor import measure_all_dimensions


def get_number_of_null_samples(configuration):
    """30 in development mode, 50 in final mode (from the config file)."""
    run_mode = configuration["run_mode"]
    return configuration["null_bootstrap_samples"][run_mode]


def build_null_distribution(reference_context, holdout_table, window_rows, number_of_samples, seed):
    """Measure D1..D5 on many 'nothing changed' windows and collect the raw scores."""
    if seed is None:
        seed = 0
    random_generator = np.random.default_rng([seed, 999])

    raw_values_by_dimension = {}
    for dimension_name in DIMENSION_NAMES:
        raw_values_by_dimension[dimension_name] = []

    for sample_number in range(number_of_samples):
        chosen_rows = random_generator.integers(0, len(holdout_table), size=window_rows)
        null_window = holdout_table.iloc[chosen_rows].reset_index(drop=True)

        measurement = measure_all_dimensions(reference_context, null_window, labels_available=True)

        for dimension_name in DIMENSION_NAMES:
            result = measurement["dimension_results"][dimension_name]
            if result["is_available"] and not math.isnan(result["raw_score"]):
                raw_values_by_dimension[dimension_name].append(result["raw_score"])

    return raw_values_by_dimension


def summarise_null_distribution(raw_values_by_dimension):
    """Keep the median and 95th percentile of the no-change values for every dimension."""
    summary = {}
    for dimension_name, raw_values in raw_values_by_dimension.items():
        if len(raw_values) == 0:
            summary[dimension_name] = {"null_median": 0.0, "null_p95": 0.0, "null_samples": 0}
            continue
        summary[dimension_name] = {
            "null_median": float(np.median(raw_values)),
            "null_p95": float(np.percentile(raw_values, 95)),
            "null_samples": len(raw_values),
        }
    return summary


def calibrate_reference_context(reference_context, holdout_table, window_rows, configuration):
    """
    One call that does everything: build the null distribution and summarise it.
    The result is used by the scoring engine for every window of this model.
    """
    number_of_samples = get_number_of_null_samples(configuration)
    raw_values_by_dimension = build_null_distribution(
        reference_context=reference_context,
        holdout_table=holdout_table,
        window_rows=window_rows,
        number_of_samples=number_of_samples,
        seed=reference_context["seed"],
    )
    calibration = {
        "window_rows": window_rows,
        "number_of_samples": number_of_samples,
        "summary": summarise_null_distribution(raw_values_by_dimension),
        "raw_null_values": raw_values_by_dimension,
    }
    return calibration
