"""
d1_distribution.py

D1 - Distribution change: have the INPUT values changed compared with normal data?

Needs:  only the input features (no labels, no model) -> always available.

Measurements for every feature:
    PSI (Population Stability Index)
        The reference values are cut into 10 equal-sized "bins" (deciles).
        We compare what share of rows falls in each bin, normal vs window.
        An extra bin counts missing values, so data-quality problems show up too.
            PSI = sum over bins of (window share - reference share) x ln(window share / reference share)
        Industry rule of thumb: < 0.10 no real change, 0.10-0.25 moderate, > 0.25 significant.
    Jensen-Shannon distance   another bin-based difference measure (0 = same, 1 = no overlap)
    KS test (Kolmogorov-Smirnov)
        A statistical test of whether two samples come from the same distribution.
        We count a feature as "significantly shifted" when p < 0.05 / number of features
        (Bonferroni correction, so testing 6 features does not create false alarms).
    Wasserstein distance      how far values had to "move", in units of the reference std

Main raw score:  the average PSI over all features.
"""

import math

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from ddi.dimensions.common import create_dimension_result, sort_contributors

DIMENSION_NAME = "D1_distribution"
NUMBER_OF_BINS = 10
SMALLEST_ALLOWED_SHARE = 0.0001   # avoids dividing by zero / log of zero in PSI
SIGNIFICANCE_LEVEL = 0.05


def build_bin_edges(reference_values):
    """Cut points that split the reference values into (up to) 10 equal-sized groups."""
    clean_values = reference_values[~np.isnan(reference_values)]
    quantile_positions = np.linspace(0, 1, NUMBER_OF_BINS + 1)[1:-1]
    inner_edges = np.unique(np.quantile(clean_values, quantile_positions))

    # The outer edges are open, so values far outside the normal range still get a bin
    bin_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    return bin_edges


def calculate_bin_shares(values, bin_edges):
    """Share of rows in each bin, plus one last share for missing values."""
    values = np.asarray(values, dtype=float)
    number_of_rows = len(values)

    is_missing = np.isnan(values)
    clean_values = values[~is_missing]

    counts_per_bin, _ = np.histogram(clean_values, bins=bin_edges)
    missing_count = is_missing.sum()

    all_counts = np.append(counts_per_bin, missing_count)
    shares = all_counts / number_of_rows
    return shares


def calculate_psi(reference_shares, window_shares):
    """Population Stability Index between two sets of bin shares."""
    reference_shares = np.clip(reference_shares, SMALLEST_ALLOWED_SHARE, None)
    window_shares = np.clip(window_shares, SMALLEST_ALLOWED_SHARE, None)

    psi_value = 0.0
    for position in range(len(reference_shares)):
        reference_share = reference_shares[position]
        window_share = window_shares[position]
        psi_value = psi_value + (window_share - reference_share) * math.log(window_share / reference_share)
    return float(psi_value)


def prepare_d1_reference(holdout_table, feature_names):
    """Everything D1 needs from the normal data, calculated once and re-used for every window."""
    reference_by_feature = {}
    for feature_name in feature_names:
        reference_values = holdout_table[feature_name].to_numpy(dtype=float)
        bin_edges = build_bin_edges(reference_values)
        clean_reference_values = reference_values[~np.isnan(reference_values)]

        reference_by_feature[feature_name] = {
            "bin_edges": bin_edges,
            "reference_shares": calculate_bin_shares(reference_values, bin_edges),
            "clean_reference_values": clean_reference_values,
            "reference_std": float(np.std(clean_reference_values)),
        }
    return reference_by_feature


def measure_d1_distribution(d1_reference, window_table, feature_names):
    """Compare every feature in the window with the normal data."""
    per_feature_results = {}
    psi_by_feature = {}
    number_of_significant_features = 0
    bonferroni_level = SIGNIFICANCE_LEVEL / len(feature_names)

    for feature_name in feature_names:
        reference_info = d1_reference[feature_name]
        window_values = window_table[feature_name].to_numpy(dtype=float)
        clean_window_values = window_values[~np.isnan(window_values)]

        window_shares = calculate_bin_shares(window_values, reference_info["bin_edges"])
        psi_value = calculate_psi(reference_info["reference_shares"], window_shares)
        js_distance = float(jensenshannon(reference_info["reference_shares"], window_shares, base=2))

        if len(clean_window_values) > 0:
            ks_result = ks_2samp(reference_info["clean_reference_values"], clean_window_values)
            ks_statistic = float(ks_result.statistic)
            ks_p_value = float(ks_result.pvalue)
            moved_distance = wasserstein_distance(reference_info["clean_reference_values"], clean_window_values)
            if reference_info["reference_std"] > 0:
                wasserstein_in_std = float(moved_distance / reference_info["reference_std"])
            else:
                wasserstein_in_std = 0.0
        else:
            ks_statistic = 1.0
            ks_p_value = 0.0
            wasserstein_in_std = float("nan")

        is_significant = ks_p_value < bonferroni_level
        if is_significant:
            number_of_significant_features = number_of_significant_features + 1

        per_feature_results[feature_name] = {
            "psi": psi_value,
            "jensen_shannon": js_distance,
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_p_value,
            "ks_significant": bool(is_significant),
            "wasserstein_in_std": wasserstein_in_std,
            "missing_share": float(np.isnan(window_values).mean()),
        }
        psi_by_feature[feature_name] = psi_value

    all_psi_values = list(psi_by_feature.values())
    mean_psi = float(np.mean(all_psi_values))

    details = {
        "mean_psi": mean_psi,
        "max_psi": float(np.max(all_psi_values)),
        "share_of_features_significantly_shifted": number_of_significant_features / len(feature_names),
        "per_feature": per_feature_results,
    }
    top_contributors = sort_contributors(psi_by_feature)
    return create_dimension_result(DIMENSION_NAME, mean_psi, details, top_contributors)
