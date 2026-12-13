"""
methods.py

The monitoring METHODS that are compared in the experiments. Each method looks at
one window's row of results and answers one question: "raise an alert - yes or no?"

Label-free methods (usable the moment new data arrives, before true outcomes are known):
    PSI baseline          alert if ANY feature has PSI >= 0.25 (common industry rule)
    KS-test baseline      alert if ANY feature is significantly different (KS test,
                          Bonferroni-corrected) - a standard statistical drift test
    Uncertainty only      alert if the D5 score >= 50
    DDI label-free        alert if the label-free DDI (D1 + D5) >= 50

Methods that need true labels:
    Performance only      alert if the D4 score >= 50 (classic performance monitoring)
    DDI full              alert if the full DDI (D1-D5, equal weights) >= 50

DDI variants (ablation - what happens if the weighting changes?):
    without D1 ... without D5   leave one dimension out, the others share its weight
    performance-weighted        D4 gets 40%, the other four 15% each
    any dimension severe        alert if ANY single dimension score >= 75
                                (instead of averaging)

All DDI variants are recalculated from the stored 0-100 dimension scores, so the
ablation needs no extra model runs.
"""

import math

import numpy as np

from ddi.dimensions.common import DIMENSION_NAMES

ALERT_SCORE = 50.0
PSI_ALERT_LEVEL = 0.25
SEVERE_SINGLE_DIMENSION_SCORE = 75.0

METHOD_DISPLAY_NAMES = {
    "psi_baseline": "PSI baseline (any feature PSI >= 0.25)",
    "ks_baseline": "KS-test baseline (any feature significant)",
    "uncertainty_only": "Uncertainty only (D5)",
    "ddi_label_free": "DDI label-free (D1 + D5)",
    "performance_only": "Performance only (D4)",
    "ddi_full": "DDI full (D1-D5, equal weights)",
}

LABEL_FREE_METHODS = ["psi_baseline", "ks_baseline", "uncertainty_only", "ddi_label_free"]
LABELLED_METHODS = ["performance_only", "ddi_full"]

SHORT_DIMENSION_NAMES = {
    "D1_distribution": "D1",
    "D2_feature_relevance": "D2",
    "D3_feature_target": "D3",
    "D4_performance": "D4",
    "D5_uncertainty": "D5",
}


def build_ablation_weight_sets():
    """Every weighting tested in the ablation study, by name."""
    weight_sets = {}

    equal_weights = {}
    for dimension_name in DIMENSION_NAMES:
        equal_weights[dimension_name] = 0.2
    weight_sets["Equal weights (DDI full)"] = equal_weights

    for left_out_dimension in DIMENSION_NAMES:
        weights = {}
        for dimension_name in DIMENSION_NAMES:
            if dimension_name == left_out_dimension:
                weights[dimension_name] = 0.0
            else:
                weights[dimension_name] = 0.25
        weight_sets[f"Without {SHORT_DIMENSION_NAMES[left_out_dimension]}"] = weights

    performance_weighted = {}
    for dimension_name in DIMENSION_NAMES:
        if dimension_name == "D4_performance":
            performance_weighted[dimension_name] = 0.4
        else:
            performance_weighted[dimension_name] = 0.15
    weight_sets["Performance-weighted (D4 = 40%)"] = performance_weighted

    return weight_sets


def recalculate_ddi(row, weights):
    """Weighted average of the AVAILABLE dimension scores in one row (same rule as the scoring engine)."""
    weighted_total = 0.0
    weight_total = 0.0
    for dimension_name in DIMENSION_NAMES:
        score = row[f"{dimension_name}_score"]
        weight = weights[dimension_name]
        if weight <= 0 or score is None or math.isnan(score):
            continue
        weighted_total = weighted_total + weight * score
        weight_total = weight_total + weight
    if weight_total == 0:
        return float("nan")
    return weighted_total / weight_total


def any_dimension_severe(row):
    """True if any single available dimension score is at least 75."""
    for dimension_name in DIMENSION_NAMES:
        score = row[f"{dimension_name}_score"]
        if score is not None and not math.isnan(score) and score >= SEVERE_SINGLE_DIMENSION_SCORE:
            return True
    return False


def score_at_least(value, threshold):
    """Safe comparison: missing values never raise an alert."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    return value >= threshold


def add_method_alert_columns(results_table):
    """Add one True/False column per method (alert_<method>) and the ablation variant columns."""
    table = results_table.copy()

    psi_alerts = []
    ks_alerts = []
    uncertainty_alerts = []
    label_free_alerts = []
    performance_alerts = []
    full_alerts = []
    for _, row in table.iterrows():
        psi_alerts.append(score_at_least(row["max_psi"], PSI_ALERT_LEVEL))
        ks_alerts.append(score_at_least(row["ks_share_significant"], 1e-9))
        uncertainty_alerts.append(score_at_least(row["D5_uncertainty_score"], ALERT_SCORE))
        label_free_alerts.append(score_at_least(row["ddi_label_free"], ALERT_SCORE))
        performance_alerts.append(score_at_least(row["D4_performance_score"], ALERT_SCORE))
        full_alerts.append(score_at_least(row["ddi_full"], ALERT_SCORE))

    table["alert_psi_baseline"] = psi_alerts
    table["alert_ks_baseline"] = ks_alerts
    table["alert_uncertainty_only"] = uncertainty_alerts
    table["alert_ddi_label_free"] = label_free_alerts
    table["alert_performance_only"] = performance_alerts
    table["alert_ddi_full"] = full_alerts

    return table


def add_ablation_columns(results_table):
    """Add ablation_score_<name> and ablation_alert_<name> columns for every weighting variant."""
    table = results_table.copy()
    weight_sets = build_ablation_weight_sets()

    for variant_name, weights in weight_sets.items():
        scores = []
        alerts = []
        for _, row in table.iterrows():
            ddi_value = recalculate_ddi(row, weights)
            scores.append(ddi_value)
            alerts.append(score_at_least(ddi_value, ALERT_SCORE))
        table[f"ablation_score_{variant_name}"] = scores
        table[f"ablation_alert_{variant_name}"] = alerts

    severe_alerts = []
    for _, row in table.iterrows():
        severe_alerts.append(any_dimension_severe(row))
    table["ablation_score_Any dimension >= 75"] = np.nan
    table["ablation_alert_Any dimension >= 75"] = severe_alerts

    return table


def get_ablation_variant_names():
    names = list(build_ablation_weight_sets().keys())
    names.append("Any dimension >= 75")
    return names
