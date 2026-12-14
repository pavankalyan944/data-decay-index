"""
explanations.py

Turns the numbers into plain-English explanations a Data Scientist can act on:

    1. a DIAGNOSIS - what kind of decay this most likely is, and what to do
    2. one EVIDENCE sentence per dimension - what was measured, and which
       features drove it

Diagnosis rules (a dimension counts as "high" at a score of 50 or more,
"quiet" below 25):

    no dimension measurable                     -> NO_EVIDENCE
    many missing values in the inputs           -> DATA_QUALITY
    performance (D4) high:
        inputs quiet, relationships (D2/D3) high -> CONCEPT_DRIFT
        inputs (D1) high                         -> HARMFUL_DATA_DRIFT
        otherwise                                -> PERFORMANCE_DECAY
    performance measured but NOT high:
        inputs (D1) or uncertainty (D5) high     -> HARMLESS_DRIFT
        relationships (D2/D3) high               -> EARLY_RELATIONSHIP_CHANGE
        DDI at WATCH level or above              -> MINOR_CHANGES
        otherwise                                -> STABLE
    performance not measurable yet (no labels):
        inputs (D1) or uncertainty (D5) high     -> UNCONFIRMED_DRIFT
        DDI at WATCH level or above              -> MINOR_CHANGES
        otherwise                                -> NO_SIGN_OF_DECAY_YET
"""

import math

from ddi.dimensions.common import DIMENSION_DISPLAY_NAMES

HIGH_SCORE = 50.0
QUIET_SCORE = 25.0
MISSING_VALUE_WARNING_SHARE = 0.05

DIAGNOSES = {
    "NO_EVIDENCE": {
        "title": "Not enough evidence",
        "action": "The window could not be measured. Collect more data before judging the model.",
    },
    "DATA_QUALITY": {
        "title": "Data quality problem",
        "action": "Inputs contain many missing or corrupted values. Check the data pipeline before retraining.",
    },
    "CONCEPT_DRIFT": {
        "title": "Concept drift",
        "action": "Inputs look normal but their link to the target has changed. Retrain on recent labelled data.",
    },
    "HARMFUL_DATA_DRIFT": {
        "title": "Harmful data drift",
        "action": "Inputs moved outside their normal range and performance fell. Investigate the shifted features and retrain.",
    },
    "PERFORMANCE_DECAY": {
        "title": "Performance decay (cause unclear)",
        "action": "Performance fell without a clear input or relationship change. Review recent data and labels.",
    },
    "HARMLESS_DRIFT": {
        "title": "Harmless drift",
        "action": "Inputs or model behaviour changed, but performance holds. Keep monitoring; no retraining needed yet.",
    },
    "EARLY_RELATIONSHIP_CHANGE": {
        "title": "Early relationship change",
        "action": "Feature-target relationships are shifting before performance has dropped. Watch closely.",
    },
    "MINOR_CHANGES": {
        "title": "Minor changes",
        "action": "Several dimensions show small changes but none is severe yet. Watch the next windows.",
    },
    "STABLE": {
        "title": "Stable",
        "action": "No meaningful change. No action needed.",
    },
    "UNCONFIRMED_DRIFT": {
        "title": "Drift detected, impact not yet confirmed",
        "action": "Inputs or model behaviour changed. Collect true labels soon to confirm whether performance is affected.",
    },
    "NO_SIGN_OF_DECAY_YET": {
        "title": "No sign of decay yet",
        "action": "Label-free evidence looks normal. Note: concept drift cannot be ruled out until labels arrive.",
    },
}


def is_high(score):
    return score is not None and not math.isnan(score) and score >= HIGH_SCORE


def is_quiet(score):
    return score is None or math.isnan(score) or score < QUIET_SCORE


def get_largest_missing_share(measurement):
    """Largest share of missing values in any feature (from D1's details)."""
    d1_result = measurement["dimension_results"]["D1_distribution"]
    if not d1_result["is_available"]:
        return 0.0
    largest_share = 0.0
    for feature_result in d1_result["details"]["per_feature"].values():
        if feature_result["missing_share"] > largest_share:
            largest_share = feature_result["missing_share"]
    return largest_share


def diagnose_decay_type(dimension_scores, dimension_available, measurement, ddi_score=None, watch_threshold=25.0):
    """
    Return the diagnosis code (one of the keys in DIAGNOSES).
    If no single dimension is high but the overall DDI has reached the WATCH level,
    the window is called MINOR_CHANGES instead of STABLE / NO_SIGN_OF_DECAY_YET.
    """
    overall_watch = ddi_score is not None and not math.isnan(ddi_score) and ddi_score >= watch_threshold

    any_available = False
    for is_available in dimension_available.values():
        if is_available:
            any_available = True
    if not any_available:
        return "NO_EVIDENCE"

    d1_score = dimension_scores["D1_distribution"]
    d2_score = dimension_scores["D2_feature_relevance"]
    d3_score = dimension_scores["D3_feature_target"]
    d4_score = dimension_scores["D4_performance"]
    d5_score = dimension_scores["D5_uncertainty"]

    if get_largest_missing_share(measurement) >= MISSING_VALUE_WARNING_SHARE:
        return "DATA_QUALITY"

    relationships_high = is_high(d2_score) or is_high(d3_score)

    if dimension_available["D4_performance"]:
        if is_high(d4_score):
            if is_quiet(d1_score) and relationships_high:
                return "CONCEPT_DRIFT"
            if is_high(d1_score):
                return "HARMFUL_DATA_DRIFT"
            return "PERFORMANCE_DECAY"
        if is_high(d1_score) or is_high(d5_score):
            return "HARMLESS_DRIFT"
        if relationships_high:
            return "EARLY_RELATIONSHIP_CHANGE"
        if overall_watch:
            return "MINOR_CHANGES"
        return "STABLE"

    if is_high(d1_score) or is_high(d5_score):
        return "UNCONFIRMED_DRIFT"
    if overall_watch:
        return "MINOR_CHANGES"
    return "NO_SIGN_OF_DECAY_YET"


def join_feature_names(top_contributors, number_of_features=2):
    names = []
    for contributor in top_contributors[:number_of_features]:
        names.append(contributor["feature"])
    if len(names) == 0:
        return "no single feature"
    return ", ".join(names)


def describe_dimension_evidence(dimension_name, dimension_result):
    """One plain-English sentence about what a dimension measured."""
    if not dimension_result["is_available"]:
        return f"not measured - {dimension_result['unavailable_reason']}"

    details = dimension_result["details"]
    top_features = join_feature_names(dimension_result["top_contributors"])

    if dimension_name == "D1_distribution":
        return (f"input distributions shifted (mean PSI {details['mean_psi']:.2f}, "
                f"{details['share_of_features_significantly_shifted']:.0%} of features significantly); "
                f"most changed: {top_features}.")

    if dimension_name == "D2_feature_relevance":
        return (f"the model's reliance on its features changed by "
                f"{details['importance_pattern_shift']:.0%}; largest change: {top_features}.")

    if dimension_name == "D3_feature_target":
        return (f"the information features carry about the target changed by "
                f"{details['relative_information_change']:.0%} of its normal amount; "
                f"largest change: {top_features}.")

    if dimension_name == "D4_performance":
        metric_name = details["primary_metric"].upper().replace("_", "-")
        drop = details["relative_performance_drop"]
        if drop >= 0:
            change_text = f"{drop:.0%} worse than normal"
        else:
            change_text = f"{-drop:.0%} better than normal"
        return (f"{metric_name} went from {details['reference_score']:.3f} to "
                f"{details['window_score']:.3f} ({change_text}).")

    if dimension_name == "D5_uncertainty":
        return (f"average prediction uncertainty changed by {details['signed_relative_change']:+.0%} "
                f"- the model is {details['direction']}.")

    return ""


def build_explanation_lines(score_result, measurement):
    """All explanation sentences for one window, most important first."""
    lines = []
    diagnosis = DIAGNOSES[score_result["diagnosis_code"]]

    if math.isnan(score_result["ddi_score"]):
        lines.append("DDI could not be calculated for this window.")
    else:
        lines.append(f"DDI = {score_result['ddi_score']:.0f} / 100  ({score_result['ddi_level']}).")
    lines.append(f"Diagnosis: {diagnosis['title']}. {diagnosis['action']}")

    # Available dimensions, highest score first
    available_names = []
    for dimension_name, is_available in score_result["dimension_available"].items():
        if is_available:
            available_names.append(dimension_name)

    # Sort the available dimensions from highest to lowest score (simple bubble sort,
    # so the logic is easy to follow)
    for first_position in range(len(available_names)):
        for second_position in range(first_position + 1, len(available_names)):
            first_score = score_result["dimension_scores"][available_names[first_position]]
            second_score = score_result["dimension_scores"][available_names[second_position]]
            if second_score > first_score:
                swap = available_names[first_position]
                available_names[first_position] = available_names[second_position]
                available_names[second_position] = swap

    for dimension_name in available_names:
        score = score_result["dimension_scores"][dimension_name]
        evidence = describe_dimension_evidence(dimension_name, measurement["dimension_results"][dimension_name])
        lines.append(f"{DIMENSION_DISPLAY_NAMES[dimension_name]} - score {score:.0f}: {evidence}")

    for dimension_name, is_available in score_result["dimension_available"].items():
        if not is_available:
            evidence = describe_dimension_evidence(dimension_name, measurement["dimension_results"][dimension_name])
            lines.append(f"{DIMENSION_DISPLAY_NAMES[dimension_name]}: {evidence}")

    lines.append(f"Evidence coverage: {score_result['evidence_coverage']:.0%} "
                 f"({len(available_names)} of {len(score_result['dimension_available'])} dimensions measured).")

    if score_result["sample_size_warning"]:
        lines.append(f"Warning: {score_result['sample_size_warning']}")
    if score_result["data_quality_warning"]:
        lines.append(f"Warning: {score_result['data_quality_warning']}")

    change = score_result["change_from_previous"]
    if change is not None and not math.isnan(change):
        mover = score_result["biggest_mover"]
        mover_text = ""
        if mover:
            mover_text = f" Largest change: {DIMENSION_DISPLAY_NAMES[mover]}."
        if abs(change) < 0.5:
            lines.append(f"Change since previous window: no change.{mover_text}")
        else:
            lines.append(f"Change since previous window: {change:+.0f} points.{mover_text}")

    return lines
