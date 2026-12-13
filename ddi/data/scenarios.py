"""
scenarios.py

Defines the six experimental scenarios. Each scenario describes HOW the data
changes in monitoring windows W1 to W5 compared with the reference period W0.

    S1_stable              nothing changes (only random sampling noise)
    S2_gradual_drift       drifting features move a little further every window
    S3_sudden_drift        drifting features jump suddenly at a chosen window
    S4_concept_drift       features stay the same, but the TRUE rule that links
                           features to the target slowly changes
    S5_data_quality_decay  more missing values, impossible values and noise
                           every window (the true rule does not change)
    S6_benign_shift        different ("seasonal") features move up and down like a
                           season, staying inside their normal range, with effects
                           that roughly cancel out - so a good model should NOT be
                           harmed (any alarm here is a false alarm)

All sizes are measured in "standard deviations" (std) of the feature,
so the same scenario has a comparable strength in every profile.
"""

import math

# ----- Strength settings for each scenario (all in one place) -----

# S2: the shift grows by this many std every window (W5 = 5 x 0.6 = 3.0 std)
GRADUAL_DRIFT_STEP_IN_STD = 0.6

# S3: size of the sudden jump
SUDDEN_DRIFT_SIZE_IN_STD = 2.5

# S6: the largest seasonal swing (stays inside the normal range of the data)
BENIGN_SEASONAL_AMPLITUDE_IN_STD = 0.6

# S5: how much the data quality gets worse every window
MISSING_SHARE_PER_WINDOW = 0.03      # W5 = 15% of values missing
OUTLIER_SHARE_PER_WINDOW = 0.01      # W5 = 5% of values impossible / corrupted
NOISE_STRENGTH_PER_WINDOW = 0.10     # W5 = extra noise of 0.5 std


def get_mean_shift_in_std(scenario_name, window_number, sudden_drift_start_window):
    """
    How far (in std) the drifting features move away from their normal average
    in this window. The direction (+ or -) comes from the profile.
    """
    if scenario_name == "S2_gradual_drift":
        shift_size = GRADUAL_DRIFT_STEP_IN_STD * window_number
        return shift_size

    if scenario_name == "S3_sudden_drift":
        if window_number >= sudden_drift_start_window:
            return SUDDEN_DRIFT_SIZE_IN_STD
        return 0.0

    if scenario_name == "S6_benign_shift":
        # One full seasonal cycle over the 5 windows: up, up, down, down, back to normal
        angle = 2 * math.pi * window_number / 5
        shift_size = BENIGN_SEASONAL_AMPLITUDE_IN_STD * math.sin(angle)
        return shift_size

    # S1, S4 and S5 do not move the feature averages
    return 0.0


def get_concept_drift_share(scenario_name, window_number, total_windows):
    """
    How far the true rule has moved from the original rule towards the new rule.
    0.0 = original rule, 1.0 = completely new rule.
    Only S4 uses this; it grows evenly: W1 = 0.2 ... W5 = 1.0
    """
    if scenario_name == "S4_concept_drift":
        share = window_number / total_windows
        return share
    return 0.0


def get_data_quality_settings(scenario_name, window_number):
    """Return how much missing data, corrupted data and extra noise to add."""
    settings = {
        "missing_share": 0.0,
        "outlier_share": 0.0,
        "noise_strength_in_std": 0.0,
    }
    if scenario_name == "S5_data_quality_decay":
        settings["missing_share"] = MISSING_SHARE_PER_WINDOW * window_number
        settings["outlier_share"] = OUTLIER_SHARE_PER_WINDOW * window_number
        settings["noise_strength_in_std"] = NOISE_STRENGTH_PER_WINDOW * window_number
    return settings


def get_expected_effect(scenario_name):
    """A short plain-English description of what the scenario should do to a model."""
    expected_effects = {
        "S1_stable": "No change. A model should keep its performance.",
        "S2_gradual_drift": "Inputs move steadily outside their normal range. Performance should fall more each window.",
        "S3_sudden_drift": "Inputs jump outside their normal range at one window. Performance should drop from that window.",
        "S4_concept_drift": "Inputs look the same but their link to the target changes. Performance should fall while input drift tests stay quiet.",
        "S5_data_quality_decay": "Rising missing, corrupted and noisy values. Performance should fall.",
        "S6_benign_shift": "Inputs move but stay inside the normal range and the true rule is unchanged. Performance should hold; any alarm is a false alarm.",
    }
    return expected_effects[scenario_name]


def describe_scenario_change(profile, scenario_name, window_number,
                             sudden_drift_start_window, total_windows):
    """
    Return a dictionary describing exactly what was changed in one window.
    This is the 'ground truth' stored in the manifest, so every result
    can later be checked against what really happened.
    """
    shift_in_std = get_mean_shift_in_std(scenario_name, window_number, sudden_drift_start_window)
    concept_share = get_concept_drift_share(scenario_name, window_number, total_windows)
    quality_settings = get_data_quality_settings(scenario_name, window_number)

    if scenario_name == "S6_benign_shift":
        features_that_move = profile["seasonal_features"]
    else:
        features_that_move = profile["drifting_features"]

    drifting_feature_text = ""
    if shift_in_std != 0.0:
        parts = []
        for feature_name, direction in features_that_move.items():
            signed_shift = round(direction * shift_in_std, 3)
            parts.append(f"{feature_name} ({signed_shift:+} std)")
        drifting_feature_text = "; ".join(parts)

    description = {
        "profile_name": profile["profile_name"],
        "scenario_name": scenario_name,
        "window_number": window_number,
        "mean_shift_in_std": round(shift_in_std, 3),
        "shifted_features": drifting_feature_text,
        "concept_drift_share": round(concept_share, 3),
        "missing_share": round(quality_settings["missing_share"], 3),
        "outlier_share": round(quality_settings["outlier_share"], 3),
        "noise_strength_in_std": round(quality_settings["noise_strength_in_std"], 3),
        "expected_effect": get_expected_effect(scenario_name),
    }
    return description
