"""
generator.py

Creates the synthetic data for every profile and scenario.

Main functions used by the rest of the project:
    generate_reference_data(...)    -> the "normal" period W0
    split_reference_data(...)       -> splits W0 into training rows and reference-holdout rows
    generate_monitoring_window(...) -> one monitoring window (W1..W5) for one scenario
    build_experiment_dataset(...)   -> everything one experiment needs, in one dictionary

Important design rules:
  * Reproducible: the same seed always gives exactly the same data.
  * The target is always created from the CLEAN feature values using the true rule.
    In S5 the corruption is added afterwards, because in real life the world
    behaves normally - it is only our recorded data that gets worse.
  * Every window gets its own random generator, built from
    (seed, profile number, scenario number, window number),
    so windows never depend on each other.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ddi.config_loader import get_row_counts
from ddi.data.profiles import get_feature_names, get_profile, get_profile_number
from ddi.data.scenarios import (
    get_concept_drift_share,
    get_data_quality_settings,
    get_mean_shift_in_std,
)

# A fixed number for each scenario, used only to build random seeds.
# 0 is reserved for the reference period W0.
SCENARIO_NUMBERS = {
    "reference": 0,
    "S1_stable": 1,
    "S2_gradual_drift": 2,
    "S3_sudden_drift": 3,
    "S4_concept_drift": 4,
    "S5_data_quality_decay": 5,
    "S6_benign_shift": 6,
}

TARGET_COLUMN_NAME = "target"


def create_random_generator(seed, profile_name, scenario_name, window_number):
    """Build a random number generator that is unique to one profile/scenario/window."""
    profile_number = get_profile_number(profile_name)
    scenario_number = SCENARIO_NUMBERS[scenario_name]
    seed_parts = [seed, profile_number, scenario_number, window_number]
    random_generator = np.random.default_rng(seed_parts)
    return random_generator


def standardise_feature_values(feature_values, feature):
    """Turn raw values into z-scores using the feature's normal mean and std."""
    z_values = (feature_values - feature["mean"]) / feature["std"]
    return z_values


def generate_feature_values(profile, number_of_rows, random_generator, mean_shift_in_std_by_feature):
    """
    Create the feature columns.

    mean_shift_in_std_by_feature: a dictionary like {"credit_score": -1.2}
    meaning "move the average of credit_score down by 1.2 std".
    Features not in the dictionary keep their normal average.
    """
    feature_columns = {}

    for feature in profile["features"]:
        feature_name = feature["name"]

        shift_in_std = 0.0
        if feature_name in mean_shift_in_std_by_feature:
            shift_in_std = mean_shift_in_std_by_feature[feature_name]

        shifted_mean = feature["mean"] + shift_in_std * feature["std"]

        values = random_generator.normal(loc=shifted_mean, scale=feature["std"], size=number_of_rows)

        # Keep values physically possible (e.g. no negative income)
        values = np.clip(values, feature["min"], feature["max"])

        if feature["is_integer"]:
            values = np.round(values)

        feature_columns[feature_name] = values

    features_table = pd.DataFrame(feature_columns)
    return features_table


def mix_feature_weights(original_weights, new_weights, share_of_new_rule):
    """
    Blend the original true rule and the new (concept-drift) rule.
    share_of_new_rule = 0.0 gives the original rule, 1.0 gives the new rule.
    """
    mixed_weights = {}
    for feature_name in original_weights:
        original_weight = original_weights[feature_name]
        new_weight = new_weights[feature_name]
        mixed_weight = (1 - share_of_new_rule) * original_weight + share_of_new_rule * new_weight
        mixed_weights[feature_name] = mixed_weight
    return mixed_weights


def compute_target(features_table, profile, feature_weights, random_generator):
    """Apply the true rule to the (clean) features and return the target values."""
    number_of_rows = len(features_table)
    signal = np.full(number_of_rows, float(profile["base_value"]))

    # Straight-line part: weight x z-score for every feature
    for feature in profile["features"]:
        feature_name = feature["name"]
        z_values = standardise_feature_values(features_table[feature_name].to_numpy(dtype=float), feature)
        signal = signal + feature_weights[feature_name] * z_values

    # Curved part: one feature also has a quadratic effect
    quadratic_feature_name = profile["quadratic_feature"]
    for feature in profile["features"]:
        if feature["name"] == quadratic_feature_name:
            z_values = standardise_feature_values(features_table[quadratic_feature_name].to_numpy(dtype=float), feature)
            signal = signal + profile["quadratic_weight"] * (z_values * z_values - 1)

    if profile["task_type"] == "classification":
        probability_of_positive_class = 1 / (1 + np.exp(-signal))
        random_numbers = random_generator.uniform(0, 1, number_of_rows)
        target_values = (random_numbers < probability_of_positive_class).astype(int)
    else:
        noise = random_generator.normal(0, profile["noise_std"], number_of_rows)
        target_values = np.round(signal + noise, 2)

    return target_values


def apply_data_quality_decay(features_table, profile, quality_settings, random_generator):
    """
    Make the recorded data worse (used in S5):
      1. add extra random noise to every value
      2. replace some values with impossible values (3 x the feature maximum)
      3. delete some values (set them to missing / NaN)
    """
    corrupted_table = features_table.copy()
    number_of_rows = len(corrupted_table)

    for feature in profile["features"]:
        feature_name = feature["name"]
        column_values = corrupted_table[feature_name].to_numpy(dtype=float).copy()

        # 1. extra noise
        noise_strength = quality_settings["noise_strength_in_std"]
        if noise_strength > 0:
            extra_noise = random_generator.normal(0, noise_strength * feature["std"], number_of_rows)
            column_values = column_values + extra_noise

        # 2. impossible values
        number_of_outliers = int(round(quality_settings["outlier_share"] * number_of_rows))
        if number_of_outliers > 0:
            outlier_positions = random_generator.choice(number_of_rows, size=number_of_outliers, replace=False)
            column_values[outlier_positions] = feature["max"] * 3

        # 3. missing values
        number_of_missing = int(round(quality_settings["missing_share"] * number_of_rows))
        if number_of_missing > 0:
            missing_positions = random_generator.choice(number_of_rows, size=number_of_missing, replace=False)
            column_values[missing_positions] = np.nan

        corrupted_table[feature_name] = column_values

    return corrupted_table


def generate_reference_data(profile_name, seed, number_of_rows):
    """Create the reference period W0: normal data, original true rule."""
    profile = get_profile(profile_name)
    random_generator = create_random_generator(seed, profile_name, "reference", 0)

    features_table = generate_feature_values(profile, number_of_rows, random_generator, {})
    target_values = compute_target(features_table, profile, profile["feature_weights"], random_generator)

    reference_table = features_table.copy()
    reference_table[TARGET_COLUMN_NAME] = target_values
    return reference_table


def split_reference_data(reference_table, training_share, seed, task_type):
    """
    Split W0 into:
      training rows          -> used to train the models
      reference-holdout rows -> the 'normal' baseline that windows are compared with
    The model never sees the holdout rows during training.
    For classification the split keeps the same share of 0s and 1s in both parts.
    """
    stratify_column = None
    if task_type == "classification":
        stratify_column = reference_table[TARGET_COLUMN_NAME]

    training_table, holdout_table = train_test_split(
        reference_table,
        train_size=training_share,
        random_state=seed,
        stratify=stratify_column,
    )
    training_table = training_table.reset_index(drop=True)
    holdout_table = holdout_table.reset_index(drop=True)
    return training_table, holdout_table


def generate_monitoring_window(profile_name, scenario_name, window_number, seed, number_of_rows,
                               sudden_drift_start_window=3, total_windows=5):
    """Create one monitoring window (W1..W5) for one scenario."""
    profile = get_profile(profile_name)
    random_generator = create_random_generator(seed, profile_name, scenario_name, window_number)

    # Step 1: decide which features move, and how far, in this window.
    #   S2 and S3 move the harmful "drifting_features".
    #   S6 moves the harmless "seasonal_features".
    shift_in_std = get_mean_shift_in_std(scenario_name, window_number, sudden_drift_start_window)
    if scenario_name == "S6_benign_shift":
        features_that_move = profile["seasonal_features"]
    else:
        features_that_move = profile["drifting_features"]

    mean_shift_in_std_by_feature = {}
    for feature_name, direction in features_that_move.items():
        mean_shift_in_std_by_feature[feature_name] = direction * shift_in_std

    # Step 2: create clean feature values
    features_table = generate_feature_values(profile, number_of_rows, random_generator,
                                             mean_shift_in_std_by_feature)

    # Step 3: decide which true rule applies (changes only in S4)
    share_of_new_rule = get_concept_drift_share(scenario_name, window_number, total_windows)
    current_weights = mix_feature_weights(profile["feature_weights"],
                                          profile["concept_drift_feature_weights"],
                                          share_of_new_rule)

    # Step 4: create the target from the CLEAN features
    target_values = compute_target(features_table, profile, current_weights, random_generator)

    # Step 5: damage the recorded features (only does something in S5)
    quality_settings = get_data_quality_settings(scenario_name, window_number)
    observed_features_table = apply_data_quality_decay(features_table, profile,
                                                       quality_settings, random_generator)

    window_table = observed_features_table.copy()
    window_table[TARGET_COLUMN_NAME] = target_values
    return window_table


def build_experiment_dataset(profile_name, scenario_name, seed, configuration):
    """
    Build everything one experiment needs:
        training data, reference-holdout data and the 5 monitoring windows.
    Row counts come from the config file (development or final mode).
    """
    profile = get_profile(profile_name)
    reference_rows, window_rows = get_row_counts(configuration)
    total_windows = configuration["monitoring_windows"]
    sudden_drift_start_window = configuration["sudden_drift_starts_at_window"]
    training_share = configuration["reference_split"]["training_share"]

    reference_table = generate_reference_data(profile_name, seed, reference_rows)
    training_table, holdout_table = split_reference_data(reference_table, training_share,
                                                         seed, profile["task_type"])

    monitoring_windows = {}
    for window_number in range(1, total_windows + 1):
        window_table = generate_monitoring_window(
            profile_name=profile_name,
            scenario_name=scenario_name,
            window_number=window_number,
            seed=seed,
            number_of_rows=window_rows,
            sudden_drift_start_window=sudden_drift_start_window,
            total_windows=total_windows,
        )
        monitoring_windows[window_number] = window_table

    experiment_dataset = {
        "profile_name": profile_name,
        "scenario_name": scenario_name,
        "seed": seed,
        "task_type": profile["task_type"],
        "feature_names": get_feature_names(profile_name),
        "training_data": training_table,
        "reference_holdout_data": holdout_table,
        "monitoring_windows": monitoring_windows,
    }
    return experiment_dataset
