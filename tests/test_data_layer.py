"""
Section 1 checks: the synthetic data generator.

Each test confirms one promise the data layer makes, so later sections
can rely on it without re-checking.
"""

import numpy as np
import pytest

from ddi.config_loader import get_all_profile_names, load_configuration
from ddi.data.generator import (
    build_experiment_dataset,
    generate_monitoring_window,
    generate_reference_data,
    split_reference_data,
)
from ddi.data.profiles import get_feature_names, get_profile

CONFIGURATION = load_configuration()
ALL_PROFILE_NAMES = get_all_profile_names(CONFIGURATION)
TEST_SEED = 11
TEST_ROWS = 2000


def get_feature(profile_name, feature_name):
    """Small helper: return the definition of one feature."""
    profile = get_profile(profile_name)
    for feature in profile["features"]:
        if feature["name"] == feature_name:
            return feature
    raise ValueError(feature_name)


def shift_of_feature_in_std(profile_name, window_table, feature_name):
    """How far (in std) the window's average has moved from the feature's normal mean."""
    feature = get_feature(profile_name, feature_name)
    window_average = window_table[feature_name].mean()
    shift = (window_average - feature["mean"]) / feature["std"]
    return shift


# ---------- basic shape and quality ----------

@pytest.mark.parametrize("profile_name", ALL_PROFILE_NAMES)
def test_reference_data_has_right_shape_and_no_missing_values(profile_name):
    reference_table = generate_reference_data(profile_name, TEST_SEED, TEST_ROWS)
    expected_columns = get_feature_names(profile_name) + ["target"]

    assert len(reference_table) == TEST_ROWS
    assert list(reference_table.columns) == expected_columns
    assert reference_table.isna().sum().sum() == 0


@pytest.mark.parametrize("profile_name", ALL_PROFILE_NAMES)
def test_values_stay_inside_allowed_range_in_clean_data(profile_name):
    reference_table = generate_reference_data(profile_name, TEST_SEED, TEST_ROWS)
    profile = get_profile(profile_name)
    for feature in profile["features"]:
        assert reference_table[feature["name"]].min() >= feature["min"]
        assert reference_table[feature["name"]].max() <= feature["max"]


@pytest.mark.parametrize("profile_name", ["credit_default", "customer_churn", "predictive_maintenance"])
def test_classification_targets_are_balanced_enough(profile_name):
    reference_table = generate_reference_data(profile_name, TEST_SEED, TEST_ROWS)
    positive_share = reference_table["target"].mean()
    assert set(reference_table["target"].unique()) == {0, 1}
    assert 0.10 <= positive_share <= 0.50


# ---------- reproducibility ----------

def test_same_seed_gives_identical_data():
    first_table = generate_monitoring_window("credit_default", "S2_gradual_drift", 3, TEST_SEED, 500)
    second_table = generate_monitoring_window("credit_default", "S2_gradual_drift", 3, TEST_SEED, 500)
    assert first_table.equals(second_table)


def test_different_seeds_give_different_data():
    first_table = generate_reference_data("credit_default", 11, 500)
    second_table = generate_reference_data("credit_default", 22, 500)
    assert not first_table.equals(second_table)


# ---------- reference split ----------

def test_reference_split_sizes_and_no_overlap():
    reference_table = generate_reference_data("customer_churn", TEST_SEED, 1000)
    reference_table["row_id"] = np.arange(len(reference_table))

    training_table, holdout_table = split_reference_data(reference_table, 0.6, TEST_SEED, "classification")

    assert len(training_table) == 600
    assert len(holdout_table) == 400
    overlapping_rows = set(training_table["row_id"]).intersection(set(holdout_table["row_id"]))
    assert len(overlapping_rows) == 0


# ---------- each scenario does what it promises ----------

@pytest.mark.parametrize("profile_name", ALL_PROFILE_NAMES)
def test_s1_stable_does_not_move_features(profile_name):
    window_table = generate_monitoring_window(profile_name, "S1_stable", 5, TEST_SEED, TEST_ROWS)
    for feature_name in get_feature_names(profile_name):
        assert abs(shift_of_feature_in_std(profile_name, window_table, feature_name)) < 0.2


def test_s2_gradual_drift_grows_every_window():
    feature_name = "debt_to_income_ratio"
    shifts = []
    for window_number in range(1, 6):
        window_table = generate_monitoring_window("credit_default", "S2_gradual_drift",
                                                  window_number, TEST_SEED, TEST_ROWS)
        shifts.append(shift_of_feature_in_std("credit_default", window_table, feature_name))

    for position in range(1, 5):
        assert shifts[position] > shifts[position - 1]
    assert shifts[4] > 2.5


def test_s2_moves_features_in_the_profile_direction():
    window_table = generate_monitoring_window("credit_default", "S2_gradual_drift", 5, TEST_SEED, TEST_ROWS)
    # credit_score has direction -1, so it must go DOWN
    assert shift_of_feature_in_std("credit_default", window_table, "credit_score") < -2.5


def test_s3_sudden_drift_jumps_at_window_three():
    feature_name = "traffic_index"
    window_two = generate_monitoring_window("delivery_time", "S3_sudden_drift", 2, TEST_SEED, TEST_ROWS)
    window_three = generate_monitoring_window("delivery_time", "S3_sudden_drift", 3, TEST_SEED, TEST_ROWS)

    assert abs(shift_of_feature_in_std("delivery_time", window_two, feature_name)) < 0.2
    assert shift_of_feature_in_std("delivery_time", window_three, feature_name) > 2.0


def test_s4_concept_drift_keeps_features_but_changes_the_rule():
    reference_table = generate_reference_data("credit_default", TEST_SEED, 5000)
    window_table = generate_monitoring_window("credit_default", "S4_concept_drift", 5, TEST_SEED, 5000)

    # The inputs look the same...
    for feature_name in get_feature_names("credit_default"):
        assert abs(shift_of_feature_in_std("credit_default", window_table, feature_name)) < 0.2

    # ...but the link between credit_score and default has changed
    # (originally strongly negative, after concept drift slightly positive)
    reference_link = np.corrcoef(reference_table["credit_score"], reference_table["target"])[0, 1]
    window_link = np.corrcoef(window_table["credit_score"], window_table["target"])[0, 1]
    assert reference_link < -0.15
    assert window_link > reference_link + 0.15


def test_s5_data_quality_gets_worse_every_window():
    missing_shares = []
    for window_number in range(1, 6):
        window_table = generate_monitoring_window("housing_value", "S5_data_quality_decay",
                                                  window_number, TEST_SEED, TEST_ROWS)
        feature_columns = window_table[get_feature_names("housing_value")]
        missing_shares.append(feature_columns.isna().mean().mean())

    for position in range(1, 5):
        assert missing_shares[position] > missing_shares[position - 1]
    assert abs(missing_shares[4] - 0.15) < 0.01


def test_s5_contains_impossible_values():
    window_table = generate_monitoring_window("housing_value", "S5_data_quality_decay", 5, TEST_SEED, TEST_ROWS)
    feature = get_feature("housing_value", "floor_area_m2")
    assert window_table["floor_area_m2"].max() > feature["max"]


def test_s5_target_has_no_missing_values():
    window_table = generate_monitoring_window("energy_consumption", "S5_data_quality_decay", 5, TEST_SEED, TEST_ROWS)
    assert window_table["target"].isna().sum() == 0


@pytest.mark.parametrize("profile_name", ALL_PROFILE_NAMES)
def test_s6_benign_shift_stays_inside_normal_range(profile_name):
    profile = get_profile(profile_name)
    for window_number in range(1, 6):
        window_table = generate_monitoring_window(profile_name, "S6_benign_shift",
                                                  window_number, TEST_SEED, TEST_ROWS)
        for feature_name in profile["seasonal_features"]:
            assert abs(shift_of_feature_in_std(profile_name, window_table, feature_name)) < 0.9


def test_s6_moves_seasonal_features_not_drifting_features():
    profile = get_profile("credit_default")
    window_table = generate_monitoring_window("credit_default", "S6_benign_shift", 1, TEST_SEED, TEST_ROWS)
    for feature_name in profile["seasonal_features"]:
        assert abs(shift_of_feature_in_std("credit_default", window_table, feature_name)) > 0.3
    for feature_name in profile["drifting_features"]:
        assert abs(shift_of_feature_in_std("credit_default", window_table, feature_name)) < 0.2


# ---------- the complete experiment bundle ----------

@pytest.mark.parametrize("profile_name", ALL_PROFILE_NAMES)
@pytest.mark.parametrize("scenario_name", CONFIGURATION["scenarios"])
def test_every_profile_and_scenario_builds(profile_name, scenario_name):
    experiment_dataset = build_experiment_dataset(profile_name, scenario_name, TEST_SEED, CONFIGURATION)

    assert len(experiment_dataset["monitoring_windows"]) == CONFIGURATION["monitoring_windows"]
    assert len(experiment_dataset["training_data"]) > 0
    assert len(experiment_dataset["reference_holdout_data"]) > 0

    expected_columns = experiment_dataset["feature_names"] + ["target"]
    for window_table in experiment_dataset["monitoring_windows"].values():
        assert list(window_table.columns) == expected_columns
