"""
Section 3 checks: the five DDI dimensions.

Each dimension is checked against the scenario it is designed to catch,
and against the stable scenario where it should stay low.
"""

import math

import numpy as np
import pandas as pd
import pytest

from ddi.config_loader import load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.dimensions.common import DIMENSION_NAMES, total_variation_distance, turn_values_into_shares
from ddi.dimensions.d1_distribution import build_bin_edges, calculate_bin_shares, calculate_psi
from ddi.dimensions.d5_uncertainty import calculate_binary_entropy, calculate_expected_calibration_error
from ddi.dimensions.monitor import (
    build_reference_context,
    count_available_dimensions,
    flatten_measurement,
    measure_all_dimensions,
)
from ddi.models.trainer import train_model

CONFIGURATION = load_configuration()
TEST_SEED = 11


def build_context_and_data(profile_name, scenario_name, model_name):
    experiment_dataset = build_experiment_dataset(profile_name, scenario_name, TEST_SEED, CONFIGURATION)
    model_bundle = train_model(
        model_name=model_name,
        task_type=experiment_dataset["task_type"],
        training_table=experiment_dataset["training_data"],
        feature_names=experiment_dataset["feature_names"],
        profile_name=profile_name,
        seed=TEST_SEED,
    )
    reference_context = build_reference_context(model_bundle, experiment_dataset["reference_holdout_data"],
                                                TEST_SEED)
    return reference_context, experiment_dataset


def raw_score_at_window_five(reference_context, experiment_dataset, dimension_name):
    window_table = experiment_dataset["monitoring_windows"][5]
    measurement = measure_all_dimensions(reference_context, window_table, labels_available=True)
    return measurement["dimension_results"][dimension_name]["raw_score"]


# The training data is the same for every scenario, so one trained model is enough.
@pytest.fixture(scope="module")
def credit_context():
    reference_context, stable_experiment = build_context_and_data("credit_default", "S1_stable",
                                                                  "gradient_boosting")
    return reference_context


@pytest.fixture(scope="module")
def credit_experiments():
    experiments = {}
    for scenario_name in CONFIGURATION["scenarios"]:
        experiments[scenario_name] = build_experiment_dataset("credit_default", scenario_name,
                                                              TEST_SEED, CONFIGURATION)
    return experiments


# ---------- small building blocks ----------

def test_psi_is_zero_for_identical_shares():
    shares = np.array([0.1] * 10 + [0.0])
    assert calculate_psi(shares, shares) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_when_shares_move():
    reference_shares = np.array([0.1] * 10 + [0.0])
    small_move = np.array([0.08, 0.12] + [0.1] * 8 + [0.0])
    big_move = np.array([0.0] * 5 + [0.2] * 5 + [0.0])
    assert calculate_psi(reference_shares, big_move) > calculate_psi(reference_shares, small_move) > 0


def test_missing_values_get_their_own_bin():
    reference_values = np.arange(100, dtype=float)
    bin_edges = build_bin_edges(reference_values)
    window_values = np.array([1.0, 2.0, np.nan, np.nan])
    shares = calculate_bin_shares(window_values, bin_edges)
    assert shares[-1] == pytest.approx(0.5)
    assert shares.sum() == pytest.approx(1.0)


def test_entropy_is_one_for_coin_flip_and_zero_for_certain():
    entropy_values = calculate_binary_entropy([0.5, 0.0, 1.0])
    assert entropy_values[0] == pytest.approx(1.0)
    assert entropy_values[1] == pytest.approx(0.0, abs=1e-6)
    assert entropy_values[2] == pytest.approx(0.0, abs=1e-6)


def test_calibration_error_is_near_zero_for_honest_probabilities():
    random_generator = np.random.default_rng(0)
    probabilities = random_generator.uniform(0, 1, 50000)
    labels = (random_generator.uniform(0, 1, 50000) < probabilities).astype(int)
    assert calculate_expected_calibration_error(labels, probabilities) < 0.02


def test_shares_and_total_variation_distance():
    shares = turn_values_into_shares({"a": 3.0, "b": 1.0, "c": -2.0})
    assert shares == {"a": 0.75, "b": 0.25, "c": 0.0}
    assert total_variation_distance(shares, shares) == 0.0
    assert total_variation_distance({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}) == 1.0


# ---------- each dimension reacts to what it is designed for ----------

def test_d1_detects_gradual_drift_and_names_the_drifting_features(credit_context, credit_experiments):
    stable_score = raw_score_at_window_five(credit_context, credit_experiments["S1_stable"], "D1_distribution")
    drift_window = credit_experiments["S2_gradual_drift"]["monitoring_windows"][5]
    measurement = measure_all_dimensions(credit_context, drift_window)
    drift_result = measurement["dimension_results"]["D1_distribution"]

    assert stable_score < 0.10
    assert drift_result["raw_score"] > 0.25
    top_two_features = {drift_result["top_contributors"][0]["feature"],
                        drift_result["top_contributors"][1]["feature"]}
    assert top_two_features == {"debt_to_income_ratio", "credit_score"}


def test_d1_detects_data_quality_decay(credit_context, credit_experiments):
    quality_score = raw_score_at_window_five(credit_context, credit_experiments["S5_data_quality_decay"],
                                             "D1_distribution")
    assert quality_score > 0.25


def test_d1_stays_quiet_under_concept_drift(credit_context, credit_experiments):
    concept_score = raw_score_at_window_five(credit_context, credit_experiments["S4_concept_drift"],
                                             "D1_distribution")
    assert concept_score < 0.10


def test_d2_detects_concept_drift(credit_context, credit_experiments):
    stable_score = raw_score_at_window_five(credit_context, credit_experiments["S1_stable"],
                                            "D2_feature_relevance")
    concept_score = raw_score_at_window_five(credit_context, credit_experiments["S4_concept_drift"],
                                             "D2_feature_relevance")
    assert concept_score > stable_score + 0.15


def test_d3_detects_concept_drift(credit_context, credit_experiments):
    stable_score = raw_score_at_window_five(credit_context, credit_experiments["S1_stable"],
                                            "D3_feature_target")
    concept_score = raw_score_at_window_five(credit_context, credit_experiments["S4_concept_drift"],
                                             "D3_feature_target")
    assert concept_score > stable_score + 0.3


def test_d4_separates_stable_from_concept_drift(credit_context, credit_experiments):
    stable_score = raw_score_at_window_five(credit_context, credit_experiments["S1_stable"], "D4_performance")
    concept_score = raw_score_at_window_five(credit_context, credit_experiments["S4_concept_drift"],
                                             "D4_performance")
    assert stable_score < 0.10
    assert concept_score > 0.10


def test_d5_reacts_when_inputs_start_to_drift(credit_context, credit_experiments):
    stable_score = raw_score_at_window_five(credit_context, credit_experiments["S1_stable"], "D5_uncertainty")
    first_drift_window = credit_experiments["S2_gradual_drift"]["monitoring_windows"][1]
    measurement = measure_all_dimensions(credit_context, first_drift_window)
    drift_score = measurement["dimension_results"]["D5_uncertainty"]["raw_score"]
    assert stable_score < 0.10
    assert drift_score > stable_score + 0.10


def test_d5_catches_over_confidence_far_outside_normal_range():
    # Logistic regression extends its straight line, so far outside the normal range
    # it becomes MORE confident while being wrong. D5 counts this as a change too.
    reference_context, experiment_dataset = build_context_and_data("credit_default", "S2_gradual_drift",
                                                                   "logistic_regression")
    measurement = measure_all_dimensions(reference_context, experiment_dataset["monitoring_windows"][5])
    d5_result = measurement["dimension_results"]["D5_uncertainty"]

    assert d5_result["details"]["signed_relative_change"] < -0.30
    assert "over-confidence" in d5_result["details"]["direction"]
    assert d5_result["raw_score"] > 0.30
    assert measurement["dimension_results"]["D4_performance"]["raw_score"] > 0.10


# ---------- availability rules ----------

def test_without_labels_only_d1_and_d5_are_measured(credit_context, credit_experiments):
    window_table = credit_experiments["S2_gradual_drift"]["monitoring_windows"][3]
    measurement = measure_all_dimensions(credit_context, window_table, labels_available=False)
    results = measurement["dimension_results"]

    assert results["D1_distribution"]["is_available"] is True
    assert results["D5_uncertainty"]["is_available"] is True
    for dimension_name in ["D2_feature_relevance", "D3_feature_target", "D4_performance"]:
        assert results[dimension_name]["is_available"] is False
        assert math.isnan(results[dimension_name]["raw_score"])
        assert "labels" in results[dimension_name]["unavailable_reason"]
    assert count_available_dimensions(measurement) == 2


def test_tiny_window_makes_everything_unavailable(credit_context, credit_experiments):
    tiny_window = credit_experiments["S1_stable"]["monitoring_windows"][1].head(10)
    measurement = measure_all_dimensions(credit_context, tiny_window)
    assert count_available_dimensions(measurement) == 0
    assert measurement["sample_size_warning"] != ""


def test_small_window_gives_warning_but_is_measured(credit_context, credit_experiments):
    small_window = credit_experiments["S1_stable"]["monitoring_windows"][1].head(120)
    measurement = measure_all_dimensions(credit_context, small_window)
    assert "Small window" in measurement["sample_size_warning"]
    assert measurement["dimension_results"]["D1_distribution"]["is_available"] is True


def test_single_class_window_marks_label_dimensions_unavailable(credit_context, credit_experiments):
    window_table = credit_experiments["S1_stable"]["monitoring_windows"][1]
    only_zeros = window_table[window_table["target"] == 0].head(300)
    measurement = measure_all_dimensions(credit_context, only_zeros)
    results = measurement["dimension_results"]
    assert results["D4_performance"]["is_available"] is False
    assert results["D2_feature_relevance"]["is_available"] is False
    assert results["D1_distribution"]["is_available"] is True


# ---------- regression works end to end ----------

def test_regression_profile_measures_all_five_dimensions():
    reference_context, experiment_dataset = build_context_and_data("delivery_time", "S3_sudden_drift",
                                                                   "linear_regression")
    window_before_jump = experiment_dataset["monitoring_windows"][2]
    window_after_jump = experiment_dataset["monitoring_windows"][3]

    before = measure_all_dimensions(reference_context, window_before_jump)
    after = measure_all_dimensions(reference_context, window_after_jump)

    assert count_available_dimensions(after) == 5
    assert after["dimension_results"]["D1_distribution"]["raw_score"] > \
        before["dimension_results"]["D1_distribution"]["raw_score"] + 0.25
    assert after["dimension_results"]["D4_performance"]["raw_score"] > 0.10


def test_flattened_row_has_every_dimension():
    reference_context, experiment_dataset = build_context_and_data("housing_value", "S1_stable",
                                                                   "linear_regression")
    measurement = measure_all_dimensions(reference_context, experiment_dataset["monitoring_windows"][1])
    row = flatten_measurement(measurement, {"profile_name": "housing_value", "window_number": 1})
    assert row["profile_name"] == "housing_value"
    for dimension_name in DIMENSION_NAMES:
        assert f"{dimension_name}_raw" in row
        assert f"{dimension_name}_available" in row
    assert isinstance(pd.DataFrame([row]), pd.DataFrame)
