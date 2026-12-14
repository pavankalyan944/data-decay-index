"""
Section 4 checks: calibration, normalisation, the composite DDI, levels,
diagnoses and explanations.
"""

import math

import pytest

from ddi.config_loader import load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.dimensions.common import DIMENSION_NAMES
from ddi.dimensions.monitor import build_reference_context, measure_all_dimensions
from ddi.models.trainer import train_model
from ddi.scoring.calibration import calibrate_reference_context, summarise_null_distribution
from ddi.scoring.ddi_calculator import (
    combine_dimension_scores,
    flatten_score_result,
    get_ddi_level,
    score_window,
)
from ddi.scoring.normalisation import get_effective_anchor, normalise_raw_score

CONFIGURATION = load_configuration()
TEST_SEED = 11
EQUAL_WEIGHTS = CONFIGURATION["dimension_weights"]


# ---------- normalisation ----------

def test_noise_level_gives_zero_and_anchor_gives_hundred():
    assert normalise_raw_score(0.05, noise_level=0.05, anchor=0.25) == 0.0
    assert normalise_raw_score(0.25, noise_level=0.05, anchor=0.25) == 100.0
    assert normalise_raw_score(0.15, noise_level=0.05, anchor=0.25) == pytest.approx(50.0)


def test_scores_are_kept_between_zero_and_hundred():
    assert normalise_raw_score(-1.0, noise_level=0.05, anchor=0.25) == 0.0
    assert normalise_raw_score(99.0, noise_level=0.05, anchor=0.25) == 100.0


def test_nan_raw_score_stays_nan():
    assert math.isnan(normalise_raw_score(float("nan"), noise_level=0.05, anchor=0.25))


def test_noisy_dimension_gets_a_higher_anchor():
    # Noise 0.8 is close to the anchor 1.0, so the anchor is raised to 2 x 0.8 = 1.6
    assert get_effective_anchor(1.0, 0.8) == pytest.approx(1.6)
    assert get_effective_anchor(0.25, 0.01) == 0.25


# ---------- combining dimensions ----------

def test_ddi_is_weighted_average_when_all_available():
    scores = {"D1_distribution": 100, "D2_feature_relevance": 0, "D3_feature_target": 50,
              "D4_performance": 50, "D5_uncertainty": 0}
    available = {name: True for name in DIMENSION_NAMES}
    ddi_score, used_weights, coverage = combine_dimension_scores(scores, available, EQUAL_WEIGHTS)
    assert ddi_score == pytest.approx(40.0)
    assert coverage == pytest.approx(1.0)


def test_unavailable_dimensions_are_excluded_not_counted_as_zero():
    scores = {"D1_distribution": 80, "D2_feature_relevance": float("nan"), "D3_feature_target": float("nan"),
              "D4_performance": float("nan"), "D5_uncertainty": 40}
    available = {"D1_distribution": True, "D2_feature_relevance": False, "D3_feature_target": False,
                 "D4_performance": False, "D5_uncertainty": True}
    ddi_score, used_weights, coverage = combine_dimension_scores(scores, available, EQUAL_WEIGHTS)

    assert ddi_score == pytest.approx(60.0)          # average of 80 and 40, NOT (80 + 40) / 5 = 24
    assert used_weights["D1_distribution"] == pytest.approx(0.5)
    assert used_weights["D4_performance"] == 0.0
    assert coverage == pytest.approx(0.4)


def test_no_available_dimension_gives_nan_ddi():
    scores = {name: float("nan") for name in DIMENSION_NAMES}
    available = {name: False for name in DIMENSION_NAMES}
    ddi_score, used_weights, coverage = combine_dimension_scores(scores, available, EQUAL_WEIGHTS)
    assert math.isnan(ddi_score)
    assert coverage == 0.0


def test_levels_follow_config_thresholds():
    assert get_ddi_level(10, CONFIGURATION) == "STABLE"
    assert get_ddi_level(25, CONFIGURATION) == "WATCH"
    assert get_ddi_level(49.9, CONFIGURATION) == "WATCH"
    assert get_ddi_level(50, CONFIGURATION) == "ALERT"
    assert get_ddi_level(float("nan"), CONFIGURATION) == "NOT AVAILABLE"


def test_null_summary_uses_median_and_95th_percentile():
    summary = summarise_null_distribution({"D1_distribution": list(range(101))})
    assert summary["D1_distribution"]["null_median"] == pytest.approx(50.0)
    assert summary["D1_distribution"]["null_p95"] == pytest.approx(95.0)


# ---------- full pipeline on real scenario data ----------

@pytest.fixture(scope="module")
def credit_setup():
    stable_experiment = build_experiment_dataset("credit_default", "S1_stable", TEST_SEED, CONFIGURATION)
    model_bundle = train_model("gradient_boosting", "classification", stable_experiment["training_data"],
                               stable_experiment["feature_names"], "credit_default", TEST_SEED)
    holdout_table = stable_experiment["reference_holdout_data"]
    reference_context = build_reference_context(model_bundle, holdout_table, TEST_SEED)
    window_rows = len(stable_experiment["monitoring_windows"][1])
    calibration = calibrate_reference_context(reference_context, holdout_table, window_rows, CONFIGURATION)
    return reference_context, calibration


def score_scenario_window(credit_setup, scenario_name, window_number, labels_available=True):
    reference_context, calibration = credit_setup
    experiment = build_experiment_dataset("credit_default", scenario_name, TEST_SEED, CONFIGURATION)
    measurement = measure_all_dimensions(reference_context, experiment["monitoring_windows"][window_number],
                                         labels_available)
    return score_window(measurement, calibration, CONFIGURATION)


def test_calibration_noise_levels_are_sensible(credit_setup):
    reference_context, calibration = credit_setup
    summary = calibration["summary"]
    for dimension_name in DIMENSION_NAMES:
        assert summary[dimension_name]["null_samples"] > 0
        assert summary[dimension_name]["null_p95"] >= summary[dimension_name]["null_median"]
    # The duplicate-row fix keeps D3's noise level far below the old (wrong) value of ~2.4
    assert summary["D3_feature_target"]["null_median"] < 1.0


def test_stable_window_is_stable(credit_setup):
    result = score_scenario_window(credit_setup, "S1_stable", 5)
    assert result["ddi_score"] < 25
    assert result["ddi_level"] == "STABLE"
    assert result["diagnosis_code"] == "STABLE"
    assert result["evidence_coverage"] == pytest.approx(1.0)


def test_concept_drift_raises_alert_with_correct_diagnosis(credit_setup):
    result = score_scenario_window(credit_setup, "S4_concept_drift", 5)
    assert result["ddi_level"] == "ALERT"
    assert result["diagnosis_code"] == "CONCEPT_DRIFT"
    assert result["dimension_scores"]["D1_distribution"] < 25


def test_sudden_drift_is_picked_up_at_window_three(credit_setup):
    before = score_scenario_window(credit_setup, "S3_sudden_drift", 2)
    after = score_scenario_window(credit_setup, "S3_sudden_drift", 3)
    assert before["ddi_level"] == "STABLE"
    assert after["ddi_level"] in ["WATCH", "ALERT"]
    assert after["ddi_score"] > before["ddi_score"] + 25
    assert after["diagnosis_code"] == "HARMFUL_DATA_DRIFT"
    assert after["dimension_scores"]["D1_distribution"] > 90


def test_data_quality_decay_is_diagnosed(credit_setup):
    result = score_scenario_window(credit_setup, "S5_data_quality_decay", 5)
    assert result["diagnosis_code"] == "DATA_QUALITY"
    assert result["data_quality_warning"] != ""


def test_label_free_mode_uses_only_d1_and_d5(credit_setup):
    result = score_scenario_window(credit_setup, "S2_gradual_drift", 3, labels_available=False)
    assert result["evidence_coverage"] == pytest.approx(0.4)
    assert result["dimension_available"]["D4_performance"] is False
    assert result["diagnosis_code"] == "UNCONFIRMED_DRIFT"
    assert result["ddi_level"] == "ALERT"


def test_label_free_mode_cannot_see_concept_drift(credit_setup):
    # Important limitation (answers RQ2): without labels, concept drift is invisible
    result = score_scenario_window(credit_setup, "S4_concept_drift", 5, labels_available=False)
    assert result["ddi_level"] == "STABLE"
    assert result["diagnosis_code"] == "NO_SIGN_OF_DECAY_YET"


def test_explanation_lines_are_complete(credit_setup):
    result = score_scenario_window(credit_setup, "S4_concept_drift", 5)
    all_text = " ".join(result["explanation_lines"])
    assert result["explanation_lines"][0].startswith("DDI = ")
    assert "Diagnosis: Concept drift" in all_text
    assert "ROC-AUC went from" in all_text
    assert "Evidence coverage: 100%" in all_text
    for dimension_label in ["D1", "D2", "D3", "D4", "D5"]:
        assert dimension_label in all_text


def test_change_from_previous_window(credit_setup):
    reference_context, calibration = credit_setup
    experiment = build_experiment_dataset("credit_default", "S3_sudden_drift", TEST_SEED, CONFIGURATION)
    window_two = measure_all_dimensions(reference_context, experiment["monitoring_windows"][2])
    window_three = measure_all_dimensions(reference_context, experiment["monitoring_windows"][3])
    result_two = score_window(window_two, calibration, CONFIGURATION)
    result_three = score_window(window_three, calibration, CONFIGURATION, previous_score_result=result_two)

    assert result_three["change_from_previous"] > 25
    assert result_three["biggest_mover"] in DIMENSION_NAMES
    assert "Change since previous window" in " ".join(result_three["explanation_lines"])


def test_custom_weights_change_the_ddi(credit_setup):
    reference_context, calibration = credit_setup
    experiment = build_experiment_dataset("credit_default", "S4_concept_drift", TEST_SEED, CONFIGURATION)
    measurement = measure_all_dimensions(reference_context, experiment["monitoring_windows"][5])
    performance_only = {"D1_distribution": 0.0, "D2_feature_relevance": 0.0, "D3_feature_target": 0.0,
                        "D4_performance": 1.0, "D5_uncertainty": 0.0}
    result = score_window(measurement, calibration, CONFIGURATION, weights=performance_only)
    assert result["ddi_score"] == pytest.approx(result["dimension_scores"]["D4_performance"])


def test_flattened_row(credit_setup):
    result = score_scenario_window(credit_setup, "S1_stable", 1)
    row = flatten_score_result(result, {"profile_name": "credit_default"})
    assert row["profile_name"] == "credit_default"
    assert "ddi_score" in row and "diagnosis_code" in row
    for dimension_name in DIMENSION_NAMES:
        assert f"{dimension_name}_score" in row


def test_watch_level_without_a_severe_dimension_is_minor_changes():
    from ddi.scoring.explanations import diagnose_decay_type
    moderate_scores = {"D1_distribution": 30.0, "D2_feature_relevance": 40.0, "D3_feature_target": 35.0,
                       "D4_performance": 40.0, "D5_uncertainty": 10.0}
    available = {name: True for name in DIMENSION_NAMES}
    empty_measurement = {"dimension_results": {"D1_distribution": {"is_available": False}}}
    assert diagnose_decay_type(moderate_scores, available, empty_measurement, ddi_score=31) == "MINOR_CHANGES"
    assert diagnose_decay_type(moderate_scores, available, empty_measurement, ddi_score=10) == "STABLE"
