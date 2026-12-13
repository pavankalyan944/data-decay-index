"""
Section 5 checks: alert methods, evaluation metrics, lead time, ablation and
one small end-to-end experiment run.
"""

import math

import pandas as pd
import pytest

from ddi.config_loader import load_configuration
from ddi.dimensions.common import DIMENSION_NAMES
from ddi.experiments.analysis import calculate_alert_metrics, calculate_lead_time_for_run
from ddi.experiments.experiment_runner import (
    is_change_injected,
    make_label_free_measurement,
    run_profile_and_seed,
)
from ddi.experiments.methods import (
    add_ablation_columns,
    add_method_alert_columns,
    build_ablation_weight_sets,
    recalculate_ddi,
)

CONFIGURATION = load_configuration()


def make_row(**values):
    """A fake result row with sensible defaults, for testing the methods."""
    row = {
        "max_psi": 0.0, "ks_share_significant": 0.0, "ddi_label_free": 0.0, "ddi_full": 0.0,
        "D1_distribution_score": 0.0, "D2_feature_relevance_score": 0.0, "D3_feature_target_score": 0.0,
        "D4_performance_score": 0.0, "D5_uncertainty_score": 0.0,
    }
    for key, value in values.items():
        row[key] = value
    return row


# ---------- metrics ----------

def test_alert_metrics_on_a_simple_example():
    alerts = [True, True, False, False, True]
    truth = [True, False, True, False, True]
    metrics = calculate_alert_metrics(alerts, truth)
    assert metrics["true_positives"] == 2
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["detection_rate"] == pytest.approx(2 / 3)
    assert metrics["false_alarm_rate"] == pytest.approx(1 / 2)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 / 3)


def test_alert_metrics_when_nothing_is_alerted():
    metrics = calculate_alert_metrics([False, False], [True, False])
    assert metrics["detection_rate"] == 0.0
    assert math.isnan(metrics["precision"])
    assert metrics["f1"] == 0.0


def test_lead_time_early_on_time_late_and_missed():
    def run(decay, alert):
        return pd.DataFrame({"window_number": [1, 2, 3, 4, 5], "is_true_decay": decay, "my_alert": alert})

    early = calculate_lead_time_for_run(run([False, False, True, True, True], [False, True, True, True, True]), "my_alert")
    on_time = calculate_lead_time_for_run(run([False, False, True, True, True], [False, False, True, True, True]), "my_alert")
    late = calculate_lead_time_for_run(run([False, True, True, True, True], [False, False, False, True, True]), "my_alert")
    missed = calculate_lead_time_for_run(run([False, False, True, True, True], [False] * 5), "my_alert")
    no_decay = calculate_lead_time_for_run(run([False] * 5, [True] * 5), "my_alert")

    assert early["lead_time"] == 1
    assert on_time["lead_time"] == 0
    assert late["lead_time"] == -2
    assert missed["lead_time"] is None
    assert no_decay is None


# ---------- methods ----------

def test_method_alert_rules():
    rows = pd.DataFrame([
        make_row(max_psi=0.30),                         # PSI alert only
        make_row(ks_share_significant=0.5),             # KS alert only
        make_row(ddi_full=55, D4_performance_score=80),  # full DDI + performance
        make_row(ddi_label_free=49.9),                  # just below threshold
        make_row(max_psi=float("nan")),                 # missing never alerts
    ])
    table = add_method_alert_columns(rows)
    assert table["alert_psi_baseline"].tolist() == [True, False, False, False, False]
    assert table["alert_ks_baseline"].tolist() == [False, True, False, False, False]
    assert table["alert_ddi_full"].tolist() == [False, False, True, False, False]
    assert table["alert_performance_only"].tolist() == [False, False, True, False, False]
    assert table["alert_ddi_label_free"].tolist() == [False, False, False, False, False]


def test_ablation_weight_sets_add_up_to_one():
    for variant_name, weights in build_ablation_weight_sets().items():
        assert sum(weights.values()) == pytest.approx(1.0), variant_name


def test_recalculated_ddi_skips_unavailable_dimensions():
    row = make_row(D1_distribution_score=80, D2_feature_relevance_score=float("nan"),
                   D3_feature_target_score=float("nan"), D4_performance_score=float("nan"),
                   D5_uncertainty_score=40)
    equal_weights = build_ablation_weight_sets()["Equal weights (DDI full)"]
    assert recalculate_ddi(row, equal_weights) == pytest.approx(60.0)


def test_without_d4_variant_ignores_performance():
    row = make_row(D1_distribution_score=0, D2_feature_relevance_score=0, D3_feature_target_score=0,
                   D4_performance_score=100, D5_uncertainty_score=0)
    weights = build_ablation_weight_sets()["Without D4"]
    assert recalculate_ddi(row, weights) == 0.0


def test_any_dimension_severe_variant():
    rows = pd.DataFrame([make_row(D2_feature_relevance_score=80), make_row(D2_feature_relevance_score=70)])
    table = add_ablation_columns(rows)
    assert table["ablation_alert_Any dimension >= 75"].tolist() == [True, False]


# ---------- runner helpers ----------

def test_change_injected_ground_truth():
    assert is_change_injected("S1_stable", 5, CONFIGURATION) is False
    assert is_change_injected("S6_benign_shift", 2, CONFIGURATION) is False
    assert is_change_injected("S3_sudden_drift", 2, CONFIGURATION) is False
    assert is_change_injected("S3_sudden_drift", 3, CONFIGURATION) is True
    assert is_change_injected("S4_concept_drift", 1, CONFIGURATION) is True


def test_label_free_copy_does_not_change_the_original():
    measurement = {
        "labels_available": True,
        "dimension_results": {name: {"is_available": True, "raw_score": 1.0} for name in DIMENSION_NAMES},
    }
    label_free = make_label_free_measurement(measurement)
    assert label_free["labels_available"] is False
    assert label_free["dimension_results"]["D4_performance"]["is_available"] is False
    assert label_free["dimension_results"]["D1_distribution"]["is_available"] is True
    # the original measurement is untouched
    assert measurement["dimension_results"]["D4_performance"]["is_available"] is True


# ---------- small end-to-end run ----------

def test_small_end_to_end_run():
    small_configuration = load_configuration()
    small_configuration["run_mode"] = "development"
    small_configuration["row_counts"]["development"] = {"reference_rows": 1500, "window_rows": 300}
    small_configuration["null_bootstrap_samples"]["development"] = 3
    small_configuration["models"]["classification"] = ["logistic_regression"]

    rows = run_profile_and_seed("customer_churn", 11, small_configuration)
    table = pd.DataFrame(rows)

    # 1 model x 6 scenarios x 5 windows
    assert len(table) == 30
    expected_columns = ["ddi_full", "ddi_label_free", "is_true_decay", "relative_performance_drop",
                        "max_psi", "ks_share_significant", "diagnosis_full"]
    for column_name in expected_columns:
        assert column_name in table.columns
    for dimension_name in DIMENSION_NAMES:
        assert f"{dimension_name}_score" in table.columns
    assert table["ddi_full"].between(0, 100).all()
