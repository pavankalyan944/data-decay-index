"""
Section 2 checks: model creation, training, prediction, evaluation and saving.
"""

import math

import numpy as np
import pytest

from ddi.config_loader import load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.models.evaluation import (
    calculate_classification_metrics,
    calculate_relative_performance_drop,
    is_true_decay,
)
from ddi.models.model_factory import create_model_pipeline, get_model_names_for_task
from ddi.models.model_storage import load_model_bundle, save_model_bundle
from ddi.models.trainer import (
    evaluate_model_over_windows,
    get_prediction_outputs,
    train_all_models_for_experiment,
    train_model,
)

CONFIGURATION = load_configuration()
TEST_SEED = 11


# Build the experiment data and train the models only ONCE for all tests in this file
# (a "module" fixture), because training takes a few seconds.

@pytest.fixture(scope="module")
def credit_experiment_concept_drift():
    return build_experiment_dataset("credit_default", "S4_concept_drift", TEST_SEED, CONFIGURATION)


@pytest.fixture(scope="module")
def credit_models(credit_experiment_concept_drift):
    return train_all_models_for_experiment(credit_experiment_concept_drift, CONFIGURATION,
                                           save_to_disk=False)


@pytest.fixture(scope="module")
def delivery_experiment_quality_decay():
    return build_experiment_dataset("delivery_time", "S5_data_quality_decay", TEST_SEED, CONFIGURATION)


@pytest.fixture(scope="module")
def delivery_models(delivery_experiment_quality_decay):
    return train_all_models_for_experiment(delivery_experiment_quality_decay, CONFIGURATION,
                                           save_to_disk=False)


# ---------- model factory ----------

def test_three_models_per_task_from_config():
    assert get_model_names_for_task("classification", CONFIGURATION) == [
        "logistic_regression", "random_forest", "gradient_boosting"]
    assert get_model_names_for_task("regression", CONFIGURATION) == [
        "linear_regression", "random_forest", "gradient_boosting"]


def test_pipeline_has_three_steps_in_order():
    pipeline = create_model_pipeline("random_forest", "classification", TEST_SEED)
    step_names = []
    for step_name, step_object in pipeline.steps:
        step_names.append(step_name)
    assert step_names == ["fill_missing_values", "rescale_features", "model"]


def test_unknown_model_name_raises_error():
    with pytest.raises(ValueError):
        create_model_pipeline("neural_network", "classification", TEST_SEED)


# ---------- training data does not depend on the scenario ----------

def test_training_data_is_identical_for_every_scenario():
    stable_experiment = build_experiment_dataset("housing_value", "S1_stable", TEST_SEED, CONFIGURATION)
    drift_experiment = build_experiment_dataset("housing_value", "S3_sudden_drift", TEST_SEED, CONFIGURATION)
    assert stable_experiment["training_data"].equals(drift_experiment["training_data"])
    assert stable_experiment["reference_holdout_data"].equals(drift_experiment["reference_holdout_data"])


# ---------- classification predictions ----------

def test_classification_probabilities_are_valid(credit_models, credit_experiment_concept_drift):
    holdout_table = credit_experiment_concept_drift["reference_holdout_data"]
    for model_bundle in credit_models.values():
        outputs = get_prediction_outputs(model_bundle, holdout_table)
        probabilities = outputs["positive_class_probabilities"]
        assert len(probabilities) == len(holdout_table)
        assert probabilities.min() >= 0.0
        assert probabilities.max() <= 1.0
        assert set(np.unique(outputs["predicted_labels"])).issubset({0, 1})


def test_classification_models_learn_something_useful(credit_models, credit_experiment_concept_drift):
    for model_bundle in credit_models.values():
        rows = evaluate_model_over_windows(model_bundle, credit_experiment_concept_drift, CONFIGURATION)
        reference_row = rows[0]
        assert reference_row["window_number"] == 0
        assert reference_row["primary_metric"] == "roc_auc"
        assert reference_row["primary_score"] > 0.75


def test_concept_drift_really_hurts_every_classification_model(credit_models,
                                                               credit_experiment_concept_drift):
    for model_bundle in credit_models.values():
        rows = evaluate_model_over_windows(model_bundle, credit_experiment_concept_drift, CONFIGURATION)
        last_window_row = rows[-1]
        assert last_window_row["window_number"] == 5
        assert last_window_row["relative_performance_drop"] > 0.10
        assert last_window_row["is_true_decay"] is True


# ---------- regression predictions ----------

def test_regression_outputs_include_uncertainty(delivery_models, delivery_experiment_quality_decay):
    holdout_table = delivery_experiment_quality_decay["reference_holdout_data"]
    for model_bundle in delivery_models.values():
        assert len(model_bundle["bootstrap_pipelines"]) == 5
        outputs = get_prediction_outputs(model_bundle, holdout_table)
        assert len(outputs["predicted_values"]) == len(holdout_table)
        assert len(outputs["bootstrap_prediction_std"]) == len(holdout_table)
        assert outputs["bootstrap_prediction_std"].min() >= 0.0


def test_regression_models_learn_something_useful(delivery_models, delivery_experiment_quality_decay):
    for model_bundle in delivery_models.values():
        rows = evaluate_model_over_windows(model_bundle, delivery_experiment_quality_decay, CONFIGURATION)
        assert rows[0]["primary_metric"] == "rmse"
        assert rows[0]["r2"] > 0.80


def test_models_cope_with_missing_values(delivery_models, delivery_experiment_quality_decay):
    window_five = delivery_experiment_quality_decay["monitoring_windows"][5]
    assert window_five.isna().sum().sum() > 0
    for model_bundle in delivery_models.values():
        outputs = get_prediction_outputs(model_bundle, window_five)
        assert not np.isnan(outputs["predicted_values"]).any()


def test_data_quality_decay_really_hurts_regression(delivery_models, delivery_experiment_quality_decay):
    for model_bundle in delivery_models.values():
        rows = evaluate_model_over_windows(model_bundle, delivery_experiment_quality_decay, CONFIGURATION)
        assert rows[-1]["relative_performance_drop"] > 0.10


# ---------- evaluation helpers ----------

def test_relative_drop_when_higher_is_better():
    # ROC-AUC fell from 0.80 to 0.60 -> 25% worse
    assert math.isclose(calculate_relative_performance_drop(0.80, 0.60, "roc_auc"), 0.25)
    # ROC-AUC rose -> negative drop (improvement)
    assert calculate_relative_performance_drop(0.80, 0.88, "roc_auc") < 0


def test_relative_drop_when_lower_is_better():
    # RMSE rose from 10 to 15 -> 50% worse
    assert math.isclose(calculate_relative_performance_drop(10.0, 15.0, "rmse"), 0.50)
    assert calculate_relative_performance_drop(10.0, 8.0, "rmse") < 0


def test_true_decay_uses_threshold_from_config():
    assert is_true_decay(0.15, CONFIGURATION) is True
    assert is_true_decay(0.05, CONFIGURATION) is False
    assert is_true_decay(float("nan"), CONFIGURATION) is False


def test_roc_auc_is_nan_when_only_one_class_present():
    metrics = calculate_classification_metrics([1, 1, 1, 1], [0.9, 0.8, 0.7, 0.6])
    assert math.isnan(metrics["roc_auc"])


# ---------- saving and loading ----------

def test_saved_model_gives_identical_predictions(credit_experiment_concept_drift, tmp_path, monkeypatch):
    # Save into a temporary test folder instead of the real saved_models folder
    import ddi.models.model_storage as model_storage_module
    monkeypatch.setattr(model_storage_module, "SAVED_MODELS_FOLDER", tmp_path)

    model_bundle = train_model(
        model_name="logistic_regression",
        task_type="classification",
        training_table=credit_experiment_concept_drift["training_data"],
        feature_names=credit_experiment_concept_drift["feature_names"],
        profile_name="credit_default",
        seed=TEST_SEED,
    )
    save_model_bundle(model_bundle, "test")
    loaded_bundle = load_model_bundle("credit_default", TEST_SEED, "logistic_regression", "test")

    holdout_table = credit_experiment_concept_drift["reference_holdout_data"]
    original = get_prediction_outputs(model_bundle, holdout_table)["positive_class_probabilities"]
    reloaded = get_prediction_outputs(loaded_bundle, holdout_table)["positive_class_probabilities"]
    assert np.allclose(original, reloaded)


def test_loading_a_missing_model_returns_none(tmp_path, monkeypatch):
    import ddi.models.model_storage as model_storage_module
    monkeypatch.setattr(model_storage_module, "SAVED_MODELS_FOLDER", tmp_path)
    assert load_model_bundle("credit_default", 999, "random_forest", "test") is None
