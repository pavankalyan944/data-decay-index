"""
app_service.py

The logic behind the Streamlit app, kept separate from the screen layout so it
can be tested automatically. The app (app/streamlit_app.py) only draws screens
and calls these functions.

A "setup" is everything needed before monitoring can start:
    data source, task type, feature names, training rows, reference-holdout rows,
    and the three trained models.

Three kinds of data source are supported:
    1. synthetic   one of the 6 benchmark profiles (windows come from a scenario)
    2. elec2       the real ELEC2 electricity dataset (windows in time order)
    3. uploaded    the user's own CSV file (reference data), plus uploaded window CSVs
"""

import pandas as pd

from ddi.config_loader import get_row_counts
from ddi.data.generator import build_experiment_dataset, split_reference_data
from ddi.data.real_dataset_loader import build_elec2_experiment_dataset
from ddi.dimensions.monitor import build_reference_context, measure_all_dimensions
from ddi.models.trainer import evaluate_model_over_windows, train_all_models_for_experiment
from ddi.scoring.calibration import calibrate_reference_context
from ddi.scoring.ddi_calculator import score_window

TARGET_COLUMN_NAME = "target"
MINIMUM_REFERENCE_ROWS_FOR_UPLOAD = 200


# ---------------------------------------------------------------------
# Building a setup
# ---------------------------------------------------------------------

def create_synthetic_setup(profile_name, seed, configuration):
    """Setup for one synthetic benchmark profile (models are loaded if already saved)."""
    experiment_dataset = build_experiment_dataset(profile_name, "S1_stable", seed, configuration)
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    return {
        "data_source": "synthetic",
        "profile_name": profile_name,
        "seed": seed,
        "task_type": experiment_dataset["task_type"],
        "feature_names": experiment_dataset["feature_names"],
        "training_data": experiment_dataset["training_data"],
        "reference_holdout_data": experiment_dataset["reference_holdout_data"],
        "trained_models": trained_models,
    }


def create_elec2_setup(configuration):
    """Setup for the real ELEC2 dataset."""
    experiment_dataset = build_elec2_experiment_dataset(configuration)
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    return {
        "data_source": "elec2",
        "profile_name": experiment_dataset["profile_name"],
        "seed": None,
        "task_type": "classification",
        "feature_names": experiment_dataset["feature_names"],
        "training_data": experiment_dataset["training_data"],
        "reference_holdout_data": experiment_dataset["reference_holdout_data"],
        "trained_models": trained_models,
        "elec2_windows": experiment_dataset["monitoring_windows"],
    }


def guess_task_type(target_values):
    """Two different target values -> classification, otherwise regression."""
    number_of_unique_values = target_values.dropna().nunique()
    if number_of_unique_values == 2:
        return "classification"
    return "regression"


def prepare_uploaded_reference(uploaded_table, target_column, task_type):
    """
    Check and clean an uploaded reference table:
      * keeps only number columns as features (text columns are listed as skipped)
      * renames the target column to 'target'
      * classification targets are turned into 0 / 1
    Returns (clean_table, feature_names, positive_class_value, messages).
    positive_class_value is None for regression.
    """
    messages = []
    positive_value = None
    if target_column not in uploaded_table.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the file.")

    clean_table = uploaded_table.dropna(subset=[target_column]).copy()
    if len(clean_table) < MINIMUM_REFERENCE_ROWS_FOR_UPLOAD:
        raise ValueError(f"The reference file needs at least {MINIMUM_REFERENCE_ROWS_FOR_UPLOAD} rows "
                         f"with a target value (it has {len(clean_table)}).")

    feature_names = []
    skipped_columns = []
    for column_name in clean_table.columns:
        if column_name == target_column:
            continue
        if pd.api.types.is_numeric_dtype(clean_table[column_name]):
            feature_names.append(column_name)
        else:
            skipped_columns.append(column_name)

    if len(feature_names) == 0:
        raise ValueError("No number (numeric) feature columns were found.")
    if len(skipped_columns) > 0:
        messages.append(f"Skipped non-numeric columns: {', '.join(skipped_columns)}")

    target_values = clean_table[target_column]
    if task_type == "classification":
        unique_values = sorted(target_values.unique().tolist(), key=str)
        if len(unique_values) != 2:
            raise ValueError("Classification needs a target with exactly two different values.")
        positive_value = unique_values[1]
        clean_table[TARGET_COLUMN_NAME] = (target_values == positive_value).astype(int)
        messages.append(f"Target '{target_column}': '{positive_value}' is treated as the positive class (1).")
    else:
        clean_table[TARGET_COLUMN_NAME] = pd.to_numeric(target_values, errors="coerce")
        clean_table = clean_table.dropna(subset=[TARGET_COLUMN_NAME])

    columns_to_keep = list(feature_names)
    columns_to_keep.append(TARGET_COLUMN_NAME)
    clean_table = clean_table[columns_to_keep].reset_index(drop=True)
    return clean_table, feature_names, positive_value, messages


def create_uploaded_setup(uploaded_table, target_column, task_type, configuration, project_name):
    """Setup from the user's own reference CSV: split 60/40 and train the three models."""
    clean_table, feature_names, positive_value, messages = prepare_uploaded_reference(
        uploaded_table, target_column, task_type)
    training_share = configuration["reference_split"]["training_share"]
    training_table, holdout_table = split_reference_data(clean_table, training_share, 0, task_type)

    experiment_dataset = {
        "profile_name": project_name,
        "scenario_name": "uploaded",
        "seed": 0,
        "task_type": task_type,
        "feature_names": feature_names,
        "training_data": training_table,
        "reference_holdout_data": holdout_table,
        "monitoring_windows": {},
    }
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=False, reuse_saved_models=False)
    return {
        "data_source": "uploaded",
        "profile_name": project_name,
        "seed": 0,
        "task_type": task_type,
        "feature_names": feature_names,
        "training_data": training_table,
        "reference_holdout_data": holdout_table,
        "trained_models": trained_models,
        "original_target_column": target_column,
        "positive_class_value": positive_value,
        "upload_messages": messages,
    }


def prepare_uploaded_window(window_table, setup):
    """
    Make an uploaded window match the setup's columns.
    If the target column is missing, labels are treated as not available (label-free mode).
    Returns (clean_window, labels_available, messages).
    """
    messages = []
    missing_features = []
    for feature_name in setup["feature_names"]:
        if feature_name not in window_table.columns:
            missing_features.append(feature_name)
    if len(missing_features) > 0:
        raise ValueError(f"The window file is missing these feature columns: {', '.join(missing_features)}")

    clean_window = pd.DataFrame()
    for feature_name in setup["feature_names"]:
        clean_window[feature_name] = pd.to_numeric(window_table[feature_name], errors="coerce")

    original_target = setup.get("original_target_column", TARGET_COLUMN_NAME)
    labels_available = original_target in window_table.columns
    if labels_available:
        target_values = window_table[original_target]
        positive_value = setup.get("positive_class_value")
        if setup["task_type"] == "classification" and positive_value is not None:
            # same rule as the reference file: the positive value becomes 1, anything else 0
            clean_window[TARGET_COLUMN_NAME] = (target_values.astype(str) == str(positive_value)).astype(int)
        else:
            clean_window[TARGET_COLUMN_NAME] = pd.to_numeric(target_values, errors="coerce")
        clean_window = clean_window.dropna(subset=[TARGET_COLUMN_NAME]).reset_index(drop=True)
    else:
        messages.append(f"No '{original_target}' column in the window file: running in label-free mode (D1 + D5).")
        # a placeholder target column keeps every function working; it is never used without labels
        clean_window[TARGET_COLUMN_NAME] = 0

    return clean_window, labels_available, messages


# ---------------------------------------------------------------------
# Baseline performance and windows
# ---------------------------------------------------------------------

def get_baseline_performance_table(setup, configuration):
    """How good each model is on the reference holdout (normal data)."""
    rows = []
    dummy_dataset = {
        "profile_name": setup["profile_name"],
        "scenario_name": "baseline",
        "seed": setup["seed"],
        "reference_holdout_data": setup["reference_holdout_data"],
        "monitoring_windows": {},
    }
    for model_name, model_bundle in setup["trained_models"].items():
        reference_row = evaluate_model_over_windows(model_bundle, dummy_dataset, configuration)[0]
        row = {"model": model_bundle["display_name"], "primary_metric": reference_row["primary_metric"],
               "score_on_normal_data": reference_row["primary_score"]}
        if setup["task_type"] == "classification":
            row["f1"] = reference_row["f1"]
            row["accuracy"] = reference_row["accuracy"]
        else:
            row["mae"] = reference_row["mae"]
            row["r2"] = reference_row["r2"]
        rows.append(row)
    return pd.DataFrame(rows)


def get_synthetic_window(setup, scenario_name, window_number, configuration):
    """One monitoring window of a scenario for the current synthetic profile and seed."""
    experiment_dataset = build_experiment_dataset(setup["profile_name"], scenario_name, setup["seed"], configuration)
    return experiment_dataset["monitoring_windows"][window_number]


def get_all_synthetic_windows(setup, scenario_name, configuration):
    experiment_dataset = build_experiment_dataset(setup["profile_name"], scenario_name, setup["seed"], configuration)
    return experiment_dataset["monitoring_windows"]


# ---------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------

def get_reference_context(setup, model_name, context_cache):
    """Build (once) and cache the reference context for one model."""
    if model_name not in context_cache:
        context_cache[model_name] = build_reference_context(setup["trained_models"][model_name],
                                                            setup["reference_holdout_data"], setup["seed"])
    return context_cache[model_name]


def get_calibration(setup, model_name, window_rows, context_cache, calibration_cache, configuration):
    """Build (once) and cache the noise calibration for one model and window size."""
    cache_key = f"{model_name}__{window_rows}"
    if cache_key not in calibration_cache:
        reference_context = get_reference_context(setup, model_name, context_cache)
        calibration_cache[cache_key] = calibrate_reference_context(
            reference_context, setup["reference_holdout_data"], window_rows, configuration)
    return calibration_cache[cache_key]


def monitor_window(setup, model_name, window_table, labels_available, configuration,
                   context_cache, calibration_cache, previous_score_result=None):
    """Measure D1-D5 and calculate the DDI for one window. Returns (measurement, score_result)."""
    reference_context = get_reference_context(setup, model_name, context_cache)
    calibration = get_calibration(setup, model_name, len(window_table), context_cache,
                                  calibration_cache, configuration)
    measurement = measure_all_dimensions(reference_context, window_table, labels_available)
    score_result = score_window(measurement, calibration, configuration,
                                previous_score_result=previous_score_result)
    return measurement, score_result


def get_window_rows_from_config(configuration):
    reference_rows, window_rows = get_row_counts(configuration)
    return window_rows
