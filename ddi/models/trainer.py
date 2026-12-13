"""
trainer.py

Trains the models, makes predictions and evaluates them over the monitoring windows.

A trained model is stored in a "model bundle": a dictionary holding the trained
pipeline plus everything needed to use it correctly later:

    model_name, display_name, task_type, profile_name, seed,
    feature_names          the exact input columns, in the right order
    pipeline               the trained model
    bootstrap_pipelines    regression only - 5 extra copies (see below)
    training_rows          how many rows the model was trained on

Why the extra bootstrap copies for regression?
    DDI dimension D5 measures how UNCERTAIN the model's predictions are.
    For classification, the predicted probability already shows uncertainty
    (0.5 = very unsure, 0.0 or 1.0 = very sure).
    A regression model only gives one number, so we train 5 more copies of the
    same model, each on a slightly different random resample of the training data
    ("bootstrap"). Where the copies disagree a lot, the model is unsure.
    This works the same way for all three regression models.
"""

import numpy as np
from sklearn.base import clone

from ddi.models.evaluation import (
    PRIMARY_METRIC_BY_TASK,
    calculate_metrics,
    calculate_relative_performance_drop,
    is_true_decay,
)
from ddi.models.model_factory import (
    create_model_pipeline,
    get_model_display_name,
    get_model_names_for_task,
)
from ddi.models.model_storage import load_model_bundle, save_model_bundle

NUMBER_OF_BOOTSTRAP_COPIES = 5
TARGET_COLUMN_NAME = "target"


def train_bootstrap_copies(base_pipeline, training_features, training_target, random_seed):
    """Train several copies of the model, each on a random resample of the training rows."""
    random_generator = np.random.default_rng(random_seed)
    number_of_rows = len(training_features)
    bootstrap_pipelines = []

    for copy_number in range(NUMBER_OF_BOOTSTRAP_COPIES):
        # Pick rows at random WITH replacement (some rows twice, some not at all)
        chosen_rows = random_generator.integers(0, number_of_rows, size=number_of_rows)
        resampled_features = training_features.iloc[chosen_rows]
        resampled_target = training_target.iloc[chosen_rows]

        copy_pipeline = clone(base_pipeline)
        copy_pipeline.fit(resampled_features, resampled_target)
        bootstrap_pipelines.append(copy_pipeline)

    return bootstrap_pipelines


def train_model(model_name, task_type, training_table, feature_names, profile_name, seed):
    """Train one model on the training rows and return its model bundle."""
    # The real dataset has no seed (seed = None), so use 0 for the models there
    if seed is None:
        random_seed = 0
    else:
        random_seed = seed

    training_features = training_table[feature_names]
    training_target = training_table[TARGET_COLUMN_NAME]

    pipeline = create_model_pipeline(model_name, task_type, random_seed)
    pipeline.fit(training_features, training_target)

    bootstrap_pipelines = []
    if task_type == "regression":
        untrained_pipeline = create_model_pipeline(model_name, task_type, random_seed)
        bootstrap_pipelines = train_bootstrap_copies(untrained_pipeline, training_features,
                                                     training_target, random_seed)

    model_bundle = {
        "model_name": model_name,
        "display_name": get_model_display_name(model_name),
        "task_type": task_type,
        "profile_name": profile_name,
        "seed": seed,
        "feature_names": list(feature_names),
        "pipeline": pipeline,
        "bootstrap_pipelines": bootstrap_pipelines,
        "training_rows": len(training_table),
    }
    return model_bundle


def get_prediction_outputs(model_bundle, data_table):
    """
    Run the model on a table and return everything later sections need.

    classification -> positive_class_probabilities, predicted_labels
    regression     -> predicted_values, bootstrap_prediction_std
                      (how much the 5 bootstrap copies disagree, per row)
    """
    features = data_table[model_bundle["feature_names"]]
    pipeline = model_bundle["pipeline"]
    prediction_outputs = {}

    if model_bundle["task_type"] == "classification":
        # predict_proba gives two columns: [probability of 0, probability of 1]
        probabilities_both_classes = pipeline.predict_proba(features)
        positive_class_probabilities = probabilities_both_classes[:, 1]
        prediction_outputs["positive_class_probabilities"] = positive_class_probabilities
        prediction_outputs["predicted_labels"] = (positive_class_probabilities >= 0.5).astype(int)
    else:
        prediction_outputs["predicted_values"] = pipeline.predict(features)

        copy_predictions = []
        for copy_pipeline in model_bundle["bootstrap_pipelines"]:
            copy_predictions.append(copy_pipeline.predict(features))
        copy_predictions = np.vstack(copy_predictions)          # shape: copies x rows
        prediction_outputs["bootstrap_prediction_std"] = copy_predictions.std(axis=0)

    return prediction_outputs


def train_all_models_for_experiment(experiment_dataset, configuration,
                                    save_to_disk=True, reuse_saved_models=False):
    """
    Train all three models for one experiment dataset.

    The training rows depend only on the profile and the seed (never on the scenario),
    so with reuse_saved_models=True a model trained once is re-used for all six
    scenarios, which saves a lot of time in the experiments.
    """
    task_type = experiment_dataset["task_type"]
    profile_name = experiment_dataset["profile_name"]
    seed = experiment_dataset["seed"]
    run_mode = configuration["run_mode"]

    trained_models = {}
    for model_name in get_model_names_for_task(task_type, configuration):
        model_bundle = None

        if reuse_saved_models:
            model_bundle = load_model_bundle(profile_name, seed, model_name, run_mode)

        if model_bundle is None:
            model_bundle = train_model(
                model_name=model_name,
                task_type=task_type,
                training_table=experiment_dataset["training_data"],
                feature_names=experiment_dataset["feature_names"],
                profile_name=profile_name,
                seed=seed,
            )
            if save_to_disk:
                save_model_bundle(model_bundle, run_mode)

        trained_models[model_name] = model_bundle

    return trained_models


def evaluate_model_over_windows(model_bundle, experiment_dataset, configuration):
    """
    Evaluate one model on the reference holdout (window 0) and every monitoring window.
    Returns a list of rows (one dictionary per window) ready to become a table.
    """
    task_type = model_bundle["task_type"]
    primary_metric = PRIMARY_METRIC_BY_TASK[task_type]

    holdout_table = experiment_dataset["reference_holdout_data"]
    holdout_outputs = get_prediction_outputs(model_bundle, holdout_table)
    holdout_metrics = calculate_metrics(task_type, holdout_table[TARGET_COLUMN_NAME], holdout_outputs)
    reference_primary_score = holdout_metrics[primary_metric]

    result_rows = []

    reference_row = {
        "profile_name": experiment_dataset["profile_name"],
        "scenario_name": experiment_dataset["scenario_name"],
        "seed": experiment_dataset["seed"],
        "model_name": model_bundle["model_name"],
        "window_number": 0,
        "primary_metric": primary_metric,
        "primary_score": reference_primary_score,
        "relative_performance_drop": 0.0,
        "is_true_decay": False,
    }
    for metric_name, metric_value in holdout_metrics.items():
        reference_row[metric_name] = metric_value
    result_rows.append(reference_row)

    for window_number, window_table in experiment_dataset["monitoring_windows"].items():
        window_outputs = get_prediction_outputs(model_bundle, window_table)
        window_metrics = calculate_metrics(task_type, window_table[TARGET_COLUMN_NAME], window_outputs)
        window_primary_score = window_metrics[primary_metric]

        relative_drop = calculate_relative_performance_drop(reference_primary_score,
                                                            window_primary_score, primary_metric)
        window_row = {
            "profile_name": experiment_dataset["profile_name"],
            "scenario_name": experiment_dataset["scenario_name"],
            "seed": experiment_dataset["seed"],
            "model_name": model_bundle["model_name"],
            "window_number": window_number,
            "primary_metric": primary_metric,
            "primary_score": window_primary_score,
            "relative_performance_drop": relative_drop,
            "is_true_decay": is_true_decay(relative_drop, configuration),
        }
        for metric_name, metric_value in window_metrics.items():
            window_row[metric_name] = metric_value
        result_rows.append(window_row)

    return result_rows
