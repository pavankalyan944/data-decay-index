"""
experiment_runner.py

Runs the full DDI experiment:

    6 profiles x seeds x 3 models x 6 scenarios x 5 windows   (+ ELEC2 x 3 models x 5 windows)

For every window it stores ONE table row with:
    * the ground truth: the model's real performance drop and whether it counts as
      "true decay" (10% or more worse)
    * the five raw measurements and five 0-100 dimension scores
    * the full DDI (with labels) and the label-free DDI (D1 + D5 only),
      with their levels and diagnoses
    * the inputs for the baseline methods (PSI, KS test)

The analysis (analysis.py) later compares the methods using these rows.

Resumable: results are saved per profile and seed in results/raw_runs/<run mode>/.
If the run is interrupted, simply start it again - finished parts are skipped.

Run from the project folder with, for example:
    python -m ddi.experiments.experiment_runner                       (uses the config run mode, all 5 seeds)
    python -m ddi.experiments.experiment_runner --mode final --seeds 3
"""

import argparse
import copy
import math
import time

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER, get_all_profile_names, get_row_counts, load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.data.real_dataset_loader import ELEC2_PROFILE_NAME, build_elec2_experiment_dataset
from ddi.dimensions.common import DIMENSION_NAMES, create_unavailable_result
from ddi.dimensions.monitor import build_reference_context, measure_all_dimensions
from ddi.models.evaluation import is_true_decay
from ddi.models.trainer import train_all_models_for_experiment
from ddi.scoring.calibration import calibrate_reference_context
from ddi.scoring.ddi_calculator import score_window

RAW_RUNS_FOLDER = PROJECT_ROOT_FOLDER / "results" / "raw_runs"
LABEL_DIMENSIONS = ["D2_feature_relevance", "D3_feature_target", "D4_performance"]


def is_change_injected(scenario_name, window_number, configuration):
    """
    Scenario ground truth: was a potentially harmful change put into this window on purpose?
    (S1 and S6 never; S3 only from the sudden-drift window; S2, S4, S5 always.)
    """
    if scenario_name in ["S1_stable", "S6_benign_shift"]:
        return False
    if scenario_name == "S3_sudden_drift":
        return window_number >= configuration["sudden_drift_starts_at_window"]
    if scenario_name in ["S2_gradual_drift", "S4_concept_drift", "S5_data_quality_decay"]:
        return True
    return None  # real-world data: unknown


def make_label_free_measurement(measurement):
    """Copy of a measurement as if labels had not arrived yet: D2, D3, D4 become unavailable."""
    label_free = copy.copy(measurement)
    label_free["labels_available"] = False
    label_free["dimension_results"] = dict(measurement["dimension_results"])
    for dimension_name in LABEL_DIMENSIONS:
        label_free["dimension_results"][dimension_name] = create_unavailable_result(
            dimension_name, "True labels for this window are not available yet.")
    return label_free


def build_result_row(experiment_dataset, model_name, window_number, measurement,
                     full_result, label_free_result, configuration):
    """Collect everything about one window into one flat dictionary."""
    d1_details = measurement["dimension_results"]["D1_distribution"]["details"]
    d4_result = measurement["dimension_results"]["D4_performance"]
    d5_details = measurement["dimension_results"]["D5_uncertainty"]["details"]

    if d4_result["is_available"]:
        relative_drop = d4_result["raw_score"]
        reference_score = d4_result["details"]["reference_score"]
        window_score = d4_result["details"]["window_score"]
    else:
        relative_drop = float("nan")
        reference_score = float("nan")
        window_score = float("nan")

    seed_value = experiment_dataset["seed"]
    if seed_value is None:
        seed_value = -1   # real dataset has no seed

    row = {
        "profile_name": experiment_dataset["profile_name"],
        "task_type": experiment_dataset["task_type"],
        "scenario_name": experiment_dataset["scenario_name"],
        "seed": seed_value,
        "model_name": model_name,
        "window_number": window_number,
        "window_rows": measurement["window_rows"],
        "change_injected": is_change_injected(experiment_dataset["scenario_name"], window_number, configuration),
        "reference_primary_score": reference_score,
        "window_primary_score": window_score,
        "relative_performance_drop": relative_drop,
        "is_true_decay": is_true_decay(relative_drop, configuration),
        # baseline method inputs
        "mean_psi": d1_details["mean_psi"],
        "max_psi": d1_details["max_psi"],
        "ks_share_significant": d1_details["share_of_features_significantly_shifted"],
        "d5_signed_change": d5_details["signed_relative_change"],
        # full DDI (with labels)
        "ddi_full": full_result["ddi_score"],
        "level_full": full_result["ddi_level"],
        "diagnosis_full": full_result["diagnosis_code"],
        "coverage_full": full_result["evidence_coverage"],
        # label-free DDI (D1 + D5)
        "ddi_label_free": label_free_result["ddi_score"],
        "level_label_free": label_free_result["ddi_level"],
        "diagnosis_label_free": label_free_result["diagnosis_code"],
    }

    for dimension_name in DIMENSION_NAMES:
        dimension_result = measurement["dimension_results"][dimension_name]
        row[f"{dimension_name}_raw"] = dimension_result["raw_score"]
        row[f"{dimension_name}_score"] = full_result["dimension_scores"][dimension_name]
        top_feature = ""
        if len(dimension_result["top_contributors"]) > 0:
            top_feature = dimension_result["top_contributors"][0]["feature"]
        row[f"{dimension_name}_top_feature"] = top_feature

    return row


def run_model_on_scenarios(model_name, model_bundle, experiment_datasets, configuration):
    """Calibrate one model once, then score every window of every scenario."""
    first_dataset = experiment_datasets[0]
    holdout_table = first_dataset["reference_holdout_data"]
    window_rows = len(first_dataset["monitoring_windows"][1])

    reference_context = build_reference_context(model_bundle, holdout_table, first_dataset["seed"])
    calibration = calibrate_reference_context(reference_context, holdout_table, window_rows, configuration)

    rows = []
    for experiment_dataset in experiment_datasets:
        previous_full = None
        previous_label_free = None
        for window_number, window_table in experiment_dataset["monitoring_windows"].items():
            measurement = measure_all_dimensions(reference_context, window_table, labels_available=True)
            label_free_measurement = make_label_free_measurement(measurement)

            full_result = score_window(measurement, calibration, configuration,
                                       previous_score_result=previous_full)
            label_free_result = score_window(label_free_measurement, calibration, configuration,
                                             previous_score_result=previous_label_free)
            previous_full = full_result
            previous_label_free = label_free_result

            rows.append(build_result_row(experiment_dataset, model_name, window_number, measurement,
                                         full_result, label_free_result, configuration))
    return rows


def run_profile_and_seed(profile_name, seed, configuration):
    """All 3 models x 6 scenarios x 5 windows for one profile and one seed."""
    experiment_datasets = []
    for scenario_name in configuration["scenarios"]:
        experiment_datasets.append(build_experiment_dataset(profile_name, scenario_name, seed, configuration))

    # Training data is identical for every scenario, so train (or load) once
    trained_models = train_all_models_for_experiment(experiment_datasets[0], configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    rows = []
    for model_name, model_bundle in trained_models.items():
        for row in run_model_on_scenarios(model_name, model_bundle, experiment_datasets, configuration):
            rows.append(row)
    return rows


def run_real_dataset(configuration):
    """All 3 models x 5 windows on ELEC2."""
    experiment_dataset = build_elec2_experiment_dataset(configuration)
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    rows = []
    for model_name, model_bundle in trained_models.items():
        for row in run_model_on_scenarios(model_name, model_bundle, [experiment_dataset], configuration):
            rows.append(row)
    return rows


def get_part_file_path(run_mode, profile_name, seed):
    folder = RAW_RUNS_FOLDER / run_mode
    folder.mkdir(parents=True, exist_ok=True)
    if seed is None:
        return folder / f"{profile_name}__seedNA.csv"
    return folder / f"{profile_name}__seed{seed}.csv"


def format_minutes(seconds):
    if seconds is None or math.isnan(seconds):
        return "?"
    return f"{seconds / 60:.1f} min"


def run_all_experiments(configuration, number_of_seeds=None, profile_names=None):
    """Run every profile/seed part that is not finished yet, then ELEC2. Returns the combined table."""
    run_mode = configuration["run_mode"]
    seeds = configuration["random_seeds"]
    if number_of_seeds is not None:
        seeds = seeds[:number_of_seeds]
    if profile_names is None:
        profile_names = get_all_profile_names(configuration)

    parts_to_run = []
    for seed in seeds:
        for profile_name in profile_names:
            parts_to_run.append((profile_name, seed))
    parts_to_run.append((ELEC2_PROFILE_NAME, None))

    total_parts = len(parts_to_run)
    finished_durations = []
    all_tables = []
    start_time = time.time()

    for part_number, (profile_name, seed) in enumerate(parts_to_run, start=1):
        part_file = get_part_file_path(run_mode, profile_name, seed)
        if seed is None:
            seed_text = "n/a"
        else:
            seed_text = str(seed)
        label = f"[{part_number}/{total_parts}] {profile_name}, seed {seed_text}"

        if part_file.exists():
            print(f"{label}: already finished - loading saved results")
            all_tables.append(pd.read_csv(part_file))
            continue

        part_start = time.time()
        if profile_name == ELEC2_PROFILE_NAME:
            rows = run_real_dataset(configuration)
        else:
            rows = run_profile_and_seed(profile_name, seed, configuration)

        part_table = pd.DataFrame(rows)
        part_table.to_csv(part_file, index=False)
        all_tables.append(part_table)

        duration = time.time() - part_start
        finished_durations.append(duration)
        average_duration = sum(finished_durations) / len(finished_durations)
        parts_left = total_parts - part_number
        print(f"{label}: done in {format_minutes(duration)}  "
              f"(about {format_minutes(average_duration * parts_left)} left)")

    combined_table = pd.concat(all_tables, ignore_index=True)
    combined_path = RAW_RUNS_FOLDER / run_mode / "all_results.csv"
    combined_table.to_csv(combined_path, index=False)
    print(f"\nAll experiments finished in {format_minutes(time.time() - start_time)}.")
    print(f"Combined results ({len(combined_table)} rows) saved to: {combined_path}")
    return combined_table


def main():
    parser = argparse.ArgumentParser(description="Run the full DDI experiments.")
    parser.add_argument("--mode", choices=["development", "final"], default=None,
                        help="Overrides run_mode from the config file.")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Use only the first N seeds from the config (default: all).")
    arguments = parser.parse_args()

    configuration = load_configuration()
    if arguments.mode is not None:
        configuration["run_mode"] = arguments.mode

    reference_rows, window_rows = get_row_counts(configuration)
    if arguments.seeds is None:
        number_of_seeds = len(configuration["random_seeds"])
    else:
        number_of_seeds = arguments.seeds
    print(f"Run mode: {configuration['run_mode']}  |  reference rows: {reference_rows}  |  "
          f"window rows: {window_rows}  |  seeds: {number_of_seeds}")
    print("Finished parts are saved as they complete; if this stops, run the same command again to resume.\n")

    run_all_experiments(configuration, number_of_seeds=arguments.seeds)

    print(f"\nNext step: python -m ddi.experiments.analysis --mode {configuration['run_mode']}")


if __name__ == "__main__":
    main()
