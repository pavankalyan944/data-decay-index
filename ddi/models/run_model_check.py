"""
run_model_check.py

Trains the three models for every profile (first seed only) and for the real
ELEC2 dataset, then evaluates them on the reference holdout and on every
scenario window. This is a quick health check of the model layer and gives
the first numbers for the report.

Output files (in results/tables/):
    model_baseline_performance.csv   how good each model is on normal data
    model_check_all_windows.csv      every metric for every profile/scenario/model/window

Run from the project folder with:
    python -m ddi.models.run_model_check
"""

import time

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER, get_all_profile_names, load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.data.real_dataset_loader import build_elec2_experiment_dataset
from ddi.models.trainer import evaluate_model_over_windows, train_all_models_for_experiment

RESULTS_TABLES_FOLDER = PROJECT_ROOT_FOLDER / "results" / "tables"


def check_one_synthetic_profile(profile_name, seed, configuration):
    """Train the 3 models once, then evaluate them on all 6 scenarios."""
    all_rows = []

    # The training rows are the same for every scenario, so train only once
    first_scenario_name = configuration["scenarios"][0]
    first_experiment = build_experiment_dataset(profile_name, first_scenario_name, seed, configuration)
    trained_models = train_all_models_for_experiment(first_experiment, configuration, save_to_disk=True)

    for scenario_name in configuration["scenarios"]:
        experiment_dataset = build_experiment_dataset(profile_name, scenario_name, seed, configuration)
        for model_name, model_bundle in trained_models.items():
            rows = evaluate_model_over_windows(model_bundle, experiment_dataset, configuration)
            for row in rows:
                all_rows.append(row)

    return all_rows


def check_real_dataset(configuration):
    """Train and evaluate the 3 classification models on ELEC2."""
    all_rows = []
    experiment_dataset = build_elec2_experiment_dataset(configuration)
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration, save_to_disk=True)
    for model_name, model_bundle in trained_models.items():
        rows = evaluate_model_over_windows(model_bundle, experiment_dataset, configuration)
        for row in rows:
            all_rows.append(row)
    return all_rows


def print_baseline_table(results_table):
    """Show how good each model is on the reference holdout (normal data)."""
    baseline_rows = results_table[(results_table["window_number"] == 0)
                                  & (results_table["scenario_name"].isin(["S1_stable", "real_world"]))]
    print("\nBaseline performance on normal data (reference holdout):")
    print("-" * 72)
    for _, row in baseline_rows.iterrows():
        print(f"  {row['profile_name']:24s} {row['model_name']:22s} "
              f"{row['primary_metric']:8s} = {row['primary_score']:.3f}")


def print_window_five_summary(results_table):
    """Show the average performance drop at the last window for each scenario."""
    last_window = results_table["window_number"].max()
    last_window_rows = results_table[results_table["window_number"] == last_window]
    summary = last_window_rows.groupby(["scenario_name", "model_name"])["relative_performance_drop"].mean()
    summary_table = summary.unstack("model_name")

    print(f"\nAverage performance drop at window {last_window} (0.10 = 10% worse):")
    print("-" * 72)
    print(summary_table.round(3).to_string())


def main():
    configuration = load_configuration()
    seed = configuration["random_seeds"][0]
    RESULTS_TABLES_FOLDER.mkdir(parents=True, exist_ok=True)

    print(f"Run mode: {configuration['run_mode']}   Seed: {seed}")
    all_rows = []
    start_time = time.time()

    for profile_name in get_all_profile_names(configuration):
        profile_start = time.time()
        profile_rows = check_one_synthetic_profile(profile_name, seed, configuration)
        for row in profile_rows:
            all_rows.append(row)
        print(f"  {profile_name}: done in {time.time() - profile_start:.1f} s")

    real_start = time.time()
    real_rows = check_real_dataset(configuration)
    for row in real_rows:
        all_rows.append(row)
    print(f"  elec2_electricity: done in {time.time() - real_start:.1f} s")

    results_table = pd.DataFrame(all_rows)
    results_table.to_csv(RESULTS_TABLES_FOLDER / "model_check_all_windows.csv", index=False)

    baseline_table = results_table[results_table["window_number"] == 0]
    baseline_table = baseline_table.drop_duplicates(subset=["profile_name", "model_name"])
    baseline_table.to_csv(RESULTS_TABLES_FOLDER / "model_baseline_performance.csv", index=False)

    print_baseline_table(results_table)
    print_window_five_summary(results_table)

    print(f"\nFinished in {time.time() - start_time:.1f} s")
    print(f"Tables saved in: {RESULTS_TABLES_FOLDER}")


if __name__ == "__main__":
    main()
