"""
run_dimension_check.py

Measures all five DDI dimensions for every profile, scenario and window
(first seed, Gradient Boosting model) and for the real ELEC2 dataset.
It shows whether each dimension reacts to the kind of change it is designed for.

Output file:  results/tables/dimension_check_raw_scores.csv

Run from the project folder with:
    python -m ddi.dimensions.run_dimension_check
"""

import time

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER, get_all_profile_names, load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.data.real_dataset_loader import build_elec2_experiment_dataset
from ddi.dimensions.common import DIMENSION_NAMES
from ddi.dimensions.monitor import build_reference_context, flatten_measurement, measure_all_dimensions
from ddi.models.trainer import train_all_models_for_experiment

RESULTS_TABLES_FOLDER = PROJECT_ROOT_FOLDER / "results" / "tables"
MODEL_USED_FOR_CHECK = "gradient_boosting"


def measure_experiment(experiment_dataset, configuration):
    """Measure D1..D5 for every window of one experiment and return table rows."""
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    model_bundle = trained_models[MODEL_USED_FOR_CHECK]
    reference_context = build_reference_context(model_bundle,
                                                experiment_dataset["reference_holdout_data"],
                                                experiment_dataset["seed"])
    rows = []
    for window_number, window_table in experiment_dataset["monitoring_windows"].items():
        measurement = measure_all_dimensions(reference_context, window_table, labels_available=True)
        extra_columns = {
            "profile_name": experiment_dataset["profile_name"],
            "scenario_name": experiment_dataset["scenario_name"],
            "model_name": MODEL_USED_FOR_CHECK,
            "window_number": window_number,
        }
        rows.append(flatten_measurement(measurement, extra_columns))
    return rows


def main():
    configuration = load_configuration()
    seed = configuration["random_seeds"][0]
    RESULTS_TABLES_FOLDER.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    all_rows = []

    for profile_name in get_all_profile_names(configuration):
        profile_start = time.time()
        for scenario_name in configuration["scenarios"]:
            experiment_dataset = build_experiment_dataset(profile_name, scenario_name, seed, configuration)
            for row in measure_experiment(experiment_dataset, configuration):
                all_rows.append(row)
        print(f"  {profile_name}: done in {time.time() - profile_start:.1f} s")

    elec2_experiment = build_elec2_experiment_dataset(configuration)
    for row in measure_experiment(elec2_experiment, configuration):
        all_rows.append(row)
    print("  elec2_electricity: done")

    results_table = pd.DataFrame(all_rows)
    results_table.to_csv(RESULTS_TABLES_FOLDER / "dimension_check_raw_scores.csv", index=False)

    raw_columns = []
    for dimension_name in DIMENSION_NAMES:
        raw_columns.append(f"{dimension_name}_raw")

    last_window = configuration["monitoring_windows"]
    synthetic_last = results_table[(results_table["window_number"] == last_window)
                                   & (results_table["scenario_name"] != "real_world")]
    summary = synthetic_last.groupby("scenario_name")[raw_columns].mean()
    summary.columns = ["D1", "D2", "D3", "D4", "D5"]

    print(f"\nAverage RAW dimension scores at window {last_window} (all 6 profiles):")
    print("-" * 72)
    print(summary.round(3).to_string())

    elec2_rows = results_table[results_table["scenario_name"] == "real_world"]
    elec2_summary = elec2_rows.set_index("window_number")[raw_columns]
    elec2_summary.columns = ["D1", "D2", "D3", "D4", "D5"]
    print("\nELEC2 real-world data, every window:")
    print("-" * 72)
    print(elec2_summary.round(3).to_string())

    print(f"\nFinished in {time.time() - start_time:.1f} s")
    print(f"Table saved in: {RESULTS_TABLES_FOLDER / 'dimension_check_raw_scores.csv'}")


if __name__ == "__main__":
    main()
