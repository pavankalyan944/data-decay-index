"""
run_scoring_check.py

Calculates the full DDI for every profile, scenario and window (first seed,
Gradient Boosting model) - once WITH labels (all five dimensions) and once
WITHOUT labels (label-free mode: D1 and D5 only) - plus the real ELEC2 data.

It also prints one complete example explanation, exactly as the app will show it.

Output file:  results/tables/ddi_scoring_check.csv

Run from the project folder with:
    python -m ddi.scoring.run_scoring_check
"""

import time

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER, get_all_profile_names, get_row_counts, load_configuration
from ddi.data.generator import build_experiment_dataset
from ddi.data.real_dataset_loader import build_elec2_experiment_dataset
from ddi.dimensions.monitor import build_reference_context, measure_all_dimensions
from ddi.models.trainer import train_all_models_for_experiment
from ddi.scoring.calibration import calibrate_reference_context
from ddi.scoring.ddi_calculator import flatten_score_result, score_window

RESULTS_TABLES_FOLDER = PROJECT_ROOT_FOLDER / "results" / "tables"
MODEL_USED_FOR_CHECK = "gradient_boosting"


def prepare_model_and_calibration(experiment_dataset, window_rows, configuration):
    """Load (or train) the model, build its reference context and calibrate it once."""
    trained_models = train_all_models_for_experiment(experiment_dataset, configuration,
                                                     save_to_disk=True, reuse_saved_models=True)
    model_bundle = trained_models[MODEL_USED_FOR_CHECK]
    holdout_table = experiment_dataset["reference_holdout_data"]
    reference_context = build_reference_context(model_bundle, holdout_table, experiment_dataset["seed"])
    calibration = calibrate_reference_context(reference_context, holdout_table, window_rows, configuration)
    return reference_context, calibration


def score_experiment(experiment_dataset, reference_context, calibration, configuration):
    """Score every window with labels and without labels. Returns rows and the last full result."""
    rows = []
    previous_full_result = None
    previous_label_free_result = None
    example_result = None

    for window_number, window_table in experiment_dataset["monitoring_windows"].items():
        for labels_available in [True, False]:
            measurement = measure_all_dimensions(reference_context, window_table, labels_available)
            if labels_available:
                previous_result = previous_full_result
            else:
                previous_result = previous_label_free_result

            score_result = score_window(measurement, calibration, configuration,
                                        previous_score_result=previous_result)
            extra_columns = {
                "profile_name": experiment_dataset["profile_name"],
                "scenario_name": experiment_dataset["scenario_name"],
                "model_name": MODEL_USED_FOR_CHECK,
                "window_number": window_number,
            }
            rows.append(flatten_score_result(score_result, extra_columns))

            if labels_available:
                previous_full_result = score_result
                example_result = score_result
            else:
                previous_label_free_result = score_result

    return rows, example_result


def main():
    configuration = load_configuration()
    seed = configuration["random_seeds"][0]
    reference_rows, window_rows = get_row_counts(configuration)
    RESULTS_TABLES_FOLDER.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    all_rows = []
    example_to_show = None

    for profile_name in get_all_profile_names(configuration):
        profile_start = time.time()
        first_experiment = build_experiment_dataset(profile_name, configuration["scenarios"][0], seed, configuration)
        reference_context, calibration = prepare_model_and_calibration(first_experiment, window_rows, configuration)

        for scenario_name in configuration["scenarios"]:
            experiment_dataset = build_experiment_dataset(profile_name, scenario_name, seed, configuration)
            rows, last_result = score_experiment(experiment_dataset, reference_context, calibration, configuration)
            for row in rows:
                all_rows.append(row)
            if profile_name == "credit_default" and scenario_name == "S4_concept_drift":
                example_to_show = last_result
        print(f"  {profile_name}: done in {time.time() - profile_start:.1f} s")

    elec2_experiment = build_elec2_experiment_dataset(configuration)
    elec2_window_rows = len(elec2_experiment["monitoring_windows"][1])
    elec2_context, elec2_calibration = prepare_model_and_calibration(elec2_experiment, elec2_window_rows,
                                                                     configuration)
    elec2_rows, elec2_last = score_experiment(elec2_experiment, elec2_context, elec2_calibration, configuration)
    for row in elec2_rows:
        all_rows.append(row)
    print("  elec2_electricity: done")

    results_table = pd.DataFrame(all_rows)
    results_table.to_csv(RESULTS_TABLES_FOLDER / "ddi_scoring_check.csv", index=False)

    synthetic_rows = results_table[results_table["scenario_name"] != "real_world"]
    for labels_available, title in [(True, "FULL mode (with labels, D1-D5)"),
                                    (False, "LABEL-FREE mode (D1 + D5 only)")]:
        mode_rows = synthetic_rows[synthetic_rows["labels_available"] == labels_available]
        summary = mode_rows.pivot_table(index="scenario_name", columns="window_number",
                                        values="ddi_score", aggfunc="mean")
        print(f"\nAverage DDI per window - {title}:")
        print("-" * 60)
        print(summary.round(0).to_string())

    full_last_window = synthetic_rows[(synthetic_rows["labels_available"])
                                      & (synthetic_rows["window_number"] == configuration["monitoring_windows"])]
    diagnosis_counts = pd.crosstab(full_last_window["scenario_name"], full_last_window["diagnosis_code"])
    print("\nDiagnosis at the last window (number of profiles):")
    print("-" * 60)
    print(diagnosis_counts.to_string())

    elec2_table = results_table[results_table["scenario_name"] == "real_world"]
    elec2_summary = elec2_table.pivot_table(index="window_number", columns="labels_available",
                                            values="ddi_score")
    elec2_summary.columns = ["label-free DDI", "full DDI"]
    elec2_diagnosis = elec2_table[elec2_table["labels_available"]].set_index("window_number")["diagnosis_code"]
    elec2_summary["full-mode diagnosis"] = elec2_diagnosis
    print("\nELEC2 real-world data:")
    print("-" * 60)
    print(elec2_summary.round(0).to_string())

    print("\nExample explanation (credit_default, S4 concept drift, window 5):")
    print("-" * 60)
    for line in example_to_show["explanation_lines"]:
        print("  " + line)

    print(f"\nFinished in {time.time() - start_time:.1f} s")
    print(f"Table saved in: {RESULTS_TABLES_FOLDER / 'ddi_scoring_check.csv'}")


if __name__ == "__main__":
    main()
