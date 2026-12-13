"""
export_samples.py

Writes the benchmark's documentation files into the sample_data/ folder:

    <profile>_sample.csv     one small CSV per profile containing the reference
                             period and every scenario/window (seed 11)
    data_dictionary.csv      every column of every profile: meaning, unit,
                             normal mean/std, allowed range, role in scenarios
    scenario_manifest.csv    the ground truth: exactly what was changed in
                             every profile / scenario / window
    elec2_electricity.csv    the real dataset (downloaded once from OpenML)

These files are what the report links to as "the dataset". The full-size data is
never stored: it is re-created on demand by the generator from the same seeds.

Run from the project folder with:
    python -m ddi.data.export_samples
"""

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER, get_all_profile_names, load_configuration
from ddi.data.generator import generate_monitoring_window, generate_reference_data
from ddi.data.profiles import get_profile
from ddi.data.real_dataset_loader import download_or_load_elec2
from ddi.data.scenarios import describe_scenario_change

SAMPLE_DATA_FOLDER = PROJECT_ROOT_FOLDER / "sample_data"

SAMPLE_REFERENCE_ROWS = 1000
SAMPLE_WINDOW_ROWS = 500


def export_profile_sample(profile_name, configuration):
    """Save one CSV containing the reference period and all scenario windows."""
    seed = configuration["random_seeds"][0]
    total_windows = configuration["monitoring_windows"]
    sudden_drift_start_window = configuration["sudden_drift_starts_at_window"]

    all_parts = []

    reference_table = generate_reference_data(profile_name, seed, SAMPLE_REFERENCE_ROWS)
    reference_table.insert(0, "scenario", "reference")
    reference_table.insert(1, "window", 0)
    all_parts.append(reference_table)

    for scenario_name in configuration["scenarios"]:
        for window_number in range(1, total_windows + 1):
            window_table = generate_monitoring_window(
                profile_name=profile_name,
                scenario_name=scenario_name,
                window_number=window_number,
                seed=seed,
                number_of_rows=SAMPLE_WINDOW_ROWS,
                sudden_drift_start_window=sudden_drift_start_window,
                total_windows=total_windows,
            )
            window_table.insert(0, "scenario", scenario_name)
            window_table.insert(1, "window", window_number)
            all_parts.append(window_table)

    combined_table = pd.concat(all_parts, ignore_index=True)
    output_path = SAMPLE_DATA_FOLDER / f"{profile_name}_sample.csv"
    combined_table.to_csv(output_path, index=False)
    return output_path, len(combined_table)


def build_data_dictionary(configuration):
    """One row per column of every profile, describing what it means."""
    dictionary_rows = []

    for profile_name in get_all_profile_names(configuration):
        profile = get_profile(profile_name)

        for feature in profile["features"]:
            role_parts = []
            if feature["name"] in profile["drifting_features"]:
                role_parts.append("moves in S2/S3 (harmful drift)")
            if feature["name"] in profile["seasonal_features"]:
                role_parts.append("moves in S6 (benign seasonal shift)")
            if feature["name"] == profile["quadratic_feature"]:
                role_parts.append("has a curved effect on the target")

            dictionary_rows.append({
                "profile_name": profile_name,
                "task_type": profile["task_type"],
                "column_name": feature["name"],
                "column_type": "feature",
                "description": feature["description"],
                "unit": feature["unit"],
                "normal_mean": feature["mean"],
                "normal_std": feature["std"],
                "allowed_min": feature["min"],
                "allowed_max": feature["max"],
                "whole_numbers_only": feature["is_integer"],
                "role_in_scenarios": "; ".join(role_parts),
            })

        dictionary_rows.append({
            "profile_name": profile_name,
            "task_type": profile["task_type"],
            "column_name": "target",
            "column_type": "target",
            "description": profile["target_description"],
            "unit": "",
            "normal_mean": "",
            "normal_std": "",
            "allowed_min": "",
            "allowed_max": "",
            "whole_numbers_only": profile["task_type"] == "classification",
            "role_in_scenarios": "rule changes in S4 (concept drift)",
        })

    return pd.DataFrame(dictionary_rows)


def build_scenario_manifest(configuration):
    """One row per profile / scenario / window describing what was changed."""
    total_windows = configuration["monitoring_windows"]
    sudden_drift_start_window = configuration["sudden_drift_starts_at_window"]
    manifest_rows = []

    for profile_name in get_all_profile_names(configuration):
        profile = get_profile(profile_name)
        for scenario_name in configuration["scenarios"]:
            for window_number in range(1, total_windows + 1):
                description = describe_scenario_change(
                    profile, scenario_name, window_number,
                    sudden_drift_start_window, total_windows,
                )
                manifest_rows.append(description)

    return pd.DataFrame(manifest_rows)


def main():
    configuration = load_configuration()
    SAMPLE_DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    print("Exporting one sample CSV per profile...")
    for profile_name in get_all_profile_names(configuration):
        output_path, number_of_rows = export_profile_sample(profile_name, configuration)
        print(f"  {output_path.name}: {number_of_rows} rows")

    data_dictionary = build_data_dictionary(configuration)
    data_dictionary.to_csv(SAMPLE_DATA_FOLDER / "data_dictionary.csv", index=False)
    print(f"  data_dictionary.csv: {len(data_dictionary)} rows")

    scenario_manifest = build_scenario_manifest(configuration)
    scenario_manifest.to_csv(SAMPLE_DATA_FOLDER / "scenario_manifest.csv", index=False)
    print(f"  scenario_manifest.csv: {len(scenario_manifest)} rows")

    print("Making sure the real ELEC2 dataset is available...")
    elec2_table = download_or_load_elec2(configuration["real_dataset"]["openml_id"])
    print(f"  elec2_electricity.csv: {len(elec2_table)} rows")

    print("Done. All files are in the sample_data folder.")


if __name__ == "__main__":
    main()
