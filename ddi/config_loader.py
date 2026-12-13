"""
config_loader.py

Loads the central configuration file (config/experiment_config.yaml)
so that every part of the project reads its settings from one place.
"""

from pathlib import Path

import yaml

PROJECT_ROOT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG_FILE_PATH = PROJECT_ROOT_FOLDER / "config" / "experiment_config.yaml"


def load_configuration():
    """Read the YAML settings file and return it as a Python dictionary."""
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        configuration = yaml.safe_load(config_file)
    return configuration


def get_row_counts(configuration):
    """Return (reference_rows, window_rows) for the current run mode."""
    current_mode = configuration["run_mode"]
    row_settings = configuration["row_counts"][current_mode]
    reference_rows = row_settings["reference_rows"]
    window_rows = row_settings["window_rows"]
    return reference_rows, window_rows


def get_task_type(profile_name, configuration):
    """Return 'classification' or 'regression' for a profile name."""
    if profile_name in configuration["profiles"]["classification"]:
        return "classification"
    if profile_name in configuration["profiles"]["regression"]:
        return "regression"
    raise ValueError(f"Unknown profile name: {profile_name}")


def get_all_profile_names(configuration):
    """Return all six profile names, classification first, then regression."""
    all_profile_names = []
    for profile_name in configuration["profiles"]["classification"]:
        all_profile_names.append(profile_name)
    for profile_name in configuration["profiles"]["regression"]:
        all_profile_names.append(profile_name)
    return all_profile_names
