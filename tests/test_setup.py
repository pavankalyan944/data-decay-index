"""
Section 0 check: confirms the configuration file exists, loads correctly,
and contains sensible values before any other code is built on top of it.
"""

from pathlib import Path
import yaml

PROJECT_ROOT_FOLDER = Path(__file__).resolve().parent.parent
CONFIG_FILE_PATH = PROJECT_ROOT_FOLDER / "config" / "experiment_config.yaml"


def load_configuration():
    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        configuration = yaml.safe_load(config_file)
    return configuration


def test_configuration_file_exists():
    assert CONFIG_FILE_PATH.exists(), "The config file is missing"


def test_dimension_weights_add_up_to_one():
    configuration = load_configuration()
    total_weight = sum(configuration["dimension_weights"].values())
    assert abs(total_weight - 1.0) < 0.000001


def test_reference_split_adds_up_to_one():
    configuration = load_configuration()
    split_settings = configuration["reference_split"]
    total_share = split_settings["training_share"] + split_settings["reference_holdout_share"]
    assert abs(total_share - 1.0) < 0.000001


def test_three_models_per_task():
    configuration = load_configuration()
    assert len(configuration["models"]["classification"]) == 3
    assert len(configuration["models"]["regression"]) == 3


def test_six_scenarios_defined():
    configuration = load_configuration()
    assert len(configuration["scenarios"]) == 6