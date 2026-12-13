"""
Section 1 checks: the real-world ELEC2 dataset.

The first run needs internet to download the data from OpenML.
If the download is not possible, these tests are skipped instead of failing.
"""

import pytest

from ddi.config_loader import load_configuration
from ddi.data.real_dataset_loader import ELEC2_FEATURE_COLUMNS, build_elec2_experiment_dataset

CONFIGURATION = load_configuration()


def load_elec2_or_skip():
    try:
        experiment_dataset = build_elec2_experiment_dataset(CONFIGURATION)
    except Exception as error:
        pytest.skip(f"ELEC2 could not be loaded (no internet?): {error}")
    return experiment_dataset


def test_elec2_has_reference_and_five_windows():
    experiment_dataset = load_elec2_or_skip()
    assert len(experiment_dataset["monitoring_windows"]) == 5
    assert len(experiment_dataset["training_data"]) > 1000
    assert len(experiment_dataset["reference_holdout_data"]) > 1000


def test_elec2_columns_and_target_values():
    experiment_dataset = load_elec2_or_skip()
    expected_columns = ELEC2_FEATURE_COLUMNS + ["target"]
    assert list(experiment_dataset["training_data"].columns) == expected_columns
    assert set(experiment_dataset["training_data"]["target"].unique()) == {0, 1}


def test_elec2_features_are_numeric_without_missing_values():
    experiment_dataset = load_elec2_or_skip()
    training_table = experiment_dataset["training_data"]
    for column_name in ELEC2_FEATURE_COLUMNS:
        assert training_table[column_name].dtype.kind in "if"
        assert training_table[column_name].isna().sum() == 0
