"""
real_dataset_loader.py

Loads the real-world ELEC2 dataset (Australian New South Wales electricity market,
1996-1998) from OpenML: https://www.openml.org/d/151

Why this dataset:
  * It is a well-known benchmark for data that changes over time (market rules,
    seasons and demand patterns all shift during the two years).
  * It is in time order, so we can treat it exactly like our synthetic data:
    the first block is the reference period W0, the next five blocks are W1..W5.
  * Task: predict whether the electricity price goes UP (1) or DOWN (0)
    compared with the average of the last 24 hours.

Unlike the synthetic data, we do NOT know what changed in each window.
That is the point: it tests whether DDI also behaves sensibly on real data.

The file is downloaded once and then kept in sample_data/elec2_electricity.csv,
so later runs work without internet.
"""

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER

ELEC2_LOCAL_FILE_PATH = PROJECT_ROOT_FOLDER / "sample_data" / "elec2_electricity.csv"

# "date" is left out on purpose: it simply counts upwards over time, so it would
# always look like drift and tell us nothing useful.
ELEC2_FEATURE_COLUMNS = [
    "day",        # day of the week (1 = Monday ... 7 = Sunday)
    "period",     # half-hour period of the day, scaled 0 to 1
    "nswprice",   # New South Wales electricity price (scaled)
    "nswdemand",  # New South Wales electricity demand (scaled)
    "vicprice",   # Victoria electricity price (scaled)
    "vicdemand",  # Victoria electricity demand (scaled)
    "transfer",   # electricity transferred between the two states (scaled)
]

ELEC2_PROFILE_NAME = "elec2_electricity"
TARGET_COLUMN_NAME = "target"


def download_or_load_elec2(openml_id):
    """Load ELEC2 from the local copy, or download it from OpenML the first time."""
    if ELEC2_LOCAL_FILE_PATH.exists():
        print(f"Loading ELEC2 from local copy: {ELEC2_LOCAL_FILE_PATH}")
        full_table = pd.read_csv(ELEC2_LOCAL_FILE_PATH)
        return full_table

    print("Downloading ELEC2 from OpenML (only needed once)...")
    # Imported here so the rest of the project does not need internet access
    from sklearn.datasets import fetch_openml

    downloaded = fetch_openml(data_id=openml_id, as_frame=True, parser="auto")
    full_table = downloaded.frame.copy()

    ELEC2_LOCAL_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_table.to_csv(ELEC2_LOCAL_FILE_PATH, index=False)
    print(f"Saved a local copy to: {ELEC2_LOCAL_FILE_PATH}")
    return full_table


def prepare_elec2_table(full_table):
    """Keep only the feature columns as numbers and turn UP/DOWN into 1/0."""
    prepared_table = pd.DataFrame()

    for column_name in ELEC2_FEATURE_COLUMNS:
        column_as_text = full_table[column_name].astype(str)
        prepared_table[column_name] = pd.to_numeric(column_as_text, errors="coerce")

    class_as_text = full_table["class"].astype(str).str.strip().str.upper()
    prepared_table[TARGET_COLUMN_NAME] = (class_as_text == "UP").astype(int)

    return prepared_table


def build_elec2_experiment_dataset(configuration):
    """
    Split ELEC2 in time order into 6 equal blocks:
        block 0      -> reference period W0
                        (first 60% = training rows, last 40% = reference-holdout rows,
                         kept in time order so the model never sees the future)
        blocks 1..5  -> monitoring windows W1..W5

    Returns a dictionary with exactly the same structure as the synthetic
    build_experiment_dataset(), so all later code can treat both the same way.
    """
    openml_id = configuration["real_dataset"]["openml_id"]
    total_windows = configuration["monitoring_windows"]
    training_share = configuration["reference_split"]["training_share"]

    full_table = download_or_load_elec2(openml_id)
    prepared_table = prepare_elec2_table(full_table)

    number_of_blocks = total_windows + 1
    rows_per_block = len(prepared_table) // number_of_blocks

    reference_table = prepared_table.iloc[0:rows_per_block]
    number_of_training_rows = int(rows_per_block * training_share)
    training_table = reference_table.iloc[0:number_of_training_rows].reset_index(drop=True)
    holdout_table = reference_table.iloc[number_of_training_rows:].reset_index(drop=True)

    monitoring_windows = {}
    for window_number in range(1, total_windows + 1):
        start_row = window_number * rows_per_block
        end_row = start_row + rows_per_block
        window_table = prepared_table.iloc[start_row:end_row].reset_index(drop=True)
        monitoring_windows[window_number] = window_table

    experiment_dataset = {
        "profile_name": ELEC2_PROFILE_NAME,
        "scenario_name": "real_world",
        "seed": None,
        "task_type": "classification",
        "feature_names": list(ELEC2_FEATURE_COLUMNS),
        "training_data": training_table,
        "reference_holdout_data": holdout_table,
        "monitoring_windows": monitoring_windows,
    }
    return experiment_dataset
