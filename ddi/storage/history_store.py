"""
history_store.py

Saves every monitoring run to a small SQLite database, so the app can show the
history of DDI scores over time (and it survives closing the app).

SQLite is a database stored in a single file (results/ddi_history.db). It needs
no server and comes built into Python. The .db file is listed in .gitignore,
so it stays on your computer and is never uploaded to GitHub.

One table, one row per monitored window:
    monitoring_runs (id, created_at, project_name, data_source, profile_name,
                     scenario_name, window_label, model_name, labels_available,
                     window_rows, ddi_score, ddi_level, diagnosis_code,
                     evidence_coverage, d1_score ... d5_score, explanation_text)
"""

import json
import math
import sqlite3
from datetime import datetime

import pandas as pd

from ddi.config_loader import PROJECT_ROOT_FOLDER

DEFAULT_DATABASE_PATH = PROJECT_ROOT_FOLDER / "results" / "ddi_history.db"

DIMENSION_COLUMN_NAMES = {
    "D1_distribution": "d1_score",
    "D2_feature_relevance": "d2_score",
    "D3_feature_target": "d3_score",
    "D4_performance": "d4_score",
    "D5_uncertainty": "d5_score",
}

CREATE_TABLE_STATEMENT = """
CREATE TABLE IF NOT EXISTS monitoring_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    project_name TEXT,
    data_source TEXT,
    profile_name TEXT,
    scenario_name TEXT,
    window_label TEXT,
    model_name TEXT,
    labels_available INTEGER,
    window_rows INTEGER,
    ddi_score REAL,
    ddi_level TEXT,
    diagnosis_code TEXT,
    evidence_coverage REAL,
    d1_score REAL,
    d2_score REAL,
    d3_score REAL,
    d4_score REAL,
    d5_score REAL,
    explanation_text TEXT
)
"""


def open_connection(database_path=None):
    """
    Open the database file (it is created automatically the first time).
    database_path=None means the default file results/ddi_history.db.
    """
    if database_path is None:
        database_path = DEFAULT_DATABASE_PATH
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(database_path))
    connection.execute(CREATE_TABLE_STATEMENT)
    return connection


def value_or_none(value):
    """SQLite cannot store NaN, so store 'not a number' as an empty value (NULL)."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def save_monitoring_result(score_result, run_information, database_path=None):
    """
    Save one monitored window.
    run_information: dictionary with project_name, data_source, profile_name,
                     scenario_name, window_label and model_name.
    Returns the id of the new row.
    """
    if score_result["labels_available"]:
        labels_flag = 1
    else:
        labels_flag = 0

    row_values = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_name": run_information.get("project_name", ""),
        "data_source": run_information.get("data_source", ""),
        "profile_name": run_information.get("profile_name", ""),
        "scenario_name": run_information.get("scenario_name", ""),
        "window_label": run_information.get("window_label", ""),
        "model_name": run_information.get("model_name", ""),
        "labels_available": labels_flag,
        "window_rows": score_result["window_rows"],
        "ddi_score": value_or_none(score_result["ddi_score"]),
        "ddi_level": score_result["ddi_level"],
        "diagnosis_code": score_result["diagnosis_code"],
        "evidence_coverage": value_or_none(score_result["evidence_coverage"]),
        "explanation_text": json.dumps(score_result["explanation_lines"]),
    }
    for dimension_name, column_name in DIMENSION_COLUMN_NAMES.items():
        row_values[column_name] = value_or_none(score_result["dimension_scores"][dimension_name])

    column_names = list(row_values.keys())
    placeholders = ", ".join(["?"] * len(column_names))
    statement = f"INSERT INTO monitoring_runs ({', '.join(column_names)}) VALUES ({placeholders})"

    connection = open_connection(database_path)
    values_in_order = []
    for column_name in column_names:
        values_in_order.append(row_values[column_name])
    cursor = connection.execute(statement, values_in_order)
    connection.commit()
    new_id = cursor.lastrowid
    connection.close()
    return new_id


def load_history(database_path=None, project_name=None):
    """Load saved runs as a table (newest first), optionally only for one project."""
    connection = open_connection(database_path)
    if project_name:
        history_table = pd.read_sql_query(
            "SELECT * FROM monitoring_runs WHERE project_name = ? ORDER BY id DESC",
            connection, params=[project_name])
    else:
        history_table = pd.read_sql_query("SELECT * FROM monitoring_runs ORDER BY id DESC", connection)
    connection.close()
    return history_table


def list_projects(database_path=None):
    """Names of all projects that have saved runs."""
    connection = open_connection(database_path)
    rows = connection.execute(
        "SELECT DISTINCT project_name FROM monitoring_runs ORDER BY project_name").fetchall()
    connection.close()
    project_names = []
    for row in rows:
        if row[0]:
            project_names.append(row[0])
    return project_names


def delete_history(database_path=None, project_name=None):
    """Delete saved runs (all of them, or only one project's). Returns how many were deleted."""
    connection = open_connection(database_path)
    if project_name:
        cursor = connection.execute("DELETE FROM monitoring_runs WHERE project_name = ?", [project_name])
    else:
        cursor = connection.execute("DELETE FROM monitoring_runs")
    connection.commit()
    deleted_count = cursor.rowcount
    connection.close()
    return deleted_count
