"""
Section 6 checks: history database, report export, the app service
(including your-own-CSV uploads) and a smoke test of every app page.
"""

import math

import numpy as np
import pandas as pd
import pytest

import ddi.storage.history_store as history_store_module
from ddi.app_service import (
    create_synthetic_setup,
    create_uploaded_setup,
    get_baseline_performance_table,
    get_synthetic_window,
    guess_task_type,
    monitor_window,
    prepare_uploaded_reference,
    prepare_uploaded_window,
)
from ddi.config_loader import load_configuration
from ddi.storage.history_store import delete_history, list_projects, load_history, save_monitoring_result
from ddi.storage.report_builder import build_html_report, build_markdown_report

CONFIGURATION = load_configuration()
CONFIGURATION["run_mode"] = "development"
CONFIGURATION["null_bootstrap_samples"]["development"] = 5   # keep the tests fast


@pytest.fixture(autouse=True)
def temporary_database(tmp_path, monkeypatch):
    """Every test uses its own empty database, never your real history."""
    monkeypatch.setattr(history_store_module, "DEFAULT_DATABASE_PATH", tmp_path / "test_history.db")


@pytest.fixture(scope="module")
def credit_setup():
    return create_synthetic_setup("credit_default", 11, CONFIGURATION)


@pytest.fixture(scope="module")
def concept_drift_result(credit_setup):
    window_table = get_synthetic_window(credit_setup, "S4_concept_drift", 5, CONFIGURATION)
    measurement, score_result = monitor_window(credit_setup, "logistic_regression", window_table, True,
                                               CONFIGURATION, {}, {})
    return measurement, score_result


RUN_INFORMATION = {"project_name": "test project", "data_source": "synthetic", "profile_name": "credit_default",
                   "scenario_name": "S4_concept_drift", "window_label": "W5", "model_name": "logistic_regression"}


# ---------- history database ----------

def test_save_load_and_delete_history(concept_drift_result):
    measurement, score_result = concept_drift_result
    first_id = save_monitoring_result(score_result, RUN_INFORMATION)
    second_id = save_monitoring_result(score_result, dict(RUN_INFORMATION, project_name="other project"))
    assert second_id > first_id

    history_table = load_history()
    assert len(history_table) == 2
    assert history_table.iloc[0]["id"] == second_id          # newest first
    assert history_table.iloc[0]["ddi_level"] == score_result["ddi_level"]
    assert set(list_projects()) == {"test project", "other project"}

    assert len(load_history(project_name="test project")) == 1
    assert delete_history(project_name="test project") == 1
    assert len(load_history()) == 1
    assert delete_history() == 1
    assert len(load_history()) == 0


def test_missing_scores_are_stored_as_empty(concept_drift_result):
    measurement, score_result = concept_drift_result
    label_free_copy = dict(score_result)
    label_free_copy["dimension_scores"] = dict(score_result["dimension_scores"])
    label_free_copy["dimension_scores"]["D4_performance"] = float("nan")
    save_monitoring_result(label_free_copy, RUN_INFORMATION)
    stored_value = load_history().iloc[0]["d4_score"]
    assert stored_value is None or math.isnan(stored_value)


# ---------- reports ----------

def test_markdown_report_contains_key_sections(concept_drift_result):
    measurement, score_result = concept_drift_result
    report = build_markdown_report(score_result, measurement, RUN_INFORMATION)
    for expected_text in ["# Data Decay Index - Monitoring Report", "## Run details", "## Dimension scores",
                          "## Explanation", "## Input drift per feature (D1)", "## Model performance (D4)",
                          "credit_default", score_result["diagnosis_title"]]:
        assert expected_text in report


def test_html_report_is_a_complete_page(concept_drift_result):
    measurement, score_result = concept_drift_result
    page = build_html_report(score_result, measurement, RUN_INFORMATION)
    assert page.startswith("<!DOCTYPE html>")
    assert page.endswith("</html>")
    assert "<table>" in page and "<h2>" in page and "<li>" in page


# ---------- app service ----------

def test_baseline_table_has_three_models(credit_setup):
    table = get_baseline_performance_table(credit_setup, CONFIGURATION)
    assert len(table) == 3
    assert (table["score_on_normal_data"] > 0.7).all()


def test_concept_drift_through_the_service(concept_drift_result):
    measurement, score_result = concept_drift_result
    assert score_result["ddi_level"] in ["WATCH", "ALERT"]
    assert score_result["evidence_coverage"] == pytest.approx(1.0)


def test_guess_task_type():
    assert guess_task_type(pd.Series(["yes", "no", "yes"])) == "classification"
    assert guess_task_type(pd.Series([1.5, 2.7, 3.1, 4.0])) == "regression"


def make_uploaded_table(number_of_rows, seed):
    random_generator = np.random.default_rng(seed)
    table = pd.DataFrame({
        "age": random_generator.normal(40, 10, number_of_rows),
        "income": random_generator.normal(50000, 12000, number_of_rows),
        "city": random_generator.choice(["Berlin", "Munich"], number_of_rows),
    })
    risk = (table["age"] - 40) / 10 - (table["income"] - 50000) / 12000
    table["churned"] = np.where(risk + random_generator.normal(0, 0.5, number_of_rows) > 0, "yes", "no")
    return table


def test_uploaded_reference_is_cleaned():
    clean_table, feature_names, positive_value, messages = prepare_uploaded_reference(
        make_uploaded_table(400, 1), "churned", "classification")
    assert feature_names == ["age", "income"]
    assert positive_value == "yes"
    assert set(clean_table["target"].unique()) == {0, 1}
    assert any("city" in message for message in messages)


def test_uploaded_reference_errors():
    with pytest.raises(ValueError):
        prepare_uploaded_reference(make_uploaded_table(400, 1), "not_a_column", "classification")
    with pytest.raises(ValueError):
        prepare_uploaded_reference(make_uploaded_table(50, 1), "churned", "classification")


def test_uploaded_end_to_end_with_and_without_labels():
    setup = create_uploaded_setup(make_uploaded_table(1000, 1), "churned", "classification",
                                  CONFIGURATION, "my upload")
    assert len(setup["trained_models"]) == 3

    labelled_window, labels_available, messages = prepare_uploaded_window(make_uploaded_table(300, 2), setup)
    assert labels_available is True
    measurement, score_result = monitor_window(setup, "logistic_regression", labelled_window, True,
                                               CONFIGURATION, {}, {})
    assert score_result["evidence_coverage"] == pytest.approx(1.0)

    unlabelled = make_uploaded_table(300, 3).drop(columns=["churned"])
    unlabelled_window, labels_available, messages = prepare_uploaded_window(unlabelled, setup)
    assert labels_available is False
    assert any("label-free" in message for message in messages)
    measurement, score_result = monitor_window(setup, "logistic_regression", unlabelled_window, False,
                                               CONFIGURATION, {}, {})
    assert score_result["evidence_coverage"] == pytest.approx(0.4)


def test_uploaded_window_with_missing_feature_column_is_rejected():
    setup = create_uploaded_setup(make_uploaded_table(600, 1), "churned", "classification",
                                  CONFIGURATION, "my upload")
    with pytest.raises(ValueError):
        prepare_uploaded_window(make_uploaded_table(300, 2).drop(columns=["age"]), setup)


# ---------- the app itself ----------

def test_every_app_page_opens_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("app/streamlit_app.py", default_timeout=120)
    app.run()
    assert len(app.exception) == 0
    page_names = app.sidebar.radio[0].options
    assert len(page_names) == 7
    for page_name in page_names:
        app.sidebar.radio[0].set_value(page_name).run()
        assert len(app.exception) == 0, page_name
