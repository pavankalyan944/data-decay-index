"""
streamlit_app.py

The Data Decay Index (DDI) web application for Data Scientists and ML Engineers.

Start it from the project folder with:
    streamlit run app/streamlit_app.py

Pages (left sidebar):
    1 Overview             what DDI measures and how to read it
    2. Setup               choose data (benchmark profile, ELEC2 or your own CSV) and load/train models
    3. Monitor a window    DDI score, level, diagnosis, dimension scores, explanation, feature drift
    4. Scenario timeline   all 5 windows of a scenario - DDI over time
    5. History             every saved monitoring run (SQLite database)
    6. Experiment results  tables and figures from the full experiments
    7. Report export       download a technical report for the latest run

All calculations are done by the ddi package; this file only draws the screens.
"""

import math
import sys
from pathlib import Path

# Make the project folder importable when Streamlit runs this file from app/
PROJECT_ROOT_FOLDER = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT_FOLDER) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOLDER))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ddi.app_service import (
    create_elec2_setup,
    create_synthetic_setup,
    create_uploaded_setup,
    get_all_synthetic_windows,
    get_baseline_performance_table,
    get_synthetic_window,
    guess_task_type,
    monitor_window,
    prepare_uploaded_window,
)
from ddi.config_loader import get_all_profile_names, load_configuration
from ddi.data.profiles import get_profile
from ddi.dimensions.common import DIMENSION_NAMES
from ddi.models.model_factory import get_model_display_name
from ddi.storage.history_store import delete_history, list_projects, load_history, save_monitoring_result
from ddi.storage.report_builder import build_html_report, build_markdown_report, collect_feature_drift_rows

# ----- Look and feel -----
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
LEVEL_COLOURS = {"STABLE": "#008a17", "WATCH": "#f2a600", "ALERT": "#ec4647", "NOT AVAILABLE": "#666666"}
LEVEL_ICONS = {"STABLE": "✅", "WATCH": "⚠️", "ALERT": "🚨", "NOT AVAILABLE": "⬜"}
SCENARIO_DISPLAY_NAMES = {
    "S1_stable": "S1 Stable (nothing changes)",
    "S2_gradual_drift": "S2 Gradual drift",
    "S3_sudden_drift": "S3 Sudden drift (from window 3)",
    "S4_concept_drift": "S4 Concept drift",
    "S5_data_quality_decay": "S5 Data-quality decay",
    "S6_benign_shift": "S6 Benign seasonal shift",
}
SHORT_DIMENSION_LABELS = {
    "D1_distribution": "D1 Distribution",
    "D2_feature_relevance": "D2 Relevance",
    "D3_feature_target": "D3 Feature-target",
    "D4_performance": "D4 Performance",
    "D5_uncertainty": "D5 Uncertainty",
}

st.set_page_config(page_title="Data Decay Index", page_icon="📉", layout="wide")


# =====================================================================
# Session state (what the app remembers while it is open)
# =====================================================================

def describe_profile_option(profile_name):
    """How a profile is shown in the drop-down list, e.g. 'credit_default  (classification)'."""
    return f"{profile_name}  ({get_profile(profile_name)['task_type']})"


def describe_scenario_option(scenario_name):
    """How a scenario is shown in the drop-down list, e.g. 'S4 Concept drift'."""
    return SCENARIO_DISPLAY_NAMES[scenario_name]


def initialise_session_state():
    defaults = {
        "configuration": None,
        "setup": None,
        "project_name": "",
        "context_cache": {},
        "calibration_cache": {},
        "previous_results": {},
        "last_run": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if st.session_state["configuration"] is None:
        configuration = load_configuration()
        configuration["run_mode"] = "development"   # the app always uses the fast data size
        st.session_state["configuration"] = configuration


def reset_monitoring_caches():
    st.session_state["context_cache"] = {}
    st.session_state["calibration_cache"] = {}
    st.session_state["previous_results"] = {}
    st.session_state["last_run"] = None


def require_setup():
    """Show a message and stop the page if no setup has been made yet."""
    if st.session_state["setup"] is None:
        st.info("Start on the **Setup** page: choose a dataset and load the models.")
        st.stop()
    return st.session_state["setup"]


# =====================================================================
# Reusable display pieces
# =====================================================================

def format_score(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.0f}"


def show_ddi_headline(score_result):
    level = score_result["ddi_level"]
    columns = st.columns([1.2, 1.2, 1, 2.6])
    columns[0].metric("DDI score (0-100)", format_score(score_result["ddi_score"]))
    columns[1].markdown(
        f"<div style='font-size:14px;color:#666'>Level</div>"
        f"<div style='font-size:30px;font-weight:600;color:{LEVEL_COLOURS[level]}'>{LEVEL_ICONS[level]} {level}</div>",
        unsafe_allow_html=True)
    columns[2].metric("Evidence coverage", f"{score_result['evidence_coverage']:.0%}")
    change = score_result["change_from_previous"]
    if change is not None and not math.isnan(change):
        columns[3].metric("Change since previous window", f"{change:+.0f} points")
    st.markdown(f"**Diagnosis: {score_result['diagnosis_title']}** — {score_result['recommended_action']}")


def dimension_score_chart(score_result):
    labels = []
    values = []
    texts = []
    for dimension_name in DIMENSION_NAMES:
        labels.append(SHORT_DIMENSION_LABELS[dimension_name])
        score = score_result["dimension_scores"][dimension_name]
        if score_result["dimension_available"][dimension_name]:
            values.append(score)
            texts.append(f"{score:.0f}")
        else:
            values.append(0)
            texts.append("not measured")

    figure = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=SERIES_COLOURS[0],
                              text=texts, textposition="outside",
                              hovertemplate="%{y}: %{text}<extra></extra>"))
    figure.add_vline(x=50, line_dash="dash", line_color="#666666", annotation_text="ALERT 50",
                     annotation_position="top")
    figure.update_layout(height=280, margin=dict(l=10, r=30, t=30, b=10), xaxis=dict(range=[0, 115], title="Score"),
                         yaxis=dict(autorange="reversed"), plot_bgcolor="white")
    figure.update_xaxes(gridcolor="#e6e6e6")
    return figure


def feature_drift_chart(measurement):
    rows = collect_feature_drift_rows(measurement)
    if len(rows) == 0:
        return None
    features = []
    psi_values = []
    for row in rows:
        features.append(row["feature"])
        psi_values.append(row["psi"])
    figure = go.Figure(go.Bar(x=psi_values, y=features, orientation="h", marker_color=SERIES_COLOURS[1],
                              hovertemplate="%{y}: PSI %{x:.3f}<extra></extra>"))
    figure.add_vline(x=0.25, line_dash="dash", line_color="#666666", annotation_text="PSI 0.25",
                     annotation_position="top")
    figure.update_layout(height=60 + 34 * len(features), margin=dict(l=10, r=20, t=30, b=10),
                         xaxis_title="PSI (input drift per feature)", yaxis=dict(autorange="reversed"),
                         plot_bgcolor="white")
    figure.update_xaxes(gridcolor="#e6e6e6")
    return figure


def show_full_result(measurement, score_result):
    show_ddi_headline(score_result)
    if score_result["sample_size_warning"]:
        st.warning(score_result["sample_size_warning"])
    if score_result["data_quality_warning"]:
        st.warning(score_result["data_quality_warning"])

    left, right = st.columns(2)
    with left:
        st.subheader("Dimension scores")
        st.plotly_chart(dimension_score_chart(score_result), width="stretch")
    with right:
        st.subheader("Input drift per feature (D1)")
        drift_figure = feature_drift_chart(measurement)
        if drift_figure is not None:
            st.plotly_chart(drift_figure, width="stretch")

    st.subheader("Explanation")
    for line in score_result["explanation_lines"][2:]:
        st.markdown(f"- {line}")

    d4_result = measurement["dimension_results"]["D4_performance"]
    if d4_result["is_available"]:
        with st.expander("Model performance details (D4)"):
            metric_rows = []
            for metric_name, values in d4_result["details"]["per_metric"].items():
                metric_rows.append({"metric": metric_name.upper(), "normal data": round(values["reference"], 4),
                                    "this window": round(values["window"], 4),
                                    "relative change (+ = worse)": f"{values['relative_drop']:+.1%}"})
            st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")


def save_and_remember(score_result, measurement, run_information):
    save_monitoring_result(score_result, run_information)
    st.session_state["last_run"] = {"score_result": score_result, "measurement": measurement,
                                    "run_information": run_information}


def choose_model(setup, key):
    model_names = list(setup["trained_models"].keys())
    default_position = 0
    if "gradient_boosting" in model_names:
        default_position = model_names.index("gradient_boosting")
    return st.selectbox("Model to monitor", model_names, index=default_position, key=key,
                        format_func=get_model_display_name)


# =====================================================================
# Pages
# =====================================================================

def page_overview():
    st.title("📉 Data Decay Index (DDI)")
    st.markdown(
        "Machine learning models are trained on yesterday's data but used on today's. "
        "When the data changes, models can silently become less reliable. **DDI measures that decay** "
        "with one explainable 0-100 score, built from five kinds of evidence:")
    overview_rows = [
        ["D1 Distribution change", "Have the input values changed?", "No", "PSI, KS test, Wasserstein"],
        ["D2 Feature relevance change", "Does the model still rely on the same features?", "Yes", "Permutation importance"],
        ["D3 Feature-target change", "Does the data still link inputs and target the same way?", "Yes", "Mutual information"],
        ["D4 Performance degradation", "Is the model actually making worse predictions?", "Yes", "ROC-AUC / RMSE"],
        ["D5 Uncertainty change", "Is the model more unsure, or over-confident?", "No", "Entropy / bootstrap spread"],
    ]
    st.dataframe(pd.DataFrame(overview_rows, columns=["Dimension", "Question", "Needs labels?", "Method"]),
                 hide_index=True, width="stretch")
    st.markdown(
        "**How to read the score:** every dimension is calibrated against normal random noise "
        "(0 = no more change than noise, 100 = severe). The DDI is the weighted average of the dimensions "
        "that could be measured - a missing dimension is never counted as zero.\n\n"
        f"{LEVEL_ICONS['STABLE']} **STABLE** below 25  ·  {LEVEL_ICONS['WATCH']} **WATCH** 25-49  ·  "
        f"{LEVEL_ICONS['ALERT']} **ALERT** 50 or more\n\n"
        "**Two modes:** before true outcomes arrive, DDI runs *label-free* (D1 + D5) as an early warning; "
        "once labels arrive, all five dimensions confirm the impact and diagnose the cause.")
    st.markdown("**Start on the Setup page** in the sidebar.")


def page_setup():
    st.title("Setup: data and models")
    configuration = st.session_state["configuration"]

    st.session_state["project_name"] = st.text_input(
        "Project name (used to group saved runs in History)",
        value=st.session_state["project_name"] or "DDI demo")

    source = st.radio("Data source", ["Synthetic benchmark profile", "ELEC2 real-world dataset", "Upload my own CSV"],
                      horizontal=True)

    if source == "Synthetic benchmark profile":
        profile_names = get_all_profile_names(configuration)
        profile_name = st.selectbox("Profile", profile_names,
                                    format_func=describe_profile_option)
        profile = get_profile(profile_name)
        st.caption(f"{profile['business_description']}  Target: {profile['target_description']}.")
        seed = st.selectbox("Random seed", configuration["random_seeds"])
        if st.button("Load data and models", type="primary"):
            with st.spinner("Loading data and models (training only if not saved yet)..."):
                st.session_state["setup"] = create_synthetic_setup(profile_name, seed, configuration)
                reset_monitoring_caches()

    elif source == "ELEC2 real-world dataset":
        st.caption("New South Wales electricity market (OpenML 151). Predict whether the price goes UP or DOWN. "
                   "The data is split in time order: the first block is normal data, the next five are monitoring windows.")
        if st.button("Load ELEC2 and models", type="primary"):
            with st.spinner("Loading ELEC2 and models..."):
                st.session_state["setup"] = create_elec2_setup(configuration)
                reset_monitoring_caches()

    else:
        st.caption("Upload a CSV of **normal (reference) data** that includes the true target. "
                   "Number columns become features. 60% trains the models, 40% becomes the baseline.")
        uploaded_file = st.file_uploader("Reference data (CSV)", type=["csv"])
        if uploaded_file is not None:
            uploaded_table = pd.read_csv(uploaded_file)
            st.dataframe(uploaded_table.head(), width="stretch")
            target_column = st.selectbox("Target column", list(uploaded_table.columns),
                                         index=len(uploaded_table.columns) - 1)
            guessed = guess_task_type(uploaded_table[target_column])
            if guessed == "classification":
                guessed_position = 0
            else:
                guessed_position = 1
            task_type = st.radio("Task type", ["classification", "regression"],
                                 index=guessed_position, horizontal=True)
            if st.button("Train the three models", type="primary"):
                with st.spinner("Training models on your data..."):
                    try:
                        st.session_state["setup"] = create_uploaded_setup(
                            uploaded_table, target_column, task_type, configuration,
                            st.session_state["project_name"])
                        reset_monitoring_caches()
                        for message in st.session_state["setup"]["upload_messages"]:
                            st.info(message)
                    except ValueError as error:
                        st.error(str(error))

    setup = st.session_state["setup"]
    if setup is not None:
        st.success(f"Ready: **{setup['profile_name']}** ({setup['task_type']}), "
                   f"{len(setup['training_data'])} training rows, "
                   f"{len(setup['reference_holdout_data'])} reference rows, {len(setup['feature_names'])} features.")
        st.subheader("Model performance on normal data")
        st.dataframe(get_baseline_performance_table(setup, configuration).round(3), hide_index=True,
                     width="stretch")
        st.caption("Next: open **Monitor a window** or **Scenario timeline** in the sidebar.")


def page_monitor_window():
    st.title("Monitor a window")
    setup = require_setup()
    configuration = st.session_state["configuration"]
    model_name = choose_model(setup, "monitor_model")

    window_table = None
    labels_available = True
    scenario_name = ""
    window_label = ""

    if setup["data_source"] == "synthetic":
        column_a, column_b = st.columns(2)
        scenario_name = column_a.selectbox("Scenario", configuration["scenarios"],
                                           format_func=describe_scenario_option)
        window_number = column_b.selectbox("Window", [1, 2, 3, 4, 5], index=4)
        labels_available = st.toggle("True labels are available for this window", value=True,
                                     help="Switch off to see label-free mode (D1 + D5 only).")
        window_table = get_synthetic_window(setup, scenario_name, window_number, configuration)
        window_label = f"W{window_number}"
    elif setup["data_source"] == "elec2":
        window_number = st.selectbox("Window (time order)", [1, 2, 3, 4, 5])
        labels_available = st.toggle("True labels are available for this window", value=True)
        window_table = setup["elec2_windows"][window_number]
        scenario_name = "real_world"
        window_label = f"W{window_number}"
    else:
        uploaded_window = st.file_uploader("New data window (CSV, same columns; target column optional)", type=["csv"])
        if uploaded_window is not None:
            window_label = st.text_input("Window name", value=uploaded_window.name)
            try:
                window_table, labels_available, messages = prepare_uploaded_window(pd.read_csv(uploaded_window), setup)
                for message in messages:
                    st.info(message)
            except ValueError as error:
                st.error(str(error))
                st.stop()
        scenario_name = "uploaded"

    if window_table is None:
        st.stop()

    st.caption(f"{len(window_table)} rows in this window.")
    if st.button("Calculate DDI", type="primary"):
        with st.spinner("Measuring D1-D5 (the first run per model also calibrates normal noise, ~30-60 s)..."):
            previous_key = f"{model_name}__{labels_available}"
            measurement, score_result = monitor_window(
                setup, model_name, window_table, labels_available, configuration,
                st.session_state["context_cache"], st.session_state["calibration_cache"],
                previous_score_result=st.session_state["previous_results"].get(previous_key))
            st.session_state["previous_results"][previous_key] = score_result
            run_information = {
                "project_name": st.session_state["project_name"], "data_source": setup["data_source"],
                "profile_name": setup["profile_name"], "scenario_name": scenario_name,
                "window_label": window_label, "model_name": model_name,
            }
            save_and_remember(score_result, measurement, run_information)

    if st.session_state["last_run"] is not None:
        last_run = st.session_state["last_run"]
        information = last_run["run_information"]
        st.divider()
        st.caption(f"Result for: {information['profile_name']} · {information['scenario_name']} · "
                   f"{information['window_label']} · {get_model_display_name(information['model_name'])}"
                   " (saved to History)")
        show_full_result(last_run["measurement"], last_run["score_result"])


def page_scenario_timeline():
    st.title("Scenario timeline")
    setup = require_setup()
    configuration = st.session_state["configuration"]

    if setup["data_source"] == "uploaded":
        st.info("The timeline uses the benchmark scenarios or ELEC2. For your own data, upload windows one by one "
                "on **Monitor a window**; the **History** page then shows them over time.")
        st.stop()

    model_name = choose_model(setup, "timeline_model")
    if setup["data_source"] == "synthetic":
        scenario_name = st.selectbox("Scenario", configuration["scenarios"], index=3,
                                     format_func=describe_scenario_option)
    else:
        scenario_name = "real_world"
        st.caption("ELEC2: the five windows follow each other in time.")

    if st.button("Run all 5 windows", type="primary"):
        if setup["data_source"] == "synthetic":
            windows = get_all_synthetic_windows(setup, scenario_name, configuration)
        else:
            windows = setup["elec2_windows"]

        timeline_rows = []
        progress = st.progress(0, text="Calibrating and measuring...")
        previous_full = None
        previous_label_free = None
        for window_number, window_table in windows.items():
            measurement, full_result = monitor_window(
                setup, model_name, window_table, True, configuration, st.session_state["context_cache"],
                st.session_state["calibration_cache"], previous_full)
            label_free_measurement, label_free_result = monitor_window(
                setup, model_name, window_table, False, configuration, st.session_state["context_cache"],
                st.session_state["calibration_cache"], previous_label_free)
            previous_full = full_result
            previous_label_free = label_free_result

            run_information = {
                "project_name": st.session_state["project_name"], "data_source": setup["data_source"],
                "profile_name": setup["profile_name"], "scenario_name": scenario_name,
                "window_label": f"W{window_number}", "model_name": model_name,
            }
            save_and_remember(full_result, measurement, run_information)

            row = {"window": window_number, "DDI full": full_result["ddi_score"],
                   "DDI label-free": label_free_result["ddi_score"], "level": full_result["ddi_level"],
                   "diagnosis": full_result["diagnosis_title"]}
            for dimension_name in DIMENSION_NAMES:
                row[SHORT_DIMENSION_LABELS[dimension_name]] = full_result["dimension_scores"][dimension_name]
            timeline_rows.append(row)
            progress.progress(window_number / len(windows), text=f"Window {window_number} of {len(windows)} done")
        progress.empty()
        st.session_state["timeline"] = {"rows": timeline_rows, "scenario_name": scenario_name,
                                        "model_name": model_name}

    if "timeline" in st.session_state and st.session_state["timeline"] is not None:
        timeline = st.session_state["timeline"]
        timeline_table = pd.DataFrame(timeline["rows"])
        st.subheader(f"{timeline['scenario_name']} · {get_model_display_name(timeline['model_name'])}")

        figure = go.Figure()
        figure.add_trace(go.Scatter(x=timeline_table["window"], y=timeline_table["DDI full"], mode="lines+markers",
                                    name="DDI full (with labels)", line=dict(color=SERIES_COLOURS[0], width=2),
                                    marker=dict(size=9)))
        figure.add_trace(go.Scatter(x=timeline_table["window"], y=timeline_table["DDI label-free"],
                                    mode="lines+markers", name="DDI label-free (D1 + D5)",
                                    line=dict(color=SERIES_COLOURS[1], width=2), marker=dict(size=9)))
        figure.add_hline(y=50, line_dash="dash", line_color="#666666", annotation_text="ALERT")
        figure.add_hline(y=25, line_dash="dot", line_color="#999999", annotation_text="WATCH")
        figure.update_layout(height=360, yaxis=dict(range=[0, 105], title="DDI (0-100)"),
                             xaxis=dict(title="Monitoring window", dtick=1), plot_bgcolor="white",
                             hovermode="x unified", legend=dict(orientation="h", y=1.12))
        figure.update_yaxes(gridcolor="#e6e6e6")
        st.plotly_chart(figure, width="stretch")

        display_table = timeline_table.copy()
        for column_name in display_table.columns:
            if display_table[column_name].dtype.kind == "f":
                display_table[column_name] = display_table[column_name].round(0)
        st.dataframe(display_table, hide_index=True, width="stretch")
        st.caption("All 5 windows were saved to History. The last window is available on Report export.")


def page_history():
    st.title("Monitoring history")
    projects = list_projects()
    if len(projects) == 0:
        st.info("No saved runs yet. Every DDI calculation is saved here automatically.")
        st.stop()

    chosen_project = st.selectbox("Project", ["All projects"] + projects)
    if chosen_project == "All projects":
        project_filter = None
    else:
        project_filter = chosen_project
    history_table = load_history(project_name=project_filter)
    st.caption(f"{len(history_table)} saved runs.")

    chart_table = history_table.sort_values("id")
    figure = go.Figure(go.Scatter(
        x=list(range(1, len(chart_table) + 1)), y=chart_table["ddi_score"], mode="lines+markers",
        line=dict(color=SERIES_COLOURS[0], width=2), marker=dict(size=8),
        customdata=chart_table[["created_at", "profile_name", "scenario_name", "window_label", "model_name", "ddi_level"]],
        hovertemplate=("DDI %{y:.0f} (%{customdata[5]})<br>%{customdata[1]} · %{customdata[2]} · "
                       "%{customdata[3]}<br>%{customdata[4]} · %{customdata[0]}<extra></extra>")))
    figure.add_hline(y=50, line_dash="dash", line_color="#666666", annotation_text="ALERT")
    figure.update_layout(height=320, yaxis=dict(range=[0, 105], title="DDI"), xaxis_title="Run number (oldest to newest)",
                         plot_bgcolor="white")
    figure.update_yaxes(gridcolor="#e6e6e6")
    st.plotly_chart(figure, width="stretch")

    shown_columns = ["id", "created_at", "project_name", "profile_name", "scenario_name", "window_label", "model_name",
                     "labels_available", "ddi_score", "ddi_level", "diagnosis_code", "evidence_coverage",
                     "d1_score", "d2_score", "d3_score", "d4_score", "d5_score"]
    st.dataframe(history_table[shown_columns].round(1), hide_index=True, width="stretch")
    st.download_button("Download history as CSV", history_table.to_csv(index=False), "ddi_history.csv", "text/csv")

    with st.expander("Delete history"):
        st.warning("This permanently deletes the saved runs shown above. It cannot be undone.")
        if st.button("Delete these runs"):
            deleted_count = delete_history(project_name=project_filter)
            st.success(f"Deleted {deleted_count} runs.")
            st.rerun()


def page_experiment_results():
    st.title("Experiment results")
    available_modes = []
    for mode in ["final", "development"]:
        if (PROJECT_ROOT_FOLDER / "results" / "tables" / mode / "table1_method_comparison.csv").exists():
            available_modes.append(mode)
    if len(available_modes) == 0:
        st.info("No experiment results yet. Run: python -m ddi.experiments.experiment_runner, then "
                "python -m ddi.experiments.analysis")
        st.stop()

    run_mode = st.radio("Results", available_modes, horizontal=True)
    tables_folder = PROJECT_ROOT_FOLDER / "results" / "tables" / run_mode
    figures_folder = PROJECT_ROOT_FOLDER / "results" / "figures" / run_mode

    table_files = [
        ("Method comparison", "table1_method_comparison.csv"),
        ("Alert rate by scenario", "table2_alert_rate_by_scenario.csv"),
        ("Warning lead time", "table3_lead_time.csv"),
        ("Correlation with real decay", "table4_correlation.csv"),
        ("Ablation (weightings)", "table5_ablation.csv"),
        ("Diagnosis accuracy", "table6_diagnosis_accuracy.csv"),
        ("ELEC2 real-world", "table8_elec2.csv"),
    ]
    tab_titles = ["Figures"]
    for title, file_name in table_files:
        tab_titles.append(title)
    tabs = st.tabs(tab_titles)
    with tabs[0]:
        for figure_file in sorted(figures_folder.glob("*.png")):
            st.image(str(figure_file), width="stretch")
    for position, (title, file_name) in enumerate(table_files, start=1):
        with tabs[position]:
            file_path = tables_folder / file_name
            if file_path.exists():
                table = pd.read_csv(file_path)
                st.dataframe(table.round(3), hide_index=True, width="stretch")
            else:
                st.info("Not available.")


def page_report_export():
    st.title("Report export")
    last_run = st.session_state["last_run"]
    if last_run is None:
        st.info("Calculate a DDI first (Monitor a window or Scenario timeline). The latest result can be exported here.")
        st.stop()

    information = last_run["run_information"]
    st.markdown(f"Latest run: **{information['profile_name']} · {information['scenario_name']} · "
                f"{information['window_label']} · {get_model_display_name(information['model_name'])}**")
    markdown_report = build_markdown_report(last_run["score_result"], last_run["measurement"], information)
    html_report = build_html_report(last_run["score_result"], last_run["measurement"], information)

    file_stem = f"ddi_report_{information['profile_name']}_{information['scenario_name']}_{information['window_label']}"
    file_stem = file_stem.replace(" ", "_").replace(".", "_")
    column_a, column_b = st.columns(2)
    column_a.download_button("Download report (HTML, printable to PDF)", html_report, f"{file_stem}.html", "text/html",
                             type="primary")
    column_b.download_button("Download report (Markdown)", markdown_report, f"{file_stem}.md", "text/markdown")
    st.divider()
    st.markdown(markdown_report)


# =====================================================================
# Navigation
# =====================================================================

PAGES = {
    "1 · Overview": page_overview,
    "2 · Setup": page_setup,
    "3 · Monitor a window": page_monitor_window,
    "4 · Scenario timeline": page_scenario_timeline,
    "5 · History": page_history,
    "6 · Experiment results": page_experiment_results,
    "7 · Report export": page_report_export,
}


def main():
    initialise_session_state()
    st.sidebar.title("📉 Data Decay Index")
    chosen_page = st.sidebar.radio("Pages", list(PAGES.keys()))
    setup = st.session_state["setup"]
    if setup is not None:
        st.sidebar.success(f"Loaded: {setup['profile_name']}\n\n({setup['task_type']})")
    else:
        st.sidebar.info("No data loaded yet.")
    st.sidebar.caption("For Data Scientists and ML Engineers: monitor how data changes affect model reliability.")
    PAGES[chosen_page]()


main()
