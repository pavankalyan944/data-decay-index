"""
analysis.py

Turns the raw experiment rows into the tables and figures for the report.

GROUND TRUTH used to judge every method:
    "true decay" = the model's real performance in the window is at least 10% worse
                   than on normal data (ROC-AUC for classification, RMSE for regression).
    This is measured per model, because the same drift harms different models differently.

What is calculated:
    Table 1  method comparison     detection rate, false-alarm rate, precision, F1
    Table 2  alert rate by scenario
    Table 3  warning lead time     how many windows BEFORE real decay a method warned
    Table 4  correlation           does a higher score go with a bigger real drop?
    Table 5  ablation              DDI with different weightings / aggregation
    Table 6  diagnosis accuracy    does DDI name the right type of decay?
    Table 7  model comparison      which model decays most under which change
    Table 8  ELEC2 real-world results
    Figures 1-6 (PNG) for the report

Run from the project folder with:
    python -m ddi.experiments.analysis --mode development
    python -m ddi.experiments.analysis --mode final
"""

import argparse
import math

import matplotlib

matplotlib.use("Agg")   # draw straight to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ddi.config_loader import PROJECT_ROOT_FOLDER, load_configuration
from ddi.dimensions.common import DIMENSION_NAMES
from ddi.experiments.methods import (
    LABEL_FREE_METHODS,
    LABELLED_METHODS,
    METHOD_DISPLAY_NAMES,
    SHORT_DIMENSION_NAMES,
    add_ablation_columns,
    add_method_alert_columns,
    get_ablation_variant_names,
)
from ddi.models.model_factory import get_model_display_name

RAW_RUNS_FOLDER = PROJECT_ROOT_FOLDER / "results" / "raw_runs"
REAL_WORLD_SCENARIO = "real_world"


def to_display_names(scenario_names):
    """Turn internal scenario names (S4_concept_drift) into readable ones (S4 Concept drift)."""
    display_names = []
    for scenario_name in scenario_names:
        display_names.append(SCENARIO_DISPLAY_NAMES[scenario_name])
    return display_names


def safe_share(count, total):
    """count / total, or 'not a number' when total is 0."""
    if total == 0:
        return float("nan")
    return count / total

SCENARIO_DISPLAY_NAMES = {
    "S1_stable": "S1 Stable",
    "S2_gradual_drift": "S2 Gradual drift",
    "S3_sudden_drift": "S3 Sudden drift",
    "S4_concept_drift": "S4 Concept drift",
    "S5_data_quality_decay": "S5 Data-quality decay",
    "S6_benign_shift": "S6 Benign shift",
}

EXPECTED_DIAGNOSIS_WHEN_DECAYED = {
    "S2_gradual_drift": ["HARMFUL_DATA_DRIFT"],
    "S3_sudden_drift": ["HARMFUL_DATA_DRIFT"],
    "S4_concept_drift": ["CONCEPT_DRIFT"],
    "S5_data_quality_decay": ["DATA_QUALITY"],
}
EXPECTED_DIAGNOSIS_WHEN_HARMLESS = ["STABLE", "HARMLESS_DRIFT", "MINOR_CHANGES"]

# ----- Chart style (validated reference palette, light mode) -----
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOUR = "#e6e6e6"
SEQUENTIAL_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# =====================================================================
# Basic metric helpers
# =====================================================================

def calculate_alert_metrics(alerts, truth):
    """Detection rate, false-alarm rate, precision and F1 for one method."""
    alerts = np.asarray(alerts, dtype=bool)
    truth = np.asarray(truth, dtype=bool)

    true_positives = int(np.sum(alerts & truth))
    false_positives = int(np.sum(alerts & ~truth))
    false_negatives = int(np.sum(~alerts & truth))
    true_negatives = int(np.sum(~alerts & ~truth))

    if true_positives + false_negatives > 0:
        detection_rate = true_positives / (true_positives + false_negatives)
    else:
        detection_rate = float("nan")

    if false_positives + true_negatives > 0:
        false_alarm_rate = false_positives / (false_positives + true_negatives)
    else:
        false_alarm_rate = float("nan")

    if true_positives + false_positives > 0:
        precision = true_positives / (true_positives + false_positives)
    else:
        precision = float("nan")

    if not math.isnan(precision) and not math.isnan(detection_rate) and (precision + detection_rate) > 0:
        f1_score = 2 * precision * detection_rate / (precision + detection_rate)
    else:
        f1_score = 0.0

    return {
        "detection_rate": detection_rate,
        "false_alarm_rate": false_alarm_rate,
        "precision": precision,
        "f1": f1_score,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
    }


def calculate_lead_time_for_run(run_rows, alert_column):
    """
    For one run (one profile/seed/model/scenario, windows 1..5):
        first_decay_window = first window with true decay
        first_alert_window = first window the method alerted
        lead_time          = first_decay_window - first_alert_window
                             (positive = warned early, 0 = warned on time, negative = late)
    Returns None if the run never truly decays.
    """
    run_rows = run_rows.sort_values("window_number")
    decayed_windows = run_rows[run_rows["is_true_decay"]]["window_number"].tolist()
    if len(decayed_windows) == 0:
        return None
    first_decay_window = decayed_windows[0]

    alert_windows = run_rows[run_rows[alert_column]]["window_number"].tolist()
    if len(alert_windows) == 0:
        return {"first_decay_window": first_decay_window, "first_alert_window": None, "lead_time": None}

    first_alert_window = alert_windows[0]
    return {
        "first_decay_window": first_decay_window,
        "first_alert_window": first_alert_window,
        "lead_time": first_decay_window - first_alert_window,
    }


# =====================================================================
# Tables
# =====================================================================

def build_method_comparison_table(synthetic_rows):
    """Table 1: every method judged against true decay, plus false alarms on S1/S6."""
    harmless_scenarios = synthetic_rows["scenario_name"].isin(["S1_stable", "S6_benign_shift"])
    table_rows = []

    for method_name in LABEL_FREE_METHODS + LABELLED_METHODS:
        alert_column = f"alert_{method_name}"
        metrics = calculate_alert_metrics(synthetic_rows[alert_column], synthetic_rows["is_true_decay"])
        harmless_alert_rate = synthetic_rows.loc[harmless_scenarios, alert_column].mean()

        if method_name in LABEL_FREE_METHODS:
            needs_labels = "No"
        else:
            needs_labels = "Yes"

        table_rows.append({
            "method": METHOD_DISPLAY_NAMES[method_name],
            "needs_labels": needs_labels,
            "detection_rate": metrics["detection_rate"],
            "false_alarm_rate": metrics["false_alarm_rate"],
            "precision": metrics["precision"],
            "f1": metrics["f1"],
            "alert_rate_on_S1_and_S6": harmless_alert_rate,
        })
    return pd.DataFrame(table_rows)


def build_alert_rate_by_scenario_table(synthetic_rows):
    """Table 2: share of windows with an alert, per scenario and method (plus the true decay share)."""
    table = pd.DataFrame(index=list(SCENARIO_DISPLAY_NAMES.keys()))
    table["truly_decayed_share"] = synthetic_rows.groupby("scenario_name")["is_true_decay"].mean()
    for method_name in LABEL_FREE_METHODS + LABELLED_METHODS:
        table[METHOD_DISPLAY_NAMES[method_name]] = synthetic_rows.groupby("scenario_name")[f"alert_{method_name}"].mean()
    table.index = to_display_names(table.index)
    return table


def build_lead_time_table(synthetic_rows):
    """Table 3: warning lead time per method, over all runs that truly decay."""
    run_columns = ["profile_name", "seed", "model_name", "scenario_name"]
    table_rows = []

    for method_name in LABEL_FREE_METHODS + LABELLED_METHODS:
        alert_column = f"alert_{method_name}"
        lead_times = []
        missed_runs = 0
        early_or_on_time_runs = 0
        decaying_runs = 0

        for _, run_rows in synthetic_rows.groupby(run_columns):
            result = calculate_lead_time_for_run(run_rows, alert_column)
            if result is None:
                continue
            decaying_runs = decaying_runs + 1
            if result["lead_time"] is None:
                missed_runs = missed_runs + 1
            else:
                lead_times.append(result["lead_time"])
                if result["lead_time"] >= 0:
                    early_or_on_time_runs = early_or_on_time_runs + 1

        if len(lead_times) > 0:
            mean_lead_time = float(np.mean(lead_times))
        else:
            mean_lead_time = float("nan")

        table_rows.append({
            "method": METHOD_DISPLAY_NAMES[method_name],
            "decaying_runs": decaying_runs,
            "warned_early_or_on_time": safe_share(early_or_on_time_runs, decaying_runs),
            "missed_completely": safe_share(missed_runs, decaying_runs),
            "mean_lead_time_in_windows": mean_lead_time,
        })
    return pd.DataFrame(table_rows)


def build_correlation_table(synthetic_rows):
    """Table 4: Spearman rank correlation between each score and the real performance drop."""
    score_columns = {
        "Mean PSI (baseline)": "mean_psi",
        "DDI label-free": "ddi_label_free",
        "DDI full": "ddi_full",
    }
    for dimension_name in DIMENSION_NAMES:
        score_columns[f"{SHORT_DIMENSION_NAMES[dimension_name]} score"] = f"{dimension_name}_score"

    table_rows = []
    for display_name, column_name in score_columns.items():
        usable = synthetic_rows[[column_name, "relative_performance_drop"]].dropna()
        correlation = spearmanr(usable[column_name], usable["relative_performance_drop"]).statistic
        table_rows.append({"score": display_name, "spearman_correlation_with_real_drop": float(correlation),
                           "windows_used": len(usable)})
    return pd.DataFrame(table_rows)


def build_ablation_table(synthetic_rows):
    """Table 5: the DDI with different weightings or aggregation rules."""
    harmless_scenarios = synthetic_rows["scenario_name"].isin(["S1_stable", "S6_benign_shift"])
    concept_rows = synthetic_rows["scenario_name"] == "S4_concept_drift"
    quality_rows = synthetic_rows["scenario_name"] == "S5_data_quality_decay"
    table_rows = []

    for variant_name in get_ablation_variant_names():
        alert_column = f"ablation_alert_{variant_name}"
        metrics = calculate_alert_metrics(synthetic_rows[alert_column], synthetic_rows["is_true_decay"])

        concept_decayed = concept_rows & synthetic_rows["is_true_decay"]
        quality_decayed = quality_rows & synthetic_rows["is_true_decay"]

        table_rows.append({
            "variant": variant_name,
            "detection_rate": metrics["detection_rate"],
            "false_alarm_rate": metrics["false_alarm_rate"],
            "f1": metrics["f1"],
            "alert_rate_on_S1_and_S6": synthetic_rows.loc[harmless_scenarios, alert_column].mean(),
            "detection_rate_concept_drift": synthetic_rows.loc[concept_decayed, alert_column].mean(),
            "detection_rate_data_quality": synthetic_rows.loc[quality_decayed, alert_column].mean(),
        })
    return pd.DataFrame(table_rows)


def build_diagnosis_tables(synthetic_rows):
    """Table 6: how often the diagnosis names the right kind of decay."""
    accuracy_rows = []
    for scenario_name, expected_codes in EXPECTED_DIAGNOSIS_WHEN_DECAYED.items():
        decayed = synthetic_rows[(synthetic_rows["scenario_name"] == scenario_name)
                                 & (synthetic_rows["is_true_decay"])]
        if len(decayed) == 0:
            continue
        correct = decayed["diagnosis_full"].isin(expected_codes).mean()
        accuracy_rows.append({"scenario": SCENARIO_DISPLAY_NAMES[scenario_name],
                              "windows_with_true_decay": len(decayed),
                              "expected_diagnosis": " / ".join(expected_codes),
                              "diagnosis_accuracy": correct})

    harmless = synthetic_rows[synthetic_rows["scenario_name"].isin(["S1_stable", "S6_benign_shift"])
                              & (~synthetic_rows["is_true_decay"])]
    accuracy_rows.append({"scenario": "S1 + S6 (no decay)",
                          "windows_with_true_decay": 0,
                          "expected_diagnosis": " / ".join(EXPECTED_DIAGNOSIS_WHEN_HARMLESS),
                          "diagnosis_accuracy": harmless["diagnosis_full"].isin(EXPECTED_DIAGNOSIS_WHEN_HARMLESS).mean()})

    confusion = pd.crosstab(synthetic_rows["scenario_name"], synthetic_rows["diagnosis_full"])
    confusion.index = to_display_names(confusion.index)
    return pd.DataFrame(accuracy_rows), confusion


def build_model_comparison_table(synthetic_rows, last_window):
    """Table 7: average real performance drop at the last window, per scenario and model."""
    last_rows = synthetic_rows[synthetic_rows["window_number"] == last_window]
    table = last_rows.pivot_table(index=["task_type", "scenario_name"], columns="model_name",
                                  values="relative_performance_drop", aggfunc="mean")
    return table


def build_elec2_table(real_rows):
    """Table 8: ELEC2 window by window, averaged over the 3 models."""
    table = real_rows.groupby("window_number").agg(
        real_performance_drop=("relative_performance_drop", "mean"),
        models_with_true_decay=("is_true_decay", "sum"),
        ddi_full=("ddi_full", "mean"),
        ddi_label_free=("ddi_label_free", "mean"),
        psi_alerts=("alert_psi_baseline", "sum"),
        ks_alerts=("alert_ks_baseline", "sum"),
        ddi_full_alerts=("alert_ddi_full", "sum"),
    )
    diagnosis_by_window = {}
    for window_number, window_rows in real_rows.groupby("window_number"):
        diagnosis_by_window[window_number] = ", ".join(sorted(window_rows["diagnosis_full"].unique()))
    table["diagnoses_full_mode"] = pd.Series(diagnosis_by_window)
    return table


# =====================================================================
# Figures
# =====================================================================

def apply_chart_style(axis):
    """Recessive axes and grid, readable text."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(GRID_COLOUR)
    axis.spines["bottom"].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    axis.grid(axis="y", color=GRID_COLOUR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.title.set_color(TEXT_PRIMARY)
    axis.xaxis.label.set_color(TEXT_SECONDARY)
    axis.yaxis.label.set_color(TEXT_SECONDARY)


def draw_threshold_line(axis, value, text):
    """Dashed horizontal line, labelled just outside the right edge of the plot."""
    axis.axhline(value, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.text(1.01, value, text, color=TEXT_SECONDARY, fontsize=8, va="center", ha="left",
              transform=axis.get_yaxis_transform())


def figure_ddi_over_windows(synthetic_rows, figures_folder, run_mode):
    """Figure 1: average DDI per window for every scenario, full vs label-free."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for axis, column_name, title in [(axes[0], "ddi_full", "DDI full (with labels, D1-D5)"),
                                     (axes[1], "ddi_label_free", "DDI label-free (D1 + D5)")]:
        means = synthetic_rows.pivot_table(index="window_number", columns="scenario_name",
                                           values=column_name, aggfunc="mean")
        colour_position = 0
        for scenario_name in SCENARIO_DISPLAY_NAMES:
            axis.plot(means.index, means[scenario_name], color=SERIES_COLOURS[colour_position],
                      linewidth=2, marker="o", markersize=5, label=SCENARIO_DISPLAY_NAMES[scenario_name])
            colour_position = colour_position + 1
        apply_chart_style(axis)
        draw_threshold_line(axis, 50, "ALERT")
        draw_threshold_line(axis, 25, "WATCH")
        axis.set_title(title, fontsize=11, loc="left")
        axis.set_xlabel("Monitoring window")
        axis.set_xticks([1, 2, 3, 4, 5])
        axis.set_ylim(0, 100)
    axes[0].set_ylabel("Average DDI (0-100)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.14, 1.0), frameon=False, fontsize=9,
                   labelcolor=TEXT_PRIMARY)
    figure.suptitle(f"Figure 1. DDI per scenario over time ({run_mode} run)", x=0.01, ha="left",
                    fontsize=12, color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig1_ddi_over_windows.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def draw_heatmap(axis, values_table, value_format, maximum_value, colour_bar_label, figure):
    colour_map = matplotlib.colors.LinearSegmentedColormap.from_list("ddi_blues", SEQUENTIAL_BLUES)
    image = axis.imshow(values_table.to_numpy(dtype=float), cmap=colour_map, vmin=0, vmax=maximum_value,
                        aspect="auto")
    axis.set_xticks(range(len(values_table.columns)))
    axis.set_xticklabels(values_table.columns, fontsize=9, color=TEXT_PRIMARY)
    axis.set_yticks(range(len(values_table.index)))
    axis.set_yticklabels(values_table.index, fontsize=9, color=TEXT_PRIMARY)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)

    for row_position in range(len(values_table.index)):
        for column_position in range(len(values_table.columns)):
            value = values_table.iat[row_position, column_position]
            if value is None or (isinstance(value, float) and math.isnan(value)):
                continue
            if value > maximum_value * 0.55:
                text_colour = "#ffffff"
            else:
                text_colour = TEXT_PRIMARY
            axis.text(column_position, row_position, value_format.format(value), ha="center", va="center",
                      fontsize=9, color=text_colour)
    colour_bar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colour_bar.set_label(colour_bar_label, color=TEXT_SECONDARY, fontsize=9)
    colour_bar.outline.set_visible(False)


def figure_dimension_heatmap(synthetic_rows, figures_folder, run_mode):
    """Figure 2: average 0-100 score of each dimension per scenario (all windows)."""
    score_columns = []
    for dimension_name in DIMENSION_NAMES:
        score_columns.append(f"{dimension_name}_score")
    means = synthetic_rows.groupby("scenario_name")[score_columns].mean()
    means = means.loc[list(SCENARIO_DISPLAY_NAMES.keys())]
    means.index = to_display_names(means.index)
    means.columns = ["D1\nDistribution", "D2\nRelevance", "D3\nFeature-target", "D4\nPerformance", "D5\nUncertainty"]

    figure, axis = plt.subplots(figsize=(8, 4.2))
    draw_heatmap(axis, means, "{:.0f}", 100, "Average dimension score (0-100)", figure)
    axis.set_title(f"Figure 2. Which dimension reacts to which change ({run_mode} run, all windows)",
                   fontsize=11, loc="left", color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig2_dimension_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def draw_horizontal_bars(axis, labels, values, colour, title, value_format="{:.0%}"):
    positions = np.arange(len(labels))
    axis.barh(positions, values, color=colour, height=0.6)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=9, color=TEXT_PRIMARY)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.15)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_color(TEXT_SECONDARY)
    axis.spines["bottom"].set_visible(False)
    axis.set_xticks([])
    axis.tick_params(length=0)
    for position, value in zip(positions, values):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        axis.text(value + 0.02, position, value_format.format(value), va="center", fontsize=9, color=TEXT_PRIMARY)
    axis.set_title(title, fontsize=10, loc="left", color=TEXT_PRIMARY)


def figure_method_comparison(method_table, figures_folder, run_mode):
    """Figure 3: detection rate and false-alarm rate of every method."""
    labels = []
    for _, row in method_table.iterrows():
        labels.append(f"{row['method']}  [labels: {row['needs_labels']}]")

    figure, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    draw_horizontal_bars(axes[0], labels, method_table["detection_rate"].tolist(), SERIES_COLOURS[0],
                         "Detection rate (higher is better)")
    draw_horizontal_bars(axes[1], labels, method_table["false_alarm_rate"].tolist(), SERIES_COLOURS[1],
                         "False-alarm rate (lower is better)")
    figure.suptitle(f"Figure 3. Monitoring methods judged against true decay ({run_mode} run)",
                    x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig3_method_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def figure_elec2(real_rows, figures_folder, run_mode):
    """Figure 4: ELEC2 - DDI (top) and the model's real performance drop (bottom)."""
    means = real_rows.groupby("window_number")[["ddi_full", "ddi_label_free", "relative_performance_drop"]].mean()

    figure, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    axes[0].plot(means.index, means["ddi_full"], color=SERIES_COLOURS[0], linewidth=2, marker="o",
                 label="DDI full (with labels)")
    axes[0].plot(means.index, means["ddi_label_free"], color=SERIES_COLOURS[1], linewidth=2, marker="o",
                 label="DDI label-free")
    apply_chart_style(axes[0])
    draw_threshold_line(axes[0], 50, "ALERT")
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Average DDI (0-100)")
    axes[0].legend(frameon=False, fontsize=9, loc="lower center", labelcolor=TEXT_PRIMARY)
    axes[0].set_title("DDI over time (average of 3 models)", fontsize=10, loc="left")

    axes[1].bar(means.index, means["relative_performance_drop"] * 100, color=SERIES_COLOURS[2], width=0.5)
    apply_chart_style(axes[1])
    axes[1].axhline(10, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axes[1].axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    axes[1].text(5.35, 10.5, "true decay (10%)", color=TEXT_SECONDARY, fontsize=8, ha="right")
    axes[1].set_ylabel("Real ROC-AUC drop (%)")
    axes[1].set_xlabel("Monitoring window (time order)")
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_title("What really happened to the models", fontsize=10, loc="left")

    figure.suptitle(f"Figure 4. ELEC2 real-world electricity data ({run_mode} run)", x=0.01, ha="left",
                    fontsize=12, color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig4_elec2_real_world.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def figure_model_comparison(model_table, figures_folder, run_mode):
    """Figure 5: real performance drop at the last window per scenario and model (two task types)."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, task_type in zip(axes, ["classification", "regression"]):
        task_table = model_table.loc[task_type].copy() * 100
        scenarios_present = []
        for scenario_name in SCENARIO_DISPLAY_NAMES:
            if scenario_name in task_table.index:
                scenarios_present.append(scenario_name)
        task_table = task_table.loc[scenarios_present]
        task_table.index = to_display_names(task_table.index)
        ordered_columns = []
        for model_name in ["logistic_regression", "linear_regression", "random_forest", "gradient_boosting"]:
            if model_name in task_table.columns:
                ordered_columns.append(model_name)
        task_table = task_table[ordered_columns]
        task_table = task_table.dropna(axis="columns", how="all")   # e.g. no linear regression in classification
        wrapped_names = []
        for model_name in task_table.columns:
            wrapped_names.append(get_model_display_name(model_name).replace(" ", "\n"))
        task_table.columns = wrapped_names
        if task_type == "classification":
            maximum_value = 50
            label = "ROC-AUC drop (%)"
        else:
            maximum_value = 300
            label = "RMSE increase (%, colour capped at 300)"
        draw_heatmap(axis, task_table.clip(lower=0), "{:.0f}%", maximum_value, label, figure)
        axis.set_title(task_type.capitalize(), fontsize=10, loc="left", color=TEXT_PRIMARY)
    figure.suptitle(f"Figure 5. How much each model decays by the last window ({run_mode} run)",
                    x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig5_model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def figure_ablation(ablation_table, figures_folder, run_mode):
    """Figure 6: F1 and false-alarm rate of each DDI weighting variant."""
    labels = ablation_table["variant"].tolist()
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    draw_horizontal_bars(axes[0], labels, ablation_table["f1"].tolist(), SERIES_COLOURS[0],
                         "F1 score vs true decay (higher is better)", "{:.2f}")
    draw_horizontal_bars(axes[1], labels, ablation_table["false_alarm_rate"].tolist(), SERIES_COLOURS[1],
                         "False-alarm rate, all windows (lower is better)")
    figure.suptitle(f"Figure 6. Ablation: DDI with different weightings ({run_mode} run)",
                    x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    figure.tight_layout()
    figure.savefig(figures_folder / "fig6_ablation.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


# =====================================================================
# Main
# =====================================================================

def format_table_for_print(table):
    printable = table.copy()
    for column_name in printable.columns:
        if printable[column_name].dtype.kind == "f":
            printable[column_name] = printable[column_name].round(3)
    return printable.to_string()


def run_analysis(results_table, configuration, run_mode):
    tables_folder = PROJECT_ROOT_FOLDER / "results" / "tables" / run_mode
    figures_folder = PROJECT_ROOT_FOLDER / "results" / "figures" / run_mode
    tables_folder.mkdir(parents=True, exist_ok=True)
    figures_folder.mkdir(parents=True, exist_ok=True)

    table = add_method_alert_columns(results_table)
    table = add_ablation_columns(table)

    synthetic_rows = table[table["scenario_name"] != REAL_WORLD_SCENARIO].copy()
    real_rows = table[table["scenario_name"] == REAL_WORLD_SCENARIO].copy()
    last_window = configuration["monitoring_windows"]

    method_table = build_method_comparison_table(synthetic_rows)
    scenario_table = build_alert_rate_by_scenario_table(synthetic_rows)
    lead_time_table = build_lead_time_table(synthetic_rows)
    correlation_table = build_correlation_table(synthetic_rows)
    ablation_table = build_ablation_table(synthetic_rows)
    diagnosis_accuracy, diagnosis_confusion = build_diagnosis_tables(synthetic_rows)
    model_table = build_model_comparison_table(synthetic_rows, last_window)

    method_table.to_csv(tables_folder / "table1_method_comparison.csv", index=False)
    scenario_table.to_csv(tables_folder / "table2_alert_rate_by_scenario.csv")
    lead_time_table.to_csv(tables_folder / "table3_lead_time.csv", index=False)
    correlation_table.to_csv(tables_folder / "table4_correlation.csv", index=False)
    ablation_table.to_csv(tables_folder / "table5_ablation.csv", index=False)
    diagnosis_accuracy.to_csv(tables_folder / "table6_diagnosis_accuracy.csv", index=False)
    diagnosis_confusion.to_csv(tables_folder / "table6b_diagnosis_confusion.csv")
    model_table.to_csv(tables_folder / "table7_model_comparison.csv")

    figure_ddi_over_windows(synthetic_rows, figures_folder, run_mode)
    figure_dimension_heatmap(synthetic_rows, figures_folder, run_mode)
    figure_method_comparison(method_table, figures_folder, run_mode)
    figure_model_comparison(model_table, figures_folder, run_mode)
    figure_ablation(ablation_table, figures_folder, run_mode)

    print("\nTABLE 1 - Method comparison (judged against true decay = 10%+ real performance drop)")
    print(format_table_for_print(method_table))
    print("\nTABLE 2 - Share of windows with an alert, per scenario")
    print(format_table_for_print(scenario_table))
    print("\nTABLE 3 - Warning lead time (runs that truly decay)")
    print(format_table_for_print(lead_time_table))
    print("\nTABLE 4 - Correlation of each score with the real performance drop")
    print(format_table_for_print(correlation_table))
    print("\nTABLE 5 - Ablation: DDI with different weightings")
    print(format_table_for_print(ablation_table))
    print("\nTABLE 6 - Diagnosis accuracy")
    print(format_table_for_print(diagnosis_accuracy))

    if len(real_rows) > 0:
        elec2_table = build_elec2_table(real_rows)
        elec2_table.to_csv(tables_folder / "table8_elec2.csv")
        figure_elec2(real_rows, figures_folder, run_mode)
        print("\nTABLE 8 - ELEC2 real-world data (3 models per window)")
        print(format_table_for_print(elec2_table))

    print(f"\nWindows analysed: {len(synthetic_rows)} synthetic + {len(real_rows)} real-world")
    print(f"Tables saved in:  {tables_folder}")
    print(f"Figures saved in: {figures_folder}")


def main():
    parser = argparse.ArgumentParser(description="Analyse the DDI experiment results.")
    parser.add_argument("--mode", choices=["development", "final"], default=None)
    arguments = parser.parse_args()

    configuration = load_configuration()
    run_mode = arguments.mode
    if run_mode is None:
        run_mode = configuration["run_mode"]

    results_path = RAW_RUNS_FOLDER / run_mode / "all_results.csv"
    if not results_path.exists():
        print(f"No results found at {results_path}.")
        print(f"Run first: python -m ddi.experiments.experiment_runner --mode {run_mode}")
        return

    results_table = pd.read_csv(results_path)
    run_analysis(results_table, configuration, run_mode)


if __name__ == "__main__":
    main()
