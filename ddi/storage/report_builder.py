"""
report_builder.py

Builds a downloadable technical report for one monitored window, in two formats:
    Markdown (.md)  - plain text, easy to paste into documentation or GitHub
    HTML (.html)    - opens in any browser and can be printed to PDF

The report contains: run details, the DDI score and level, the diagnosis and
recommended action, the five dimension scores, the plain-English explanation,
per-feature drift (D1) and the model's performance (D4).
"""

import html
import math
from datetime import datetime

from ddi.dimensions.common import DIMENSION_DISPLAY_NAMES, DIMENSION_NAMES


def format_number(value, number_format="{:.1f}"):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not available"
    return number_format.format(value)


def collect_feature_drift_rows(measurement):
    """Per-feature drift from D1, sorted by PSI (largest first)."""
    d1_result = measurement["dimension_results"]["D1_distribution"]
    if not d1_result["is_available"]:
        return []
    rows = []
    for feature_name, feature_result in d1_result["details"]["per_feature"].items():
        rows.append({
            "feature": feature_name,
            "psi": feature_result["psi"],
            "ks_significant": feature_result["ks_significant"],
            "missing_share": feature_result["missing_share"],
        })

    # simple sort from largest to smallest PSI
    for first_position in range(len(rows)):
        for second_position in range(first_position + 1, len(rows)):
            if rows[second_position]["psi"] > rows[first_position]["psi"]:
                swap = rows[first_position]
                rows[first_position] = rows[second_position]
                rows[second_position] = swap
    return rows


def build_markdown_report(score_result, measurement, run_information):
    """Return the report as Markdown text."""
    lines = []
    lines.append("# Data Decay Index - Monitoring Report")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Run details")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("|---|---|")
    for label, key in [("Project", "project_name"), ("Data source", "data_source"),
                       ("Dataset / profile", "profile_name"), ("Scenario", "scenario_name"),
                       ("Window", "window_label"), ("Model", "model_name")]:
        lines.append(f"| {label} | {run_information.get(key, '')} |")
    lines.append(f"| Rows in window | {score_result['window_rows']} |")
    if score_result["labels_available"]:
        labels_text = "Yes (all five dimensions)"
    else:
        labels_text = "No (label-free mode: D1 and D5 only)"
    lines.append(f"| True labels available | {labels_text} |")
    lines.append("")

    lines.append("## Result")
    lines.append("")
    lines.append(f"**DDI: {format_number(score_result['ddi_score'], '{:.0f}')} / 100 - {score_result['ddi_level']}**")
    lines.append("")
    lines.append(f"**Diagnosis:** {score_result['diagnosis_title']}")
    lines.append("")
    lines.append(f"**Recommended action:** {score_result['recommended_action']}")
    lines.append("")
    lines.append(f"Evidence coverage: {score_result['evidence_coverage']:.0%}")
    lines.append("")

    lines.append("## Dimension scores (0 = normal noise, 100 = severe decay)")
    lines.append("")
    lines.append("| Dimension | Score | Weight used |")
    lines.append("|---|---|---|")
    for dimension_name in DIMENSION_NAMES:
        score = score_result["dimension_scores"][dimension_name]
        weight = score_result["used_weights"][dimension_name]
        lines.append(f"| {DIMENSION_DISPLAY_NAMES[dimension_name]} | {format_number(score, '{:.0f}')} | {weight:.0%} |")
    lines.append("")

    lines.append("## Explanation")
    lines.append("")
    for explanation_line in score_result["explanation_lines"]:
        lines.append(f"- {explanation_line}")
    lines.append("")

    feature_rows = collect_feature_drift_rows(measurement)
    if len(feature_rows) > 0:
        lines.append("## Input drift per feature (D1)")
        lines.append("")
        lines.append("| Feature | PSI | KS significant | Missing values |")
        lines.append("|---|---|---|---|")
        for row in feature_rows:
            if row["ks_significant"]:
                significant_text = "yes"
            else:
                significant_text = "no"
            lines.append(f"| {row['feature']} | {row['psi']:.3f} | {significant_text} | {row['missing_share']:.1%} |")
        lines.append("")

    d4_result = measurement["dimension_results"]["D4_performance"]
    if d4_result["is_available"]:
        lines.append("## Model performance (D4)")
        lines.append("")
        lines.append("| Metric | Normal data | This window | Change |")
        lines.append("|---|---|---|---|")
        for metric_name, metric_values in d4_result["details"]["per_metric"].items():
            drop = metric_values["relative_drop"]
            if drop is None or math.isnan(drop):
                change_text = "n/a"
            elif drop >= 0:
                change_text = f"{drop:.1%} worse"
            else:
                change_text = f"{-drop:.1%} better"
            lines.append(f"| {metric_name.upper()} | {metric_values['reference']:.3f} | "
                         f"{metric_values['window']:.3f} | {change_text} |")
        lines.append("")

    lines.append("---")
    lines.append("DDI levels: below 25 = STABLE, 25-49 = WATCH, 50 or more = ALERT.")
    return "\n".join(lines)


def build_html_report(score_result, measurement, run_information):
    """Return the report as a simple, printable HTML page (built from the Markdown content)."""
    markdown_text = build_markdown_report(score_result, measurement, run_information)
    body_parts = []
    in_table = False
    in_list = False

    for line in markdown_text.split("\n"):
        if line.startswith("|"):
            # skip the |---|---| separator line of a Markdown table
            if line.replace("|", "").replace("-", "").strip() == "":
                continue
            cells = []
            for cell in line.strip("|").split("|"):
                cells.append(cell.strip())
            if not in_table:
                body_parts.append("<table>")
                in_table = True
                cell_tag = "th"
            else:
                cell_tag = "td"
            row_html = "<tr>"
            for cell in cells:
                row_html = row_html + f"<{cell_tag}>{html.escape(cell)}</{cell_tag}>"
            row_html = row_html + "</tr>"
            body_parts.append(row_html)
            continue
        if in_table:
            body_parts.append("</table>")
            in_table = False

        if line.startswith("- "):
            if not in_list:
                body_parts.append("<ul>")
                in_list = True
            body_parts.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            body_parts.append("</ul>")
            in_list = False

        if line.startswith("# "):
            body_parts.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body_parts.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("**") and line.endswith("**"):
            body_parts.append(f"<p class='headline'>{html.escape(line.strip('*'))}</p>")
        elif line.startswith("**"):
            label, _, rest = line[2:].partition(":**")
            body_parts.append(f"<p><strong>{html.escape(label)}:</strong>{html.escape(rest)}</p>")
        elif line == "---":
            body_parts.append("<hr>")
        elif line.strip():
            body_parts.append(f"<p>{html.escape(line)}</p>")

    if in_table:
        body_parts.append("</table>")
    if in_list:
        body_parts.append("</ul>")

    style = """
    body { font-family: Arial, Helvetica, sans-serif; max-width: 860px; margin: 32px auto; color: #191919; line-height: 1.5; }
    h1 { font-size: 24px; } h2 { font-size: 18px; margin-top: 28px; border-bottom: 1px solid #e6e6e6; padding-bottom: 4px; }
    table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 14px; }
    th, td { border: 1px solid #e6e6e6; padding: 6px 10px; text-align: left; }
    th { background: #f5f5f5; }
    .headline { font-size: 20px; font-weight: bold; }
    """
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>DDI Monitoring Report</title>"
            f"<style>{style}</style></head><body>{''.join(body_parts)}</body></html>")
