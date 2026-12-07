"""Tam: turn the aggregate comparison JSON into Markdown tables.

Avoids hand-copying numbers into documentation. Reads aggregate files only:
    python -m quizzard.tam_report > reports/tam_tables.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TABLE_METRICS = (
    ("pr_auc_risk", "PR-AUC (risk)"),
    ("roc_auc_risk", "ROC-AUC (risk)"),
    ("f2_at_risk", "F2 @0.50"),
    ("recall_at_risk", "Recall @0.50"),
    ("precision_at_risk", "Precision @0.50"),
    ("alert_rate", "Alert rate @0.50"),
    ("precision_at_budget", "Precision @budget"),
    ("recall_at_budget", "Recall @budget"),
)


def _cell(entry):
    if entry["mean"] is None:
        return "n/a"
    return f"{entry['mean']:.4f} ± {entry['std']:.4f}"


def results_table(report):
    """One row per candidate: mean ± sample std over model seeds."""

    header = ["Candidate", "Seeds", *(label for _, label in TABLE_METRICS)]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    for name, entry in report["summary"].items():
        cells = [name, str(entry["n_seeds"])]
        cells += [_cell(entry[key]) for key, _ in TABLE_METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def segment_table(segments, title):
    """Markdown table for one segment view of one model."""

    header = (
        "| Segment | Rows | Learners | Observed risk | Mean predicted | "
        "Gap | Missed | False alarms |\n|---|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| {s['dimension']}={s['value']} | {s['rows']} | {s['learners']} | "
        f"{s['observed_risk_rate']:.3f} | {s['mean_predicted_risk']:.3f} | "
        f"{s['calibration_gap']:+.3f} | {s['missed_risks']} | {s['false_alarms']} |"
        for s in segments
    ]
    return f"**{title}**\n\n{header}\n" + "\n".join(rows)


def render(report, segment_report):
    parts = [
        "# Tam comparison tables (validation only)",
        f"Run `{report['run_id']}` | source SHA-256 `{report['source_sha256']}` | "
        f"seeds {report['model_seeds']} | test evaluated: {report['test_evaluated']}",
        results_table(report),
        f"Selection: `{report['selection']['selected']}` "
        f"({report['selection']['reason']}).",
    ]
    for model, views in segment_report["models"].items():
        for key, title in (
            ("largest_calibration_gap", "Largest calibration gaps"),
            ("most_missed_risks", "Most missed risks"),
        ):
            parts.append(segment_table(views[key], f"{model}: {title}"))
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Render Tam comparison tables")
    parser.add_argument(
        "--report", type=Path, default=Path("reports/tam_comparison.json")
    )
    parser.add_argument(
        "--segments", type=Path, default=Path("reports/tam_segments.json")
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    segments = json.loads(args.segments.read_text(encoding="utf-8"))
    print(render(report, segments))


if __name__ == "__main__":
    main()
