"""Tam: validation-only comparison of four approaches on identical rows.

Run (after Q1-Q3 reports exist and the corrected CSV is in data/raw/):
    python -m quizzard.tam_compare

Rules enforced here:
* Only the train and validation partitions are read; TEST labels never are.
* The student split, seed 42 and Q3 Logistic Regression are reused unchanged;
  the Q3 validation numbers must be reproduced before anything new is reported.
* Only seeds of the models vary (Random Forest, MLP) to measure dispersion.
* Reports hold aggregates only: no learner IDs, no individual responses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from quizzard.data_pipeline import (
    FEATURES,
    features_and_label,
    load_settings,
    prepare_features,
    split_by_student,
)
from quizzard.data_readiness import DEFAULT_INPUT
from quizzard.q3 import verify_lineage
from quizzard.q3_model import (
    load_model_settings,
    predict_risk,
    validation_metrics,
)
from quizzard.q3_tracking import current_git_sha
from quizzard.tam_models import (
    BASELINES,
    SIMPLICITY_ORDER,
    build_tam_candidates,
    load_compare_settings,
)

DETERMINISTIC = ("majority_class", "alert_all", "logistic_regression")
Q3_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "precision_at_risk",
    "recall_at_risk",
    "f2_at_risk",
    "true_risk_alerts",
    "missed_risks",
    "false_alarms",
    "correct_no_alerts",
    "validation_rows",
)
EXTRA_KEYS = (
    "roc_auc_risk",
    "pr_auc_risk",
    "alert_rate",
    "false_alarms_per_true_alert",
    "precision_at_budget",
    "recall_at_budget",
)
SUMMARY_KEYS = tuple(k for k in Q3_KEYS if k != "validation_rows") + EXTRA_KEYS
CSV_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "git_sha",
    "source_sha256",
    "train_fingerprint",
    "split_seed",
    "model_seed",
    "candidate",
    *Q3_KEYS,
    *EXTRA_KEYS,
]


def alert_budget_metrics(risk, scores, budget):
    """Precision/recall when only the top `budget` share of rows can be reviewed.

    Ties at the cut-off are handled by expectation, not by row order, because
    three categorical inputs create many identical scores.
    """

    risk = np.asarray(risk, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(risk) == 0 or len(risk) != len(scores) or risk.sum() == 0:
        raise ValueError("Need matched, nonempty arrays with at least one risk row")
    if not 0 < budget < 1:
        raise ValueError("budget must be between 0 and 1")
    k = max(1, int(round(budget * len(risk))))
    cutoff = np.sort(scores)[::-1][k - 1]
    above = scores > cutoff
    tied = scores == cutoff
    needed = k - int(above.sum())
    tie_rate = risk[tied].sum() / tied.sum()
    expected_hits = float(risk[above].sum() + needed * tie_rate)
    return expected_hits / k, expected_hits / float(risk.sum())


def extra_metrics(truth, p_risk, labels, budget):
    """Threshold-free and operational metrics for the risk class (label 0)."""

    truth = np.asarray(truth, dtype=int)
    risk = (truth == 0).astype(int)
    p_risk = np.asarray(p_risk, dtype=float)
    labels = np.asarray(labels, dtype=int)
    alerts = int((labels == 0).sum())
    true_alerts = int(((labels == 0) & (truth == 0)).sum())
    precision_budget, recall_budget = alert_budget_metrics(risk, p_risk, budget)
    return {
        "roc_auc_risk": float(roc_auc_score(risk, p_risk)),
        "pr_auc_risk": float(average_precision_score(risk, p_risk)),
        "alert_rate": alerts / len(truth),
        "false_alarms_per_true_alert": (
            (alerts - true_alerts) / true_alerts if true_alerts else math.inf
        ),
        "precision_at_budget": precision_budget,
        "recall_at_budget": recall_budget,
    }


def compare_on_parts(parts, split_settings, model_settings, compare, include_mlp=True):
    """Fit on TRAIN, score on VALIDATION. Reads no other partition.

    Returns (per_seed_rows, scores_by_candidate, validation_frame). Scores come
    from the first seed and exist only to support aggregate segment analysis.
    """

    train_x, train_y = features_and_label(parts["train"])
    val_frame = parts["validation"]
    val_x, val_y = features_and_label(val_frame)
    if tuple(train_x.columns) != FEATURES or tuple(val_x.columns) != FEATURES:
        raise AssertionError("Only the Q2 approved feature list is permitted")
    if set(train_y.unique()) != {0, 1} or set(val_y.unique()) != {0, 1}:
        raise ValueError("Train and validation must each contain classes 0 and 1")

    rows, scores = [], {}
    cache = {}
    for index, seed in enumerate(compare.seeds):
        candidates = build_tam_candidates(
            model_settings, compare, seed, include_mlp=include_mlp
        )
        for name, model in candidates.items():
            if name in DETERMINISTIC and name in cache:
                labels, p_risk = cache[name]
            else:
                model.fit(train_x, train_y)  # encoder fitted on TRAIN only
                labels, p_risk = predict_risk(
                    model, val_x, model_settings.risk_threshold
                )
                if name in DETERMINISTIC:
                    cache[name] = (labels, p_risk)
            row = {
                "candidate": name,
                "model_seed": seed,
                **validation_metrics(val_y, labels),
                **extra_metrics(val_y, p_risk, labels, compare.alert_budget),
            }
            rows.append(row)
            if index == 0:
                scores[name] = p_risk
    return rows, scores, val_frame


def summarize_runs(rows):
    """Mean, sample std, min and max across model seeds, per candidate."""

    frame = pd.DataFrame(rows)
    summary = {}
    for name, group in frame.groupby("candidate", sort=False):
        entry = {
            "n_seeds": int(len(group)),
            "seed_sensitive": name not in DETERMINISTIC,
        }
        for key in SUMMARY_KEYS:
            values = group[key].replace([np.inf], np.nan).dropna().to_numpy(float)
            if len(values) == 0:
                entry[key] = {"mean": None, "std": None, "min": None, "max": None}
                continue
            entry[key] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "min": float(values.min()),
                "max": float(values.max()),
            }
        summary[name] = entry
    return summary


def reproduce_q3(rows, q3_report, tolerance=1e-6):
    """Fail closed unless the Q3 majority and LR numbers are reproduced."""

    expected = {r["candidate"]: r for r in q3_report["results"]}
    checked = {}
    for name in ("majority_class", "logistic_regression"):
        observed = next(r for r in rows if r["candidate"] == name)
        for key in Q3_KEYS:
            if not math.isclose(
                observed[key], expected[name][key], rel_tol=tolerance, abs_tol=tolerance
            ):
                raise ValueError(
                    f"Q3 not reproduced: {name}.{key} = {observed[key]} "
                    f"but Q3 report says {expected[name][key]}"
                )
        checked[name] = "reproduced"
    return checked


def select_model(summary, compare):
    """Apply the predeclared VALIDATION-only rule; never reads TEST."""

    metric = compare.selection_metric
    floor = summary["alert_all"][metric]["mean"]
    eligible = {
        name: entry[metric]["mean"]
        for name, entry in summary.items()
        if name not in BASELINES
        and entry[metric]["mean"] is not None
        and entry[metric]["mean"] > floor
    }
    rule = {
        "metric": metric,
        "tie_margin": compare.selection_tie_margin,
        "simplicity_order": list(SIMPLICITY_ORDER),
        "alert_all_floor": floor,
        "test_used": False,
    }
    if not eligible:
        return {"selected": None, "reason": "no candidate beat alert_all", **rule}
    best = max(eligible.values())
    close = [
        name
        for name, value in eligible.items()
        if best - value <= compare.selection_tie_margin
    ]
    chosen = min(close, key=SIMPLICITY_ORDER.index)
    reason = (
        f"highest mean {metric}"
        if chosen == max(eligible, key=eligible.get)
        else f"within {compare.selection_tie_margin} of the best {metric}; "
        "simpler model preferred"
    )
    return {
        "selected": chosen,
        "reason": reason,
        "eligible": dict(sorted(eligible.items(), key=lambda kv: -kv[1])),
        **rule,
    }


def _segment_stats(group, p_risk, threshold):
    truth_risk = (group["correct"].to_numpy() == 0).astype(int)
    scores = p_risk[group.index.to_numpy()]
    alerts = scores >= threshold
    true_alerts = int((alerts & (truth_risk == 1)).sum())
    return {
        "rows": int(len(group)),
        "learners": int(group["user_id"].nunique()),
        "observed_risk_rate": float(truth_risk.mean()),
        "mean_predicted_risk": float(scores.mean()),
        "calibration_gap": float(scores.mean() - truth_risk.mean()),
        "recall_at_risk": (
            true_alerts / int(truth_risk.sum()) if truth_risk.sum() else None
        ),
        "precision_at_risk": true_alerts / int(alerts.sum()) if alerts.sum() else None,
        "missed_risks": int(((~alerts) & (truth_risk == 1)).sum()),
        "false_alarms": int((alerts & (truth_risk == 0)).sum()),
    }


def segment_analysis(val_frame, p_risk, threshold, compare):
    """Aggregate segment errors; small groups are suppressed (privacy).

    Output has segment names and counts only: no user IDs, no response rows.
    """

    frame = val_frame.reset_index(drop=True)
    p_risk = np.asarray(p_risk, dtype=float)
    frame["answer_type__tutor_mode"] = (
        frame["answer_type"] + " | " + frame["tutor_mode"]
    )
    dimensions = [*FEATURES, "answer_type__tutor_mode"]
    shown, hidden_groups, hidden_rows = [], 0, 0
    for dimension in dimensions:
        for value, group in frame.groupby(dimension, sort=True):
            if (
                len(group) < compare.segment_min_rows
                or group["user_id"].nunique() < compare.segment_min_learners
            ):
                hidden_groups += 1
                hidden_rows += len(group)
                continue
            shown.append(
                {"dimension": dimension, "value": str(value)}
                | _segment_stats(group, p_risk, threshold)
            )
    top = compare.segment_report_top_n
    return {
        "suppression_rule": {
            "min_rows": compare.segment_min_rows,
            "min_learners": compare.segment_min_learners,
        },
        "segments_shown": len(shown),
        "segments_suppressed": hidden_groups,
        "rows_in_suppressed_segments": hidden_rows,
        "largest_calibration_gap": sorted(
            shown, key=lambda s: -abs(s["calibration_gap"])
        )[:top],
        "most_missed_risks": sorted(shown, key=lambda s: -s["missed_risks"])[:top],
        "most_false_alarms": sorted(shown, key=lambda s: -s["false_alarms"])[:top],
    }


def append_results(csv_path, rows, lineage):
    """Append aggregate per-seed rows to Tam's own CSV (Q3's file is untouched)."""

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size:
        with csv_path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream), []) != CSV_COLUMNS:
                raise ValueError("Existing tam_results.csv has incompatible columns")
        new_file = False
    else:
        new_file = True
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({**lineage, **row})


def run_comparison(
    source_path,
    q1_path,
    q2_path,
    q3_path,
    split_config,
    model_config,
    compare_config,
    report_path,
    segments_path,
    results_path,
    include_mlp=True,
    repro_tolerance=1e-6,
):
    split_settings = load_settings(split_config)
    model_settings = load_model_settings(model_config)
    compare = load_compare_settings(compare_config)
    q1 = json.loads(Path(q1_path).read_text(encoding="utf-8"))
    q2 = json.loads(Path(q2_path).read_text(encoding="utf-8"))
    q3 = json.loads(Path(q3_path).read_text(encoding="utf-8"))
    raw = pd.read_csv(source_path, encoding="ISO-8859-15", low_memory=False)
    frame, _ = prepare_features(raw, min_rows=split_settings.min_eligible_rows)
    parts = split_by_student(frame, split_settings)
    source_hash, training_hash = verify_lineage(
        source_path, q1, q2, split_settings, parts
    )
    rows, scores, val_frame = compare_on_parts(
        parts, split_settings, model_settings, compare, include_mlp=include_mlp
    )
    reproduction = reproduce_q3(rows, q3, tolerance=repro_tolerance)
    summary = summarize_runs(rows)
    selection = select_model(summary, compare)

    segments = {}
    for name, p_risk in scores.items():
        if name in BASELINES:
            continue
        segments[name] = segment_analysis(
            val_frame, p_risk, model_settings.risk_threshold, compare
        )

    run_id = uuid.uuid4().hex[:12]
    created = datetime.now(UTC).isoformat()
    lineage = {
        "run_id": run_id,
        "timestamp_utc": created,
        "git_sha": current_git_sha(),
        "source_sha256": source_hash,
        "train_fingerprint": training_hash,
        "split_seed": split_settings.seed,
    }
    report = {
        "stage": "Tam-validation-only-model-comparison",
        **lineage,
        "features": list(FEATURES),
        "risk_label": 0,
        "train_rows": int(len(parts["train"])),
        "validation_rows": int(len(parts["validation"])),
        "model_seeds": list(compare.seeds),
        "per_seed": _json_safe(rows),
        "q3_reproduction": reproduction,
        "summary": summary,
        "selection": selection,
        "compare_settings": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in compare.__dict__.items()
        },
        "segment_scores_from_seed": compare.seeds[0],
        "test_evaluated": False,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    Path(segments_path).write_text(
        json.dumps(
            {"run_id": run_id, "test_evaluated": False, "models": segments},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    append_results(results_path, _finite(rows), lineage)
    return report


def _json_safe(rows):
    """JSON forbids Infinity; ratios without true alerts become null."""

    return [
        {
            key: (None if isinstance(value, float) and math.isinf(value) else value)
            for key, value in row.items()
        }
        for row in rows
    ]


def _finite(rows):
    """CSV-safe copy: infinite ratios (no true alerts) become empty cells."""

    return [
        {k: ("" if isinstance(v, float) and math.isinf(v) else v) for k, v in r.items()}
        for r in rows
    ]


def main():
    parser = argparse.ArgumentParser(description="Tam model comparison (validation)")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--q1", type=Path, default=Path("reports/data_readiness.json"))
    parser.add_argument("--q2", type=Path, default=Path("reports/split_summary.json"))
    parser.add_argument(
        "--q3-report", type=Path, default=Path("reports/q3_validation.json")
    )
    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument("--model-config", default="configs/model.toml")
    parser.add_argument("--compare-config", default="configs/compare.toml")
    parser.add_argument(
        "--report", type=Path, default=Path("reports/tam_comparison.json")
    )
    parser.add_argument(
        "--segments", type=Path, default=Path("reports/tam_segments.json")
    )
    parser.add_argument(
        "--results", type=Path, default=Path("reports/tam_results.csv")
    )
    parser.add_argument("--skip-mlp", action="store_true")
    parser.add_argument("--repro-tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    report = run_comparison(
        args.input,
        args.q1,
        args.q2,
        args.q3_report,
        args.config,
        args.model_config,
        args.compare_config,
        args.report,
        args.segments,
        args.results,
        include_mlp=not args.skip_mlp,
        repro_tolerance=args.repro_tolerance,
    )
    print("TAM COMPARISON: PASS (validation only)")
    print("Q3 reproduction:", report["q3_reproduction"])
    for name, entry in report["summary"].items():
        pr = entry["pr_auc_risk"]
        f2 = entry["f2_at_risk"]
        print(
            f"{name}: PR-AUC={pr['mean']:.4f}+/-{pr['std']:.4f} "
            f"F2@0.5={f2['mean']:.4f}+/-{f2['std']:.4f}"
        )
    print("Selection (validation only):", report["selection"]["selected"])
    print("Held-out TEST data were NOT evaluated.")


if __name__ == "__main__":
    main()
