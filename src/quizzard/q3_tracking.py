"""Privacy-safe Q3 run log: summary metrics and reproducibility only."""

from __future__ import annotations

import csv
import json
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from quizzard.data_pipeline import FEATURES

CSV_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "git_sha",
    "source_sha256",
    "train_fingerprint",
    "seed",
    "candidate",
    "risk_threshold",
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
]


def current_git_sha():
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if process.returncode != 0:
        return "git-not-available"
    return process.stdout.strip()


def build_run_payload(rows, source_hash, training_hash, split_settings, model_settings):
    """No user IDs, free-text answers, raw rows, or test metrics are recorded."""
    created = datetime.now(UTC).isoformat()
    run_id = uuid.uuid4().hex[:12]
    common = {
        "run_id": run_id,
        "timestamp_utc": created,
        "git_sha": current_git_sha(),
        "source_sha256": source_hash,
        "train_fingerprint": training_hash,
        "seed": split_settings.seed,
        "risk_threshold": model_settings.risk_threshold,
    }
    csv_rows = [{**common, **row} for row in rows]
    detailed = {
        "run_id": run_id,
        "timestamp_utc": created,
        "git_sha": common["git_sha"],
        "data": {
            "source_sha256": source_hash,
            "train_fingerprint": training_hash,
            "features": list(FEATURES),
            "target": "correct",
            "risk_label": 0,
            "evaluation_partition": "validation-only",
        },
        "split_config": asdict(split_settings),
        "model_config": asdict(model_settings),
        "results": rows,
        "test_evaluated": False,
    }
    return csv_rows, detailed


def append_tracking(csv_path: Path, jsonl_path: Path, csv_rows, detailed):
    csv_path = Path(csv_path)
    jsonl_path = Path(jsonl_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            existing_header = next(csv.reader(stream), [])
        if existing_header != CSV_COLUMNS:
            raise ValueError("Existing results.csv has an incompatible column layout")
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerows(csv_rows)
    with jsonl_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(detailed, sort_keys=True, ensure_ascii=False) + "\n")
