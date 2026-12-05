"""Q3 entrypoint: validation-only experiment + optional immutable pilot artifact.

Run once: python -m quizzard.q3
Repeat validation safely: python -m quizzard.q3 --validation-only
Verify version: python -m quizzard.q3 --verify v0001
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from quizzard.data_pipeline import (
    FEATURES,
    load_settings,
    prepare_features,
    split_by_student,
    train_fingerprint,
)
from quizzard.data_readiness import DEFAULT_INPUT, sha256_file
from quizzard.q3_model import load_model_settings, train_validate
from quizzard.q3_registry import save_pilot_version, verify_version
from quizzard.q3_tracking import append_tracking, build_run_payload


def verify_lineage(source, q1, q2, split_settings, parts):
    """Fail closed if Q3 does not use the exact Q1/Q2 dataset and split."""
    source_hash = sha256_file(source)
    if source_hash != q1["sha256"] or source_hash != q2["source_sha256"]:
        raise ValueError("Input SHA-256 does not match Q1 and Q2")
    if q2["settings"] != asdict(split_settings):
        raise ValueError("Split settings changed after Q2; regenerate and review Q2")
    if q2["approved_features"] != list(FEATURES):
        raise ValueError("Feature contract does not match Q2")
    training_hash = train_fingerprint(parts["train"])
    if q2["train_fingerprint"] != training_hash:
        raise ValueError("Training fingerprint changed after Q2")
    for name in ("train", "validation", "test"):
        if q2["splits"][name]["rows"] != len(parts[name]):
            raise ValueError(f"{name} split size changed after Q2")
    return source_hash, training_hash


def run_q3(
    source_path,
    q1_path,
    q2_path,
    split_config,
    model_config,
    results_path,
    runs_path,
    report_path,
    registry_root,
    pilot_version="v0001",
    validation_only=False,
):
    registry_root = Path(registry_root)
    if not validation_only and (registry_root / pilot_version).exists():
        raise FileExistsError(
            f"{pilot_version} exists. Use --validation-only to repeat experiments "
            "without overwriting the immutable pilot."
        )
    split_settings = load_settings(split_config)
    model_settings = load_model_settings(model_config)
    q1 = json.loads(Path(q1_path).read_text(encoding="utf-8"))
    q2 = json.loads(Path(q2_path).read_text(encoding="utf-8"))
    raw = pd.read_csv(source_path, encoding="ISO-8859-15", low_memory=False)
    frame, _ = prepare_features(raw, min_rows=split_settings.min_eligible_rows)
    parts = split_by_student(frame, split_settings)
    source_hash, training_hash = verify_lineage(
        source_path, q1, q2, split_settings, parts
    )

    # The test DataFrame exists for partition integrity, but its LABELS ARE NEVER READ.
    fitted, rows = train_validate(parts, split_settings, model_settings)
    csv_rows, detailed = build_run_payload(
        rows, source_hash, training_hash, split_settings, model_settings
    )
    report = {
        "stage": "Q3-validation-only-pilot",
        "run_id": detailed["run_id"],
        "source_sha256": source_hash,
        "train_fingerprint": training_hash,
        "features": list(FEATURES),
        "risk_label": 0,
        "train_rows": int(len(parts["train"])),
        "validation_rows": int(len(parts["validation"])),
        "results": rows,
        "pilot_candidate": "logistic_regression",
        "pilot_selection": "predeclared teaching pilot; not final model selection",
        "test_evaluated": False,
    }
    if not validation_only:
        selected = next(
            row for row in rows if row["candidate"] == "logistic_regression"
        )
        location, metadata = save_pilot_version(
            registry_root,
            pilot_version,
            fitted["logistic_regression"],
            selected,
            {
                "source_sha256": source_hash,
                "train_fingerprint": training_hash,
                "split_settings": asdict(split_settings),
                "git_sha": detailed["git_sha"],
            },
            model_settings,
        )
        report["pilot_version"] = pilot_version
        report["pilot_model_sha256"] = metadata["model_sha256"]
        report["pilot_path"] = str(location)
    else:
        report["pilot_version"] = "skipped: validation-only rerun"

    # These files contain only model settings, hashes, and aggregate scores.
    append_tracking(Path(results_path), Path(runs_path), csv_rows, detailed)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description="Quizzard Q3 training and pilot")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--q1", type=Path, default=Path("reports/data_readiness.json"))
    parser.add_argument("--q2", type=Path, default=Path("reports/split_summary.json"))
    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument("--model-config", default="configs/model.toml")
    parser.add_argument("--results", type=Path, default=Path("reports/results.csv"))
    parser.add_argument("--runs", type=Path, default=Path("reports/runs.jsonl"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/q3_validation.json")
    )
    parser.add_argument("--registry-root", type=Path, default=Path("registry"))
    parser.add_argument("--pilot-version", default="v0001")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--verify", default=None)
    args = parser.parse_args()

    if args.verify is not None:
        meta = verify_version(args.registry_root, args.verify)
        print(f"PILOT INTEGRITY: PASS | version={args.verify}")
        print("SHA-256:", meta["model_sha256"])
        print("Held-out test evaluated:", meta["test_evaluated"])
        return
    report = run_q3(
        args.input,
        args.q1,
        args.q2,
        args.config,
        args.model_config,
        args.results,
        args.runs,
        args.report,
        args.registry_root,
        pilot_version=args.pilot_version,
        validation_only=args.validation_only,
    )
    print("Q3 VALIDATION: PASS")
    print("Approved features:", report["features"])
    for row in report["results"]:
        print(
            f"{row['candidate']}: F2_risk={row['f2_at_risk']:.4f}, "
            f"recall_risk={row['recall_at_risk']:.4f}, "
            f"precision_risk={row['precision_at_risk']:.4f}, "
            f"missed_risks={row['missed_risks']}, "
            f"false_alarms={row['false_alarms']}"
        )
    print("Pilot version:", report["pilot_version"])
    print("Train fingerprint:", report["train_fingerprint"])
    print("Held-out TEST data were NOT evaluated.")


if __name__ == "__main__":
    main()
