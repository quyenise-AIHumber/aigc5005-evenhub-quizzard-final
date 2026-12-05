"""Audit the official, corrected ASSISTments CSV without exporting student rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

OFFICIAL_URL = (
    "https://sites.google.com/site/assistmentsdata/home/"
    "2009-2010-assistment-data/skill-builder-data-2009-2010"
)
DEFAULT_INPUT = Path("data/raw/skill_builder_data_corrected_collapsed.csv")
DEFAULT_REPORT = Path("reports/data_readiness.json")
REQUIRED = {"order_id", "user_id", "problem_id", "original", "correct"}


def sha256_file(path: Path) -> str:
    """Hash original bytes so data provenance can be checked later."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(frame: pd.DataFrame, min_rows: int = 1000) -> dict:
    """Validate a corrected one-row-per-interaction dataset."""
    missing = REQUIRED.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not {"skill_id", "skill_name"}.intersection(frame.columns):
        raise ValueError("Need skill_id or skill_name for Quizzard analysis")
    if len(frame) < min_rows:
        raise ValueError(f"Too few labelled rows: {len(frame)}")
    if frame[["order_id", "user_id", "problem_id"]].isna().any().any():
        raise ValueError("Missing required response, learner, or question IDs")

    duplicates = int(frame["order_id"].duplicated().sum())
    if duplicates:
        raise ValueError(
            f"Found {duplicates} repeated order_id values; "
            "use the official corrected collapsed file, not the raw export"
        )

    correct = pd.to_numeric(frame["correct"], errors="coerce")
    original = pd.to_numeric(frame["original"], errors="coerce")
    if correct.isna().any() or not correct.isin([0, 1]).all():
        raise ValueError("correct must contain only nonmissing 0/1 labels")
    if original.isna().any() or not original.isin([0, 1]).all():
        raise ValueError("original must contain only nonmissing 0/1 flags")

    skills = pd.Series(False, index=frame.index)
    for column in ("skill_id", "skill_name"):
        if column in frame.columns:
            nonblank = frame[column].notna() & (
                frame[column].astype("string").str.strip().fillna("") != ""
            )
            skills = skills | nonblank

    eligible = original.eq(1) & skills
    counts = correct.value_counts().to_dict()
    return {
        "dataset": "ASSISTments 2009-2010 Skill Builder (corrected collapsed)",
        "official_source": OFFICIAL_URL,
        "raw_rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "unique_interactions": int(frame["order_id"].nunique()),
        "unique_learners": int(frame["user_id"].nunique()),
        "unique_problems": int(frame["problem_id"].nunique()),
        "label_0": int(counts.get(0, 0)),
        "label_1": int(counts.get(1, 0)),
        "first_attempt_success_rate": round(float(correct.mean()), 6),
        "main_problem_rows": int(original.eq(1).sum()),
        "rows_without_skill": int((~skills).sum()),
        "eligible_main_problem_rows": int(eligible.sum()),
        "duplicate_order_ids": duplicates,
        "contains_student_level_data": True,
        "data_redistribution": "DO NOT commit raw or processed learner-level CSV",
    }


def audit_file(input_path: Path, report_path: Path) -> dict:
    """Load, validate, fingerprint, and record aggregate metadata only."""
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Expected corrected file at {input_path}. "
            "Run scripts/fetch_assistments.py first."
        )

    frame = pd.read_csv(input_path, encoding="ISO-8859-15", low_memory=False)
    result = summarize(frame)
    result["sha256"] = sha256_file(input_path)
    result["file_size_bytes"] = input_path.stat().st_size
    result["file_name"] = input_path.name

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate data-readiness audit")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    result = audit_file(args.input, args.report)

    print("DATA AUDIT: PASS")
    print("Rows:", result["raw_rows"])
    print("Unique learner IDs:", result["unique_learners"])
    print("Positive class rate:", result["first_attempt_success_rate"])
    print("Eligible main problems:", result["eligible_main_problem_rows"])
    print("SHA-256:", result["sha256"])
    print("Aggregate report:", args.report)
    print("No student-level rows were exported.")


if __name__ == "__main__":
    main()
