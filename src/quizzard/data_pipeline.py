"""Leakage-safe ASSISTments features and disjoint student-grouped splits.

Only approved pre-response fields are exposed to the model. The split
uses user_id for grouping; user_id is NOT an input feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

from quizzard.data_readiness import DEFAULT_INPUT, sha256_file, summarize

FEATURES = ("skill", "answer_type", "tutor_mode")
TARGET = "correct"
REQUIRED = {
    "order_id",
    "user_id",
    "correct",
    "original",
    "answer_type",
    "tutor_mode",
}
EMPTY_MARKERS = {"", "na", "nan", "none", "null", "<na>"}


@dataclass(frozen=True)
class SplitSettings:
    """Immutable settings for deterministic student-grouped splitting."""

    seed: int = 42
    train_share: float = 0.60
    validation_share: float = 0.20
    test_share: float = 0.20
    min_eligible_rows: int = 1000

    def __post_init__(self):
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer")
        if (
            isinstance(self.min_eligible_rows, bool)
            or not isinstance(self.min_eligible_rows, int)
            or self.min_eligible_rows < 1
        ):
            raise ValueError("min_eligible_rows must be positive")
        shares = (self.train_share, self.validation_share, self.test_share)
        if any(not 0 < x < 1 for x in shares) or abs(sum(shares) - 1) > 1e-9:
            raise ValueError("Split shares must be positive and sum to 1")


def load_settings(path="configs/base.toml", environ=None, seed_override=None):
    """Precedence: defaults < TOML < QUIZZARD_SEED < CLI override."""

    values = asdict(SplitSettings())
    payload = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(payload) - set(values)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    values.update(payload)
    env = os.environ if environ is None else environ
    if "QUIZZARD_SEED" in env:
        values["seed"] = int(env["QUIZZARD_SEED"])
    if seed_override is not None:
        values["seed"] = int(seed_override)
    return SplitSettings(**values)


def _clean_text(series):
    """Normalize missing text without extracting answer information."""

    result = series.astype("string").str.strip().str.lower()
    return result.where(~result.isin(EMPTY_MARKERS))


def prepare_features(raw, *, min_rows=1000):
    """Filter main problems and allowlist pre-response features only.

    Returns (frame, aggregate_exclusions). Never writes learner rows to disk.
    """

    summarize(raw, min_rows=min_rows)  # Q1: unique IDs and valid labels
    missing = REQUIRED - set(raw.columns)
    if missing:
        raise ValueError(f"Missing pre-response columns: {sorted(missing)}")
    name_col = next(
        (column for column in ("skill_name", "list_skills") if column in raw),
        None,
    )
    id_col = next(
        (column for column in ("skill_id", "list_skill_ids") if column in raw),
        None,
    )
    if not name_col and not id_col:
        raise ValueError("Missing skill_name / skill_id information")

    names = (
        _clean_text(raw[name_col])
        if name_col
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    ids = (
        _clean_text(raw[id_col])
        if id_col
        else pd.Series(pd.NA, index=raw.index, dtype="string")
    )
    skills = names.fillna("id:" + ids)

    main = pd.to_numeric(raw["original"], errors="coerce").eq(1)
    skill_known = skills.notna()
    answer_type = _clean_text(raw["answer_type"]).fillna("unknown")
    tutor_mode = _clean_text(raw["tutor_mode"]).fillna("unknown")

    # The source's open_response grading differs from ordinary first attempts.
    is_open_response = answer_type.eq("open_response")
    eligible = main & skill_known & ~is_open_response
    if int(eligible.sum()) < min_rows:
        raise ValueError(f"Only {int(eligible.sum())} eligible rows; need {min_rows}")

    frame = pd.DataFrame(
        {
            "order_id": raw.loc[eligible, "order_id"].astype("string"),
            "user_id": raw.loc[eligible, "user_id"].astype("string"),
            "skill": skills.loc[eligible],
            "answer_type": answer_type.loc[eligible],
            "tutor_mode": tutor_mode.loc[eligible],
            "correct": pd.to_numeric(raw.loc[eligible, "correct"]).astype("int8"),
        }
    )
    # Sorting makes fingerprints stable; it DOES NOT imply time order.
    frame = frame.sort_values("order_id", kind="stable").reset_index(drop=True)
    exclusions = {
        "source_rows": int(len(raw)),
        "excluded_non_main": int((~main).sum()),
        "excluded_missing_skill_after_main": int((main & ~skill_known).sum()),
        "excluded_open_response_after_prior_filters": int(
            (main & skill_known & is_open_response).sum()
        ),
        "eligible_rows": int(len(frame)),
    }
    return frame, exclusions


def split_by_student(frame, settings):
    """Approximate 60/20/20 by groups; never split one learner across sets."""

    if frame["user_id"].nunique() < 10:
        raise ValueError("Need at least 10 distinct learners for grouped splitting")

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=settings.test_share,
        random_state=settings.seed,
    )
    train_val_idx, test_idx = next(first.split(frame, groups=frame["user_id"]))
    train_val = frame.iloc[train_val_idx]
    test = frame.iloc[test_idx].copy()

    val_share_of_remaining = settings.validation_share / (1 - settings.test_share)
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=val_share_of_remaining,
        random_state=settings.seed + 1,
    )
    train_idx, val_idx = next(second.split(train_val, groups=train_val["user_id"]))
    train = train_val.iloc[train_idx].copy()
    val = train_val.iloc[val_idx].copy()

    parts = {"train": train, "validation": val, "test": test}
    groups = {name: set(part["user_id"]) for name, part in parts.items()}
    overlapping = (
        bool(groups["train"] & groups["validation"])
        or bool(groups["train"] & groups["test"])
        or bool(groups["validation"] & groups["test"])
    )
    if overlapping:
        raise AssertionError("Student leakage across splits")
    for name, part in parts.items():
        if part.empty:
            raise ValueError(f"{name} has no rows")
        # Deliberately do not inspect the held-out test labels in Q2.
        if name != "test" and part[TARGET].nunique() != 2:
            raise ValueError(f"{name} has only one target class")

    return {
        name: part.sort_values("order_id", kind="stable").reset_index(drop=True)
        for name, part in parts.items()
    }


def features_and_label(frame):
    """Return ONLY permitted pre-response inputs and the binary label."""

    return frame.loc[:, list(FEATURES)].copy(), frame[TARGET].copy()


def build_preprocessor():
    """Return UNFITTED encoder; fit it on TRAIN only in Q3."""

    return ColumnTransformer(
        [("categorical", OneHotEncoder(handle_unknown="ignore"), list(FEATURES))],
        remainder="drop",
    )


def train_fingerprint(frame):
    """Stable training-data hash without exporting individual rows."""

    columns = ["order_id", "user_id", *FEATURES, TARGET]
    canonical = frame.loc[:, columns].sort_values("order_id", kind="stable")
    content = canonical.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def audit_splits(parts, exclusions, settings, source_sha256):
    """Aggregate-only report with no learner IDs or records."""

    total = sum(len(part) for part in parts.values())
    splits = {}
    for name, frame in parts.items():
        info = {
            "rows": int(len(frame)),
            "unique_learners": int(frame["user_id"].nunique()),
            "row_share": round(float(len(frame) / total), 6),
        }
        # Keep test labels hidden until the one-time final evaluation.
        if name != "test":
            info["positive_rate"] = round(float(frame[TARGET].mean()), 6)
        splits[name] = info
    return {
        "source_sha256": source_sha256,
        "settings": asdict(settings),
        "approved_features": list(FEATURES),
        "target": TARGET,
        "exclusions": exclusions,
        "splits": splits,
        "train_fingerprint": train_fingerprint(parts["train"]),
        "grouping": "Each learner belongs to exactly one partition",
        "caution": (
            "Group proportions are approximate by rows; "
            "response IDs are not assumed chronological."
        ),
        "privacy": "Aggregate report only; no individual student rows exported",
    }


def main():
    parser = argparse.ArgumentParser(description="Quizzard Q2 data split audit")
    parser.add_argument("--config", default="configs/base.toml")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--q1-report",
        type=Path,
        default=Path("reports/data_readiness.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/split_summary.json"),
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    settings = load_settings(args.config, seed_override=args.seed)
    previous = json.loads(args.q1_report.read_text(encoding="utf-8"))
    current_sha = sha256_file(args.input)
    if current_sha != previous.get("sha256"):
        raise ValueError("Dataset hash differs from Q1 audit; source file changed")

    raw = pd.read_csv(args.input, encoding="ISO-8859-15", low_memory=False)
    prepared, exclusions = prepare_features(
        raw,
        min_rows=settings.min_eligible_rows,
    )
    parts = split_by_student(prepared, settings)
    report = audit_splits(parts, exclusions, settings, current_sha)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("Q2 DATA PIPELINE: PASS")
    print("Approved features:", report["approved_features"])
    for name, stats in report["splits"].items():
        label_note = (
            f"class 1 = {stats['positive_rate']:.2%}"
            if name != "test"
            else "labels reserved"
        )
        print(
            f"{name}: {stats['rows']:,} rows | "
            f"{stats['unique_learners']:,} learners | {label_note}"
        )
    print("Train fingerprint:", report["train_fingerprint"])
    print("Aggregate report:", args.report)
    print("No student rows exported. Test labels reserved for final evaluation.")


if __name__ == "__main__":
    main()
