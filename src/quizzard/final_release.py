"""Controlled one-time held-out evaluation and immutable v0002 release.

Owner: Quyen. Runs only AFTER peer approvals and candidate Gradio checks.
Never retrains, tunes hyperparameters, or evaluates test without atomic lock.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from quizzard.data_pipeline import (
    FEATURES,
    features_and_label,
    load_settings,
    prepare_features,
    split_by_student,
)
from quizzard.data_readiness import DEFAULT_INPUT
from quizzard.q3 import verify_lineage
from quizzard.quyen_finalize import read_json, verify_saved_candidate
from quizzard.q3_registry import sha256_model


def _write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _load_verified_candidate(
    candidate: Path,
    comparison: Path,
    q1: Path,
    q2: Path,
    source: Path,
    split_config: Path,
):
    model, meta = verify_saved_candidate(candidate)
    selected = read_json(comparison)
    if selected.get("selection", {}).get("selected") != "pytorch_mlp":
        raise ValueError("Saved model comparison did not select pytorch_mlp")
    if selected.get("test_evaluated") is not False:
        raise ValueError("Model comparison already used test data")
    if (
        meta.get("status") != "candidate-validation-only"
        or meta.get("test_evaluated") is not False
    ):
        raise ValueError("Not a pretest approved candidate")
    if meta.get("candidate") != "pytorch_mlp" or meta.get("model_seed") != 11:
        raise ValueError("Frozen model identity changed")
    if meta.get("training_partition") != "train_only":
        raise ValueError("Candidate was not trained exclusively on train")
    if meta.get("approved_features") != list(FEATURES):
        raise ValueError("Feature contract changed")
    if meta.get("class_order") != [0, 1] or meta.get("risk_label") != 0:
        raise ValueError("Wrong risk class order")
    settings = load_settings(split_config)
    if (
        meta.get("split_seed") != settings.seed
        or selected.get("split_seed") != settings.seed
    ):
        raise ValueError("Student split seed changed")
    raw = pd.read_csv(source, encoding="ISO-8859-15", low_memory=False)
    frame, _ = prepare_features(raw, min_rows=settings.min_eligible_rows)
    parts = split_by_student(frame, settings)
    source_hash, train_hash = verify_lineage(
        source, read_json(q1), read_json(q2), settings, parts
    )
    if meta["source_sha256"] != source_hash or meta["train_fingerprint"] != train_hash:
        raise ValueError("Candidate data lineage mismatch")
    if (
        selected["source_sha256"] != source_hash
        or selected["train_fingerprint"] != train_hash
    ):
        raise ValueError("Comparison data lineage mismatch")
    return model, meta, parts, source_hash, train_hash


def _approval(approval: Path, candidate_sha: str):
    if not approval.is_file():
        raise FileNotFoundError(
            f"Missing independently reviewed approval file: {approval}"
        )
    data = read_json(approval)
    required = (
        "quyen_release_signoff",
        "teresa_data_review",
        "tam_selection_review",
        "imah_serving_review",
    )
    for key in required:
        if data.get(key) is not True:
            raise ValueError(f"Approval not confirmed: {key}")
    if data.get("candidate_sha256") != candidate_sha:
        raise ValueError("Approved candidate hash differs from saved candidate")
    if not all(data.get(f"{k}_evidence") for k in required):
        raise ValueError("Add real PR links or written evidence for every signoff")
    return data


def preflight(args):
    candidate = Path(args.candidate)
    model, meta, parts, source_sha, train_sha = _load_verified_candidate(
        candidate,
        Path(args.comparison),
        Path(args.q1),
        Path(args.q2),
        Path(args.source),
        Path(args.split_config),
    )
    approval = _approval(Path(args.approval), meta["model_sha256"])
    if (
        Path(args.version_dir).exists()
        or Path(args.final_json).exists()
        or Path(args.test_lock).exists()
    ):
        raise FileExistsError(
            "Final release or test lock exists: do NOT rerun one-time evaluation"
        )
    return model, meta, parts, source_sha, train_sha, approval


def _risk_metrics(y_true, probability_at_risk, threshold, alert_budget):
    risk = (np.asarray(y_true) == 0).astype(int)
    p = np.asarray(probability_at_risk, dtype=float)
    if not 0 < threshold < 1 or not 0 < alert_budget < 1:
        raise ValueError("Invalid frozen threshold/alert budget")
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability values")
    alert = (p >= threshold).astype(int)
    # Stable top-budget rule: sort by probability descending, break exact ties by row index.
    n_alert = max(1, math.ceil(len(p) * alert_budget))
    order = np.lexsort((np.arange(len(p)), -p))
    budget_alert = np.zeros(len(p), dtype=int)
    budget_alert[order[:n_alert]] = 1
    tn, fp, fn, tp = confusion_matrix(risk, alert, labels=[0, 1]).ravel()
    return {
        "test_rows": len(risk),
        "test_risk_prevalence": float(risk.mean()),
        "risk_pr_auc": float(average_precision_score(risk, p)),
        "risk_roc_auc": float(roc_auc_score(risk, p)),
        "risk_precision_at_threshold": float(
            precision_score(risk, alert, zero_division=0)
        ),
        "risk_recall_at_threshold": float(recall_score(risk, alert, zero_division=0)),
        "risk_f2_at_threshold": float(
            fbeta_score(risk, alert, beta=2, zero_division=0)
        ),
        "accuracy_at_threshold": float(accuracy_score(risk, alert)),
        "missed_risks": int(fn),
        "false_alarms": int(fp),
        "true_risks_flagged": int(tp),
        "true_nonrisks_unflagged": int(tn),
        "budget_alert_count": int(n_alert),
        "budget_fraction": float(alert_budget),
        "precision_at_budget": float(
            precision_score(risk, budget_alert, zero_division=0)
        ),
        "recall_at_budget": float(recall_score(risk, budget_alert, zero_division=0)),
    }


def _release_card(meta, metrics):
    return (
        "# EvenHub Quizzard v0002 — PyTorch MLP\n\n"
        "## Intended use\nAcademic feasibility prototype: estimate P(correct=0), a response incorrect "
        "on first attempt or requesting help. Three question-context inputs only; not an assessment "
        "of an individual learner's ability.\n\n"
        f"## Provenance\nTam developed and compared the models; Quyen trained, froze, and released "
        f"the seed-{meta['model_seed']} candidate. Source SHA-256: `{meta['source_sha256']}`. "
        f"Training fingerprint: `{meta['train_fingerprint']}`.\n\n"
        "## Validation vs test\nModel selected by validation PR-AUC only. "
        f"Held-out test PR-AUC: {metrics['risk_pr_auc']:.4f}; "
        f"risk recall: {metrics['risk_recall_at_threshold']:.4f}; "
        f"risk F2: {metrics['risk_f2_at_threshold']:.4f}; "
        f"missed risks: {metrics['missed_risks']}; "
        f"false alarms: {metrics['false_alarms']}. One-time evaluation only.\n\n"
        "## Limitations and safety\nHistorical academic dataset; evaluate source terms before publishing "
        "trained weights. Pre-response context only, no personal history, no causal educational "
        "benefit proven. Fitted Python joblib/PyTorch pipeline; deserialize trusted files only.\n"
    )


def finalize(args):
    # Preflight may inspect split membership but NEVER touches held-out test labels.
    model, meta, parts, source_sha, train_sha, approval = preflight(args)
    lock_path, release_dir, final_json = map(
        Path, (args.test_lock, args.version_dir, args.final_json)
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic, persistent lock must exist BEFORE first held-out label access. Never auto-delete.
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        file.write(
            json.dumps(
                {
                    "status": "attempted",
                    "candidate_sha256": meta["model_sha256"],
                    "started_unix": time.time(),
                },
                indent=2,
            )
            + "\n"
        )
        file.flush()
        os.fsync(file.fileno())
    # Past this line the locked test evaluation may happen ONCE, and must never be retried.
    test_x, test_y = features_and_label(parts["test"])
    probabilities = np.asarray(model.predict_proba(test_x))
    if probabilities.shape != (len(test_x), 2):
        raise ValueError("Bad test probability shape; leave the lock for manual review")
    metrics = _risk_metrics(
        test_y,
        probabilities[:, 0],
        float(meta["risk_threshold"]),
        float(args.alert_budget),
    )
    release_meta = dict(meta)
    release_meta.update(
        {
            "status": "released",
            "version": "v0002",
            "test_evaluated": True,
            "one_time_test_lock": str(lock_path),
            "test_metrics": metrics,
            "approved_evidence": {
                k: approval[f"{k}_evidence"]
                for k in (
                    "quyen_release_signoff",
                    "teresa_data_review",
                    "tam_selection_review",
                    "imah_serving_review",
                )
            },
        }
    )
    staging = release_dir.parent / f".release-staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        source_model = Path(args.candidate) / "model.joblib"
        shutil.copyfile(source_model, staging / "model.joblib")
        if sha256_model(staging / "model.joblib") != meta["model_sha256"]:
            raise ValueError("Candidate model changed during release")
        _write_json(staging / "metadata.json", release_meta)
        (staging / "MODEL_CARD.md").write_text(
            _release_card(release_meta, metrics), encoding="utf-8"
        )
        staging.rename(release_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    _write_json(
        final_json,
        {
            "version": "v0002",
            "selected": "pytorch_mlp",
            "model_seed": 11,
            "candidate_sha256": meta["model_sha256"],
            "source_sha256": source_sha,
            "train_fingerprint": train_sha,
            "test_evaluated_once": True,
            "test": metrics,
            "note": "No row-level learner predictions exported",
        },
    )
    # Lock remains persistent; final JSON + release folder are evidence.
    print("FINAL RELEASE: PASS | v0002")
    print(f"Test evaluated ONCE. PR-AUC={metrics['risk_pr_auc']:.6f}")
    print(f"Saved {release_dir}, {final_json}, {lock_path}")


def verify_release(args):
    folder = Path(args.version_dir)
    meta = read_json(folder / "metadata.json")
    if (
        meta.get("status") != "released"
        or meta.get("version") != "v0002"
        or meta.get("test_evaluated") is not True
    ):
        raise ValueError("Not a final released model")
    if meta.get("approved_features") != list(FEATURES) or meta.get("class_order") != [
        0,
        1,
    ]:
        raise ValueError("Release feature/class contract mismatch")
    if sha256_model(folder / "model.joblib") != meta.get("model_sha256"):
        raise ValueError("Release checksum mismatch")
    if not Path(args.test_lock).exists() or not Path(args.final_json).exists():
        raise ValueError("Final report or one-time lock missing")
    final = read_json(args.final_json)
    if (
        not final.get("test_evaluated_once")
        or final.get("candidate_sha256") != meta["model_sha256"]
    ):
        raise ValueError("Final report does not match release")
    print(
        "FINAL RELEASE VERIFY: PASS | v0002 | Test already evaluated (do not rescore)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "finalize", "verify"))
    parser.add_argument("--candidate", default="artifacts/quyen_mlp_candidate_seed11")
    parser.add_argument("--approval", default="reports/release_approval.json")
    parser.add_argument("--comparison", default="reports/tam_comparison.json")
    parser.add_argument("--source", default=str(DEFAULT_INPUT))
    parser.add_argument("--q1", default="reports/data_readiness.json")
    parser.add_argument("--q2", default="reports/split_summary.json")
    parser.add_argument("--split-config", default="configs/base.toml")
    parser.add_argument("--version-dir", default="registry/v0002")
    parser.add_argument("--final-json", default="reports/final.json")
    parser.add_argument("--test-lock", default="reports/test_evaluation.lock")
    parser.add_argument("--alert-budget", type=float, default=0.20)
    args = parser.parse_args()
    if args.action == "preflight":
        _, meta, parts, _, _, _ = preflight(args)
        print("RELEASE PREFLIGHT: PASS | selected candidate:", meta["candidate"])
        print("Held-out test labels not evaluated. Test rows:", len(parts["test"]))
    elif args.action == "finalize":
        finalize(args)
    else:
        verify_release(args)


if __name__ == "__main__":
    main()
