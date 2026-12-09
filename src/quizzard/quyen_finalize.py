"""Quyen executes Tam's frozen validation-selected PyTorch MLP candidate.

Never calls features_and_label() on the held-out test partition.
Never writes registry/v0002 or final test results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tomllib
import uuid
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import (
    FEATURES,
    features_and_label,
    load_settings,
    prepare_features,
    split_by_student,
)
from quizzard.data_readiness import DEFAULT_INPUT
from quizzard.q3 import verify_lineage
from quizzard.q3_model import load_model_settings
from quizzard.q3_registry import sha256_model
from quizzard.tam_models import (
    TorchMLPClassifier,
    build_tam_candidates,
    load_compare_settings,
)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def freeze_decision(report: dict, compare, policy: dict) -> int:
    """Validate that the model/seed/config were preselected without TEST."""
    decision = report.get("selection", {})
    if (
        report.get("test_evaluated") is not False
        or decision.get("test_used") is not False
    ):
        raise ValueError("Test data already used for selection; stop and review")
    if decision.get("selected") != "pytorch_mlp":
        raise ValueError("PyTorch MLP was not selected in the saved comparison")
    if decision.get("metric") != compare.selection_metric:
        raise ValueError("Selection metric changed")
    if float(decision.get("tie_margin", -1)) != compare.selection_tie_margin:
        raise ValueError("Selection tie margin changed")
    if report.get("features") != list(FEATURES):
        raise ValueError("Approved feature contract changed")
    settings = asdict(compare)
    settings["seeds"] = list(settings["seeds"])
    if report.get("compare_settings") != settings:
        raise ValueError("Comparison settings no longer match recorded validation")
    if set(policy) != {"model_seed", "training_partition"}:
        raise ValueError("Unexpected candidate policy fields")
    seed = policy["model_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != compare.seeds[0]:
        raise ValueError("Model seed must be the predeclared first seed")
    if policy["training_partition"] != "train_only":
        raise ValueError("Candidate must fit Q2 training rows only")
    return seed


def per_seed_reference(report: dict, seed: int) -> float:
    matching = [
        x
        for x in report["per_seed"]
        if x["candidate"] == "pytorch_mlp" and x["model_seed"] == seed
    ]
    if len(matching) != 1:
        raise ValueError("Missing or repeated frozen seed in comparison")
    return float(matching[0]["pr_auc_risk"])


def verify_saved_candidate(folder: str | Path):
    """Check SHA first, then load ONLY if artifact source is trusted."""
    folder = Path(folder)
    metadata = read_json(folder / "metadata.json")
    if metadata.get("status") != "candidate-validation-only":
        raise ValueError("Not an approved validation candidate")
    if metadata.get("test_evaluated") is not False:
        raise ValueError("Candidate metadata indicates test usage")
    if metadata.get("approved_features") != list(FEATURES):
        raise ValueError("Unexpected input feature contract")
    if metadata.get("class_order") != [0, 1]:
        raise ValueError("Unexpected class order")
    actual = sha256_model(folder / "model.joblib")
    if actual != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch: do not deserialize")
    model = joblib.load(folder / "model.joblib")
    if not isinstance(model, Pipeline) or not isinstance(
        model.named_steps.get("classifier"), TorchMLPClassifier
    ):
        raise ValueError("Saved object is not the agreed TorchMLP pipeline")
    if list(getattr(model, "feature_names_in_", [])) != list(FEATURES):
        raise ValueError("Fitted input columns do not match")
    if list(model.classes_) != [0, 1]:
        raise ValueError("Saved class order does not match")
    return model, metadata


def model_card(metadata: dict) -> str:
    return (
        "# PyTorch MLP — Quyen execution, Tam model design\n\n"
        "## Task\n"
        "Predict first-attempt response correctness for an exercise; class 0 "
        "means an incorrect first attempt or help request. This is NOT a "
        "student-mastery or intervention diagnosis.\n\n"
        "## Inputs and training\n"
        "Only skill, answer_type, tutor_mode. OneHotEncoder fitted on "
        "TRAIN students only; training split seed 42; candidate initialization "
        f"seed {metadata['model_seed']}. No test labels used.\n\n"
        "## Validation-only evidence\n"
        f"Saved candidate PR-AUC: {metadata['validation_pr_auc_risk']:.6f}. "
        f"Reference seed PR-AUC: {metadata['reference_seed_pr_auc_risk']:.6f}. "
        f"Five-seed mean: {metadata['selection_mean_pr_auc_risk']:.6f}.\n\n"
        "## Provenance and assignment\n"
        "Model architecture and comparison: Tam. Candidate execution, data integrity "
        "verification, and save/reload evidence: Quyen. Final release and held-out "
        "evaluation authority: Quyen.\n\n"
        "## Deployment and limitations\n"
        "Saved as a trusted Python joblib pipeline containing fitted preprocessing "
        "and a PyTorch estimator. Requires compatible PyTorch/scikit-learn "
        "versions; loading unknown pickle/joblib is unsafe. Historical school "
        "data, limited to question context, academic use subject to source terms. "
        "Not released as v0002; held-out test NOT evaluated.\n"
    )


def save_candidate(destination, model, metadata, sample_x):
    """Atomic no-overwrite staging; validates loaded predictions before publish."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Candidate exists: {destination}; do not overwrite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".staging-mlp-{uuid.uuid4().hex[:10]}"
    staging.mkdir()
    try:
        joblib.dump(model, staging / "model.joblib")
        metadata = dict(metadata)
        metadata["model_sha256"] = sha256_model(staging / "model.joblib")
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        (staging / "MODEL_CARD.md").write_text(
            model_card(metadata), encoding="utf-8"
        )
        restored, _ = verify_saved_candidate(staging)
        p_before = model.predict_proba(sample_x)
        p_after = restored.predict_proba(sample_x)
        np.testing.assert_allclose(p_before, p_after, rtol=0, atol=1e-10)
        if p_after.shape != (len(sample_x), 2):
            raise AssertionError("Expected [P(0), P(1)] for every row")
        if not np.isfinite(p_after).all() or not np.allclose(
            p_after.sum(axis=1), 1.0, atol=1e-7
        ):
            raise AssertionError("Prediction probabilities invalid")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return metadata


def run(args) -> dict:
    """Fit TRAIN, score VALIDATION, never score the held-out TEST."""
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError("Candidate already exists; verify it, don't retrain")
    compare = load_compare_settings(args.compare_config)
    model_settings = load_model_settings(args.model_config)
    report = read_json(args.comparison)
    policy = tomllib.loads(Path(args.policy).read_text(encoding="utf-8"))
    seed = freeze_decision(report, compare, policy)
    split_settings = load_settings(args.split_config)
    if report["split_seed"] != split_settings.seed:
        raise ValueError("Student split seed changed")

    q1 = read_json(args.q1)
    q2 = read_json(args.q2)
    raw = pd.read_csv(args.input, encoding="ISO-8859-15", low_memory=False)
    frame, _ = prepare_features(raw, min_rows=split_settings.min_eligible_rows)
    parts = split_by_student(frame, split_settings)
    source_sha, train_sha = verify_lineage(
        args.input, q1, q2, split_settings, parts
    )
    if (
        report["source_sha256"] != source_sha
        or report["train_fingerprint"] != train_sha
    ):
        raise ValueError("Model comparison data lineage differs from Q1/Q2")

    train_x, train_y = features_and_label(parts["train"])
    validation_x, validation_y = features_and_label(parts["validation"])
    candidate = build_tam_candidates(model_settings, compare, seed)["pytorch_mlp"]
    candidate.fit(train_x, train_y)
    probabilities = candidate.predict_proba(validation_x)
    if list(candidate.classes_) != [0, 1]:
        raise AssertionError("Risk class order must be [0, 1]")
    pr_auc = float(
        average_precision_score((validation_y.to_numpy() == 0), probabilities[:, 0])
    )
    reference = per_seed_reference(report, seed)
    if abs(pr_auc - reference) > 0.005:
        raise ValueError(
            f"Validation drift exceeds 0.005: new={pr_auc:.6f}, "
            f"reference={reference:.6f}; reconcile environment before saving"
        )
    import torch

    mean_pr_auc = float(report["summary"]["pytorch_mlp"]["pr_auc_risk"]["mean"])
    metadata = {
        "status": "candidate-validation-only",
        "model_author": "Tam (MLP design and validation comparison)",
        "assigned_execution_owner": "Quyen (candidate training and verification)",
        "final_release_owner": "Quyen",
        "candidate": "pytorch_mlp",
        "model_seed": seed,
        "training_partition": "train_only",
        "approved_features": list(FEATURES),
        "class_order": [0, 1],
        "risk_label": 0,
        "target": "correct",
        "risk_threshold": model_settings.risk_threshold,
        "source_sha256": source_sha,
        "train_fingerprint": train_sha,
        "split_seed": split_settings.seed,
        "train_rows": len(parts["train"]),
        "validation_rows": len(parts["validation"]),
        "comparison_report_sha256": file_sha256(args.comparison),
        "compare_config_sha256": file_sha256(args.compare_config),
        "model_config_sha256": file_sha256(args.model_config),
        "policy_sha256": file_sha256(args.policy),
        "validation_pr_auc_risk": pr_auc,
        "reference_seed_pr_auc_risk": reference,
        "selection_mean_pr_auc_risk": mean_pr_auc,
        "git_sha": git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "test_evaluated": False,
    }
    saved = save_candidate(destination, candidate, metadata, validation_x.iloc[:5])
    (destination.parent / "quyen_candidate_validation.json").write_text(
        json.dumps(
            {
                "candidate_path": str(destination),
                "model_sha256": saved["model_sha256"],
                "model_seed": seed,
                "validation_pr_auc_risk": pr_auc,
                "reference_seed_pr_auc_risk": reference,
                "test_evaluated": False,
                "assigned_execution_owner": "Quyen",
                "architecture_source": "quizzard.tam_models.TorchMLPClassifier",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return saved


def main():
    parser = argparse.ArgumentParser(
        description="Quyen: train and verify Tam-selected MLP candidate"
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--q1", default="reports/data_readiness.json")
    parser.add_argument("--q2", default="reports/split_summary.json")
    parser.add_argument("--comparison", default="reports/tam_comparison.json")
    parser.add_argument("--split-config", default="configs/base.toml")
    parser.add_argument("--model-config", default="configs/model.toml")
    parser.add_argument("--compare-config", default="configs/compare.toml")
    parser.add_argument("--policy", default="configs/quyen_candidate.toml")
    parser.add_argument("--output", default="artifacts/quyen_mlp_candidate_seed11")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        _, metadata = verify_saved_candidate(args.output)
        print("CANDIDATE VERIFY: PASS", metadata["model_sha256"])
        print("TEST EVALUATED:", metadata["test_evaluated"])
    else:
        metadata = run(args)
        print("QUYEN MLP CANDIDATE: PASS")
        print("Saved:", args.output)
        print("Validation PR-AUC:", round(metadata["validation_pr_auc_risk"], 6))
        print("Model SHA-256:", metadata["model_sha256"])
        print("Held-out test NOT evaluated.")


if __name__ == "__main__":
    main()
