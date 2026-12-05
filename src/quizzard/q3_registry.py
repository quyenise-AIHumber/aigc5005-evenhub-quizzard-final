"""Immutable pilot registry; version checks do not load untrusted pickle files."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy
import pandas
import sklearn

from quizzard.data_pipeline import FEATURES


def sha256_model(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_card(metadata):
    scores = metadata["validation_metrics"]
    return (
        f"# Quizzard pilot model: {metadata['version']}\n\n"
        "## Intended use\n\n"
        "Academic feasibility prototype: predict first-attempt correctness using "
        "pre-response math skill, answer type, and tutor mode. "
        "Label 0 is a wrong first attempt or help request, not a validated "
        "measure of student mastery or intervention need.\n\n"
        "## Model\n\n"
        "Logistic Regression with training-only OneHotEncoder. "
        f"Risk alert threshold (P(correct=0)): {metadata['risk_threshold']:.2f}. "
        "This is a **validation-only pilot**, not the selected final model.\n\n"
        "## Data\n\n"
        "ASSISTments 2009-2010 corrected collapsed data; original main problems "
        "with known skills; no response-derived features or student IDs used "
        "for prediction. Split by student; no learner appears in more than one set.\n\n"
        "## Results\n\n"
        f"Validation F2 (at-risk class 0): {scores['f2_at_risk']:.4f}; "
        f"recall: {scores['recall_at_risk']:.4f}; "
        f"precision: {scores['precision_at_risk']:.4f}. "
        "Held-out test set **NOT evaluated** in Q3.\n\n"
        "## Limits\n\n"
        "Historical data, potential differences from current EvenHub learners, "
        "academic-use/licence review, and no verified intervention or commercial "
        "use authorization. A model should support teacher review, not automatic "
        "student labelling. Only load the joblib artifact from a trusted source.\n"
    )


def save_pilot_version(root, version, model, metrics, lineage, settings):
    """Save model, hash, metadata and model card; NEVER overwrite versions."""
    if not re.fullmatch(r"v[0-9]{4}", version):
        raise ValueError("Version must look like v0001")
    root = Path(root)
    destination = root / version
    if destination.exists():
        raise FileExistsError(f"{version} already exists: NEVER overwrite a release")
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f".staging-{version}-{uuid.uuid4().hex[:8]}"
    temporary.mkdir()
    try:
        model_path = temporary / "model.joblib"
        joblib.dump(model, model_path)
        digest = sha256_model(model_path)
        metadata = {
            "version": version,
            "status": "pilot-validation-only",
            "candidate": "logistic_regression",
            "model_sha256": digest,
            "risk_threshold": settings.risk_threshold,
            "approved_features": list(FEATURES),
            "target": "correct",
            "risk_label": 0,
            "validation_metrics": metrics,
            "source_sha256": lineage["source_sha256"],
            "train_fingerprint": lineage["train_fingerprint"],
            "split_settings": lineage["split_settings"],
            "model_settings": asdict(settings),
            "git_sha": lineage["git_sha"],
            "environment": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numpy": numpy.__version__,
                "pandas": pandas.__version__,
                "joblib": joblib.__version__,
            },
            "test_evaluated": False,
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (temporary / "MODEL_CARD.md").write_text(model_card(metadata), encoding="utf-8")
        if destination.exists():
            raise FileExistsError(f"{version} appeared during saving")
        os.rename(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination, metadata


def verify_version(root, version):
    """Verify SHA-256 without deserializing the model."""
    root = Path(root)
    meta_path = root / version / "metadata.json"
    model_path = root / version / "model.joblib"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("version") != version:
        raise ValueError("Model version differs from metadata")
    actual = sha256_model(model_path)
    if actual != meta.get("model_sha256"):
        raise ValueError(f"SHA-256 mismatch for {version}")
    return meta
