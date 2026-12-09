"""Read-only Gradio inference for Quyen's validation-only PyTorch candidate.

No training, dataset reads, test-set reads or registry publishing are permitted.
Only load trusted local model files after checking their stored SHA-256.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import FEATURES
from quizzard.quyen_finalize import verify_saved_candidate
from quizzard.q4_serving import (
    ModelStartupError,
    UserInputError,
    _categories_from_fitted_pipeline,
)

LOGGER = logging.getLogger(__name__)
_MAX_CHARS = 256


@dataclass(frozen=True)
class CandidateService:
    """Only question-context features; never accepts learner identity."""

    model: Pipeline
    candidate: str
    threshold: float
    categories: dict[str, tuple[str, ...]]

    def validate(self, skill: object, answer_type: object, tutor_mode: object):
        supplied = (skill, answer_type, tutor_mode)
        data = {}
        for feature, value in zip(FEATURES, supplied, strict=True):
            if not isinstance(value, str) or not value.strip():
                raise UserInputError(f"{feature} is required")
            cleaned = value.strip().lower()
            if len(cleaned) > _MAX_CHARS:
                raise UserInputError(f"{feature} is too long")
            if cleaned not in self.categories[feature]:
                raise UserInputError(
                    f"{feature} must be selected from the trained categories"
                )
            data[feature] = cleaned
        return pd.DataFrame([data], columns=list(FEATURES))

    def predict(self, skill: object, answer_type: object, tutor_mode: object):
        record = self.validate(skill, answer_type, tutor_mode)
        classes = np.asarray(self.model.classes_)
        positions = np.flatnonzero(classes == 0)
        if len(positions) != 1 or set(classes.tolist()) != {0, 1}:
            raise ModelStartupError("Candidate model has an unexpected class order")
        probabilities = np.asarray(self.model.predict_proba(record))
        if probabilities.shape != (1, 2):
            raise ModelStartupError("Invalid candidate probability shape")
        probability = float(probabilities[0, int(positions[0])])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ModelStartupError("Invalid candidate probability")
        return probability

    def safe_predict(self, skill: object, answer_type: object, tutor_mode: object):
        try:
            p = self.predict(skill, answer_type, tutor_mode)
        except UserInputError as exc:
            return "", f"Input error: {exc}"
        except Exception:
            LOGGER.exception("Candidate inference failed")
            return "", "Prediction unavailable. Ask the project team to review logs."
        assessment = (
            "Optional teacher review may be worth considering"
            if p >= self.threshold
            else "No additional-practice flag at this threshold"
        )
        message = (
            f"{assessment}. PyTorch validation candidate ({self.candidate}), "
            f"threshold {self.threshold:.0%}. Academic demonstration only; "
            "not a student diagnosis or an automatic decision. "
            "Held-out TEST has not been evaluated."
        )
        return f"{p:.1%}", message


def load_candidate(path: str | Path = "artifacts/quyen_mlp_candidate_seed11"):
    """Read metadata+hash, then deserialize only a trusted local model artifact."""
    folder = Path(path)
    if not folder.is_dir():
        raise ModelStartupError(f"Candidate directory not found: {folder}")
    if any(
        p.is_symlink()
        for p in (folder, folder / "model.joblib", folder / "metadata.json")
    ):
        raise ModelStartupError("Candidate symlinks are not permitted")
    try:
        model, meta = verify_saved_candidate(folder)
        if (
            meta.get("candidate") != "pytorch_mlp"
            or meta.get("training_partition") != "train_only"
            or meta.get("risk_label") != 0
            or meta.get("target") != "correct"
            or meta.get("test_evaluated") is not False
        ):
            raise ValueError("Candidate metadata violates the pre-test contract")
        threshold = meta.get("risk_threshold")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 < threshold < 1
        ):
            raise ValueError("Invalid saved risk threshold")
        categories = _categories_from_fitted_pipeline(model)
        return CandidateService(
            model=model,
            candidate=f"pytorch_mlp_seed{meta['model_seed']}",
            threshold=float(threshold),
            categories=categories,
        )
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        raise ModelStartupError(
            f"Candidate integrity/contract check failed: {exc}"
        ) from exc
