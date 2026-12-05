"""Q4 pilot-only, privacy-conscious inference from a trusted local registry.

No dataset read, model training, or held-out test evaluation occurs here.
The Q3 model is deserialized only AFTER its stored SHA-256 is checked.
The hash checks integrity, not the authenticity of a malicious registry.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import FEATURES
from quizzard.q3_registry import verify_version

_VERSION = re.compile(r"v[0-9]{4}\Z")
_MAX_INPUT_CHARS = 256
LOGGER = logging.getLogger(__name__)


class ModelStartupError(ValueError):
    """A local pilot version is unavailable, invalid, or untrusted."""


class UserInputError(ValueError):
    """The demonstration input does not meet the saved feature contract."""


@dataclass(frozen=True)
class Prediction:
    """Aggregate inference output; never store or request learner identities."""

    probability_at_risk: float
    threshold: float
    decision: str
    version: str


@dataclass(frozen=True)
class PilotService:
    """Loaded Q3 pilot plus valid categories learned from training only."""

    model: Pipeline
    version: str
    threshold: float
    categories: dict[str, tuple[str, ...]]

    def validate(self, skill: object, answer_type: object, tutor_mode: object):
        """Create only the 3 Q2-approved predictors in their exact order."""
        supplied = (skill, answer_type, tutor_mode)
        values = {}
        for name, original in zip(FEATURES, supplied, strict=True):
            if not isinstance(original, str):
                raise UserInputError(f"{name} is required")
            normalized = original.strip().lower()
            if not normalized:
                raise UserInputError(f"{name} is required")
            if len(normalized) > _MAX_INPUT_CHARS:
                raise UserInputError(f"{name} is too long")
            if normalized not in self.categories[name]:
                raise UserInputError(
                    f"{name} must be selected from the pilot's training categories"
                )
            values[name] = normalized
        return pd.DataFrame([values], columns=list(FEATURES))

    def predict(self, skill: object, answer_type: object, tutor_mode: object):
        """Estimate P(correct=0) on one hypothetical question, not mastery."""
        frame = self.validate(skill, answer_type, tutor_mode)
        classes = np.asarray(self.model.classes_)
        if set(classes.tolist()) != {0, 1}:
            raise ModelStartupError("Pilot must have two classes: 0 and 1")
        at_risk_column = int(np.flatnonzero(classes == 0)[0])
        result = np.asarray(self.model.predict_proba(frame))
        if result.shape != (1, 2):
            raise ModelStartupError("Pilot returned an invalid prediction shape")
        probability = float(result[0, at_risk_column])
        if not math.isfinite(probability) or not (0 <= probability <= 1):
            raise ModelStartupError("Pilot returned an invalid probability")
        decision = (
            "Optional teacher review / practice may be worth considering"
            if probability >= self.threshold
            else "No additional-practice flag at this pilot threshold"
        )
        return Prediction(probability, self.threshold, decision, self.version)

    def safe_predict(self, skill: object, answer_type: object, tutor_mode: object):
        """Gradio callback: understandable errors, no student data or traceback."""
        try:
            result = self.predict(skill, answer_type, tutor_mode)
        except UserInputError as exc:
            return "", f"Input error: {exc}"
        except Exception:
            # Server-side exception without logging input values or student records.
            LOGGER.exception("Pilot inference failed")
            return "", "Prediction unavailable. Ask the project team to inspect logs."
        probability = f"{result.probability_at_risk:.1%}"
        note = (
            f"{result.decision}. Pilot version {result.version}; "
            f"threshold {result.threshold:.0%}. "
            "Academic demonstration only; not a student diagnosis "
            "or automated decision."
        )
        return probability, note


def available_versions(root):
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and not p.is_symlink() and _VERSION.fullmatch(p.name)
    )


def _categories_from_fitted_pipeline(model):
    if not isinstance(model, Pipeline):
        raise ModelStartupError("The Q3 pilot must be a fitted scikit-learn Pipeline")
    if list(getattr(model, "feature_names_in_", [])) != list(FEATURES):
        raise ModelStartupError("Model feature order differs from Q2 approved features")
    try:
        encoder = model.named_steps["preprocess"].named_transformers_[
            "categorical"
        ]
        arrays = encoder.categories_
    except (AttributeError, KeyError, TypeError) as exc:
        raise ModelStartupError("Pilot categorical encoder was not fitted") from exc
    if len(arrays) != len(FEATURES):
        raise ModelStartupError("Pilot encoder feature count differs from Q2")
    categories = {}
    for name, choices in zip(FEATURES, arrays, strict=True):
        allowed = tuple(sorted(str(x) for x in choices))
        if not allowed or any(not x for x in allowed):
            raise ModelStartupError(f"Invalid pilot categories for {name}")
        categories[name] = allowed
    return categories


def load_pilot(root: str | Path = "registry", version: str = "v0001") -> PilotService:
    """Check version, metadata and checksum before loading a trusted local joblib.

    SECURITY: A valid checksum alone cannot prove that a repo is trustworthy.
    The owner must control both registry metadata and joblib artifact.
    """
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ModelStartupError(
            "Invalid model version: expected v followed by 4 digits"
        )
    root = Path(root)
    folder = root / version
    if not folder.is_dir():
        names = available_versions(root)
        raise ModelStartupError(
            f"Model version {version} not found. "
            f"Available: {', '.join(names) if names else 'none'}"
        )
    required_paths = [
        folder,
        folder / "metadata.json",
        folder / "model.joblib",
    ]
    if any(p.is_symlink() for p in required_paths):
        raise ModelStartupError("Registry symlinks are not permitted")
    if not all(p.is_file() for p in required_paths[1:]):
        raise ModelStartupError(f"Model version {version} is missing files")
    try:
        # verify_version reads only JSON and model bytes; it does not unpickle.
        metadata = verify_version(root, version)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        raise ModelStartupError(f"Pilot integrity verification failed: {exc}") from exc
    if (
        metadata.get("status") != "pilot-validation-only"
        or metadata.get("candidate") != "logistic_regression"
        or metadata.get("approved_features") != list(FEATURES)
        or metadata.get("target") != "correct"
        or metadata.get("risk_label") != 0
        or metadata.get("test_evaluated") is not False
    ):
        raise ModelStartupError("Pilot metadata does not match the Q3 contract")
    threshold = metadata.get("risk_threshold")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, int | float)
        or not math.isfinite(threshold)
        or not 0 < threshold < 1
    ):
        raise ModelStartupError("Pilot risk threshold is invalid")
    try:
        # NEVER call joblib.load on downloaded/untrusted model files.
        model = joblib.load(folder / "model.joblib")
    except Exception as exc:
        raise ModelStartupError("Trusted pilot model could not be loaded") from exc
    categories = _categories_from_fitted_pipeline(model)
    if set(np.asarray(getattr(model, "classes_", [])).tolist()) != {0, 1}:
        raise ModelStartupError("Pilot must use binary labels 0 and 1")
    return PilotService(model, version, float(threshold), categories)
