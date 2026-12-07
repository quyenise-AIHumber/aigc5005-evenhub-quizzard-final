"""Q3: train-only preprocessing, simple baselines, and held-out validation.

For this study, label 0 = incorrect first attempt / help requested.
The held-out TEST partition must not be evaluated in this module.
"""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import FEATURES, build_preprocessor, features_and_label


@dataclass(frozen=True)
class ModelSettings:
    c: float = 1.0
    max_iter: int = 500
    solver: str = "liblinear"
    class_weight: str = "balanced"
    risk_threshold: float = 0.50

    def __post_init__(self) -> None:
        if (
            isinstance(self.c, bool)
            or not isinstance(self.c, (int, float))
            or not math.isfinite(self.c)
            or self.c <= 0
        ):
            raise ValueError("c must be a positive number")
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError("max_iter must be a positive integer")
        if self.solver not in {"liblinear", "lbfgs"}:
            raise ValueError("solver must be liblinear or lbfgs")
        if self.class_weight not in {"balanced", "none"}:
            raise ValueError("class_weight must be balanced or none")
        if (
            isinstance(self.risk_threshold, bool)
            or not isinstance(self.risk_threshold, (int, float))
            or not math.isfinite(self.risk_threshold)
            or not (0 < self.risk_threshold < 1)
        ):
            raise ValueError("risk_threshold must be between 0 and 1")


def load_model_settings(path="configs/model.toml", environ=None):
    """Settings precedence: Python defaults < TOML < QUIZZARD_* overrides."""
    values = asdict(ModelSettings())
    payload = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    extra = set(payload) - set(values)
    if extra:
        raise ValueError(f"Unknown model setting(s): {sorted(extra)}")
    values.update(payload)
    env = os.environ if environ is None else environ
    conversions = {
        "QUIZZARD_MODEL_C": ("c", float),
        "QUIZZARD_MODEL_MAX_ITER": ("max_iter", int),
        "QUIZZARD_RISK_THRESHOLD": ("risk_threshold", float),
    }
    for key, (target, converter) in conversions.items():
        if key in env:
            values[target] = converter(env[key])
    return ModelSettings(**values)


def build_candidates(settings: ModelSettings, seed: int):
    """Create UNFITTED models. Pipeline fits encoder on training data only."""
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        C=settings.c,
                        max_iter=settings.max_iter,
                        solver=settings.solver,
                        class_weight=(
                            settings.class_weight
                            if settings.class_weight != "none"
                            else None
                        ),
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def predict_risk(model, features, threshold=0.50):
    """Probability and classification for label 0 (incorrect/help)."""
    classes = np.asarray(model.classes_)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError("A binary model with classes 0 and 1 is required")
    class_0_index = int(np.flatnonzero(classes == 0)[0])
    prob_at_risk = model.predict_proba(features)[:, class_0_index]
    predictions = np.where(prob_at_risk >= threshold, 0, 1).astype("int8")
    return predictions, prob_at_risk


def validation_metrics(truth, prediction):
    """Business-relevant metrics, with label 0 treated as the risk event."""
    actual = np.asarray(truth, dtype=int)
    predicted = np.asarray(prediction, dtype=int)
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Valid nonempty matched arrays required")
    if not set(actual.tolist()).issubset({0, 1}):
        raise ValueError("truth must contain only 0 and 1")
    if not set(predicted.tolist()).issubset({0, 1}):
        raise ValueError("prediction must contain only 0 and 1")
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision_at_risk": float(
            precision_score(actual, predicted, pos_label=0, zero_division=0)
        ),
        "recall_at_risk": float(
            recall_score(actual, predicted, pos_label=0, zero_division=0)
        ),
        "f2_at_risk": float(
            fbeta_score(actual, predicted, beta=2, pos_label=0, zero_division=0)
        ),
        "true_risk_alerts": int(((actual == 0) & (predicted == 0)).sum()),
        "missed_risks": int(((actual == 0) & (predicted == 1)).sum()),
        "false_alarms": int(((actual == 1) & (predicted == 0)).sum()),
        "correct_no_alerts": int(((actual == 1) & (predicted == 1)).sum()),
        "validation_rows": int(len(actual)),
    }


def train_validate(parts, split_settings, model_settings):
    """Fit models on train only, compare on validation only. NEVER use test."""
    train_x, train_y = features_and_label(parts["train"])
    val_x, val_y = features_and_label(parts["validation"])
    if tuple(train_x.columns) != FEATURES or tuple(val_x.columns) != FEATURES:
        raise AssertionError("Only the Q2 approved feature list is permitted")
    if set(train_y.unique()) != {0, 1} or set(val_y.unique()) != {0, 1}:
        raise ValueError("Train and validation must each contain classes 0 and 1")

    fitted_models = {}
    rows = []
    for name, model in build_candidates(model_settings, split_settings.seed).items():
        model.fit(train_x, train_y)  # Encoder fitted HERE on TRAIN only.
        predicted, _ = predict_risk(model, val_x, model_settings.risk_threshold)
        fitted_models[name] = model
        rows.append({"candidate": name, **validation_metrics(val_y, predicted)})
    return fitted_models, rows
