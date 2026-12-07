"""Model definitions and comparison settings for Tam's extension.

Every candidate is an UNFITTED scikit-learn-compatible estimator whose
preprocessing lives inside the pipeline, so the encoder only ever sees the
training partition. Class order is always [0, 1]; class 0 is the risk event.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import build_preprocessor
from quizzard.q3_model import ModelSettings, build_candidates

BASELINES = ("majority_class", "alert_all")
SIMPLICITY_ORDER = ("logistic_regression", "random_forest", "pytorch_mlp")


@dataclass(frozen=True)
class CompareSettings:
    """Validated, immutable settings for Tam's comparison."""

    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    rf_n_estimators: int = 200
    rf_min_samples_leaf: int = 50
    rf_max_depth: int = 12
    rf_class_weight: str = "balanced_subsample"
    nn_hidden_units: int = 32
    nn_dropout: float = 0.10
    nn_epochs: int = 6
    nn_batch_size: int = 1024
    nn_learning_rate: float = 0.001
    nn_weight_decay: float = 0.00001
    alert_budget: float = 0.20
    segment_min_rows: int = 200
    segment_min_learners: int = 30
    segment_report_top_n: int = 12
    selection_metric: str = "pr_auc_risk"
    selection_tie_margin: float = 0.002

    def __post_init__(self) -> None:
        if len(self.seeds) < 3 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds needs at least three distinct values")
        for seed in self.seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("seeds must be nonnegative integers")
        for name in (
            "rf_n_estimators",
            "rf_min_samples_leaf",
            "rf_max_depth",
            "nn_hidden_units",
            "nn_epochs",
            "nn_batch_size",
            "segment_min_rows",
            "segment_min_learners",
            "segment_report_top_n",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.rf_class_weight not in {"balanced", "balanced_subsample", "none"}:
            raise ValueError(
                "rf_class_weight must be balanced, balanced_subsample or none"
            )
        for name in ("nn_learning_rate", "nn_weight_decay", "selection_tie_margin"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.nn_learning_rate <= 0:
            raise ValueError("nn_learning_rate must be positive")
        if not 0 <= self.nn_dropout < 1:
            raise ValueError("nn_dropout must be in [0, 1)")
        if not 0 < self.alert_budget < 1:
            raise ValueError("alert_budget must be between 0 and 1")
        if self.selection_metric not in {"pr_auc_risk", "roc_auc_risk"}:
            raise ValueError("selection_metric must be pr_auc_risk or roc_auc_risk")


def load_compare_settings(path="configs/compare.toml"):
    """Defaults < TOML. Unknown keys are rejected so typos cannot go unnoticed."""

    values = asdict(CompareSettings())
    payload = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(payload) - set(values)
    if unknown:
        raise ValueError(f"Unknown comparison settings: {sorted(unknown)}")
    values.update(payload)
    values["seeds"] = tuple(values["seeds"])
    return CompareSettings(**values)


def _prepare_feature_source(features):
    """Return either a CSR matrix or a float32 NumPy array."""

    if hasattr(features, "tocsr"):
        return features.tocsr()
    return np.asarray(features, dtype=np.float32)


def _slice_dense_float32(source, rows) -> np.ndarray:
    """Slice rows from a CSR matrix or dense array as a float32 NumPy array."""

    if hasattr(source, "toarray"):
        return source[rows].toarray().astype("float32", copy=False)
    return np.asarray(source[rows], dtype="float32")


class AlertAll(BaseEstimator, ClassifierMixin):
    """Sanity baseline: flag every response as at risk (always predicts 0)."""

    def fit(self, features, labels):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        return np.tile([1.0, 0.0], (features.shape[0], 1))

    def predict(self, features):
        return np.zeros(features.shape[0], dtype=int)


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Small PyTorch network trained on sparse one-hot or dense array input (CPU only).

    The network learns P(class 0 = risk). `predict_proba` returns columns in the
    scikit-learn order [P(0), P(1)] so `predict_risk` works unchanged.
    """

    def __init__(
        self,
        hidden_units=32,
        dropout=0.10,
        epochs=6,
        batch_size=1024,
        learning_rate=0.001,
        weight_decay=0.00001,
        seed=0,
    ):
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.seed = seed

    @staticmethod
    def _torch():
        try:
            import torch
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError(
                "PyTorch is required for pytorch_mlp: pip install torch "
                "(CPU build is enough)."
            ) from error
        return torch

    def fit(self, features, labels):
        torch = self._torch()
        labels = np.asarray(labels, dtype=int)
        if set(labels.tolist()) != {0, 1}:
            raise ValueError("Training labels must contain both classes 0 and 1")
        torch.manual_seed(self.seed)
        source = _prepare_feature_source(features)
        n_rows, n_inputs = source.shape
        risk = (labels == 0).astype("float32")
        # Same idea as class_weight="balanced": up-weight the rarer risk class.
        pos_weight = float((1 - risk.mean()) / risk.mean())
        self.model_ = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, self.hidden_units),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden_units, 1),
        )
        loss_fn = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], dtype=torch.float32)
        )
        optimiser = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        generator = torch.Generator().manual_seed(self.seed)
        self.model_.train()
        for _ in range(self.epochs):
            order = torch.randperm(n_rows, generator=generator).numpy()
            for start in range(0, n_rows, self.batch_size):
                batch = order[start : start + self.batch_size]
                x = torch.from_numpy(_slice_dense_float32(source, batch))
                y = torch.from_numpy(risk[batch]).unsqueeze(1)
                optimiser.zero_grad()
                loss_fn(self.model_(x), y).backward()
                optimiser.step()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features):
        torch = self._torch()
        if not hasattr(self, "model_"):
            raise ValueError("Model is not fitted")
        source = _prepare_feature_source(features)
        self.model_.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, source.shape[0], 8192):
                x = torch.from_numpy(
                    _slice_dense_float32(source, slice(start, start + 8192))
                )
                chunks.append(torch.sigmoid(self.model_(x)).squeeze(1).numpy())
        p_risk = np.concatenate(chunks).astype("float64")
        return np.column_stack([p_risk, 1.0 - p_risk])

    def predict(self, features):
        return (self.predict_proba(features)[:, 0] < 0.5).astype(int)


def build_tam_candidates(
    model_settings: ModelSettings, compare, seed, include_mlp=True
):
    """Unfitted candidates for ONE model seed.

    Logistic Regression comes straight from Q3 so the reproduction check and the
    comparison share the same definition.
    """

    q3 = build_candidates(model_settings, seed=42)  # LR seed fixed as in Q3
    candidates = {
        "majority_class": q3["majority_class"],
        "alert_all": AlertAll(),
        "logistic_regression": q3["logistic_regression"],
        "random_forest": Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=compare.rf_n_estimators,
                        min_samples_leaf=compare.rf_min_samples_leaf,
                        max_depth=compare.rf_max_depth,
                        class_weight=(
                            None
                            if compare.rf_class_weight == "none"
                            else compare.rf_class_weight
                        ),
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }
    if include_mlp:
        candidates["pytorch_mlp"] = Pipeline(
            [
                ("preprocess", build_preprocessor()),
                (
                    "classifier",
                    TorchMLPClassifier(
                        hidden_units=compare.nn_hidden_units,
                        dropout=compare.nn_dropout,
                        epochs=compare.nn_epochs,
                        batch_size=compare.nn_batch_size,
                        learning_rate=compare.nn_learning_rate,
                        weight_decay=compare.nn_weight_decay,
                        seed=seed,
                    ),
                ),
            ]
        )
    return candidates


__all__ = [
    "BASELINES",
    "SIMPLICITY_ORDER",
    "AlertAll",
    "CompareSettings",
    "TorchMLPClassifier",
    "build_tam_candidates",
    "load_compare_settings",
]