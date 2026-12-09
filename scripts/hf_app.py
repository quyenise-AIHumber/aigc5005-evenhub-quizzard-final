"""Hugging Face Gradio app; use only on explicitly approved released model."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import FEATURES
from quizzard.q4_serving import _categories_from_fitted_pipeline
from quizzard.tam_models import TorchMLPClassifier  # noqa: F401 - required for trusted pickle

LOG = logging.getLogger(__name__)
MODEL_ROOT = Path("registry/v0002")


def load_model():
    meta = json.loads((MODEL_ROOT / "metadata.json").read_text(encoding="utf-8"))
    if (
        meta.get("status") != "released"
        or meta.get("version") != "v0002"
        or meta.get("test_evaluated") is not True
    ):
        raise ValueError("Only the released, evaluated model can be deployed")
    if meta.get("approved_features") != list(FEATURES) or meta.get("class_order") != [
        0,
        1,
    ]:
        raise ValueError("Unexpected model input/class contract")
    saved = MODEL_ROOT / "model.joblib"
    if hashlib.sha256(saved.read_bytes()).hexdigest() != meta.get("model_sha256"):
        raise ValueError("Model integrity check failed")
    # Trusted repository owner ONLY. Hash is not proof of origin or safety.
    model = joblib.load(saved)
    if not isinstance(model, Pipeline) or not isinstance(
        model.named_steps.get("classifier"), TorchMLPClassifier
    ):
        raise ValueError("Unexpected saved model type")
    if list(getattr(model, "feature_names_in_", [])) != list(FEATURES):
        raise ValueError("Unexpected fitted feature order")
    cats = _categories_from_fitted_pipeline(model)
    return model, meta, cats


MODEL, METADATA, CATEGORIES = load_model()


def predict(skill, answer_type, tutor_mode):
    try:
        values = {}
        for feature, value in zip(
            FEATURES, (skill, answer_type, tutor_mode), strict=True
        ):
            if not isinstance(value, str) or not value.strip():
                return "", f"Input error: {feature} is required"
            cleaned = value.strip().lower()
            if len(cleaned) > 256 or cleaned not in CATEGORIES[feature]:
                return "", f"Input error: {feature} must be a supported option"
            values[feature] = cleaned
        frame = pd.DataFrame([values], columns=list(FEATURES))
        p = np.asarray(MODEL.predict_proba(frame))
        if p.shape != (1, 2) or not np.isfinite(p).all():
            raise ValueError("Invalid prediction")
        risk = float(p[0, 0])
        if not 0 <= risk <= 1:
            raise ValueError("Invalid risk probability")
        threshold = float(METADATA["risk_threshold"])
        flag = (
            "Optional teacher review may help"
            if risk >= threshold
            else "No review flag at this threshold"
        )
        return (
            f"{risk:.1%}",
            f"{flag}. Academic demonstration, not student diagnosis. Model v0002.",
        )
    except Exception:
        LOG.exception("Inference error")
        return "", "Prediction unavailable. Please contact the project team."


with gr.Blocks(title="EvenHub Quizzard | Academic Feasibility") as demo:
    gr.Markdown("# EvenHub Quizzard — First-Attempt Response Risk")
    gr.Markdown(
        "**Academic feasibility prototype**. Three exercise-context inputs only; no student identity or personal history. Predictions are not educational diagnoses."
    )
    with gr.Row():
        fields = [
            gr.Dropdown(
                choices=list(CATEGORIES[f]),
                label=label,
                value=None,
                allow_custom_value=False,
            )
            for f, label in zip(
                FEATURES, ("Math skill", "Answer format", "Session mode"), strict=True
            )
        ]
    run = gr.Button("Estimate incorrect/help response probability")
    probability = gr.Textbox(label="Estimated probability", interactive=False)
    note = gr.Textbox(label="Decision-support note", interactive=False)
    run.click(fn=predict, inputs=fields, outputs=[probability, note])
    gr.Markdown(
        "Source: ASSISTments academic historical data. Model limitations and data-use terms should be reviewed before any commercial application."
    )

if __name__ == "__main__":
    demo.launch()
