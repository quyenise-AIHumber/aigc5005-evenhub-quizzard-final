"""Quyen candidate execution tests; Tam retains model-design attribution."""

import numpy as np
import pandas as pd
import pytest

from quizzard.data_pipeline import FEATURES
from quizzard.q3_model import ModelSettings
from quizzard.quyen_finalize import (
    freeze_decision,
    model_card,
    save_candidate,
    verify_saved_candidate,
)
from quizzard.tam_models import CompareSettings, build_tam_candidates


def frozen_report(compare):
    settings = dict(compare.__dict__)
    settings["seeds"] = list(settings["seeds"])
    return {
        "selection": {
            "selected": "pytorch_mlp",
            "metric": "pr_auc_risk",
            "tie_margin": 0.002,
            "test_used": False,
        },
        "test_evaluated": False,
        "features": list(FEATURES),
        "compare_settings": settings,
    }


@pytest.mark.parametrize("flag", ["test_used", "test_evaluated"])
def test_rejects_test_usage(flag):
    c = CompareSettings()
    report = frozen_report(c)
    if flag == "test_used":
        report["selection"][flag] = True
    else:
        report[flag] = True
    with pytest.raises(ValueError, match="Test data"):
        freeze_decision(
            report, c, {"model_seed": 11, "training_partition": "train_only"}
        )


def test_requires_declared_seed():
    c = CompareSettings()
    with pytest.raises(ValueError, match="first seed"):
        freeze_decision(
            frozen_report(c), c, {"model_seed": 55, "training_partition": "train_only"}
        )


def test_freeze_accepts_frozen_settings():
    c = CompareSettings()
    assert (
        freeze_decision(
            frozen_report(c),
            c,
            {"model_seed": 11, "training_partition": "train_only"},
        )
        == 11
    )


def test_round_trip_and_integrity(tmp_path):
    pytest.importorskip("torch")
    c = CompareSettings(nn_epochs=1, nn_batch_size=4, nn_hidden_units=4)
    model = build_tam_candidates(ModelSettings(), c, seed=11)["pytorch_mlp"]
    x = pd.DataFrame(
        {
            "skill": ["fractions", "algebra"] * 6,
            "answer_type": ["numeric", "expression", "numeric"] * 4,
            "tutor_mode": ["tutor", "test", "tutor", "tutor"] * 3,
        }
    )
    y = np.asarray([0, 1] * 6)
    model.fit(x, y)
    destination = tmp_path / "candidate"
    meta = {
        "status": "candidate-validation-only",
        "test_evaluated": False,
        "approved_features": list(FEATURES),
        "class_order": [0, 1],
        "model_seed": 11,
        "validation_pr_auc_risk": 0.45,
        "reference_seed_pr_auc_risk": 0.45,
        "selection_mean_pr_auc_risk": 0.45,
    }
    save_candidate(destination, model, meta, x.iloc[:3])
    restored, metadata = verify_saved_candidate(destination)
    np.testing.assert_array_equal(
        restored.predict_proba(x.iloc[:3]), model.predict_proba(x.iloc[:3])
    )
    assert metadata["test_evaluated"] is False
    with pytest.raises(FileExistsError, match="do not overwrite"):
        save_candidate(destination, model, meta, x.iloc[:3])
    with (destination / "model.joblib").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        verify_saved_candidate(destination)


def test_model_card_preserves_ownership():
    meta = {
        "model_seed": 11,
        "validation_pr_auc_risk": 0.45,
        "reference_seed_pr_auc_risk": 0.45,
        "selection_mean_pr_auc_risk": 0.46,
    }
    text = model_card(meta)
    assert "Quyen execution" in text
    assert "Tam" in text
    assert "held-out test NOT evaluated" in text
