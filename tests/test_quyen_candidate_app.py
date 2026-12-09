"""Synthetic-only candidate UI contract tests; never inspect ASSISTments test rows."""

import numpy as np
import pandas as pd
import pytest

from quizzard.data_pipeline import FEATURES
from quizzard.q3_model import ModelSettings
from quizzard.quyen_candidate_app import build_app, main
from quizzard.quyen_candidate_serving import load_candidate
from quizzard.quyen_finalize import save_candidate
from quizzard.q4_serving import ModelStartupError
from quizzard.tam_models import CompareSettings, build_tam_candidates


@pytest.fixture(scope="module")
def trusted_candidate(tmp_path_factory):
    pytest.importorskip("torch")
    x = pd.DataFrame(
        {
            "skill": ["fractions", "geometry"] * 16,
            "answer_type": ["numeric", "expression"] * 16,
            "tutor_mode": ["tutor", "test"] * 16,
        }
    )
    y = np.array([0, 1] * 16)
    options = CompareSettings(nn_epochs=1, nn_hidden_units=4, nn_batch_size=8)
    model = build_tam_candidates(ModelSettings(), options, 11)["pytorch_mlp"]
    model.fit(x, y)
    folder = tmp_path_factory.mktemp("candidate_model") / "model"
    meta = {
        "status": "candidate-validation-only",
        "candidate": "pytorch_mlp",
        "training_partition": "train_only",
        "risk_label": 0,
        "target": "correct",
        "model_seed": 11,
        "risk_threshold": 0.5,
        "test_evaluated": False,
        "approved_features": list(FEATURES),
        "class_order": [0, 1],
        "validation_pr_auc_risk": 0.4,
        "reference_seed_pr_auc_risk": 0.4,
        "selection_mean_pr_auc_risk": 0.4,
    }
    save_candidate(folder, model, meta, x.iloc[:3])
    return folder


def sample(service):
    return {field: service.categories[field][0] for field in FEATURES}


def test_load_and_probability(trusted_candidate):
    service = load_candidate(trusted_candidate)
    inputs = sample(service)
    frame = service.validate(**inputs)
    assert list(frame.columns) == list(FEATURES)
    expected = float(service.model.predict_proba(frame)[0, 0])
    assert service.predict(**inputs) == pytest.approx(expected)
    assert 0 <= expected <= 1


@pytest.mark.parametrize("missing", [None, "", "  ", False, 3])
def test_missing_skill_rejected(trusted_candidate, missing):
    service = load_candidate(trusted_candidate)
    ex = sample(service)
    probability, message = service.safe_predict(
        missing, ex["answer_type"], ex["tutor_mode"]
    )
    assert probability == ""
    assert message == "Input error: skill is required"


@pytest.mark.parametrize("field", list(FEATURES))
def test_unknown_category_rejected(trusted_candidate, field):
    service = load_candidate(trusted_candidate)
    ex = sample(service)
    ex[field] = "impossible-category-from-unseen-students"
    probability, message = service.safe_predict(**ex)
    assert probability == ""
    assert field in message


def test_valid_output_disclaims_diagnosis(trusted_candidate):
    service = load_candidate(trusted_candidate)
    probability, message = service.safe_predict(**sample(service))
    assert probability.endswith("%")
    assert "not a student diagnosis" in message
    assert "TEST has not been evaluated" in message


def test_missing_candidate_has_friendly_error(tmp_path):
    with pytest.raises(ModelStartupError, match="not found"):
        load_candidate(tmp_path / "missing")


def test_mismatched_metadata_hash_refused(trusted_candidate, tmp_path):
    import shutil

    folder = tmp_path / "copied_model"
    shutil.copytree(trusted_candidate, folder)
    with (folder / "model.joblib").open("ab") as stream:
        stream.write(b"tamper")
    with pytest.raises(ModelStartupError, match="checksum"):
        load_candidate(folder)


def test_candidate_gradio_builds(trusted_candidate):
    app = build_app(load_candidate(trusted_candidate))
    assert app is not None
    assert hasattr(app, "launch")


def test_app_main_refuses_missing_artifact(tmp_path, capsys):
    status = main(
        {
            "QUIZZARD_CANDIDATE_PATH": str(tmp_path / "not-found"),
            "QUIZZARD_PORT": "7861",
        }
    )
    assert status == 1
    assert "STARTUP ERROR" in capsys.readouterr().err


def test_app_main_refuses_public_network(trusted_candidate, capsys):
    status = main(
        {
            "QUIZZARD_CANDIDATE_PATH": str(trusted_candidate),
            "QUIZZARD_HOST": "0.0.0.0",
        }
    )
    assert status == 1
    assert "local host" in capsys.readouterr().err
