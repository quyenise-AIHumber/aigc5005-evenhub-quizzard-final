"""Q4 privacy, input contract, loader, UI and pilot smoke tests.

Everything uses generated toy learners and temporary immutable registries.
These tests never read, inspect, or score held-out ASSISTments test labels.
"""

import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from quizzard.data_pipeline import (
    FEATURES,
    SplitSettings,
    prepare_features,
    split_by_student,
    train_fingerprint,
)
from quizzard.q3_model import ModelSettings, train_validate
from quizzard.q3_registry import save_pilot_version, sha256_model
from quizzard.q4_app import build_app, main
from quizzard.q4_serving import (
    ModelStartupError,
    UserInputError,
    available_versions,
    load_pilot,
)
from quizzard.q4_smoke import generate_report


@pytest.fixture(scope="module")
def pilot_registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("q4_pilot_registry") / "registry"
    raw_rows = []
    for student in range(36):
        for question in range(12):
            raw_rows.append(
                {
                    "user_id": student + 10_000,
                    "order_id": student * 12 + question + 1,
                    "problem_id": question + 1000,
                    "correct": int((student + question) % 3 != 0),
                    "original": 1,
                    "skill_name": "Fractions" if question % 2 else "Geometry",
                    "answer_type": ("multiple_choice" if question % 2 else "algebra"),
                    "tutor_mode": "tutor" if student % 2 else "test",
                    "hint_count": 1000 + student,
                    "answer_text": "not for model input",
                }
            )
    frame, _ = prepare_features(pd.DataFrame(raw_rows), min_rows=1)
    parts = split_by_student(frame, SplitSettings(min_eligible_rows=1))
    settings = ModelSettings()
    models, results = train_validate(parts, SplitSettings(), settings)
    logistic = next(r for r in results if r["candidate"] == "logistic_regression")
    save_pilot_version(
        root,
        "v0001",
        models["logistic_regression"],
        logistic,
        {
            "source_sha256": "synthetic-only",
            "train_fingerprint": train_fingerprint(parts["train"]),
            "split_settings": {"seed": 42},
            "git_sha": "synthetic-git",
        },
        settings,
    )
    return root


@pytest.fixture
def local_registry(tmp_path, pilot_registry):
    local = tmp_path / "registry"
    shutil.copytree(pilot_registry, local)
    return local


@pytest.fixture
def service(local_registry):
    return load_pilot(local_registry, "v0001")


def example_inputs(service):
    return {name: service.categories[name][0] for name in FEATURES}


def test_service_loads_verified_validation_only_pilot(service):
    assert service.version == "v0001"
    assert service.threshold == 0.5
    assert isinstance(service.model, Pipeline)
    assert tuple(service.categories) == FEATURES


def test_training_categories_are_only_approved_features(service):
    assert list(service.categories) == list(FEATURES)
    assert "user_id" not in service.categories
    assert "correct" not in service.categories
    assert "attempt_count" not in service.categories
    assert "hint_count" not in service.categories
    assert "answer_text" not in service.categories


def test_validate_preserves_order_and_lowercases(service):
    inputs = example_inputs(service)
    frame = service.validate(
        f" {inputs['skill'].upper()} ",
        f" {inputs['answer_type'].upper()} ",
        f" {inputs['tutor_mode'].upper()} ",
    )
    assert list(frame.columns) == list(FEATURES)
    assert frame.shape == (1, 3)
    assert frame.iloc[0].to_dict() == inputs


@pytest.mark.parametrize("missing", [None, "", "  ", 42, False])
def test_skill_missing_or_wrong_type_rejected(service, missing):
    inputs = example_inputs(service)
    with pytest.raises(UserInputError, match="skill is required"):
        service.validate(missing, inputs["answer_type"], inputs["tutor_mode"])


@pytest.mark.parametrize("name", list(FEATURES))
def test_unknown_category_is_rejected(service, name):
    inputs = example_inputs(service)
    inputs[name] = "unseen-category-never-in-training"
    with pytest.raises(UserInputError, match=name):
        service.validate(**inputs)


def test_oversized_input_rejected(service):
    inputs = example_inputs(service)
    inputs["skill"] = "x" * 257
    with pytest.raises(UserInputError, match="too long"):
        service.validate(**inputs)


def test_pilot_probability_is_for_class_zero(service):
    inputs = example_inputs(service)
    prediction = service.predict(**inputs)
    frame = service.validate(**inputs)
    index = int(np.flatnonzero(service.model.classes_ == 0)[0])
    expected = float(service.model.predict_proba(frame)[0, index])
    assert prediction.probability_at_risk == pytest.approx(expected)
    assert 0 <= prediction.probability_at_risk <= 1
    assert prediction.version == "v0001"


def test_threshold_changes_decision_consistently(service):
    for threshold in (0.0000001, 0.9999999):
        changed = replace(service, threshold=threshold)
        result = changed.predict(**example_inputs(service))
        expected = (
            "Optional teacher review"
            if result.probability_at_risk >= threshold
            else "No additional-practice flag"
        )
        assert result.decision.startswith(expected)


def test_safe_predict_valid_result_never_claims_diagnosis(service):
    probability, message = service.safe_predict(**example_inputs(service))
    assert probability.endswith("%")
    assert "Academic demonstration" in message
    assert "not a student diagnosis" in message


def test_safe_predict_invalid_returns_readable_message(service):
    inputs = example_inputs(service)
    probability, message = service.safe_predict(
        None, inputs["answer_type"], inputs["tutor_mode"]
    )
    assert probability == ""
    assert message == "Input error: skill is required"


def test_safe_predict_unexpected_error_does_not_leak_traceback(service):
    class BrokenModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, _features):
            raise RuntimeError("internal sensitive stack trace")

    broken = replace(service, model=BrokenModel())
    probability, message = broken.safe_predict(**example_inputs(service))
    assert probability == ""
    assert "Prediction unavailable" in message
    assert "internal sensitive" not in message


def test_missing_version_lists_available(local_registry):
    with pytest.raises(ModelStartupError, match="Available: v0001"):
        load_pilot(local_registry, "v9999")


@pytest.mark.parametrize("bad", ["../../evil", "v1", "v0001/../v0001", "latest", ""])
def test_version_string_is_not_a_path(local_registry, bad):
    with pytest.raises(ModelStartupError, match="Invalid model version"):
        load_pilot(local_registry, bad)


def test_empty_registry_has_friendly_error(tmp_path):
    assert available_versions(tmp_path / "missing") == []
    with pytest.raises(ModelStartupError, match="Available: none"):
        load_pilot(tmp_path / "missing")


def test_model_tamper_is_refused_before_deserializing(local_registry, monkeypatch):
    import quizzard.q4_serving as serving

    path = local_registry / "v0001" / "model.joblib"
    with path.open("ab") as stream:
        stream.write(b"tampered-after-release")
    called = []
    monkeypatch.setattr(serving.joblib, "load", lambda path: called.append(path))
    with pytest.raises(ModelStartupError, match="integrity verification failed"):
        load_pilot(local_registry)
    assert called == []


def test_invalid_metadata_rejected_before_deserializing(local_registry, monkeypatch):
    import quizzard.q4_serving as serving

    path = local_registry / "v0001" / "metadata.json"
    payload = json.loads(path.read_text())
    payload["risk_label"] = 1
    path.write_text(json.dumps(payload))
    called = []
    monkeypatch.setattr(serving.joblib, "load", lambda path: called.append(path))
    with pytest.raises(ModelStartupError, match="metadata does not match"):
        load_pilot(local_registry)
    assert called == []


def test_invalid_threshold_rejected_before_deserializing(local_registry):
    path = local_registry / "v0001" / "metadata.json"
    payload = json.loads(path.read_text())
    payload["risk_threshold"] = 10
    path.write_text(json.dumps(payload))
    with pytest.raises(ModelStartupError, match="risk threshold"):
        load_pilot(local_registry)


def test_missing_model_file_has_clear_startup_error(local_registry):
    (local_registry / "v0001" / "model.joblib").unlink()
    with pytest.raises(ModelStartupError, match="missing files"):
        load_pilot(local_registry)


def test_model_feature_order_checked(local_registry):
    import joblib

    path = local_registry / "v0001" / "model.joblib"
    model = joblib.load(path)
    model.named_steps["preprocess"].feature_names_in_ = np.array(
        ["tutor_mode", "skill", "answer_type"]
    )
    joblib.dump(model, path)
    meta_path = local_registry / "v0001" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["model_sha256"] = sha256_model(path)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ModelStartupError, match="feature order differs"):
        load_pilot(local_registry)


def test_gradio_blocks_build_without_live_server(service):
    import gradio as gr

    demo = build_app(service)
    assert isinstance(demo, gr.Blocks)
    components = str(demo.get_config_file())
    assert "Mathematics skill" in components
    assert "Estimated probability" in components
    assert "not an assessment of ability" in components


def test_missing_version_main_returns_one_and_no_traceback(local_registry, capsys):
    result = main(
        {
            "QUIZZARD_MODEL_ROOT": str(local_registry),
            "QUIZZARD_MODEL_VERSION": "v9999",
        }
    )
    captured = capsys.readouterr()
    assert result == 1
    assert "STARTUP ERROR" in captured.err
    assert "Traceback" not in captured.err
    assert "Available: v0001" in captured.err


@pytest.mark.parametrize("port", ["0", "65536", "abc"])
def test_unacceptable_port_rejected_without_launch(local_registry, capsys, port):
    result = main(
        {
            "QUIZZARD_MODEL_ROOT": str(local_registry),
            "QUIZZARD_MODEL_VERSION": "v0001",
            "QUIZZARD_PORT": port,
        }
    )
    assert result == 1
    assert "STARTUP ERROR" in capsys.readouterr().err


def test_q4_smoke_uses_no_heldout_test_data(local_registry):
    report = generate_report(local_registry, "v0001")
    assert report["held_out_test_evaluated"] is False
    assert report["live_gradio_start_verified"] is False
    assert report["student_rows_saved"] is False
    assert report["features"] == list(FEATURES)
    assert report["invalid_input_message"].startswith("Input error:")
    assert report["missing_version_message"].startswith("STARTUP ERROR:")
    text = json.dumps(report)
    assert "user_id" not in text
    assert "answer_text" not in text


def test_successful_main_disables_public_share(local_registry, monkeypatch):
    import quizzard.q4_app as app_module

    class FakeDemo:
        def launch(self, **kwargs):
            assert kwargs["share"] is False
            assert kwargs["server_port"] == 7862
            assert kwargs["show_error"] is False

    monkeypatch.setattr(app_module, "build_app", lambda service: FakeDemo())
    assert (
        main(
            {
                "QUIZZARD_MODEL_ROOT": str(local_registry),
                "QUIZZARD_MODEL_VERSION": "v0001",
                "QUIZZARD_PORT": "7862",
            }
        )
        == 0
    )


def test_busy_port_returns_readable_message(local_registry, monkeypatch, capsys):
    import quizzard.q4_app as app_module

    class FakeDemo:
        def launch(self, **_kwargs):
            raise OSError("Port is in use")

    monkeypatch.setattr(app_module, "build_app", lambda service: FakeDemo())
    result = main(
        {
            "QUIZZARD_MODEL_ROOT": str(local_registry),
            "QUIZZARD_MODEL_VERSION": "v0001",
        }
    )
    assert result == 1
    captured = capsys.readouterr()
    assert "STARTUP ERROR" in captured.err
    assert "Port is in use" in captured.err
    assert "Traceback" not in captured.err
