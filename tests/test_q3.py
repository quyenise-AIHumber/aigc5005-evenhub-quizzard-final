"""Q3 safety, metrics, reproducibility and version tests using synthetic learners."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from quizzard.data_pipeline import (
    FEATURES,
    SplitSettings,
    prepare_features,
    split_by_student,
    train_fingerprint,
)
from quizzard.q3 import run_q3, verify_lineage
from quizzard.q3_model import (
    ModelSettings,
    build_candidates,
    load_model_settings,
    predict_risk,
    train_validate,
    validation_metrics,
)
from quizzard.q3_registry import (
    model_card,
    save_pilot_version,
    verify_version,
)
from quizzard.q3_tracking import CSV_COLUMNS, append_tracking, build_run_payload


def source_fixture(n_learners=36, questions_per_learner=8):
    rows = []
    for learner in range(n_learners):
        for question in range(questions_per_learner):
            rows.append(
                {
                    "order_id": learner * questions_per_learner + question + 1,
                    "user_id": 10_000 + learner,
                    "problem_id": 100 + question,
                    "original": 1,
                    "correct": int((learner + question) % 3 != 0),
                    "skill_name": "fractions" if question % 2 == 0 else "geometry",
                    "answer_type": (
                        "algebra" if question % 2 == 0 else "multiple_choice"
                    ),
                    "tutor_mode": "tutor" if learner % 2 else "test",
                    "hint_count": 1000 + learner,
                    "attempt_count": 5 + question,
                    "answer_text": "never publish raw learner data",
                }
            )
    return pd.DataFrame(rows)


def sample_parts():
    frame, _ = prepare_features(source_fixture(), min_rows=1)
    return split_by_student(frame, SplitSettings(min_eligible_rows=1))


def model_settings():
    return ModelSettings(c=1.0, max_iter=200, solver="liblinear")


def fitted_example():
    parts = sample_parts()
    models, results = train_validate(
        parts, SplitSettings(min_eligible_rows=1), model_settings()
    )
    return models, results, parts


def test_candidate_names_and_unfitted_encoder():
    models = build_candidates(model_settings(), 42)
    assert set(models) == {"majority_class", "logistic_regression"}
    assert not hasattr(
        models["logistic_regression"].named_steps["preprocess"], "transformers_"
    )


def test_train_only_encoder_knows_training_categories():
    fitted, _, parts = fitted_example()
    preprocessor = fitted["logistic_regression"].named_steps["preprocess"]
    assert preprocessor.transformers_ is not None
    expected = set(parts["train"]["skill"])
    assert (
        set(preprocessor.named_transformers_["categorical"].categories_[0]) == expected
    )
    assert list(parts["train"][list(FEATURES)].columns) == list(FEATURES)


def test_unknown_pre_response_category_is_accepted():
    fitted, _, _ = fitted_example()
    x = pd.DataFrame(
        {"skill": ["never_seen_before"], "answer_type": ["new"], "tutor_mode": ["new"]}
    )
    labels, probabilities = predict_risk(fitted["logistic_regression"], x)
    assert labels[0] in [0, 1]
    assert 0 <= probabilities[0] <= 1


def test_validation_metrics_are_for_label_zero():
    true = np.array([0, 0, 0, 1, 1])
    predicted = np.array([0, 1, 0, 0, 1])
    report = validation_metrics(true, predicted)
    assert report["true_risk_alerts"] == 2
    assert report["missed_risks"] == 1
    assert report["false_alarms"] == 1
    assert report["correct_no_alerts"] == 1
    assert report["precision_at_risk"] == pytest.approx(2 / 3)
    assert report["recall_at_risk"] == pytest.approx(2 / 3)
    assert report["f2_at_risk"] == pytest.approx(2 / 3)
    assert report["validation_rows"] == 5


@pytest.mark.parametrize("bad", [ModelSettings(c=1.0), ModelSettings(c=2.0)])
def test_valid_model_settings(bad):
    assert bad.c > 0


@pytest.mark.parametrize("value", [0.0, -1.0, True])
def test_bad_c_rejected(value):
    with pytest.raises(ValueError, match="c must"):
        replace(model_settings(), c=value)


@pytest.mark.parametrize("value", [0, -2, True])
def test_bad_max_iter_rejected(value):
    with pytest.raises(ValueError, match="max_iter"):
        replace(model_settings(), max_iter=value)


@pytest.mark.parametrize("value", [0.0, 1.0, -0.5, True])
def test_bad_threshold_rejected(value):
    with pytest.raises(ValueError, match="risk_threshold"):
        replace(model_settings(), risk_threshold=value)


def test_config_precedence(tmp_path):
    path = tmp_path / "model.toml"
    path.write_text(
        'c=0.25\nmax_iter=100\nsolver="liblinear"\n'
        'class_weight="balanced"\nrisk_threshold=0.5\n'
    )
    loaded = load_model_settings(path, environ={"QUIZZARD_MODEL_C": "3.5"})
    assert loaded.c == 3.5
    assert loaded.max_iter == 100


def test_train_does_not_depend_on_test_labels():
    parts = sample_parts()
    _, a = train_validate(parts, SplitSettings(), model_settings())
    altered = dict(parts)
    test = parts["test"].copy()
    test["correct"] = 1 - test["correct"]
    altered["test"] = test
    _, b = train_validate(altered, SplitSettings(), model_settings())
    assert a == b


def test_run_deterministic_for_same_seed():
    first, first_results = train_validate(
        sample_parts(), SplitSettings(), model_settings()
    )
    second, second_results = train_validate(
        sample_parts(), SplitSettings(), model_settings()
    )
    assert first_results == second_results
    x = sample_parts()["validation"][list(FEATURES)]
    np.testing.assert_allclose(
        first["logistic_regression"].predict_proba(x),
        second["logistic_regression"].predict_proba(x),
    )


def test_tracking_aggregate_only(tmp_path):
    _, result_rows, parts = fitted_example()
    csv_rows, detail = build_run_payload(
        result_rows,
        "synthetic-sha",
        train_fingerprint(parts["train"]),
        SplitSettings(),
        model_settings(),
    )
    csv_path = tmp_path / "results.csv"
    jsonl_path = tmp_path / "runs.jsonl"
    append_tracking(csv_path, jsonl_path, csv_rows, detail)
    assert csv_path.read_text().splitlines()[0].split(",") == CSV_COLUMNS
    payload = jsonl_path.read_text()
    assert "user_id" not in payload
    assert "order_id" not in payload
    assert "answer_text" not in payload
    assert 'test_evaluated": false' in payload
    append_tracking(csv_path, jsonl_path, csv_rows, detail)
    assert len(jsonl_path.read_text().splitlines()) == 2


def test_registry_immutable_and_sha_valid(tmp_path):
    models, result_rows, parts = fitted_example()
    metric = next(r for r in result_rows if r["candidate"] == "logistic_regression")
    settings = model_settings()
    location, meta = save_pilot_version(
        tmp_path / "registry",
        "v0001",
        models["logistic_regression"],
        metric,
        {
            "source_sha256": "synthetic-sha",
            "train_fingerprint": train_fingerprint(parts["train"]),
            "split_settings": {"seed": 42},
            "git_sha": "test",
        },
        settings,
    )
    assert (location / "model.joblib").is_file()
    assert (location / "metadata.json").is_file()
    assert (location / "MODEL_CARD.md").is_file()
    assert (
        verify_version(tmp_path / "registry", "v0001")["model_sha256"]
        == meta["model_sha256"]
    )
    assert "Held-out test set **NOT evaluated**" in model_card(meta)
    with pytest.raises(FileExistsError, match="NEVER overwrite"):
        save_pilot_version(
            tmp_path / "registry",
            "v0001",
            models["logistic_regression"],
            metric,
            {},
            settings,
        )


def test_registry_rejects_tampered_model(tmp_path):
    models, results, parts = fitted_example()
    location, _ = save_pilot_version(
        tmp_path,
        "v0001",
        models["logistic_regression"],
        next(r for r in results if r["candidate"] == "logistic_regression"),
        {
            "source_sha256": "synthetic",
            "train_fingerprint": train_fingerprint(parts["train"]),
            "split_settings": {},
            "git_sha": "test",
        },
        model_settings(),
    )
    with (location / "model.joblib").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_version(tmp_path, "v0001")


def test_lineage_detects_mismatched_sha(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("fake", encoding="utf-8")
    parts = sample_parts()
    with pytest.raises(ValueError, match="SHA-256"):
        verify_lineage(
            source,
            {"sha256": "different"},
            {"source_sha256": "different"},
            SplitSettings(),
            parts,
        )


def test_q3_integration_only_logs_validation_and_pilot(tmp_path):
    from quizzard.data_pipeline import audit_splits
    from quizzard.data_readiness import sha256_file, summarize

    src = source_fixture(n_learners=36, questions_per_learner=8)
    path = tmp_path / "raw.csv"
    src.to_csv(path, index=False, encoding="ISO-8859-15")
    h = sha256_file(path)
    q1 = summarize(src, min_rows=1)
    q1["sha256"] = h
    (tmp_path / "q1.json").write_text(json.dumps(q1), encoding="utf-8")
    settings = SplitSettings(min_eligible_rows=1)
    frame, exclusions = prepare_features(src, min_rows=1)
    parts = split_by_student(frame, settings)
    q2 = audit_splits(parts, exclusions, settings, h)
    (tmp_path / "q2.json").write_text(json.dumps(q2), encoding="utf-8")
    (tmp_path / "split.toml").write_text(
        "seed=42\ntrain_share=0.6\nvalidation_share=0.2\n"
        "test_share=0.2\nmin_eligible_rows=1\n",
        encoding="utf-8",
    )
    (tmp_path / "model.toml").write_text(
        'c=1.0\nmax_iter=200\nsolver="liblinear"\n'
        'class_weight="balanced"\nrisk_threshold=0.5\n',
        encoding="utf-8",
    )
    args = [
        path,
        tmp_path / "q1.json",
        tmp_path / "q2.json",
        tmp_path / "split.toml",
        tmp_path / "model.toml",
        tmp_path / "results.csv",
        tmp_path / "runs.jsonl",
        tmp_path / "q3.json",
        tmp_path / "registry",
    ]
    report = run_q3(*args)
    assert report["test_evaluated"] is False
    assert report["pilot_version"] == "v0001"
    assert len(report["results"]) == 2
    assert verify_version(tmp_path / "registry", "v0001")["test_evaluated"] is False
    with pytest.raises(FileExistsError, match="--validation-only"):
        run_q3(*args)
    check = run_q3(*args, validation_only=True)
    assert check["results"] == report["results"]
    assert "test_score" not in (tmp_path / "results.csv").read_text()
