"""Tests use synthetic learners only; no confidential ASSISTments rows."""

from dataclasses import replace

import pandas as pd
import pytest

from quizzard.data_pipeline import (
    FEATURES,
    SplitSettings,
    audit_splits,
    build_preprocessor,
    features_and_label,
    load_settings,
    prepare_features,
    split_by_student,
    train_fingerprint,
)


def fixture(n_learners=40, per_learner=8):
    rows = []
    for learner in range(n_learners):
        for j in range(per_learner):
            rows.append(
                {
                    "order_id": learner * per_learner + j + 1,
                    "user_id": learner + 100,
                    "problem_id": 5000 + j,
                    "original": 1,
                    "correct": j % 2,
                    "skill_name": "Fractions" if j < 4 else "Geometry",
                    "skill_id": 1 if j < 4 else 2,
                    "answer_type": "algebra",
                    "tutor_mode": "tutor",
                    "hint_count": j + 3,  # must NEVER enter model features
                    "attempt_count": j + 1,
                    "answer_text": "private answer",
                }
            )
    return pd.DataFrame(rows)


def prepared():
    raw = fixture()
    return prepare_features(raw, min_rows=1)[0]


def test_only_allowlisted_features_and_label():
    frame = prepared()
    X, y = features_and_label(frame)
    assert list(X.columns) == list(FEATURES)
    assert list(frame.columns) == ["order_id", "user_id", *FEATURES, "correct"]
    assert "hint_count" not in X.columns
    assert "answer_text" not in X.columns
    assert y.isin([0, 1]).all()


def test_filters_scaffolds_empty_skill_and_open_response():
    raw = fixture()
    raw.loc[0, "original"] = 0
    raw.loc[1, ["skill_name", "skill_id"]] = [None, None]
    raw.loc[2, "answer_type"] = "open_response"
    result, audit = prepare_features(raw, min_rows=1)
    assert len(result) == len(raw) - 3
    assert audit["excluded_non_main"] == 1
    assert audit["excluded_missing_skill_after_main"] == 1
    assert audit["excluded_open_response_after_prior_filters"] == 1


def test_missing_skill_name_uses_skill_id_fallback():
    raw = fixture()
    raw.loc[0, "skill_name"] = None
    frame, _ = prepare_features(raw, min_rows=1)
    assert "id:1" in set(frame["skill"])


def test_duplicate_order_id_fails_closed():
    raw = fixture()
    raw.loc[1, "order_id"] = raw.loc[0, "order_id"]
    with pytest.raises(ValueError, match="repeated order_id"):
        prepare_features(raw, min_rows=1)


def test_missing_required_pre_response_column_fails():
    raw = fixture().drop(columns="answer_type")
    with pytest.raises(ValueError, match="pre-response columns"):
        prepare_features(raw, min_rows=1)


def test_grouped_splits_have_no_shared_students():
    parts = split_by_student(prepared(), SplitSettings(min_eligible_rows=1))
    assert sum(len(v) for v in parts.values()) == len(prepared())
    sets = {k: set(v.user_id) for k, v in parts.items()}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])


def test_same_seed_repeats_identical_split_and_fingerprint():
    data = prepared()
    settings = SplitSettings(min_eligible_rows=1)
    a = split_by_student(data, settings)
    b = split_by_student(data, settings)
    assert a["train"]["order_id"].tolist() == b["train"]["order_id"].tolist()
    assert train_fingerprint(a["train"]) == train_fingerprint(b["train"])


def test_input_row_order_does_not_change_split():
    data = prepared()
    settings = SplitSettings(min_eligible_rows=1)
    a = split_by_student(data, settings)
    b = split_by_student(data.sample(frac=1, random_state=9), settings)
    assert train_fingerprint(a["train"]) == train_fingerprint(b["train"])


def test_different_seed_changes_partition():
    data = prepared()
    a = split_by_student(data, SplitSettings(seed=42))
    b = split_by_student(data, SplitSettings(seed=43))
    assert set(a["train"].user_id) != set(b["train"].user_id)


def test_new_category_can_be_transformed_after_train_only_fit():
    train_X = prepared().loc[:, list(FEATURES)].head(4)
    preprocessor = build_preprocessor()
    assert not hasattr(preprocessor, "transformers_")
    preprocessor.fit(train_X)  # training-only fit
    new_X = pd.DataFrame(
        {
            "skill": ["unseen skill"],
            "answer_type": ["new"],
            "tutor_mode": ["new"],
        }
    )
    assert preprocessor.transform(new_X).shape[0] == 1


def test_fingerprint_changes_if_training_data_changes():
    frame = prepared()
    first = train_fingerprint(frame)
    frame.loc[0, "correct"] = 1 - int(frame.loc[0, "correct"])
    assert first != train_fingerprint(frame)


def test_report_is_aggregate_without_identifiers():
    parts = split_by_student(prepared(), SplitSettings())
    report = audit_splits(parts, {}, SplitSettings(), "abc")
    assert "user_id" not in report["splits"]["train"]
    assert "order_id" not in report["splits"]["train"]
    assert report["splits"]["train"]["rows"] > 0
    assert "positive_rate" in report["splits"]["validation"]
    assert "positive_rate" not in report["splits"]["test"]
    assert report["train_fingerprint"]


@pytest.mark.parametrize("bad_seed", [-1, True])
def test_invalid_seed_rejected(bad_seed):
    with pytest.raises(ValueError, match="seed"):
        replace(SplitSettings(), seed=bad_seed)


def test_config_precedence(tmp_path):
    path = tmp_path / "base.toml"
    path.write_text("seed = 11\n", encoding="utf-8")
    assert load_settings(path, environ={"QUIZZARD_SEED": "22"}).seed == 22
    assert (
        load_settings(path, environ={"QUIZZARD_SEED": "22"}, seed_override=33).seed
        == 33
    )
