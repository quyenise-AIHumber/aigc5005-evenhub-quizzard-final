"""Tam's comparison tests: synthetic learners only, no real ASSISTments rows."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quizzard.data_pipeline import SplitSettings, prepare_features, split_by_student
from quizzard.q3_model import ModelSettings, train_validate
from quizzard.tam_compare import (
    CSV_COLUMNS,
    alert_budget_metrics,
    append_results,
    compare_on_parts,
    extra_metrics,
    reproduce_q3,
    segment_analysis,
    select_model,
    summarize_runs,
)
from quizzard.tam_models import (
    AlertAll,
    CompareSettings,
    build_tam_candidates,
    load_compare_settings,
)

ROOT = Path(__file__).resolve().parents[1]
FAST = CompareSettings(
    seeds=(1, 2, 3),
    rf_n_estimators=15,
    rf_min_samples_leaf=5,
    rf_max_depth=6,
    nn_epochs=1,
    segment_min_rows=20,
    segment_min_learners=3,
    segment_report_top_n=10,
)


def synthetic_source(n_learners=60, rows_each=40):
    """Skill and mode carry real signal so models can beat the baselines."""

    rng = np.random.default_rng(7)
    skills = ["fractions", "geometry", "ratios", "equations", "graphs", "area"]
    skill_p = dict(zip(skills, [0.85, 0.40, 0.70, 0.30, 0.55, 0.75], strict=True))
    rows = []
    for learner in range(n_learners):
        for item in range(rows_each):
            skill = skills[(learner + item) % len(skills)]
            mode = "tutor" if (learner + item) % 3 else "test"
            p = skill_p[skill] - (0.10 if mode == "test" else 0.0)
            rows.append(
                {
                    "order_id": learner * rows_each + item + 1,
                    "user_id": 50_000 + learner,
                    "problem_id": 1 + item,
                    "original": 1,
                    "correct": int(rng.random() < p),
                    "skill_name": skill,
                    "answer_type": "algebra" if item % 2 else "choose_1",
                    "tutor_mode": mode,
                    "hint_count": 999,
                    "answer_text": "never publish learner answers",
                }
            )
    return pd.DataFrame(rows)


def make_parts():
    frame, _ = prepare_features(synthetic_source(), min_rows=1)
    return split_by_student(frame, SplitSettings(min_eligible_rows=1))


def run_fast(parts=None):
    parts = parts or make_parts()
    parts = {k: parts[k] for k in ("train", "validation")}
    return compare_on_parts(
        parts, SplitSettings(min_eligible_rows=1), ModelSettings(), FAST,
        include_mlp=False,
    )


# ---------- settings ----------


def test_repo_compare_config_loads_and_is_valid():
    settings = load_compare_settings(ROOT / "configs" / "compare.toml")
    assert len(settings.seeds) >= 3
    assert settings.selection_metric == "pr_auc_risk"


def test_unknown_compare_setting_rejected(tmp_path):
    path = tmp_path / "compare.toml"
    path.write_text("seeds = [1, 2, 3]\nnot_a_setting = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown comparison settings"):
        load_compare_settings(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("seeds", (1, 2), "three distinct"),
        ("seeds", (1, 1, 2), "three distinct"),
        ("seeds", (1, 2, -3), "nonnegative"),
        ("alert_budget", 1.0, "alert_budget"),
        ("rf_n_estimators", 0, "rf_n_estimators"),
        ("nn_dropout", 1.0, "nn_dropout"),
        ("nn_learning_rate", 0.0, "nn_learning_rate"),
        ("selection_metric", "test_f2", "selection_metric"),
    ],
)
def test_bad_compare_settings_rejected(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(FAST, **{field: value})


# ---------- operational metrics ----------


def test_alert_budget_metrics_hand_checked():
    risk = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1])
    precision, recall = alert_budget_metrics(risk, scores, budget=0.30)
    assert precision == pytest.approx(2 / 3)  # top 3 hold 2 risks
    assert recall == pytest.approx(2 / 3)  # 2 of 3 risks found


def test_alert_budget_ties_use_expected_value_not_row_order():
    risk = np.array([1, 0, 1, 0])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    precision, recall = alert_budget_metrics(risk, scores, budget=0.5)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("risk", "budget"),
    [([0, 0, 0], 0.2), ([1, 0, 1], 0.0), ([1, 0, 1], 1.0)],
)
def test_alert_budget_rejects_invalid_input(risk, budget):
    with pytest.raises(ValueError):
        alert_budget_metrics(risk, [0.3, 0.2, 0.1], budget)


def test_perfect_scores_give_perfect_ranking_metrics():
    truth = np.array([0, 0, 1, 1, 1])
    p_risk = np.array([0.9, 0.8, 0.2, 0.1, 0.1])
    labels = np.where(p_risk >= 0.5, 0, 1)
    metrics = extra_metrics(truth, p_risk, labels, budget=0.4)
    assert metrics["roc_auc_risk"] == pytest.approx(1.0)
    assert metrics["pr_auc_risk"] == pytest.approx(1.0)
    assert metrics["precision_at_budget"] == pytest.approx(1.0)
    assert metrics["false_alarms_per_true_alert"] == pytest.approx(0.0)


def test_alert_all_baseline_flags_everyone_and_has_chance_ranking():
    truth = np.array([0, 1, 1, 0, 1])
    model = AlertAll().fit(pd.DataFrame({"x": truth}), truth)
    labels = model.predict(pd.DataFrame({"x": truth}))
    p_risk = model.predict_proba(pd.DataFrame({"x": truth}))[:, 0]
    metrics = extra_metrics(truth, p_risk, labels, budget=0.4)
    assert metrics["alert_rate"] == 1.0
    assert metrics["roc_auc_risk"] == pytest.approx(0.5)
    assert metrics["pr_auc_risk"] == pytest.approx(0.4)  # = risk prevalence


def test_committed_q3_report_alert_all_f2_exceeds_logistic_regression():
    """Why F2 alone cannot pick a model: alerting everyone scores higher."""

    report = json.loads((ROOT / "reports" / "q3_validation.json").read_text("utf-8"))
    results = report["results"]
    lr = next(r for r in results if r["candidate"] == "logistic_regression")
    risks = lr["true_risk_alerts"] + lr["missed_risks"]
    prevalence = risks / lr["validation_rows"]
    alert_all_f2 = 5 * prevalence / (4 * prevalence + 1)  # precision=p, recall=1
    assert alert_all_f2 > lr["f2_at_risk"]


# ---------- comparison on identical rows ----------


def test_all_candidates_use_identical_validation_rows():
    rows, _, val_frame = run_fast()
    assert {r["validation_rows"] for r in rows} == {len(val_frame)}
    names = {r["candidate"] for r in rows}
    assert names == {
        "majority_class",
        "alert_all",
        "logistic_regression",
        "random_forest",
    }
    assert len(rows) == 4 * len(FAST.seeds)


def test_test_partition_labels_are_never_read():
    class Poison:
        def __getattr__(self, name):
            raise AssertionError(f"TEST partition touched via {name}")

        def __getitem__(self, key):
            raise AssertionError("TEST partition indexed")

    parts = make_parts()
    parts["test"] = Poison()
    rows, _, _ = run_fast(parts)
    assert rows  # finished without ever touching the poisoned test object


def test_random_forest_encoder_only_learns_training_categories():
    parts = make_parts()
    parts["validation"] = parts["validation"].copy()
    parts["validation"].loc[parts["validation"].index[0], "skill"] = "only_in_val"
    models = build_tam_candidates(ModelSettings(), FAST, 1, include_mlp=False)
    train_x = parts["train"][["skill", "answer_type", "tutor_mode"]]
    models["random_forest"].fit(train_x, parts["train"]["correct"])
    encoder = models["random_forest"].named_steps["preprocess"]
    learned = encoder.named_transformers_["categorical"].categories_[0]
    assert "only_in_val" not in set(learned)


def test_seed_dispersion_zero_for_deterministic_models():
    rows, _, _ = run_fast()
    summary = summarize_runs(rows)
    assert summary["logistic_regression"]["f2_at_risk"]["std"] == 0.0
    assert summary["logistic_regression"]["seed_sensitive"] is False
    assert summary["random_forest"]["seed_sensitive"] is True
    assert summary["random_forest"]["n_seeds"] == len(FAST.seeds)


def test_models_beat_alert_all_on_ranking_when_signal_exists():
    rows, _, _ = run_fast()
    summary = summarize_runs(rows)
    floor = summary["alert_all"]["pr_auc_risk"]["mean"]
    assert summary["logistic_regression"]["pr_auc_risk"]["mean"] > floor
    assert summary["random_forest"]["pr_auc_risk"]["mean"] > floor


def test_single_class_training_data_rejected():
    parts = make_parts()
    parts = {k: parts[k].copy() for k in ("train", "validation")}
    parts["train"]["correct"] = 1
    with pytest.raises(ValueError, match="classes 0 and 1"):
        compare_on_parts(
            parts, SplitSettings(min_eligible_rows=1), ModelSettings(), FAST,
            include_mlp=False,
        )


# ---------- Q3 reproduction ----------


def q3_report_for(parts):
    two = {k: parts[k] for k in ("train", "validation")}
    settings = SplitSettings(min_eligible_rows=1)
    _, results = train_validate(two, settings, ModelSettings())
    return {"results": results}


def test_q3_reproduction_passes_on_same_split_and_seed():
    parts = make_parts()
    rows, _, _ = run_fast(parts)
    checked = reproduce_q3(rows, q3_report_for(parts))
    assert checked == {
        "majority_class": "reproduced",
        "logistic_regression": "reproduced",
    }


def test_q3_reproduction_fails_closed_when_numbers_differ():
    parts = make_parts()
    rows, _, _ = run_fast(parts)
    report = q3_report_for(parts)
    results = report["results"]
    lr = next(r for r in results if r["candidate"] == "logistic_regression")
    lr["missed_risks"] += 5
    with pytest.raises(ValueError, match="Q3 not reproduced"):
        reproduce_q3(rows, report)


# ---------- model selection ----------


def fake_summary(**pr_auc):
    summary = {"alert_all": {"pr_auc_risk": {"mean": 0.35}}}
    summary["majority_class"] = {"pr_auc_risk": {"mean": 0.35}}
    for name, value in pr_auc.items():
        summary[name] = {"pr_auc_risk": {"mean": value}}
    return summary


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ({"logistic_regression": 0.50, "random_forest": 0.60}, "random_forest"),
        (
            {"logistic_regression": 0.500, "random_forest": 0.501},
            "logistic_regression",
        ),
        (
            {"random_forest": 0.600, "pytorch_mlp": 0.601, "logistic_regression": 0.40},
            "random_forest",
        ),
        ({"logistic_regression": 0.30, "random_forest": 0.34}, None),
    ],
)
def test_selection_rule(scores, expected):
    choice = select_model(fake_summary(**scores), FAST)
    assert choice["selected"] == expected
    assert choice["test_used"] is False


def test_baselines_are_never_selectable():
    summary = fake_summary(logistic_regression=0.2)
    summary["majority_class"]["pr_auc_risk"]["mean"] = 0.99
    assert select_model(summary, FAST)["selected"] is None


# ---------- segment analysis and privacy ----------


def test_segment_analysis_suppresses_small_groups_and_hides_learner_ids():
    parts = make_parts()
    val = parts["validation"].copy()
    val.loc[val.index[:2], "skill"] = "rare_skill"
    p_risk = np.full(len(val), 0.5)
    result = segment_analysis(val, p_risk, 0.5, FAST)
    shown = {s["value"] for key in ("largest_calibration_gap",) for s in result[key]}
    assert "rare_skill" not in shown
    assert result["segments_suppressed"] >= 1
    text = json.dumps(result)
    assert not any(str(uid) in text for uid in val["user_id"].unique())
    assert all(
        s["rows"] >= FAST.segment_min_rows
        and s["learners"] >= FAST.segment_min_learners
        for s in result["most_missed_risks"]
    )


def test_segment_analysis_reports_at_least_ten_segments_per_view():
    rows, scores, val_frame = run_fast()
    result = segment_analysis(val_frame, scores["random_forest"], 0.5, FAST)
    assert len(result["largest_calibration_gap"]) >= 10
    assert len(result["most_missed_risks"]) >= 10


# ---------- results file ----------


def test_append_results_writes_header_once_and_rejects_bad_header(tmp_path):
    rows, _, _ = run_fast()
    lineage = {
        "run_id": "r1",
        "timestamp_utc": "now",
        "git_sha": "abc",
        "source_sha256": "s",
        "train_fingerprint": "t",
        "split_seed": 42,
    }
    path = tmp_path / "tam_results.csv"
    append_results(path, rows, lineage)
    append_results(path, rows, lineage)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == CSV_COLUMNS
    assert len(lines) == 1 + 2 * len(rows)
    path.write_text("wrong,header\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible"):
        append_results(path, rows, lineage)


# ---------- PyTorch MLP (needs the Module 07-09 framework installed) ----------


def test_pytorch_mlp_contract_and_unseen_category():
    pytest.importorskip("torch")
    parts = make_parts()
    models = build_tam_candidates(ModelSettings(), FAST, 3)
    mlp = models["pytorch_mlp"]
    train_x = parts["train"][["skill", "answer_type", "tutor_mode"]]
    mlp.fit(train_x, parts["train"]["correct"])
    assert list(mlp.classes_) == [0, 1]
    unseen = pd.DataFrame(
        {"skill": ["never_seen"], "answer_type": ["new"], "tutor_mode": ["new"]}
    )
    probabilities = mlp.predict_proba(unseen)
    assert probabilities.shape == (1, 2)
    assert probabilities.sum(axis=1)[0] == pytest.approx(1.0)


def test_pytorch_mlp_same_seed_is_reproducible():
    pytest.importorskip("torch")
    parts = make_parts()
    x = parts["train"][["skill", "answer_type", "tutor_mode"]]
    y = parts["train"]["correct"]
    first = build_tam_candidates(ModelSettings(), FAST, 5)["pytorch_mlp"].fit(x, y)
    second = build_tam_candidates(ModelSettings(), FAST, 5)["pytorch_mlp"].fit(x, y)
    assert np.allclose(first.predict_proba(x), second.predict_proba(x), atol=1e-6)
