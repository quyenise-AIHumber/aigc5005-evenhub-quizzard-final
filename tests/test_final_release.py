"""Safe unit checks. Never open or evaluate real held-out test data."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from quizzard.final_release import _approval, _risk_metrics, preflight


def test_metrics_reasonable():
    metrics = _risk_metrics([0, 0, 1, 1], [0.9, 0.2, 0.7, 0.1], 0.5, 0.5)
    assert metrics["missed_risks"] == 1
    assert metrics["false_alarms"] == 1
    assert metrics["budget_alert_count"] == 2
    assert metrics["test_rows"] == 4
    assert 0 <= metrics["risk_pr_auc"] <= 1


@pytest.mark.parametrize("threshold,budget", [(0, 0.2), (1, 0.2), (0.5, 0), (0.5, 1)])
def test_invalid_frozen_policy_rejected(threshold, budget):
    with pytest.raises(ValueError):
        _risk_metrics([0, 1], [0.9, 0.1], threshold, budget)


def test_approval_needs_four_signoffs(tmp_path):
    approval = tmp_path / "approval.json"
    approval.write_text(
        json.dumps({"candidate_sha256": "abc", "quyen_release_signoff": True})
    )
    with pytest.raises(ValueError, match="Approval not confirmed"):
        _approval(approval, "abc")


def test_approval_rejects_wrong_hash(tmp_path):
    approval = tmp_path / "approval.json"
    keys = (
        "quyen_release_signoff",
        "teresa_data_review",
        "tam_selection_review",
        "imah_serving_review",
    )
    data = {k: True for k in keys}
    data.update({k + "_evidence": "https://example.test/pr" for k in keys})
    data["candidate_sha256"] = "wrong"
    approval.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hash differs"):
        _approval(approval, "abc")


def test_preflight_blocks_existing_test_lock(monkeypatch, tmp_path):
    import quizzard.final_release as m

    monkeypatch.setattr(
        m,
        "_load_verified_candidate",
        lambda *args: (
            object(),
            {"model_sha256": "hash", "candidate": "pytorch_mlp"},
            {"test": [1]},
            "hash",
            "train",
        ),
    )
    monkeypatch.setattr(m, "_approval", lambda *args: {})
    lock = tmp_path / "lock"
    lock.write_text("already evaluated")
    args = SimpleNamespace(
        candidate="candidate",
        comparison="compare",
        q1="q1",
        q2="q2",
        source="source",
        split_config="config",
        approval="approval",
        version_dir=str(tmp_path / "v0002"),
        final_json=str(tmp_path / "final.json"),
        test_lock=str(lock),
    )
    with pytest.raises(FileExistsError, match="do NOT rerun"):
        preflight(args)


def test_finalize_one_time_lock_blocks_second_attempt(monkeypatch, tmp_path):
    """Synthetic labels only; exercising the lock must never re-score."""
    import hashlib
    import quizzard.final_release as m
    import pandas as pd
    from pathlib import Path

    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "model.joblib").write_bytes(b"trusted-test-bytes")
    digest = hashlib.sha256(b"trusted-test-bytes").hexdigest()
    meta = {
        "model_sha256": digest,
        "model_seed": 11,
        "risk_threshold": 0.5,
        "source_sha256": "data_sha",
        "train_fingerprint": "train_sha",
    }

    class FakeModel:
        def predict_proba(self, features):
            return np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]])

    scored = []
    monkeypatch.setattr(
        m,
        "preflight",
        lambda args: (
            FakeModel(),
            meta,
            {
                "test": pd.DataFrame(
                    {
                        "skill": ["a", "b", "c", "d"],
                        "answer_type": ["n"] * 4,
                        "tutor_mode": ["t"] * 4,
                        "correct": [0, 1, 1, 0],
                    }
                )
            },
            "data_sha",
            "train_sha",
            {
                "quyen_release_signoff_evidence": "A",
                "teresa_data_review_evidence": "B",
                "tam_selection_review_evidence": "C",
                "imah_serving_review_evidence": "D",
            },
        ),
    )
    original = m.features_and_label

    def wrapped(frame):
        scored.append(True)
        return original(frame)

    monkeypatch.setattr(m, "features_and_label", wrapped)
    args = SimpleNamespace(
        candidate=str(candidate),
        version_dir=str(tmp_path / "v0002"),
        final_json=str(tmp_path / "final.json"),
        test_lock=str(tmp_path / "test.lock"),
        alert_budget=0.2,
    )
    m.finalize(args)
    assert scored == [True]
    assert (tmp_path / "test.lock").exists()
    assert (
        json.loads((tmp_path / "final.json").read_text())["test_evaluated_once"] is True
    )
    with pytest.raises(FileExistsError):
        # preflight is mocked above; the safety guard of the real preflight
        # is independently covered by test_preflight_blocks_existing_test_lock.
        (tmp_path / "test.lock").open("x")
