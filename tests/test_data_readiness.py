"""Data contract tests without using real learner-level records."""

import pandas as pd
import pytest

from quizzard.data_readiness import summarize


def sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [11, 12, 13],
            "user_id": [1, 1, 2],
            "problem_id": [101, 102, 103],
            "original": [1, 1, 0],
            "correct": [1, 0, 1],
            "skill_name": ["Fractions", None, "Geometry"],
        }
    )


def test_aggregate_counts_without_learner_rows():
    result = summarize(sample(), min_rows=3)
    assert result["raw_rows"] == 3
    assert result["unique_learners"] == 2
    assert result["eligible_main_problem_rows"] == 1
    assert "user_id" not in result


def test_duplicate_response_rejected():
    frame = sample()
    frame.loc[2, "order_id"] = 12
    with pytest.raises(ValueError, match="repeated order_id"):
        summarize(frame, min_rows=3)


@pytest.mark.parametrize("bad", [None, 2, -1, "unknown"])
def test_invalid_labels_rejected(bad):
    frame = sample()
    frame["correct"] = frame["correct"].astype(object)
    frame.loc[0, "correct"] = bad
    with pytest.raises(ValueError, match="correct must contain"):
        summarize(frame, min_rows=3)


def test_missing_required_column_rejected():
    frame = sample().drop(columns="user_id")
    with pytest.raises(ValueError, match="Missing required columns"):
        summarize(frame, min_rows=3)


def test_requires_1000_rows_by_default():
    with pytest.raises(ValueError, match="Too few labelled rows"):
        summarize(sample())
