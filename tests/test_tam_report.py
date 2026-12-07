"""Rendering tests for Tam's Markdown tables (aggregate input only)."""

import pytest

from quizzard.tam_report import render, results_table, segment_table


def fake_report():
    metric = {"mean": 0.5, "std": 0.01, "min": 0.49, "max": 0.51}
    entry = {
        "n_seeds": 3,
        "seed_sensitive": True,
        **{
            k: metric
            for k in (
                "pr_auc_risk",
                "roc_auc_risk",
                "f2_at_risk",
                "recall_at_risk",
                "precision_at_risk",
                "alert_rate",
                "precision_at_budget",
                "recall_at_budget",
            )
        },
    }
    return {
        "run_id": "abc",
        "source_sha256": "s",
        "model_seeds": [1, 2, 3],
        "test_evaluated": False,
        "summary": {"random_forest": entry},
        "selection": {"selected": "random_forest", "reason": "highest mean"},
    }


def fake_segment():
    return {
        "dimension": "skill",
        "value": "fractions",
        "rows": 300,
        "learners": 40,
        "observed_risk_rate": 0.4,
        "mean_predicted_risk": 0.5,
        "calibration_gap": 0.1,
        "missed_risks": 7,
        "false_alarms": 9,
    }


def test_results_table_has_mean_and_std():
    table = results_table(fake_report())
    assert "random_forest" in table
    assert "0.5000 ± 0.0100" in table


def test_missing_metric_is_rendered_as_na():
    report = fake_report()
    report["summary"]["random_forest"]["alert_rate"] = {"mean": None, "std": None}
    assert "n/a" in results_table(report)


@pytest.mark.parametrize("field", ["rows", "learners", "missed_risks"])
def test_segment_table_shows_counts(field):
    row = fake_segment()
    assert str(row[field]) in segment_table([row], "Example")


def test_render_states_that_test_was_not_evaluated():
    views = {"largest_calibration_gap": [fake_segment()], "most_missed_risks": []}
    text = render(fake_report(), {"models": {"random_forest": views}})
    assert "test evaluated: False" in text
    assert "random_forest: Largest calibration gaps" in text
