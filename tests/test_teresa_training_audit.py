"""Independent training-boundary checks using artificial records only."""

import pandas as pd
import pytest

from quizzard.data_pipeline import FEATURES, SplitSettings
from quizzard.q3_model import ModelSettings, train_validate


def example_parts():
    """Small training and validation sets with both outcome classes."""
    train = pd.DataFrame(
        {
            "skill": ["fractions", "geometry", "fractions", "geometry"],
            "answer_type": ["algebra"] * 4,
            "tutor_mode": ["tutor"] * 4,
            "correct": [0, 1, 1, 0],
        }
    )
    return {"train": train, "validation": train.copy()}


@pytest.mark.parametrize("feature", FEATURES)
def test_validation_only_category_never_enters_encoder(feature):
    parts = example_parts()
    validation_only = "validation_only_category"
    parts["validation"].loc[0, feature] = validation_only

    models, results = train_validate(parts, SplitSettings(), ModelSettings())

    encoder = (
        models["logistic_regression"]
        .named_steps["preprocess"]
        .named_transformers_["categorical"]
    )

    for column, learned_categories in zip(FEATURES, encoder.categories_, strict=True):
        assert set(learned_categories) == set(parts["train"][column])
        assert validation_only not in learned_categories

    assert all(
        result["validation_rows"] == len(parts["validation"]) for result in results
    )


def test_training_and_validation_work_without_test_partition():
    parts = example_parts()
    assert "test" not in parts

    models, results = train_validate(parts, SplitSettings(), ModelSettings())

    assert set(models) == {"majority_class", "logistic_regression"}
    assert {result["candidate"] for result in results} == set(models)
    assert all(
        result["validation_rows"] == len(parts["validation"]) for result in results
    )
