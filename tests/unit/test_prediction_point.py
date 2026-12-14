from __future__ import annotations

import pandas as pd
import pytest

from basira.data.schema import UCI697_FEATURES
from basira.features.prediction_point import (
    CATEGORICAL_FEATURES,
    FIRST_SEMESTER_FEATURES,
    NUMERIC_FEATURES,
    PRE_SEMESTER_FEATURES,
    PREDICTION_POINT_FEATURES,
    SECOND_SEMESTER_FEATURES,
    assert_prediction_point_cutoff,
    select_prediction_point_features,
)


def test_feature_group_sizes() -> None:
    assert len(SECOND_SEMESTER_FEATURES) == 6
    assert len(FIRST_SEMESTER_FEATURES) == 6
    assert len(PRE_SEMESTER_FEATURES) == 24
    assert len(PREDICTION_POINT_FEATURES) == 30
    assert len(NUMERIC_FEATURES) == 12
    assert len(CATEGORICAL_FEATURES) == 18


def test_groups_partition_schema() -> None:
    assert set(PREDICTION_POINT_FEATURES) | set(SECOND_SEMESTER_FEATURES) == set(UCI697_FEATURES)
    assert not set(PREDICTION_POINT_FEATURES) & set(SECOND_SEMESTER_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(PREDICTION_POINT_FEATURES)


def test_numeric_features_exclude_coded_categoricals() -> None:
    assert "Age at enrollment" in NUMERIC_FEATURES
    assert "Curricular units 1st sem (grade)" in NUMERIC_FEATURES
    assert "Course" in CATEGORICAL_FEATURES
    assert "Gender" in CATEGORICAL_FEATURES


def test_select_drops_second_semester() -> None:
    frame = pd.DataFrame({c: [1] for c in UCI697_FEATURES})
    out = select_prediction_point_features(frame)
    assert list(out.columns) == list(PREDICTION_POINT_FEATURES)


def test_assert_cutoff_raises_on_leak() -> None:
    with pytest.raises(ValueError, match="post-cutoff"):
        assert_prediction_point_cutoff(["Gender", "Curricular units 2nd sem (grade)"])


def test_assert_cutoff_passes_clean_columns() -> None:
    assert_prediction_point_cutoff(PREDICTION_POINT_FEATURES)
