"""End-of-1st-semester prediction point: feature groups for UCI #697 (spec §3)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from basira.data.schema import UCI697_FEATURES

FIRST_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    column for column in UCI697_FEATURES if column.startswith("Curricular units 1st sem")
)
SECOND_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    column for column in UCI697_FEATURES if column.startswith("Curricular units 2nd sem")
)
PRE_SEMESTER_FEATURES: tuple[str, ...] = tuple(
    column
    for column in UCI697_FEATURES
    if column not in FIRST_SEMESTER_FEATURES and column not in SECOND_SEMESTER_FEATURES
)
PREDICTION_POINT_FEATURES: tuple[str, ...] = tuple(
    column for column in UCI697_FEATURES if column not in SECOND_SEMESTER_FEATURES
)
NUMERIC_FEATURES: tuple[str, ...] = (
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)
CATEGORICAL_FEATURES: tuple[str, ...] = tuple(
    column for column in PREDICTION_POINT_FEATURES if column not in NUMERIC_FEATURES
)


def assert_prediction_point_cutoff(columns: Iterable[str]) -> None:
    """Raise if any second-semester (post-cutoff) column is present."""
    leaked = sorted(set(columns) & set(SECOND_SEMESTER_FEATURES))
    if leaked:
        raise ValueError(f"post-cutoff features present at prediction point: {leaked}")


def select_prediction_point_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the 30 prediction-point features in schema order (copy)."""
    return features.loc[:, list(PREDICTION_POINT_FEATURES)].copy()
