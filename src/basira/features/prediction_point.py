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
# Binary 0/1 indicators among the categorical features (Part 3 audit on all
# 4,424 rows). Refined encoding keeps one column per binary via
# ``drop="if_binary"`` instead of a redundant complement pair.
BINARY_FEATURES: tuple[str, ...] = (
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
)
# Genuinely ordinal codes: application preference rank (1st choice, 2nd, ...).
# Other UCI codes (course, parents' qualifications/occupations, marital
# status, ...) are nominal identifiers, not ordered levels, and stay one-hot.
ORDINAL_FEATURES: tuple[str, ...] = ("Application order",)
# Perfectly redundant with ``Nacionality == 1`` on every audited row (0
# mismatches, Part 3). Kept in the 30-feature input schema; excluded from
# model features under refined encoding.
REDUNDANT_FEATURES: tuple[str, ...] = ("International",)
# Secondary/contextual features a manual user may explicitly omit. The API
# fills omitted/null optional features with locked-train baselines (median
# for numeric, mode for categorical) and reports them as imputed; core
# features remain required. Mirrored by `optional: true` in the dashboard.
OPTIONAL_FEATURES: tuple[str, ...] = (
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)


def assert_prediction_point_cutoff(columns: Iterable[str]) -> None:
    """Raise if any second-semester (post-cutoff) column is present."""
    leaked = sorted(set(columns) & set(SECOND_SEMESTER_FEATURES))
    if leaked:
        raise ValueError(f"post-cutoff features present at prediction point: {leaked}")


def select_prediction_point_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return the 30 prediction-point features in schema order (copy)."""
    return features.loc[:, list(PREDICTION_POINT_FEATURES)].copy()
