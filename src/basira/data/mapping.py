"""Target mapping for dropout datasets.

This module owns label semantics only: no cleaning, scaling, or feature
engineering. ``Enrolled`` rows are excluded from the primary binary task
because their final outcome is ambiguous (D-009).
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

DEFAULT_TARGET_COLUMN = "Target"
TARGET_NAME = "dropout"
POSITIVE_LABEL = "Dropout"
NEGATIVE_LABEL = "Graduate"
EXCLUDED_LABELS = frozenset({"Enrolled"})

THREE_CLASS_LABELS: tuple[str, ...] = ("Graduate", "Enrolled", "Dropout")
THREE_CLASS_CODES: dict[str, int] = {
    "Graduate": 0,
    "Enrolled": 1,
    "Dropout": 2,
}
THREE_CLASS_TARGET_NAME = "outcome_3class"


def three_class_outcome_target(
    frame: pd.DataFrame,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> pd.Series:
    """Map the published labels to an ordered three-class outcome target.

    Codes follow increasing risk: ``Graduate=0``, ``Enrolled=1``, ``Dropout=2``.
    This is the deferred D-009 three-class view; it does not replace the primary
    binary target.
    """
    if target_column not in frame.columns:
        raise ValueError(f"missing target column {target_column!r}")
    labels = set(frame[target_column].unique())
    unknown = labels - set(THREE_CLASS_LABELS)
    if unknown:
        raise ValueError(f"unknown target labels: {sorted(map(str, unknown))}")
    return (
        frame[target_column]
        .map(THREE_CLASS_CODES)
        .astype("int8")
        .rename(THREE_CLASS_TARGET_NAME)
        .reset_index(drop=True)
    )


def enrolled_as_negative_target(
    frame: pd.DataFrame,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
) -> pd.Series:
    """Map ``Dropout=1`` and both ``Graduate`` and ``Enrolled`` to 0.

    This is the D-009 sensitivity target: it answers how much the primary
    exclusion of ambiguous ``Enrolled`` rows changes the binary task.
    """
    if target_column not in frame.columns:
        raise ValueError(f"missing target column {target_column!r}")
    mapping = {POSITIVE_LABEL: 1, NEGATIVE_LABEL: 0, **{label: 0 for label in EXCLUDED_LABELS}}
    labels = set(frame[target_column].unique())
    unknown = labels - set(mapping)
    if unknown:
        raise ValueError(f"unknown target labels: {sorted(map(str, unknown))}")
    return (
        frame[target_column].map(mapping).astype("int8").rename(TARGET_NAME).reset_index(drop=True)
    )


def binary_dropout_target(
    frame: pd.DataFrame,
    *,
    target_column: str = DEFAULT_TARGET_COLUMN,
    positive_label: str = POSITIVE_LABEL,
    negative_label: str = NEGATIVE_LABEL,
    excluded_labels: Iterable[str] = EXCLUDED_LABELS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a labeled frame into features and a binary dropout target.

    Positive class (1) is ``positive_label``; negative class (0) is
    ``negative_label``. Rows whose label is in ``excluded_labels`` are removed.
    The input frame is not modified; both outputs have a reset index.
    """
    if target_column not in frame.columns:
        raise ValueError(f"missing target column {target_column!r}")
    if positive_label == negative_label:
        raise ValueError("positive and negative labels must be distinct")

    excluded = set(excluded_labels)
    if positive_label in excluded or negative_label in excluded:
        raise ValueError("positive and negative labels must not be excluded")

    labels = set(frame[target_column].unique())
    unknown = labels - ({positive_label, negative_label} | excluded)
    if unknown:
        raise ValueError(f"unknown target labels: {sorted(unknown)}")

    selected = frame.loc[~frame[target_column].isin(excluded)]
    target = (
        selected[target_column]
        .map({positive_label: 1, negative_label: 0})
        .astype("int8")
        .rename(TARGET_NAME)
        .reset_index(drop=True)
    )
    features = selected.drop(columns=[target_column]).reset_index(drop=True)
    return features, target
