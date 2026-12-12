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
