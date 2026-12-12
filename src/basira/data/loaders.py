"""UCI #697 "Predict Students' Dropout and Academic Success" loader.

Dataset: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
Predict Students' Dropout and Academic Success. UCI Machine Learning Repository.
DOI: 10.24432/C5MC89. License: CC BY 4.0.

The published CSV uses ``;`` separators, a UTF-8 BOM, and a stray trailing tab
in one header; the loader normalizes those artifacts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "Target"
POSITIVE_LABEL = "Dropout"
NEGATIVE_LABEL = "Graduate"
EXCLUDED_LABEL = "Enrolled"
KNOWN_LABELS = {POSITIVE_LABEL, NEGATIVE_LABEL, EXCLUDED_LABEL}


def read_uci697(path: str | Path) -> pd.DataFrame:
    """Read UCI #697, normalizing delimiters, BOM, and header whitespace."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"UCI #697 CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]

    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"missing target column {TARGET_COLUMN!r}")

    labels = set(frame[TARGET_COLUMN].unique())
    unknown = labels - KNOWN_LABELS
    if unknown:
        raise ValueError(f"unknown target labels: {sorted(unknown)}")

    return frame


def load_uci697_dropout(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load UCI #697 and return binary dropout features and target.

    Positive class (1) is ``Dropout``; negative class (0) is ``Graduate``.
    ``Enrolled`` rows are excluded because their final outcome is ambiguous.
    No feature engineering or scaling is performed.
    """
    frame = read_uci697(path)
    frame = frame[frame[TARGET_COLUMN] != EXCLUDED_LABEL]
    target = (frame[TARGET_COLUMN] == POSITIVE_LABEL).astype("int8")
    features = frame.drop(columns=[TARGET_COLUMN])
    target = target.rename("dropout").reset_index(drop=True)
    features = features.reset_index(drop=True)
    return features, target
