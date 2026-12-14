"""UCI #697 "Predict Students' Dropout and Academic Success" loader.

Dataset: Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
Predict Students' Dropout and Academic Success. UCI Machine Learning Repository.
DOI: 10.24432/C5MC89. License: CC BY 4.0.

The published CSV uses ``;`` separators, a UTF-8 BOM, and a stray trailing tab
in one header; the loader normalizes those artifacts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from basira.data.mapping import (
    DEFAULT_TARGET_COLUMN,
    EXCLUDED_LABELS,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    binary_dropout_target,
)

TARGET_COLUMN = DEFAULT_TARGET_COLUMN
KNOWN_LABELS = {POSITIVE_LABEL, NEGATIVE_LABEL} | set(EXCLUDED_LABELS)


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


def load_uci697_dropout(
    path: str | Path, *, apply_cutoff: bool = False
) -> tuple[pd.DataFrame, pd.Series]:
    """Load UCI #697 and return binary dropout features and target.

    Positive class (1) is ``Dropout``; negative class (0) is ``Graduate``.
    ``Enrolled`` rows are excluded because their final outcome is ambiguous.
    No feature engineering or scaling is performed.

    With ``apply_cutoff=True``, the 6 second-semester curricular columns are
    dropped so only features available at the end of the 1st semester remain.
    """
    frame = read_uci697(path)
    features, target = binary_dropout_target(
        frame,
        target_column=TARGET_COLUMN,
        positive_label=POSITIVE_LABEL,
        negative_label=NEGATIVE_LABEL,
        excluded_labels=EXCLUDED_LABELS,
    )
    if apply_cutoff:
        # Local import avoids a package cycle:
        # data/__init__ -> loaders -> features.prediction_point -> data.schema.
        from basira.features.prediction_point import select_prediction_point_features

        features = select_prediction_point_features(features)
    return features, target


def frame_hash(frame: pd.DataFrame) -> str:
    """Return a deterministic SHA-256 of a frame's values and column order."""
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sample_hash(features: pd.DataFrame, target: pd.Series, rows: int = 8) -> str:
    """Hash the first ``rows`` aligned feature/target rows for reproducibility checks."""
    sample = features.head(rows).copy()
    sample[target.name or "target"] = target.head(rows).to_numpy()
    return frame_hash(sample)
