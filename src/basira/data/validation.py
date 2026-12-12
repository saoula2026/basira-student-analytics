"""Validation wrappers that raise project-specific errors.

The pandera schema is the single source of truth for column names, dtypes,
nullability, and target labels; this module only adapts its errors.
"""

from __future__ import annotations

import pandas as pd
from pandera.errors import SchemaError, SchemaErrors

from basira.data.schema import build_uci697_schema


class DataValidationError(ValueError):
    """Raised when a dataset does not match its declared schema."""


def validate_uci697(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a raw UCI #697 frame against the strict schema.

    Returns the validated frame. Raises ``DataValidationError`` with the
    underlying failure cases when any column, dtype, or label is invalid.
    """
    try:
        return build_uci697_schema().validate(frame, lazy=True)
    except (SchemaError, SchemaErrors) as exc:
        raise DataValidationError(f"UCI #697 schema validation failed:\n{exc}") from exc
