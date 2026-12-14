"""Typed dataset loaders and validation.

Phase 1 uses the UCI #697 dataset (CC BY 4.0). Loading, label mapping, and
schema validation only; cleaning and preprocessing belong to later stages and
must stay leakage-safe.
"""

from basira.data.loaders import (
    frame_hash,
    load_uci697_dropout,
    read_uci697,
    sample_hash,
)
from basira.data.validation import DataValidationError, validate_uci697

__all__ = [
    "DataValidationError",
    "frame_hash",
    "load_uci697_dropout",
    "read_uci697",
    "sample_hash",
    "validate_uci697",
]
