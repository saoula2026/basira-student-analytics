from __future__ import annotations

import pandas as pd
import pytest

from basira.data.schema import UCI697_FEATURES, UCI697_FLOAT_FEATURES, UCI697_INT_FEATURES
from basira.data.validation import DataValidationError, validate_uci697


def make_valid_frame() -> pd.DataFrame:
    row: dict[str, object] = {name: 0 for name in UCI697_INT_FEATURES}
    row.update({name: 0.0 for name in UCI697_FLOAT_FEATURES})
    row["Target"] = "Graduate"
    return pd.DataFrame([row], columns=[*UCI697_FEATURES, "Target"])


def test_valid_frame_is_returned_unchanged() -> None:
    frame = make_valid_frame()

    validated = validate_uci697(frame)

    pd.testing.assert_frame_equal(validated, frame)


def test_missing_column_raises_data_validation_error() -> None:
    frame = make_valid_frame().drop(columns=["Age at enrollment"])

    with pytest.raises(DataValidationError, match="Age at enrollment"):
        validate_uci697(frame)


def test_extra_column_is_rejected() -> None:
    frame = make_valid_frame()
    frame["leak"] = 1

    with pytest.raises(DataValidationError, match="leak"):
        validate_uci697(frame)


def test_unknown_target_label_is_rejected() -> None:
    frame = make_valid_frame()
    frame["Target"] = "Withdrawn"

    with pytest.raises(DataValidationError):
        validate_uci697(frame)


def test_wrong_dtype_is_rejected() -> None:
    frame = make_valid_frame()
    frame["Age at enrollment"] = frame["Age at enrollment"].astype(str)

    with pytest.raises(DataValidationError):
        validate_uci697(frame)
