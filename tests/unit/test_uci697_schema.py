from __future__ import annotations

import pandas as pd

from basira.data.schema import (
    UCI697_FEATURES,
    UCI697_FLOAT_FEATURES,
    UCI697_TARGET,
    build_uci697_schema,
)


def make_row() -> dict[str, object]:
    row: dict[str, object] = {
        name: (0.0 if name in UCI697_FLOAT_FEATURES else 0) for name in UCI697_FEATURES
    }
    row[UCI697_TARGET] = "Graduate"
    return row


def test_schema_accepts_valid_frame() -> None:
    frame = pd.DataFrame([make_row(), make_row()])

    validated = build_uci697_schema().validate(frame)

    assert len(validated) == 2


def test_schema_rejects_missing_column() -> None:
    frame = pd.DataFrame([make_row()]).drop(columns=[UCI697_FEATURES[0]])

    try:
        build_uci697_schema().validate(frame)
    except Exception as exc:
        assert "column" in str(exc).lower()
    else:
        raise AssertionError("schema accepted a frame with a missing column")


def test_schema_rejects_unknown_target_label() -> None:
    row = make_row()
    row[UCI697_TARGET] = "Withdrawn"
    frame = pd.DataFrame([row])

    try:
        build_uci697_schema().validate(frame)
    except Exception as exc:
        assert "Target" in str(exc) or "target" in str(exc).lower()
    else:
        raise AssertionError("schema accepted an unknown target label")


def test_schema_rejects_extra_column() -> None:
    frame = pd.DataFrame([make_row()])
    frame["source_dataset"] = "uci697"

    try:
        build_uci697_schema().validate(frame)
    except Exception as exc:
        assert "column" in str(exc).lower()
    else:
        raise AssertionError("schema accepted an unexpected column")
