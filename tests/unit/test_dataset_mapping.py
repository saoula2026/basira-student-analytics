from __future__ import annotations

import pandas as pd
import pytest

from basira.data.mapping import binary_dropout_target


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [20, 21, 19, 22],
            "Target": ["Dropout", "Enrolled", "Graduate", "Dropout"],
        }
    )


def test_binary_target_excludes_enrolled_and_aligns_rows() -> None:
    features, target = binary_dropout_target(make_frame())

    assert list(features["Age"]) == [20, 19, 22]
    assert list(target) == [1, 0, 1]
    assert target.name == "dropout"
    assert target.dtype == "int8"
    assert "Target" not in features.columns
    assert features.index.tolist() == [0, 1, 2]
    assert target.index.tolist() == [0, 1, 2]


def test_mapping_does_not_mutate_input() -> None:
    frame = make_frame()
    original = frame.copy(deep=True)

    binary_dropout_target(frame)

    pd.testing.assert_frame_equal(frame, original)


def test_mapping_requires_target_column() -> None:
    with pytest.raises(ValueError, match="target column"):
        binary_dropout_target(pd.DataFrame({"Age": [20]}))


def test_mapping_rejects_unknown_labels() -> None:
    frame = pd.DataFrame({"Age": [20], "Target": ["Withdrawn"]})

    with pytest.raises(ValueError, match="unknown target labels"):
        binary_dropout_target(frame)


def test_mapping_rejects_overlapping_labels() -> None:
    with pytest.raises(ValueError, match="distinct"):
        binary_dropout_target(
            pd.DataFrame({"Target": ["Dropout"]}),
            positive_label="Dropout",
            negative_label="Dropout",
        )
