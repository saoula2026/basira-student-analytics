"""Stage G robustness helpers: perturbation determinism and degradation deltas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.evaluation.robustness import (
    add_gaussian_noise,
    corrupt_category,
    degradation_table,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "grade": [10.0, 12.0, 14.0, 16.0],
            "age": [20.0, 21.0, 22.0, 23.0],
            "Course": [1, 2, 3, 4],
        }
    )


def test_noise_is_deterministic_and_zero_level_is_identity() -> None:
    frame = _frame()
    scales = frame[["grade", "age"]].std(ddof=1)
    first = add_gaussian_noise(frame, ["grade", "age"], levels=(0.0, 0.1), scales=scales, seed=42)
    second = add_gaussian_noise(frame, ["grade", "age"], levels=(0.0, 0.1), scales=scales, seed=42)
    pd.testing.assert_frame_equal(first[0.0], frame)
    pd.testing.assert_frame_equal(first[0.1], second[0.1])
    assert not np.allclose(first[0.1]["grade"].to_numpy(), frame["grade"].to_numpy())
    # Categorical / non-target columns untouched by noise.
    assert first[0.1]["Course"].tolist() == frame["Course"].tolist()


def test_noise_rejects_unknown_feature() -> None:
    with pytest.raises(ValueError, match="unknown"):
        add_gaussian_noise(
            _frame(), ["nope"], levels=(0.1,), scales=pd.Series({"nope": 1.0}), seed=1
        )


def test_corrupt_category_sets_unseen_value_only_there() -> None:
    frame = _frame()
    corrupted = corrupt_category(frame, "Course", unseen_value=9999)
    assert (corrupted["Course"] == 9999).all()
    assert corrupted["grade"].tolist() == frame["grade"].tolist()
    assert frame["Course"].tolist() == [1, 2, 3, 4]  # original untouched
    with pytest.raises(ValueError, match="unknown"):
        corrupt_category(frame, "nope", unseen_value=0)


def test_degradation_table_deltas_vs_clean() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    clean = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3, 0.6, 0.4])
    bad = np.full(8, 0.5)
    table = degradation_table(y, clean, {"noise_20pct": bad})
    assert list(table.columns) == [
        "scenario",
        "macro_f1",
        "pr_auc",
        "recall_pos",
        "brier_score",
        "delta_macro_f1",
        "delta_pr_auc",
    ]
    row = table.iloc[0]
    assert row["delta_macro_f1"] < 0
    clean_row = degradation_table(y, clean, {"clean": clean}).iloc[0]
    assert clean_row["delta_macro_f1"] == pytest.approx(0.0)
