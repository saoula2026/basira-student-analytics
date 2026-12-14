"""Stage D diagnostic helpers: distributions, conditional SHAP, ablations, outliers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.evaluation.fairness_diagnostics import (
    conditional_shap_importance,
    feature_block_variants,
    outlier_profile_table,
    ranking_calibration_by_group,
    recall_by_flag,
    score_distribution_table,
)


def _groups(n: int = 40) -> dict[str, pd.Series]:
    return {"Scholarship holder": pd.Series([1] * (n // 2) + [0] * (n - n // 2))}


def test_score_distribution_splits_by_group_and_outcome() -> None:
    y = np.array([1] * 10 + [0] * 10 + [1] * 10 + [0] * 10)
    scores = np.concatenate(
        [
            np.linspace(0.1, 0.5, 10),
            np.linspace(0.0, 0.4, 10),
            np.linspace(0.6, 1.0, 10),
            np.linspace(0.5, 0.9, 10),
        ]
    )
    table = score_distribution_table(y, scores, _groups())
    holder_drop = table[(table["group"] == "1") & (table["outcome"] == 1)].iloc[0]
    assert holder_drop["n"] == 10
    assert holder_drop["median"] == pytest.approx(0.3)
    assert holder_drop["share_at_or_above_0.5"] == pytest.approx(0.1)
    non_holder_drop = table[(table["group"] == "0") & (table["outcome"] == 1)].iloc[0]
    assert non_holder_drop["median"] > holder_drop["median"]


def test_score_distribution_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        score_distribution_table(np.array([1, 0]), np.array([0.5]), _groups(2))


def test_ranking_calibration_reports_auc_and_calibration() -> None:
    rng = np.random.default_rng(3)
    n = 200
    scores = rng.uniform(0, 1, n)
    y = (rng.uniform(size=n) < scores).astype(int)
    groups = {"Scholarship holder": pd.Series([1] * 100 + [0] * 100)}
    table = ranking_calibration_by_group(y, scores, groups, min_rows=30)
    assert set(table["group"].astype(str)) == {"0", "1"}
    assert table["roc_auc"].between(0, 1).all()
    assert table["ece"].notna().all()


def test_conditional_shap_uses_only_subset_rows() -> None:
    names = ["num__a", "num__b"]
    groups = {"a": ["num__a"], "b": ["num__b"]}
    values = np.array([[10.0, 0.0], [10.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    mask = np.array([True, True, False, False])
    table = conditional_shap_importance(values, names, groups, mask)
    top = table.iloc[0]
    assert top["feature"] == "a"
    assert top["mean_abs_shap_share"] == pytest.approx(1.0)
    all_rows = conditional_shap_importance(values, names, groups, np.ones(4, dtype=bool))
    assert all_rows.iloc[0]["feature"] == "a"  # 10 avg vs 0.5 avg still a, shares differ
    assert table.iloc[0]["mean_abs_shap"] == pytest.approx(10.0)


def test_conditional_shap_rejects_empty_subset() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        conditional_shap_importance(
            np.ones((2, 1)), ["num__a"], {"a": ["num__a"]}, np.array([False, False])
        )


def test_feature_block_variants_drop_columns_and_validate() -> None:
    frame = pd.DataFrame({"a": [1], "scholarship": [1], "debtor": [0], "tuition": [1]})
    variants = feature_block_variants(
        frame,
        {
            "full": [],
            "drop_scholarship": ["scholarship"],
            "drop_financial": ["scholarship", "debtor", "tuition"],
        },
    )
    assert list(variants["full"].columns) == list(frame.columns)
    assert "scholarship" not in variants["drop_scholarship"].columns
    assert list(variants["drop_financial"].columns) == ["a"]
    with pytest.raises(ValueError, match="unknown columns"):
        feature_block_variants(frame, {"bad": ["nope"]})


def test_outlier_profile_counts_by_group_and_outcome() -> None:
    y = np.array([1, 1, 0, 0, 1, 0])
    scholarship = np.array([1, 1, 1, 0, 0, 0])
    flagged = np.array([True, False, True, False, False, True])
    table = outlier_profile_table(y, scholarship, flagged)
    holder_drop = table[(table["scholarship"] == 1) & (table["outcome"] == 1)].iloc[0]
    assert holder_drop["n"] == 2
    assert holder_drop["flagged_n"] == 1
    assert holder_drop["flag_rate"] == pytest.approx(0.5)


def test_recall_by_flag_binary_split() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1, 0.9, 0.1, 0.2, 0.3])
    flagged = np.array([True, True, False, False, True, True, False, False])
    result = recall_by_flag(y, scores, flagged)
    assert result["flagged"]["recall_pos"] == pytest.approx(0.5)
    assert result["unflagged"]["recall_pos"] == pytest.approx(0.5)
    assert result["flagged"]["n"] == 4
    assert result["unflagged"]["n"] == 4
