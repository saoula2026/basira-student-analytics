from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.explain.shap_analysis import (
    bootstrap_importance_ci,
    bootstrap_rank_stability,
    normalize_importance,
    select_explanation_cases,
    shap_scale,
)

TRANSFORMED = ["num__a", "num__b"]
GROUPS = {"a": ["num__a"], "b": ["num__b"]}


def test_normalize_importance_adds_shares_summing_to_one() -> None:
    table = pd.DataFrame(
        {
            "feature": ["a", "b", "c"],
            "mean_abs_shap": [2.0, 1.0, 1.0],
        }
    )

    normalized = normalize_importance(table)

    assert list(normalized.columns) == ["feature", "mean_abs_shap", "mean_abs_shap_share"]
    assert normalized["mean_abs_shap_share"].sum() == pytest.approx(1.0)
    assert normalized["feature"].tolist() == ["a", "b", "c"]
    assert normalized["mean_abs_shap_share"].tolist() == pytest.approx([0.5, 0.25, 0.25])


def test_normalize_importance_rejects_zero_total() -> None:
    table = pd.DataFrame({"feature": ["a"], "mean_abs_shap": [0.0]})

    with pytest.raises(ValueError, match="zero"):
        normalize_importance(table)


def test_bootstrap_importance_ci_brackets_shares() -> None:
    values = np.array(
        [
            [1.0, 0.5],
            [1.0, 0.5],
            [-1.0, 0.5],
            [1.0, -0.5],
        ]
    )

    table = bootstrap_importance_ci(
        values,
        TRANSFORMED,
        GROUPS,
        n_resamples=50,
        seed=7,
    )

    assert list(table.columns) == [
        "feature",
        "mean_abs_shap",
        "mean_abs_shap_share",
        "share_low",
        "share_high",
    ]
    assert set(table["feature"]) == {"a", "b"}
    assert table["mean_abs_shap_share"].sum() == pytest.approx(1.0)
    for row in table.itertuples(index=False):
        assert 0.0 <= row.share_low <= row.mean_abs_shap_share <= row.share_high <= 1.0


def test_bootstrap_rank_stability_is_one_for_constant_rankings() -> None:
    values = np.array([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])

    result = bootstrap_rank_stability(
        values,
        TRANSFORMED,
        GROUPS,
        n_resamples=25,
        seed=7,
    )

    assert result["mean_spearman"] == pytest.approx(1.0)
    assert result["low"] == pytest.approx(1.0)
    assert result["high"] == pytest.approx(1.0)
    assert result["min"] == pytest.approx(1.0)
    assert result["n_resamples"] == 25


def test_select_explanation_cases_uses_scores_only() -> None:
    scores = np.array([0.10, 0.49, 0.80, 0.20])

    positions = select_explanation_cases(scores)

    assert positions == {"highest_risk": 2, "borderline_risk": 1, "lowest_risk": 0}


def test_select_explanation_cases_rejects_empty_or_non_finite_scores() -> None:
    with pytest.raises(ValueError, match="at least one"):
        select_explanation_cases(np.array([]))
    with pytest.raises(ValueError, match="finite"):
        select_explanation_cases(np.array([0.2, np.nan]))


def test_shap_scale_documents_model_output_units() -> None:
    assert shap_scale("logistic_regression") == "log_odds"
    assert shap_scale("random_forest") == "probability"
    assert shap_scale("xgboost") == "margin"
    assert shap_scale("unknown_model") == "raw"
