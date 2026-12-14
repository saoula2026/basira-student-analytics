from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.data.cross_dataset import (  # noqa: E402
    HARMONIZED_FEATURES,
    evaluate_transfer,
)


def _tiny_transfer_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(7)
    features = pd.DataFrame({name: rng.normal(size=100) for name in HARMONIZED_FEATURES})
    target = pd.Series(
        (features["early_score"] + 0.5 * rng.normal(size=len(features)) > 0.0).astype(int)
    )
    return features, target


def test_evaluate_transfer_bootstrap_ci_brackets_point_estimates() -> None:
    features, target = _tiny_transfer_data()

    result = evaluate_transfer(
        features.iloc[:70],
        target.iloc[:70],
        features.iloc[70:],
        target.iloc[70:],
        seed=42,
        bootstrap=True,
        n_resamples=50,
    )

    for metric in ("macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy"):
        assert result[f"{metric}_low"] <= result[metric] <= result[f"{metric}_high"]


def test_evaluate_transfer_default_keeps_legacy_keys() -> None:
    features, target = _tiny_transfer_data()

    result = evaluate_transfer(
        features.iloc[:70],
        target.iloc[:70],
        features.iloc[70:],
        target.iloc[70:],
        seed=42,
    )

    assert "macro_f1_low" not in result
    assert set(result) == {
        "macro_f1",
        "pr_auc",
        "roc_auc",
        "recall_pos",
        "accuracy",
        "n_train",
        "n_test",
    }
