from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.evaluation.sensitivity import (  # noqa: E402
    evaluate_binary_sensitivity,
    evaluate_feature_variants,
    evaluate_multiclass_sensitivity,
)
from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402


def _binary_data(rows: int = 80) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for column in NUMERIC_FEATURES:
        data[column] = rng.normal(10.0, 2.0, size=rows)
    for column in CATEGORICAL_FEATURES:
        data[column] = rng.integers(1, 4, size=rows)
    features = pd.DataFrame(data)
    target = pd.Series([0, 1] * (rows // 2), name="dropout")
    return features, target


def test_evaluate_binary_sensitivity_returns_metrics_and_confusion() -> None:
    features, target = _binary_data()
    train = slice(0, 60)
    test = slice(60, 80)

    result = evaluate_binary_sensitivity(
        features.iloc[train],
        target.iloc[train],
        features.iloc[test],
        target.iloc[test],
        model_name="logistic_regression",
    )

    assert result["model"] == "logistic_regression"
    assert 0.0 <= result["macro_f1"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert sum(result[key] for key in ("tp", "fp", "tn", "fn")) == 20


def test_evaluate_multiclass_sensitivity_returns_per_class_and_confusion() -> None:
    features, _ = _binary_data(rows=90)
    target = pd.Series([0, 1, 2] * 30, name="outcome_3class")
    train = slice(0, 60)
    test = slice(60, 90)

    result = evaluate_multiclass_sensitivity(
        features.iloc[train],
        target.iloc[train],
        features.iloc[test],
        target.iloc[test],
        model_name="logistic_regression",
        labels=(0, 1, 2),
    )

    assert result["model"] == "logistic_regression"
    assert 0.0 <= result["metrics"]["macro_f1"] <= 1.0
    assert len(result["per_class"]) == 3
    assert np.asarray(result["confusion"]).shape == (3, 3)
    assert int(np.asarray(result["confusion"]).sum()) == 30


def test_evaluate_feature_variants_emits_one_row_per_fold_and_model() -> None:
    features, target = _binary_data()
    variants = {
        "base": (features, tuple(NUMERIC_FEATURES), tuple(CATEGORICAL_FEATURES)),
        "reduced": (features, tuple(NUMERIC_FEATURES[:4]), tuple(CATEGORICAL_FEATURES)),
    }

    table = evaluate_feature_variants(
        variants,
        target,
        model_params={"logistic_regression": {}},
        seeds=(42,),
        n_splits=2,
    )

    assert len(table) == 4
    assert set(table["variant"]) == {"base", "reduced"}
    assert set(table["model"]) == {"logistic_regression"}
    assert table["macro_f1"].between(0.0, 1.0).all()
    assert table["brier_score"].between(0.0, 1.0).all()


def test_evaluate_feature_variants_validates_inputs() -> None:
    features, target = _binary_data()

    with pytest.raises(ValueError, match="at least one variant"):
        evaluate_feature_variants({}, target, model_params={}, seeds=(42,), n_splits=2)
    with pytest.raises(ValueError, match="same length"):
        evaluate_feature_variants(
            {"base": (features, tuple(NUMERIC_FEATURES[:1]), ())},
            target.iloc[:-1],
            model_params={"logistic_regression": {}},
            seeds=(42,),
            n_splits=2,
        )
