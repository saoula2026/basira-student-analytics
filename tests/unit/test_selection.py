from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from basira.evaluation.selection import model_size, select_model  # noqa: E402
from basira.pipelines.preprocessing import build_pipeline  # noqa: E402


def _xy() -> tuple[pd.DataFrame, pd.Series]:
    features = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    target = pd.Series([0, 1, 0, 1, 0, 1])
    return features, target


def test_model_size_counts_linear_coefficients() -> None:
    features, target = _xy()
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("x",),
        categorical_features=(),
    ).fit(features, target)
    model = pipeline.named_steps["model"]

    assert model_size(pipeline) == model.coef_.size + model.intercept_.size


def test_model_size_counts_tree_nodes() -> None:
    features, target = _xy()
    pipeline = build_pipeline(
        RandomForestClassifier(n_estimators=3, random_state=42),
        scale_numeric=False,
        numeric_features=("x",),
        categorical_features=(),
    ).fit(features, target)

    expected = sum(tree.tree_.node_count for tree in pipeline.named_steps["model"].estimators_)
    assert model_size(pipeline) == expected
    assert model_size(pipeline) > 0


def test_model_size_counts_booster_nodes() -> None:
    features, target = _xy()
    pipeline = build_pipeline(
        XGBClassifier(n_estimators=3, max_depth=2, random_state=42),
        scale_numeric=False,
        numeric_features=("x",),
        categorical_features=(),
    ).fit(features, target)

    assert model_size(pipeline) > 0


def test_selection_prefers_cheaper_model_within_tolerance() -> None:
    summary = pd.DataFrame(
        {
            "model": ["logistic_regression", "random_forest", "xgboost"],
            "cv_macro_f1_mean": [0.900, 0.898, 0.899],
            "cv_macro_f1_std": [0.010, 0.010, 0.010],
            "fit_seconds": [0.5, 1.0, 0.2],
        }
    )

    decision = select_model(summary, tolerance_std=1.0)

    assert decision["model"] == "xgboost"
    assert set(decision["eligible"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert "0.900" in decision["reason"]


def test_selection_rejects_models_outside_tolerance() -> None:
    summary = pd.DataFrame(
        {
            "model": ["logistic_regression", "random_forest"],
            "cv_macro_f1_mean": [0.900, 0.850],
            "cv_macro_f1_std": [0.010, 0.010],
            "fit_seconds": [0.5, 0.1],
        }
    )

    decision = select_model(summary, tolerance_std=1.0)

    assert decision["model"] == "logistic_regression"
    assert decision["eligible"] == ["logistic_regression"]


def test_selection_ties_follow_summary_order() -> None:
    summary = pd.DataFrame(
        {
            "model": ["random_forest", "logistic_regression"],
            "cv_macro_f1_mean": [0.900, 0.900],
            "cv_macro_f1_std": [0.010, 0.010],
            "fit_seconds": [0.5, 0.5],
        }
    )

    decision = select_model(summary, tolerance_std=1.0)

    assert decision["model"] == "random_forest"
