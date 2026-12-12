from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from basira.explain.shap_analysis import (  # noqa: E402
    aggregate_importance,
    explain_model,
    local_drivers,
    rank_stability,
)
from basira.pipelines.preprocessing import build_pipeline  # noqa: E402

TRANSFORMED = ["num__age", "cat__course_a", "cat__course_b", "num__grade"]
GROUPS = {
    "age": ["num__age"],
    "course": ["cat__course_a", "cat__course_b"],
    "grade": ["num__grade"],
}


def test_aggregate_importance_sums_onehot_columns_before_mean_abs() -> None:
    values = np.array(
        [
            [1.0, -2.0, 3.0, 0.5],
            [-1.0, 2.0, -1.0, -0.5],
            [2.0, 0.0, 0.0, 2.0],
        ]
    )

    table = aggregate_importance(values, TRANSFORMED, GROUPS)

    assert list(table.columns) == ["feature", "mean_abs_shap"]
    assert table["feature"].tolist() == ["age", "grade", "course"]
    assert table["mean_abs_shap"].tolist() == pytest.approx([4.0 / 3.0, 1.0, 2.0 / 3.0])


def test_aggregate_importance_rejects_unknown_transformed_column() -> None:
    values = np.ones((2, len(TRANSFORMED)))

    with pytest.raises(ValueError, match="unknown"):
        aggregate_importance(values, TRANSFORMED, {"age": ["num__missing"]})


def test_rank_stability_is_one_for_identical_rankings() -> None:
    first = pd.Series([3.0, 2.0, 1.0], index=["age", "grade", "course"])
    second = pd.Series([30.0, 20.0, 10.0], index=["age", "grade", "course"])

    assert rank_stability([first, second]) == pytest.approx(1.0)


def test_rank_stability_is_negative_for_reversed_rankings() -> None:
    first = pd.Series([3.0, 2.0, 1.0], index=["age", "grade", "course"])
    reversed_ranking = pd.Series([1.0, 2.0, 3.0], index=["age", "grade", "course"])

    assert rank_stability([first, reversed_ranking]) == pytest.approx(-1.0)


def test_local_drivers_aggregates_and_excludes_zero_contributions() -> None:
    row = np.array([1.0, -1.0, 1.0, 0.0])

    drivers = local_drivers(row, TRANSFORMED, GROUPS, top_k=5)

    assert drivers == [("age", pytest.approx(1.0))]


def test_local_drivers_orders_by_absolute_contribution() -> None:
    row = np.array([1.0, -2.0, 3.0, -0.5])

    drivers = local_drivers(row, TRANSFORMED, GROUPS, top_k=2)

    assert [name for name, _ in drivers] == ["age", "course"]


def _tiny_xy() -> tuple[pd.DataFrame, pd.Series]:
    features = pd.DataFrame(
        {
            "amount": np.linspace(0.0, 5.5, 12),
            "score": np.linspace(5.0, 0.5, 12),
            "kind": ["a", "b"] * 6,
        }
    )
    target = pd.Series([0, 1] * 6)
    return features, target


def _pipeline(estimator: object, *, scale_numeric: bool):
    return build_pipeline(
        estimator,  # type: ignore[arg-type]
        scale_numeric=scale_numeric,
        numeric_features=("amount", "score"),
        categorical_features=("kind",),
    )


def test_explain_logistic_regression_returns_positive_class_values() -> None:
    features, target = _tiny_xy()
    pipeline = _pipeline(LogisticRegression(max_iter=1000), scale_numeric=True).fit(
        features, target
    )

    values, names = explain_model(pipeline, features, model_name="logistic_regression")

    assert values.shape == (12, 4)
    assert names == ["num__amount", "num__score", "cat__kind_a", "cat__kind_b"]
    assert np.isfinite(values).all()


def test_explain_random_forest_returns_positive_class_values() -> None:
    features, target = _tiny_xy()
    pipeline = _pipeline(
        RandomForestClassifier(n_estimators=5, random_state=42), scale_numeric=False
    ).fit(features, target)

    values, names = explain_model(pipeline, features, model_name="random_forest")

    assert values.shape == (12, 4)
    assert names == ["num__amount", "num__score", "cat__kind_a", "cat__kind_b"]
    assert np.isfinite(values).all()


def test_explain_xgboost_returns_positive_class_values() -> None:
    features, target = _tiny_xy()
    pipeline = _pipeline(
        XGBClassifier(
            n_estimators=3,
            max_depth=2,
            random_state=42,
            eval_metric="logloss",
        ),
        scale_numeric=False,
    ).fit(features, target)

    values, names = explain_model(pipeline, features, model_name="xgboost")

    assert values.shape == (12, 4)
    assert names == ["num__amount", "num__score", "cat__kind_a", "cat__kind_b"]
    assert np.isfinite(values).all()
