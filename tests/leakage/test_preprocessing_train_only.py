from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sklearn.linear_model import LogisticRegression  # noqa: E402

from basira.features.prediction_point import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from basira.pipelines.preprocessing import build_pipeline  # noqa: E402


def _frame(age: list[float], course: list[int]) -> pd.DataFrame:
    rows = len(age)
    data = {column: [0.0] * rows for column in NUMERIC_FEATURES}
    data.update({column: [0] * rows for column in CATEGORICAL_FEATURES})
    data["Age at enrollment"] = age
    data["Course"] = course
    return pd.DataFrame(data)


def _imputer_statistics(pipeline: object, column: str) -> float:
    imputer = (
        pipeline.named_steps["preprocess"]  # type: ignore[attr-defined]
        .named_transformers_["num"]
        .named_steps["imputer"]
    )
    return imputer.statistics_[list(NUMERIC_FEATURES).index(column)]


def test_preprocessor_statistics_come_from_train_only() -> None:
    train = _frame(age=[20.0, 21.0, 22.0], course=[1, 2, 1])
    target = pd.Series([0, 1, 0])
    pipeline = build_pipeline(LogisticRegression(max_iter=100), scale_numeric=True).fit(
        train, target
    )

    assert _imputer_statistics(pipeline, "Age at enrollment") == 21.0

    unseen = _frame(age=[1_000.0], course=[1])
    _ = pipeline.predict(unseen)

    assert _imputer_statistics(pipeline, "Age at enrollment") == 21.0


def test_refit_on_combined_data_changes_statistics() -> None:
    train = _frame(age=[20.0, 21.0, 22.0], course=[1, 2, 1])
    combined = _frame(age=[20.0, 21.0, 22.0, 1_000.0], course=[1, 2, 1, 1])

    train_pipeline = build_pipeline(LogisticRegression(max_iter=100), scale_numeric=True).fit(
        train, pd.Series([0, 1, 0])
    )
    combined_pipeline = build_pipeline(LogisticRegression(max_iter=100), scale_numeric=True).fit(
        combined, pd.Series([0, 1, 0, 1])
    )

    assert _imputer_statistics(train_pipeline, "Age at enrollment") == 21.0
    assert _imputer_statistics(combined_pipeline, "Age at enrollment") != 21.0
