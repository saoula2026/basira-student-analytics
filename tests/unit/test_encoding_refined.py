from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sklearn.linear_model import LogisticRegression  # noqa: E402

from basira.features.prediction_point import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REDUNDANT_FEATURES,
)
from basira.pipelines.preprocessing import build_pipeline  # noqa: E402


def _fit_names(pipeline: object) -> list[str]:
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())  # type: ignore[attr-defined]


def test_refined_drops_binary_complement_column() -> None:
    frame = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0], "flag": [0, 1, 0, 1]})
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=("flag",),
        encoding="refined",
    ).fit(frame, pd.Series([0, 1, 0, 1]))

    names = _fit_names(pipeline)
    assert "cat__flag_1" in names
    assert "cat__flag_0" not in names


def test_legacy_keeps_both_binary_columns() -> None:
    frame = pd.DataFrame({"amount": [1.0, 2.0, 3.0, 4.0], "flag": [0, 1, 0, 1]})
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=("flag",),
        encoding="legacy",
    ).fit(frame, pd.Series([0, 1, 0, 1]))

    names = _fit_names(pipeline)
    assert "cat__flag_0" in names
    assert "cat__flag_1" in names


def test_refined_ordinal_feature_is_single_numeric_column() -> None:
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0],
            "Application order": [1, 2, 3, 1],
        }
    )
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=("Application order",),
        encoding="refined",
    ).fit(frame, pd.Series([0, 1, 0, 1]))

    names = _fit_names(pipeline)
    assert "num__Application order" in names
    assert not any(name.startswith("cat__Application order") for name in names)


def test_explicit_empty_ordinal_override_keeps_categorical() -> None:
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0],
            "Application order": [1, 2, 3, 1],
        }
    )
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=("Application order",),
        ordinal_features=(),
        encoding="refined",
    ).fit(frame, pd.Series([0, 1, 0, 1]))

    names = _fit_names(pipeline)
    assert "num__Application order" not in names
    assert any(name.startswith("cat__Application order") for name in names)


def test_refined_excludes_redundant_international_from_model_features() -> None:
    assert "International" in REDUNDANT_FEATURES
    rows = 8
    frame = pd.DataFrame(
        {
            **{column: [float(i) for i in range(rows)] for column in NUMERIC_FEATURES},
            **{column: [i % 2 for i in range(rows)] for column in CATEGORICAL_FEATURES},
        }
    )
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000), scale_numeric=True, encoding="refined"
    ).fit(frame, pd.Series([0, 1] * (rows // 2)))

    names = _fit_names(pipeline)
    assert not any("International" in name for name in names)
    # Input schema is unchanged: the redundant column is still accepted.
    assert pipeline.predict_proba(frame).shape == (rows, 2)


def test_zero_grade_is_preserved_not_imputed() -> None:
    frame = pd.DataFrame({"Curricular units 1st sem (grade)": [0.0, 0.0, 10.0, 20.0]})
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=False,
        numeric_features=("Curricular units 1st sem (grade)",),
        categorical_features=(),
        encoding="refined",
    ).fit(frame, pd.Series([0, 0, 1, 1]))

    transformed = pipeline.named_steps["preprocess"].transform(frame)
    values = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert values[:2, 0].tolist() == [0.0, 0.0]


def test_unknown_encoding_raises() -> None:
    with pytest.raises(ValueError, match="encoding"):
        build_pipeline(
            LogisticRegression(max_iter=100),
            scale_numeric=True,
            numeric_features=("amount",),
            categorical_features=(),
            encoding="unknown",
        )
