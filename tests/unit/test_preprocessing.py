from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from sklearn.linear_model import LogisticRegression  # noqa: E402

from basira.pipelines.preprocessing import build_pipeline  # noqa: E402


def test_pipeline_accepts_explicit_feature_lists() -> None:
    features = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0],
            "kind": ["a", "b", "a", "b"],
            "ignored": [9, 8, 7, 6],
        }
    )
    target = pd.Series([0, 1, 0, 1])
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=("kind",),
    )

    pipeline.fit(features, target)
    scores = pipeline.predict_proba(features)

    assert scores.shape == (4, 2)
    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    assert not any("ignored" in name for name in names)
    assert "num__amount" in names
    # Refined default: binary indicator keeps one column (drop="if_binary").
    assert "cat__kind_b" in names
    assert "cat__kind_a" not in names


def test_pipeline_supports_numeric_only_feature_lists() -> None:
    features = pd.DataFrame({"amount": [0.0, 1.0, 2.0, 3.0]})
    target = pd.Series([0, 1, 0, 1])
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        scale_numeric=True,
        numeric_features=("amount",),
        categorical_features=(),
    )

    pipeline.fit(features, target)

    assert pipeline.predict(features).shape == (4,)
