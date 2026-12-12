from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.pipelines.splitting import repeated_cv_splits, stratified_split  # noqa: E402


def _xy(n: int = 100) -> tuple[pd.DataFrame, pd.Series]:
    target = pd.Series([0] * 60 + [1] * 40)
    return pd.DataFrame({"x": range(n)}), target


def test_split_sizes_and_stratification() -> None:
    features, target = _xy()
    split = stratified_split(features, target, test_size=0.2, seed=42)

    assert (len(split.X_train), len(split.X_test)) == (80, 20)
    assert split.y_test.value_counts().to_dict() == {0: 12, 1: 8}


def test_split_is_deterministic() -> None:
    features, target = _xy()
    first = stratified_split(features, target, seed=42)
    second = stratified_split(features, target, seed=42)

    pd.testing.assert_frame_equal(first.X_train, second.X_train)
    pd.testing.assert_series_equal(first.y_train, second.y_train)


def test_repeated_cv_covers_each_seed_once() -> None:
    _, target = _xy()
    folds = repeated_cv_splits(target, seeds=(42, 43, 44), n_splits=5)

    assert len(folds) == 15
    for seed, train_index, validation_index in folds[:5]:
        assert seed == 42
        assert len(train_index) + len(validation_index) == 100
        assert not set(train_index) & set(validation_index)
