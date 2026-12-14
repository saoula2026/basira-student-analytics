"""Stratified train/test split and repeated CV indices (spec §4 T-202)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from basira.config import SEED


@dataclass(frozen=True)
class SplitData:
    """Aligned train/test features and targets."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def stratified_split(
    X: pd.DataFrame, y: pd.Series, *, test_size: float = 0.2, seed: int = SEED
) -> SplitData:
    """Split into stratified train/test sets with a fixed random seed."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y, shuffle=True
    )
    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def repeated_cv_splits(
    y: pd.Series, *, seeds: tuple[int, ...] = (42, 43, 44), n_splits: int = 5
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Return (seed, train_index, validation_index) for repeated stratified CV."""
    folds: list[tuple[int, np.ndarray, np.ndarray]] = []
    target = y.to_numpy()
    for seed in seeds:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds.extend(
            (seed, train_index, validation_index)
            for train_index, validation_index in splitter.split(np.zeros(len(target)), target)
        )
    return folds
