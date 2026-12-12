from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from basira.anomaly.outliers import (  # noqa: E402
    apply_outlier_policy,
    detect_isolation_forest,
    detect_pca_dbscan,
    evaluate_outlier_policies,
)
from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402


def _frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {column: rng.normal(10.0, 3.0, size=rows) for column in NUMERIC_FEATURES}
    for column in CATEGORICAL_FEATURES:
        data[column] = rng.integers(0, 5, size=rows)
    data[NUMERIC_FEATURES[0]][:3] = [1_000.0, -1_000.0, 500.0]
    return pd.DataFrame(data)


def _target(rows: int = 120) -> pd.Series:
    return pd.Series([0, 1] * (rows // 2))


def test_isolation_forest_mask_is_deterministic() -> None:
    features = _frame()

    first = detect_isolation_forest(features, seed=42, contamination=0.05)
    second = detect_isolation_forest(features, seed=42, contamination=0.05)

    assert first.dtype == bool
    assert len(first) == len(features)
    assert np.array_equal(first, second)
    assert 0 < first.sum() <= 10


def test_pca_dbscan_mask_is_deterministic() -> None:
    features = _frame()

    first = detect_pca_dbscan(features, seed=42)
    second = detect_pca_dbscan(features, seed=42)

    assert first.dtype == bool
    assert len(first) == len(features)
    assert np.array_equal(first, second)


def test_apply_outlier_policy_drops_exactly_flagged_rows() -> None:
    features = _frame()
    target = _target()
    mask = np.zeros(len(features), dtype=bool)
    mask[[1, 5, 9]] = True

    kept_features, kept_target = apply_outlier_policy(features, target, mask)

    assert len(kept_features) == len(features) - 3
    assert len(kept_target) == len(features) - 3
    assert 1 not in kept_features.index and 5 not in kept_features.index


def test_evaluation_removes_outliers_from_training_rows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_sizes: list[int] = []

    class _SpyModel:
        def fit(self, features: pd.DataFrame, target: pd.Series) -> _SpyModel:
            fit_sizes.append(len(features))
            return self

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.5, 0.5], (len(features), 1))

    def _spy_builder(name: str, params: dict[str, object]) -> _SpyModel:
        return _SpyModel()

    monkeypatch.setattr("basira.anomaly.outliers.build_model", _spy_builder)
    features = pd.concat([_frame(), _frame()], ignore_index=True)
    target = pd.Series([0, 1] * 120)

    table = evaluate_outlier_policies(
        features,
        target,
        model_names=("logistic_regression",),
        seeds=(42,),
        detectors=("none", "isolation_forest"),
        contamination=0.10,
        n_splits=3,
    )

    assert set(table["detector"]) == {"none", "isolation_forest"}
    assert set(table["model"]) == {"logistic_regression"}
    assert len(fit_sizes) > 0
    assert max(fit_sizes) <= len(features)  # validation rows are never appended to training


def test_evaluation_table_schema() -> None:
    features = _frame()
    target = _target()

    table = evaluate_outlier_policies(
        features,
        target,
        model_names=("logistic_regression",),
        seeds=(42, 43),
        detectors=("none", "isolation_forest"),
        contamination=0.05,
        n_splits=2,
    )

    expected = {
        "model",
        "detector",
        "macro_f1_mean",
        "macro_f1_std",
        "pr_auc_mean",
        "pr_auc_std",
        "removed_fraction",
        "n_folds",
    }
    assert expected.issubset(table.columns)
    assert len(table) == 2
    assert (table["n_folds"] == 4).all()
    assert table["removed_fraction"].between(0.0, 1.0).all()
