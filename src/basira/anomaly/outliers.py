"""Outlier detectors and train-only removal experiments (RQ1, D-003)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from basira.config import SEED
from basira.evaluation.metrics import compute_metrics
from basira.features.prediction_point import NUMERIC_FEATURES
from basira.models.baselines import build_model
from basira.pipelines.splitting import repeated_cv_splits

DETECTOR_NAMES: tuple[str, ...] = ("none", "isolation_forest", "pca_dbscan")


def _numeric_matrix(features: pd.DataFrame) -> np.ndarray:
    """Impute and standardize the numeric feature block (fit on the given rows).

    Callers must pass training rows only; the detectors never see validation or
    test rows when they are fitted inside a CV loop.
    """
    columns = [column for column in NUMERIC_FEATURES if column in features.columns]
    if not columns:
        raise ValueError("outlier detection requires at least one numeric feature")
    values = features.loc[:, columns].to_numpy(dtype=float)
    imputed = SimpleImputer(strategy="median").fit_transform(values)
    return StandardScaler().fit_transform(imputed)


def detect_isolation_forest(
    features: pd.DataFrame, *, seed: int = SEED, contamination: float = 0.05
) -> np.ndarray:
    """Flag rows with an Isolation Forest fitted on ``features``.

    Returns a boolean array aligned with ``features`` where ``True`` marks a
    suspected outlier. The detector must be fitted on training rows only.
    """
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    return np.asarray(model.fit_predict(_numeric_matrix(features)) == -1)


def detect_pca_dbscan(
    features: pd.DataFrame,
    *,
    seed: int = SEED,
    variance: float = 0.90,
    min_samples: int = 5,
    eps_quantile: float = 0.95,
) -> np.ndarray:
    """Flag DBSCAN noise after PCA, with ``eps`` set from a k-distance quantile.

    Fitting on standardized numeric features only (D-003); callers pass
    training rows only.
    """
    matrix = _numeric_matrix(features)
    if len(matrix) < 2:
        return np.zeros(len(matrix), dtype=bool)

    reduced = PCA(n_components=variance, random_state=seed).fit_transform(matrix)
    distances = pairwise_distances(reduced)
    neighbours = min(min_samples, len(reduced) - 1)
    kth_distance = np.sort(distances, axis=1)[:, neighbours]
    eps = float(np.quantile(kth_distance, eps_quantile))

    labels = DBSCAN(eps=max(eps, np.finfo(float).eps), min_samples=min_samples).fit_predict(reduced)
    return np.asarray(labels == -1)


def apply_outlier_policy(
    features: pd.DataFrame, target: pd.Series, mask: np.ndarray
) -> tuple[pd.DataFrame, pd.Series]:
    """Drop ``mask``-flagged rows from features and target, preserving index."""
    if len(features) != len(mask) or len(target) != len(mask):
        raise ValueError("features, target, and mask must have the same length")
    keep = ~np.asarray(mask, dtype=bool)
    return features.loc[keep].copy(), target.loc[keep].copy()


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean()) if len(array) else float("nan")
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return mean, std


def _fold_masks(
    features: pd.DataFrame,
    *,
    detector_names: Sequence[str],
    seed: int,
    contamination: float,
    variance: float,
    min_samples: int,
    eps_quantile: float,
) -> dict[str, np.ndarray]:
    masks = {"none": np.zeros(len(features), dtype=bool)}
    if "isolation_forest" in detector_names:
        masks["isolation_forest"] = detect_isolation_forest(
            features, seed=seed, contamination=contamination
        )
    if "pca_dbscan" in detector_names:
        masks["pca_dbscan"] = detect_pca_dbscan(
            features,
            seed=seed,
            variance=variance,
            min_samples=min_samples,
            eps_quantile=eps_quantile,
        )
    return masks


def evaluate_outlier_policies(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    model_names: Sequence[str] = ("logistic_regression", "random_forest"),
    seeds: Sequence[int] = (SEED, 43, 44),
    detectors: Sequence[str] = DETECTOR_NAMES,
    contamination: float = 0.05,
    n_splits: int = 5,
    variance: float = 0.90,
    min_samples: int = 5,
    eps_quantile: float = 0.95,
    params: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Compare outlier policies with repeated stratified CV on training rows.

    Detectors are fitted inside each training fold and only flagged training
    rows are removed; validation rows always keep their full size.
    """
    detector_names = tuple(detectors)
    unknown = set(detector_names) - set(DETECTOR_NAMES)
    if unknown:
        raise ValueError(f"unknown detectors {sorted(unknown)}; expected {DETECTOR_NAMES}")
    if len(features) != len(target):
        raise ValueError("features and target must have the same length")

    metric_values: dict[tuple[str, str], dict[str, list[float]]] = {}
    removed_totals: dict[str, list[float]] = {}

    for seed in seeds:
        folds = repeated_cv_splits(target, seeds=(int(seed),), n_splits=n_splits)
        for _, train_index, validation_index in folds:
            X_train = features.iloc[train_index]
            y_train = target.iloc[train_index]
            X_validation = features.iloc[validation_index]
            y_validation = target.iloc[validation_index].to_numpy()

            masks = _fold_masks(
                X_train,
                detector_names=detector_names,
                seed=int(seed),
                contamination=contamination,
                variance=variance,
                min_samples=min_samples,
                eps_quantile=eps_quantile,
            )

            for model_name in model_names:
                for detector in detector_names:
                    mask = masks[detector]
                    kept_features, kept_target = apply_outlier_policy(X_train, y_train, mask)
                    if len(kept_target) == 0 or kept_target.nunique() < 2:
                        continue
                    model_params = dict((params or {}).get(model_name, {}))
                    pipeline = build_model(model_name, model_params).fit(kept_features, kept_target)
                    scores = np.asarray(pipeline.predict_proba(X_validation))[:, 1]
                    metrics = compute_metrics(y_validation, scores)

                    bucket = metric_values.setdefault(
                        (model_name, detector),
                        {"macro_f1": [], "pr_auc": []},
                    )
                    bucket["macro_f1"].append(metrics["macro_f1"])
                    bucket["pr_auc"].append(metrics["pr_auc"])
                    removed_totals.setdefault(detector, []).append(float(mask.sum() / len(mask)))

    rows: list[dict[str, Any]] = []
    for (model_name, detector), bucket in sorted(metric_values.items()):
        macro_f1_mean, macro_f1_std = _mean_std(bucket["macro_f1"])
        pr_auc_mean, pr_auc_std = _mean_std(bucket["pr_auc"])
        rows.append(
            {
                "model": model_name,
                "detector": detector,
                "macro_f1_mean": macro_f1_mean,
                "macro_f1_std": macro_f1_std,
                "pr_auc_mean": pr_auc_mean,
                "pr_auc_std": pr_auc_std,
                "removed_fraction": float(np.mean(removed_totals.get(detector, [0.0]))),
                "n_folds": len(bucket["macro_f1"]),
            }
        )
    return pd.DataFrame(rows)
