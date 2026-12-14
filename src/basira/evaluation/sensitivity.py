"""Sensitivity evaluation: feature ablations and alternative target definitions.

All fitting happens on the supplied training rows. Test rows are only scored
once by the orchestrator; no threshold, feature, or model choice uses test
labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from basira.config import SEED
from basira.evaluation.metrics import compute_metrics, confusion_counts, multiclass_metrics
from basira.models.baselines import build_model
from basira.pipelines.splitting import repeated_cv_splits


def _positive_scores(pipeline: Any, features: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipeline.predict_proba(features))[:, 1]


def evaluate_binary_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    model_name: str,
    params: Mapping[str, Any] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Fit on train and score the held-out test rows once for a binary target."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same length")
    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have the same length")
    if len(X_test) == 0:
        raise ValueError("test rows must not be empty")

    pipeline = build_model(model_name, params).fit(X_train, y_train)
    scores = _positive_scores(pipeline, X_test)
    predictions = (scores >= threshold).astype(int)
    metrics = compute_metrics(np.asarray(y_test).astype(int), scores, threshold=threshold)
    counts = confusion_counts(np.asarray(y_test).astype(int), predictions)
    return {"model": model_name, **metrics, **counts}


def evaluate_multiclass_sensitivity(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    model_name: str,
    labels: Sequence[int],
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit on train and score the held-out test rows once for a multiclass target."""
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same length")
    if len(X_test) != len(y_test):
        raise ValueError("X_test and y_test must have the same length")
    if len(X_test) == 0:
        raise ValueError("test rows must not be empty")

    label_tuple = tuple(int(label) for label in labels)
    pipeline = build_model(model_name, params).fit(X_train, y_train)
    predictions = np.asarray(pipeline.predict(X_test)).astype(int)
    metrics = multiclass_metrics(np.asarray(y_test).astype(int), predictions, labels=label_tuple)

    label_index = {label: index for index, label in enumerate(label_tuple)}
    confusion = np.zeros((len(label_tuple), len(label_tuple)), dtype=int)
    for true_label, predicted_label in zip(
        np.asarray(y_test).astype(int), predictions, strict=False
    ):
        confusion[label_index[int(true_label)], label_index[int(predicted_label)]] += 1

    return {
        "model": model_name,
        "metrics": {key: value for key, value in metrics.items() if key != "per_class"},
        "per_class": metrics["per_class"],
        "confusion": confusion.tolist(),
        "labels": list(label_tuple),
    }


def evaluate_feature_variants(
    variants: Mapping[str, tuple[pd.DataFrame, Sequence[str], Sequence[str]]],
    y_train: pd.Series,
    *,
    model_params: Mapping[str, Mapping[str, Any] | None],
    seeds: Sequence[int] = (SEED,),
    n_splits: int = 5,
) -> pd.DataFrame:
    """Evaluate feature variants with repeated stratified CV on training rows only.

    ``variants`` maps a name to ``(features, numeric_columns, categorical_columns)``.
    Each variant may use a different frame; the target is aligned positionally.
    """
    if not variants:
        raise ValueError("at least one variant is required")
    if not model_params:
        raise ValueError("at least one model is required")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if len(y_train) == 0:
        raise ValueError("y_train must not be empty")

    target = y_train.to_numpy()
    rows: list[dict[str, Any]] = []
    for variant_name, (features, numeric, categorical) in variants.items():
        if len(features) != len(y_train):
            raise ValueError(f"variant {variant_name!r} and y_train must have the same length")
        numeric_columns = tuple(numeric)
        categorical_columns = tuple(categorical)
        if not numeric_columns and not categorical_columns:
            raise ValueError(f"variant {variant_name!r} has no features")
        missing = (set(numeric_columns) | set(categorical_columns)) - set(features.columns)
        if missing:
            raise ValueError(f"variant {variant_name!r} is missing columns: {sorted(missing)}")

        for model_name, params in model_params.items():
            folds = repeated_cv_splits(
                y_train, seeds=tuple(int(seed) for seed in seeds), n_splits=n_splits
            )
            for fold_index, (seed, train_index, validation_index) in enumerate(folds):
                pipeline = build_model(
                    model_name,
                    params,
                    numeric_features=numeric_columns,
                    categorical_features=categorical_columns,
                ).fit(features.iloc[train_index], y_train.iloc[train_index])
                scores = _positive_scores(pipeline, features.iloc[validation_index])
                metrics = compute_metrics(target[validation_index], scores)
                rows.append(
                    {
                        "variant": variant_name,
                        "model": model_name,
                        "seed": int(seed),
                        "fold": fold_index,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)
