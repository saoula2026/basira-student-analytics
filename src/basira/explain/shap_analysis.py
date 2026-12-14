"""Model-agnostic SHAP aggregation for RQ4/RQ5.

All functions operate on the transformed feature space produced by the fitted
preprocessing pipeline. Signed SHAP values are summed across the one-hot
columns belonging to an original feature before absolute values are averaged,
so a categorical feature contributes one signed value per student.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def _group_indices(
    transformed_names: Sequence[str], groups: Mapping[str, Sequence[str]]
) -> dict[str, list[int]]:
    if not groups:
        raise ValueError("groups must contain at least one original feature")
    name_to_index = {str(name): index for index, name in enumerate(transformed_names)}
    indices: dict[str, list[int]] = {}
    seen: set[str] = set()

    for feature, columns in groups.items():
        if not columns:
            raise ValueError(f"feature {feature!r} has no transformed columns")
        unknown = [str(column) for column in columns if str(column) not in name_to_index]
        if unknown:
            raise ValueError(f"unknown transformed columns for feature {feature!r}: {unknown}")
        duplicates = [str(column) for column in columns if str(column) in seen]
        if duplicates:
            raise ValueError(f"transformed columns assigned to multiple features: {duplicates}")
        seen.update(str(column) for column in columns)
        indices[str(feature)] = [name_to_index[str(column)] for column in columns]
    return indices


def aggregate_importance(
    values: np.ndarray,
    transformed_names: list[str],
    groups: dict[str, list[str]],
) -> pd.DataFrame:
    """Aggregate transformed SHAP values to original-feature importance.

    For each original feature, one-hot columns are summed signed per row and
    the mean absolute summed contribution is reported.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("values must be a 2D array aligned with transformed_names")
    if array.shape[1] != len(transformed_names):
        raise ValueError("values second dimension must match transformed_names length")
    if len(array) == 0:
        raise ValueError("values must contain at least one row")

    indices = _group_indices(transformed_names, groups)
    rows: list[dict[str, Any]] = []
    for order, (feature, columns) in enumerate(indices.items()):
        signed = array[:, columns].sum(axis=1)
        rows.append(
            {
                "feature": feature,
                "mean_abs_shap": float(np.mean(np.abs(signed))),
                "_order": order,
            }
        )

    rows.sort(key=lambda row: (-row["mean_abs_shap"], row["_order"]))
    return pd.DataFrame(rows).drop(columns=["_order"]).reset_index(drop=True)


def normalize_importance(importance: pd.DataFrame) -> pd.DataFrame:
    """Add a share column so rankings are comparable across model families.

    Raw SHAP magnitudes are in different units for linear log-odds models and
    tree explainers. Dividing by the total mean absolute SHAP yields a
    dimensionless share that can be compared across models; raw values remain
    useful only within one model.
    """
    required = {"feature", "mean_abs_shap"}
    missing = required.difference(importance.columns)
    if missing:
        raise ValueError(f"importance is missing required columns: {sorted(missing)}")
    frame = importance.copy()
    values = pd.to_numeric(frame["mean_abs_shap"], errors="coerce")
    if values.isna().any() or (values < 0).any():
        raise ValueError("mean_abs_shap must be finite and non-negative")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("mean_abs_shap total must be greater than zero")
    frame["mean_abs_shap_share"] = values / total
    return (
        frame[["feature", "mean_abs_shap", "mean_abs_shap_share"]]
        .sort_values("mean_abs_shap", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def bootstrap_importance_ci(
    values: np.ndarray,
    transformed_names: list[str],
    groups: dict[str, list[str]],
    *,
    n_resamples: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap evaluation-row uncertainty for feature importance shares.

    SHAP values are held fixed and rows are resampled; this isolates how much
    the importance ranking depends on the explanation sample. It does not
    refit the model (see ``bootstrap_rank_stability`` for ranking variation).
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    array = np.asarray(values, dtype=float)
    full = aggregate_importance(array, transformed_names, groups)
    full_values = full.set_index("feature")["mean_abs_shap"].astype(float)
    total = float(full_values.sum())
    if total <= 0.0:
        raise ValueError("mean_abs_shap total must be greater than zero")

    rng = np.random.default_rng(seed)
    share_samples: dict[str, list[float]] = {str(feature): [] for feature in full_values.index}
    for _ in range(n_resamples):
        indices = rng.integers(0, len(array), size=len(array))
        resampled = aggregate_importance(array[indices], transformed_names, groups)
        series = resampled.set_index("feature")["mean_abs_shap"].astype(float)
        resampled_total = float(series.sum())
        if resampled_total <= 0.0:
            continue
        for feature in share_samples:
            share_samples[feature].append(float(series.get(feature, 0.0) / resampled_total))

    rows: list[dict[str, Any]] = []
    for feature, point in full_values.items():
        point_share = float(point / total)
        samples = share_samples[str(feature)]
        if samples:
            low = float(np.percentile(samples, 2.5))
            high = float(np.percentile(samples, 97.5))
        else:
            low = high = float("nan")
        rows.append(
            {
                "feature": str(feature),
                "mean_abs_shap": float(point),
                "mean_abs_shap_share": point_share,
                "share_low": min(low, point_share) if np.isfinite(low) else low,
                "share_high": max(high, point_share) if np.isfinite(high) else high,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def _spearman(first: pd.Series, second: pd.Series) -> float:
    common = first.index.intersection(second.index)
    if len(common) < 2:
        return 0.0
    left = first.loc[common].astype(float)
    right = second.loc[common].astype(float)
    left_ranks = left.rank(method="average").to_numpy(dtype=float)
    right_ranks = right.rank(method="average").to_numpy(dtype=float)
    if np.std(left_ranks) == 0.0 or np.std(right_ranks) == 0.0:
        return 1.0 if np.array_equal(left_ranks, right_ranks) else 0.0
    correlation = float(np.corrcoef(left_ranks, right_ranks)[0, 1])
    return float(np.clip(correlation, -1.0, 1.0))


def rank_stability(rankings: list[pd.Series]) -> float:
    """Return the mean pairwise Spearman correlation between rankings."""
    if len(rankings) < 2:
        return 1.0
    correlations = [_spearman(first, second) for first, second in combinations(rankings, 2)]
    return float(np.mean(correlations)) if correlations else 1.0


def bootstrap_rank_stability(
    values: np.ndarray,
    transformed_names: list[str],
    groups: dict[str, list[str]],
    *,
    n_resamples: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap row-sampling stability of the global importance ranking.

    The fitted SHAP values are held fixed; only the explanation rows vary. The
    returned interval describes sampling stability, not model-refit or
    cross-cohort stability.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    array = np.asarray(values, dtype=float)
    full = aggregate_importance(array, transformed_names, groups)
    reference = full.set_index("feature")["mean_abs_shap"].astype(float)
    rng = np.random.default_rng(seed)
    correlations: list[float] = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(array), size=len(array))
        resampled = aggregate_importance(array[indices], transformed_names, groups)
        ranking = resampled.set_index("feature")["mean_abs_shap"].astype(float)
        correlations.append(rank_stability([reference, ranking]))

    if not correlations:
        return {
            "mean_spearman": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "min": float("nan"),
            "n_resamples": 0,
        }
    return {
        "mean_spearman": float(np.mean(correlations)),
        "low": float(np.percentile(correlations, 2.5)),
        "high": float(np.percentile(correlations, 97.5)),
        "min": float(np.min(correlations)),
        "n_resamples": len(correlations),
    }


_SHAP_SCALES = {
    "logistic_regression": "log_odds",
    "random_forest": "probability",
    "xgboost": "margin",
}


def shap_scale(model_name: str) -> str:
    """Return the native output scale of the model's SHAP explanation."""
    return _SHAP_SCALES.get(str(model_name), "raw")


def select_explanation_cases(scores: np.ndarray, *, center: float = 0.5) -> dict[str, int]:
    """Select illustrative score extremes without using observed labels.

    The selection depends only on predicted probabilities: highest risk,
    closest to the decision threshold, and lowest risk. Observed outcomes may
    be attached afterwards for disclosure, but must not choose the rows.
    """
    values = np.asarray(scores, dtype=float)
    if len(values) == 0:
        raise ValueError("scores must contain at least one row")
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    return {
        "highest_risk": int(np.argmax(values)),
        "borderline_risk": int(np.argmin(np.abs(values - float(center)))),
        "lowest_risk": int(np.argmin(values)),
    }


def local_drivers(
    values_row: np.ndarray,
    transformed_names: list[str],
    groups: dict[str, list[str]],
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return the largest signed original-feature contributions for one row."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    row = np.asarray(values_row, dtype=float)
    if row.ndim != 1 or len(row) != len(transformed_names):
        raise ValueError("values_row must be 1D and aligned with transformed_names")

    indices = _group_indices(transformed_names, groups)
    contributions: list[tuple[str, float, int]] = []
    for order, (feature, columns) in enumerate(indices.items()):
        contribution = float(row[columns].sum())
        if contribution != 0.0:
            contributions.append((feature, contribution, order))

    contributions.sort(key=lambda item: (-abs(item[1]), item[2]))
    return [(feature, contribution) for feature, contribution, _ in contributions[:top_k]]


def _to_dense(matrix: Any) -> np.ndarray:
    if isinstance(matrix, pd.DataFrame):
        return matrix.to_numpy(dtype=float)
    if hasattr(matrix, "toarray"):
        return np.asarray(matrix.toarray(), dtype=float)
    return np.asarray(matrix, dtype=float)


def _positive_index(estimator: Any, count: int) -> int:
    if count <= 1:
        return 0
    classes = getattr(estimator, "classes_", None)
    if classes is not None:
        class_values = list(classes)
        if 1 in class_values:
            return int(class_values.index(1))
    return count - 1


def _positive_class_values(raw: Any, estimator: Any, shape: tuple[int, int]) -> np.ndarray:
    n_rows, n_features = shape
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError("SHAP returned no class values")
        index = _positive_index(estimator, len(raw))
        array = np.asarray(raw[index], dtype=float)
    else:
        array = np.asarray(raw, dtype=float)
        if array.ndim == 3:
            if array.shape[0] == n_rows and array.shape[1] == n_features:
                index = _positive_index(estimator, array.shape[2])
                array = array[:, :, index]
            elif array.shape[1] == n_rows and array.shape[2] == n_features:
                index = _positive_index(estimator, array.shape[0])
                array = array[index, :, :]
            else:
                raise ValueError(f"unexpected SHAP value shape {array.shape} for input {shape}")
        elif array.ndim == 1 and n_rows == 1:
            array = array.reshape(1, -1)

    if array.ndim != 2 or array.shape != shape:
        raise ValueError(f"unexpected SHAP value shape {array.shape} for input {shape}")
    if not np.isfinite(array).all():
        raise ValueError("SHAP values contain non-finite entries")
    return array


def explain_model(
    pipeline: Any,
    features: pd.DataFrame,
    *,
    model_name: str,
    background: pd.DataFrame | np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Explain a fitted preprocessing pipeline for the positive dropout class.

    Tree models use SHAP's ``TreeExplainer``; logistic regression uses
    ``LinearExplainer`` with ``background`` (raw rows or an already transformed
    matrix), defaulting to ``features`` itself.
    """
    import shap

    named_steps = getattr(pipeline, "named_steps", {})
    preprocess = named_steps.get("preprocess") if isinstance(named_steps, dict) else None
    estimator = named_steps.get("model", pipeline) if isinstance(named_steps, dict) else pipeline

    if preprocess is not None:
        X_transformed = _to_dense(preprocess.transform(features))
        transformed_names = [str(name) for name in preprocess.get_feature_names_out()]
    else:
        X_transformed = features.to_numpy(dtype=float)
        transformed_names = [str(name) for name in features.columns]

    if background is None:
        background_transformed = X_transformed
    elif isinstance(background, pd.DataFrame):
        if preprocess is None:
            background_transformed = background.to_numpy(dtype=float)
        else:
            background_transformed = _to_dense(preprocess.transform(background))
    else:
        background_transformed = np.asarray(background, dtype=float)

    is_linear = model_name == "logistic_regression" or hasattr(estimator, "coef_")
    if is_linear:
        explainer = shap.LinearExplainer(estimator, background_transformed)
    else:
        explainer = shap.TreeExplainer(estimator)
    raw_values = explainer.shap_values(X_transformed)
    values = _positive_class_values(raw_values, estimator, X_transformed.shape)
    return values, transformed_names
