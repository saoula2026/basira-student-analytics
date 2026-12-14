"""Subgroup performance, uncertainty, threshold, and calibration screening."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from basira.evaluation.metrics import (
    compute_metrics,
    reliability_curve,
    threshold_for_min_cost,
)

_METRIC_COLUMNS = ["accuracy", "macro_f1", "precision_pos", "recall_pos"]
_DEFAULT_CI_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "precision_pos",
    "recall_pos",
    "f1_pos",
    "recall_neg",
    "pr_auc",
    "roc_auc",
    "brier_score",
    "log_loss",
)


def _available_metrics() -> set[str]:
    sample = compute_metrics(np.array([0, 1]), np.array([0.25, 0.75]))
    return set(sample)


def _validate_metric_names(metrics: Sequence[str]) -> tuple[str, ...]:
    names = tuple(str(name) for name in metrics)
    if not names:
        raise ValueError("metrics must contain at least one metric name")
    unknown = sorted(set(names) - _available_metrics())
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")
    return names


def _validate_inputs(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, pd.Series],
) -> tuple[np.ndarray, np.ndarray]:
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    if len(y_values) != len(score_values):
        raise ValueError("y_true and scores must have the same length")
    if len(y_values) == 0:
        raise ValueError("y_true must contain at least one row")
    for attribute, series in groups.items():
        if len(series) != len(y_values):
            raise ValueError(f"group series {attribute!r} must match y_true length")
    return y_values, score_values


def _suppressed(y_values: np.ndarray, mask: np.ndarray, min_rows: int) -> bool:
    n = int(mask.sum())
    return n < min_rows or len(np.unique(y_values[mask])) < 2


def _group_label_values(series: pd.Series) -> list[str]:
    return [str(value) for value in sorted(set(series.tolist()), key=str)]


def subgroup_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, pd.Series],
    *,
    min_rows: int = 30,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Per-group metrics at a fixed threshold, with small groups suppressed.

    Returns an ``overall`` row plus one row per attribute/group. Groups with
    fewer than ``min_rows`` rows or a single observed class keep their count
    and prevalence but get NaN metrics, so tiny slices are never over-read.
    """
    y_values, score_values = _validate_inputs(y_true, scores, groups)

    def _row(attribute: str, group: str, mask: np.ndarray) -> dict[str, object]:
        n = int(mask.sum())
        row: dict[str, object] = {
            "attribute": attribute,
            "group": group,
            "n": n,
            "prevalence": float(y_values[mask].mean()) if n else float("nan"),
        }
        if _suppressed(y_values, mask, min_rows):
            row.update({column: np.nan for column in _METRIC_COLUMNS})
            return row
        metrics = compute_metrics(y_values[mask], score_values[mask], threshold=threshold)
        row.update({column: float(metrics[column]) for column in _METRIC_COLUMNS})
        return row

    rows: list[dict[str, object]] = [_row("overall", "all", np.ones(len(y_values), dtype=bool))]
    for attribute, series in groups.items():
        values = series.to_numpy()
        for group in sorted(set(values.tolist()), key=str):
            rows.append(_row(attribute, str(group), values == group))
    return pd.DataFrame(rows)


def subgroup_metrics_with_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, pd.Series],
    *,
    metrics: Sequence[str] = _DEFAULT_CI_METRICS,
    min_rows: int = 30,
    threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Long-format subgroup metrics with within-group bootstrap 95% CIs.

    CIs resample rows inside each subgroup, so they describe evaluation-sample
    uncertainty for that subgroup at the fixed fitted model and threshold. They
    do not cover model-refit, cohort, or deployment uncertainty. Groups that
    are too small or single-class are retained with ``suppressed=True`` and NaN
    metrics rather than being silently dropped.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    names = _validate_metric_names(metrics)
    y_values, score_values = _validate_inputs(y_true, scores, groups)

    rows: list[dict[str, object]] = []
    group_specs: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(y_values), dtype=bool))
    ]
    for attribute, series in groups.items():
        values = series.to_numpy()
        for group in _group_label_values(series):
            group_specs.append((attribute, group, values == group))

    for group_index, (attribute, group, mask) in enumerate(group_specs):
        n = int(mask.sum())
        prevalence = float(y_values[mask].mean()) if n else float("nan")
        suppressed = _suppressed(y_values, mask, min_rows)
        if suppressed:
            for metric in names:
                rows.append(
                    {
                        "attribute": attribute,
                        "group": group,
                        "n": n,
                        "prevalence": prevalence,
                        "metric": metric,
                        "value": np.nan,
                        "low": np.nan,
                        "high": np.nan,
                        "n_resamples": 0,
                        "suppressed": True,
                    }
                )
            continue

        point = compute_metrics(
            y_values[mask], score_values[mask], threshold=threshold, metrics=names
        )
        rng = np.random.default_rng(seed + group_index)
        subgroup_true = y_values[mask]
        subgroup_scores = score_values[mask]
        bootstrap_values: dict[str, list[float]] = {name: [] for name in names}
        for _ in range(n_resamples):
            indices = rng.integers(0, len(subgroup_true), size=len(subgroup_true))
            resampled_true = subgroup_true[indices]
            if len(np.unique(resampled_true)) < 2:
                continue
            resampled = compute_metrics(
                resampled_true,
                subgroup_scores[indices],
                threshold=threshold,
                metrics=names,
            )
            for name in names:
                bootstrap_values[name].append(float(resampled[name]))

        for name in names:
            samples = bootstrap_values[name]
            if not samples:
                low = high = float("nan")
            else:
                low = float(np.percentile(samples, 2.5))
                high = float(np.percentile(samples, 97.5))
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": n,
                    "prevalence": prevalence,
                    "metric": name,
                    "value": float(point[name]),
                    "low": low,
                    "high": high,
                    "n_resamples": len(samples),
                    "suppressed": False,
                }
            )
    return pd.DataFrame(rows)


def group_metric_difference(
    y_true: np.ndarray,
    scores: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    *,
    metric: str = "recall_pos",
    n_resamples: int = 2000,
    seed: int = 42,
    n_permutations: int = 2000,
    permutation_seed: int = 42,
) -> dict[str, float]:
    """Bootstrap CI and permutation p-value for ``metric(a) - metric(b)``.

    The bootstrap resamples each group independently. The permutation test
    pools both groups, shuffles group labels while preserving group sizes, and
    asks how often the absolute difference is at least as large as observed.
    It tests exchangeability, not causality, and it is sensitive to prevalence
    differences when the metric is prevalence-dependent.
    """
    names = _validate_metric_names((metric,))
    name = names[0]
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    mask_a = np.asarray(group_a, dtype=bool)
    mask_b = np.asarray(group_b, dtype=bool)
    if len(mask_a) != len(y_values) or len(mask_b) != len(y_values):
        raise ValueError("group masks must match y_true length")
    if np.any(mask_a & mask_b):
        raise ValueError("group_a and group_b must be disjoint")
    if not mask_a.any() or not mask_b.any():
        raise ValueError("both groups must contain at least one row")
    if len(np.unique(y_values[mask_a])) < 2 or len(np.unique(y_values[mask_b])) < 2:
        raise ValueError("both groups must contain both observed classes")

    point_a = compute_metrics(y_values[mask_a], score_values[mask_a], metrics=(name,))[name]
    point_b = compute_metrics(y_values[mask_b], score_values[mask_b], metrics=(name,))[name]
    observed = float(point_a - point_b)

    rng = np.random.default_rng(seed)
    true_a, score_a = y_values[mask_a], score_values[mask_a]
    true_b, score_b = y_values[mask_b], score_values[mask_b]
    differences: list[float] = []
    for _ in range(n_resamples):
        indices_a = rng.integers(0, len(true_a), size=len(true_a))
        indices_b = rng.integers(0, len(true_b), size=len(true_b))
        resampled_a = true_a[indices_a]
        resampled_b = true_b[indices_b]
        if len(np.unique(resampled_a)) < 2 or len(np.unique(resampled_b)) < 2:
            continue
        value_a = compute_metrics(resampled_a, score_a[indices_a], metrics=(name,))[name]
        value_b = compute_metrics(resampled_b, score_b[indices_b], metrics=(name,))[name]
        differences.append(float(value_a - value_b))

    if differences:
        low = float(np.percentile(differences, 2.5))
        high = float(np.percentile(differences, 97.5))
        probability = float(np.mean(np.asarray(differences) > 0.0))
    else:
        low = high = probability = float("nan")

    pooled_true = np.concatenate([true_a, true_b])
    pooled_scores = np.concatenate([score_a, score_b])
    pooled_labels = np.concatenate(
        [np.ones(len(true_a), dtype=int), np.zeros(len(true_b), dtype=int)]
    )
    perm_rng = np.random.default_rng(permutation_seed)
    permutation_differences: list[float] = []
    for _ in range(n_permutations):
        permuted = perm_rng.permutation(pooled_labels)
        perm_a = permuted == 1
        perm_b = permuted == 0
        if len(np.unique(pooled_true[perm_a])) < 2 or len(np.unique(pooled_true[perm_b])) < 2:
            continue
        value_a = compute_metrics(pooled_true[perm_a], pooled_scores[perm_a], metrics=(name,))[name]
        value_b = compute_metrics(pooled_true[perm_b], pooled_scores[perm_b], metrics=(name,))[name]
        permutation_differences.append(float(value_a - value_b))

    if permutation_differences:
        exceed = np.sum(np.abs(np.asarray(permutation_differences)) >= abs(observed) - 1e-15)
        p_value = float((1 + exceed) / (1 + len(permutation_differences)))
    else:
        p_value = float("nan")

    return {
        "difference": observed,
        "low": low,
        "high": high,
        "prob_a_higher": probability,
        "p_value": p_value,
        "n_resamples": len(differences),
        "n_permutations": len(permutation_differences),
    }


def subgroup_threshold_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, pd.Series],
    *,
    thresholds: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    min_rows: int = 30,
) -> pd.DataFrame:
    """Per-subgroup precision, recall, and flag rate across thresholds.

    This is a descriptive curve, not a per-group threshold-tuning procedure.
    Every row uses the same threshold for all groups.
    """
    threshold_values = tuple(float(value) for value in thresholds)
    if not threshold_values:
        raise ValueError("thresholds must contain at least one value")
    y_values, score_values = _validate_inputs(y_true, scores, groups)

    group_specs: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(y_values), dtype=bool))
    ]
    for attribute, series in groups.items():
        values = series.to_numpy()
        for group in _group_label_values(series):
            group_specs.append((attribute, group, values == group))

    rows: list[dict[str, object]] = []
    for attribute, group, mask in group_specs:
        n = int(mask.sum())
        prevalence = float(y_values[mask].mean()) if n else float("nan")
        suppressed = _suppressed(y_values, mask, min_rows)
        for threshold in threshold_values:
            row: dict[str, object] = {
                "attribute": attribute,
                "group": group,
                "threshold": threshold,
                "n": n,
                "prevalence": prevalence,
                "flag_rate": float(np.mean(score_values[mask] >= threshold)) if n else np.nan,
                "suppressed": suppressed,
            }
            if suppressed:
                row.update(
                    {
                        "precision_pos": np.nan,
                        "recall_pos": np.nan,
                        "f1_pos": np.nan,
                        "balanced_accuracy": np.nan,
                    }
                )
            else:
                metrics = compute_metrics(
                    y_values[mask],
                    score_values[mask],
                    threshold=threshold,
                    metrics=("precision_pos", "recall_pos", "f1_pos", "balanced_accuracy"),
                )
                row.update(
                    {
                        "precision_pos": float(metrics["precision_pos"]),
                        "recall_pos": float(metrics["recall_pos"]),
                        "f1_pos": float(metrics["f1_pos"]),
                        "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def subgroup_calibration(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, pd.Series],
    *,
    n_bins: int = 10,
    min_rows: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within-group calibration summary and reliability bins.

    Returns ``(summary, bins)``. Suppressed groups keep a summary row with NaN
    metrics and contribute no reliability bins.
    """
    y_values, score_values = _validate_inputs(y_true, scores, groups)

    group_specs: list[tuple[str, str, np.ndarray]] = [
        ("overall", "all", np.ones(len(y_values), dtype=bool))
    ]
    for attribute, series in groups.items():
        values = series.to_numpy()
        for group in _group_label_values(series):
            group_specs.append((attribute, group, values == group))

    summary_rows: list[dict[str, object]] = []
    bin_rows: list[dict[str, object]] = []
    for attribute, group, mask in group_specs:
        n = int(mask.sum())
        prevalence = float(y_values[mask].mean()) if n else float("nan")
        suppressed = _suppressed(y_values, mask, min_rows)
        if suppressed:
            summary_rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "n": n,
                    "prevalence": prevalence,
                    "mean_score": float(np.mean(score_values[mask])) if n else np.nan,
                    "brier_score": np.nan,
                    "log_loss": np.nan,
                    "ece": np.nan,
                    "mce": np.nan,
                    "suppressed": True,
                }
            )
            continue

        curve = reliability_curve(
            y_values[mask], score_values[mask], n_bins=n_bins, strategy="uniform"
        )
        calibration_metrics = compute_metrics(
            y_values[mask], score_values[mask], metrics=("brier_score", "log_loss")
        )
        summary_rows.append(
            {
                "attribute": attribute,
                "group": group,
                "n": n,
                "prevalence": prevalence,
                "mean_score": float(np.mean(score_values[mask])),
                "brier_score": float(calibration_metrics["brier_score"]),
                "log_loss": float(calibration_metrics["log_loss"]),
                "ece": float(curve["ece"]),
                "mce": float(curve["mce"]),
                "suppressed": False,
            }
        )
        for bin_row in curve["bins"]:
            bin_rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "bin_index": int(bin_row["bin_index"]),
                    "lower": float(bin_row["lower"]),
                    "upper": float(bin_row["upper"]),
                    "count": int(bin_row["count"]),
                    "mean_predicted": float(bin_row["mean_predicted"]),
                    "fraction_positive": float(bin_row["fraction_positive"]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(bin_rows)


# --- V2 Stage C: OOF persistence + cross-fitted calibration/thresholds (D-025) ---
# These helpers are cross-fitted by construction: the calibrator/threshold
# scored on fold k is fitted on the other folds only. Fitting a calibrator on
# OOF scores and evaluating it on the same rows would be leakage; the helpers
# here exist so callers cannot accidentally do that.


def _validate_fold_inputs(
    y_true: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    fold_values = np.asarray(folds)
    if not (len(y_values) == len(score_values) == len(fold_values)):
        raise ValueError("y_true, scores, and folds must have the same length")
    if len(y_values) == 0:
        raise ValueError("y_true must contain at least one row")
    if len(np.unique(fold_values)) < 2:
        raise ValueError("at least two folds are required for cross-fitting")
    return y_values, score_values, fold_values


def build_oof_frame(
    *,
    row_ids: Sequence[Any],
    y_true: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray,
    model: str,
) -> pd.DataFrame:
    """Persist OOF predictions linked to row identity, model, and fold.

    Returns ``row_id, model, fold, y_true, score`` sorted by fold then row.
    Row ids must be unique so every persisted score traces to exactly one
    original (locked-train) row.
    """
    ids = list(row_ids)
    y_values, score_values, fold_values = _validate_fold_inputs(y_true, scores, folds)
    if len(ids) != len(y_values):
        raise ValueError("row_ids, y_true, scores, and folds must have the same length")
    if len(set(ids)) != len(ids):
        raise ValueError("row_ids must be unique")
    frame = pd.DataFrame(
        {
            "row_id": ids,
            "model": str(model),
            "fold": fold_values,
            "y_true": y_values,
            "score": score_values,
        }
    )
    return frame.sort_values(["fold", "row_id"], kind="mergesort").reset_index(drop=True)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def cross_fitted_platt_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray,
) -> np.ndarray:
    """Platt-calibrate scores with a calibrator fitted without each row's fold.

    For fold k, a logistic regression on ``logit(score)`` is fitted on the
    other folds' (score, label) pairs and applied to fold k. The result is a
    calibrated score per row that never used its own fold for fitting.
    """
    from sklearn.linear_model import LogisticRegression

    y_values, score_values, fold_values = _validate_fold_inputs(y_true, scores, folds)
    logits = _logit(score_values).reshape(-1, 1)
    calibrated = np.empty(len(score_values), dtype=float)
    for fold in np.unique(fold_values):
        held_out = fold_values == fold
        fit_mask = ~held_out
        if len(np.unique(y_values[fit_mask])) < 2:
            raise ValueError("cross-fitting requires both classes outside each held-out fold")
        calibrator = LogisticRegression(max_iter=1000)
        calibrator.fit(logits[fit_mask], y_values[fit_mask])
        calibrated[held_out] = calibrator.predict_proba(logits[held_out])[:, 1]
    return calibrated


def cross_fitted_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    folds: np.ndarray,
    *,
    fn_fp_ratio: float = 1.0,
) -> tuple[np.ndarray, dict[Any, float]]:
    """Select one cost-optimal threshold per fold from the other folds only.

    Returns ``(per-row threshold, {fold: threshold})``. Thresholds are the
    ``threshold_for_min_cost`` optima on the complement folds, so scoring
    fold k never uses fold k labels for selection.
    """
    y_values, score_values, fold_values = _validate_fold_inputs(y_true, scores, folds)
    per_row = np.empty(len(score_values), dtype=float)
    by_fold: dict[Any, float] = {}
    for fold in np.unique(fold_values):
        held_out = fold_values == fold
        threshold, _cost = threshold_for_min_cost(
            y_values[~held_out], score_values[~held_out], fn_fp_ratio=fn_fp_ratio
        )
        by_fold[fold.item() if hasattr(fold, "item") else fold] = float(threshold)
        per_row[held_out] = float(threshold)
    return per_row, by_fold
