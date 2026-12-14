"""Imbalance-aware metrics, implemented with numpy only (spec §4 T-204)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Return tp/fp/tn/fn counts for the positive class (label 1)."""
    true = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    return {
        "tp": int(np.sum((true == 1) & (pred == 1))),
        "fp": int(np.sum((true == 0) & (pred == 1))),
        "tn": int(np.sum((true == 0) & (pred == 0))),
        "fn": int(np.sum((true == 1) & (pred == 0))),
    }


def _class_metrics(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return precision, recall, f1


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with stable tie handling, vectorized."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    if len(values) == 0:
        return np.empty(0, dtype=float)
    starts = np.flatnonzero(np.r_[True, sorted_values[1:] != sorted_values[:-1]])
    ends = np.r_[starts[1:], len(values)]
    average_ranks = (starts + ends - 1) / 2.0 + 1.0
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.repeat(average_ranks, ends - starts)
    return ranks


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mann-Whitney ROC-AUC with average ranks for ties."""
    positives = int(np.sum(y_true == 1))
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    ranks = _rankdata(np.asarray(y_score, dtype=float))
    rank_sum = float(np.sum(ranks[y_true == 1]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average precision (PR-AUC) via descending score thresholds, vectorized."""
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return 0.0
    scores = np.asarray(y_score, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    sorted_true = y_true[order]
    sorted_scores = scores[order]
    if len(sorted_scores) == 0:
        return 0.0

    starts = np.flatnonzero(np.r_[True, sorted_scores[1:] != sorted_scores[:-1]])
    ends = np.r_[starts[1:], len(sorted_scores)]
    true_positives = np.cumsum(sorted_true == 1)[ends - 1]
    false_positives = np.cumsum(sorted_true == 0)[ends - 1]
    recall = true_positives / positives
    precision = np.divide(
        true_positives,
        true_positives + false_positives,
        out=np.zeros(len(true_positives), dtype=float),
        where=(true_positives + false_positives) > 0,
    )
    previous_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous_recall) * precision))


def brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute the Brier score (mean squared error of predicted probabilities)."""
    true = np.asarray(y_true, dtype=float)
    scores = np.asarray(y_score, dtype=float)
    if len(true) == 0:
        return 0.0
    return float(np.mean((scores - true) ** 2))


def log_loss(y_true: np.ndarray, y_score: np.ndarray, *, eps: float = 1e-15) -> float:
    """Compute binary cross-entropy (log-loss) with probability clipping."""
    true = np.asarray(y_true, dtype=float)
    scores = np.clip(np.asarray(y_score, dtype=float), eps, 1.0 - eps)
    if len(true) == 0:
        return 0.0
    return float(-np.mean(true * np.log(scores) + (1.0 - true) * np.log(1.0 - scores)))


def reliability_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, Any]:
    """Compute reliability diagram bins, ECE, and MCE using numpy only."""
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    if strategy not in {"uniform", "quantile"}:
        raise ValueError(f"unknown reliability strategy {strategy!r}; use 'uniform' or 'quantile'")

    true = np.asarray(y_true, dtype=float)
    scores = np.asarray(y_score, dtype=float)
    total = len(true)
    if total == 0:
        return {"n_bins": n_bins, "strategy": strategy, "ece": 0.0, "mce": 0.0, "bins": []}

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(scores, quantiles)
        edges[0] = min(float(edges[0]), 0.0)
        edges[-1] = max(float(edges[-1]), 1.0)
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])

    bins: list[dict[str, float | int]] = []
    ece = 0.0
    mce = 0.0
    actual_bins = len(edges) - 1
    for bin_idx in range(actual_bins):
        low = float(edges[bin_idx])
        high = float(edges[bin_idx + 1])
        if bin_idx == actual_bins - 1:
            mask = (scores >= low) & (scores <= high)
        else:
            mask = (scores >= low) & (scores < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(scores[mask]))
        frac_pos = float(np.mean(true[mask]))
        gap = abs(mean_pred - frac_pos)
        ece += gap * (count / total)
        mce = max(mce, gap)
        bins.append(
            {
                "bin_index": bin_idx,
                "lower": low,
                "upper": high,
                "count": count,
                "mean_predicted": mean_pred,
                "fraction_positive": frac_pos,
            }
        )

    return {
        "n_bins": actual_bins,
        "strategy": strategy,
        "ece": float(ece),
        "mce": float(mce),
        "bins": bins,
    }


_ALL_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "precision_neg",
    "recall_neg",
    "f1_neg",
    "precision_pos",
    "recall_pos",
    "f1_pos",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "log_loss",
)


def _available_metric_names() -> set[str]:
    return set(_ALL_METRICS)


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
    metrics: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute imbalance-aware and calibration metrics at a fixed threshold.

    By default every metric is returned. Passing ``metrics`` restricts the
    computation, which keeps bootstrap loops from recomputing expensive ROC/PR
    curves for metrics that are not requested.
    """
    requested = set(_ALL_METRICS) if metrics is None else {str(name) for name in metrics}
    unknown = sorted(requested - set(_ALL_METRICS))
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")
    if not requested:
        raise ValueError("metrics must contain at least one metric name")

    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    predictions = (scores >= threshold).astype(int)

    counts = confusion_counts(true, predictions)
    precision_pos, recall_pos, f1_pos = _class_metrics(counts["tp"], counts["fp"], counts["fn"])
    precision_neg, recall_neg, f1_neg = _class_metrics(counts["tn"], counts["fn"], counts["fp"])

    values: dict[str, float] = {}
    if "accuracy" in requested:
        values["accuracy"] = float(np.mean(predictions == true))
    if "balanced_accuracy" in requested:
        values["balanced_accuracy"] = (recall_pos + recall_neg) / 2.0
    if "macro_f1" in requested:
        values["macro_f1"] = (f1_pos + f1_neg) / 2.0
    if "precision_neg" in requested:
        values["precision_neg"] = precision_neg
    if "recall_neg" in requested:
        values["recall_neg"] = recall_neg
    if "f1_neg" in requested:
        values["f1_neg"] = f1_neg
    if "precision_pos" in requested:
        values["precision_pos"] = precision_pos
    if "recall_pos" in requested:
        values["recall_pos"] = recall_pos
    if "f1_pos" in requested:
        values["f1_pos"] = f1_pos
    if "roc_auc" in requested:
        values["roc_auc"] = _roc_auc(true, scores)
    if "pr_auc" in requested:
        values["pr_auc"] = _average_precision(true, scores)
    if "brier_score" in requested:
        values["brier_score"] = brier_score(true, scores)
    if "log_loss" in requested:
        values["log_loss"] = log_loss(true, scores)
    return values


def multiclass_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, *, labels: Sequence[int]
) -> dict[str, Any]:
    """Compute multiclass accuracy, balanced accuracy, macro-F1, and per-class rows.

    Macro averages use labels with positive support. ``per_class`` always
    includes every requested label so absent classes remain visible.
    """
    true = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")

    label_tuple = tuple(int(label) for label in labels)
    if not label_tuple:
        raise ValueError("labels must not be empty")
    if len(set(label_tuple)) != len(label_tuple):
        raise ValueError("labels must be unique")

    unexpected = (set(np.unique(true)) | set(np.unique(pred))) - set(label_tuple)
    if unexpected:
        raise ValueError(f"unexpected labels: {sorted(unexpected)}")

    rows: list[dict[str, Any]] = []
    for label in label_tuple:
        tp = int(np.sum((true == label) & (pred == label)))
        fp = int(np.sum((true != label) & (pred == label)))
        fn = int(np.sum((true == label) & (pred != label)))
        precision, recall, f1 = _class_metrics(tp, fp, fn)
        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(np.sum(true == label)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )

    present = [row for row in rows if row["support"] > 0]
    return {
        "accuracy": float(np.mean(true == pred)) if len(true) else 0.0,
        "balanced_accuracy": float(np.mean([row["recall"] for row in present])) if present else 0.0,
        "macro_f1": float(np.mean([row["f1"] for row in present])) if present else 0.0,
        "per_class": rows,
    }


def threshold_for_recall_at_precision(
    y_true: np.ndarray, y_score: np.ndarray, *, floor: float = 0.5
) -> tuple[float, float, float]:
    """Pick the threshold with maximum recall subject to precision >= floor."""
    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    positives = int(np.sum(true == 1))
    if positives == 0 or len(scores) == 0:
        return float(np.max(scores)) if len(scores) else 1.0, 0.0, 0.0

    best: tuple[float, float, float] | None = None
    for threshold in np.unique(scores)[::-1]:
        predictions = (scores >= threshold).astype(int)
        true_positives = int(np.sum((true == 1) & (predictions == 1)))
        false_positives = int(np.sum((true == 0) & (predictions == 1)))
        precision = _safe_divide(true_positives, true_positives + false_positives)
        recall = true_positives / positives
        if precision < floor:
            continue
        candidate = (float(threshold), precision, recall)
        if best is None or (recall, precision, threshold) > (best[2], best[1], best[0]):
            best = candidate

    if best is None:
        return float(np.max(scores)), 0.0, 0.0
    return best


def threshold_for_min_cost(
    y_true: np.ndarray, y_score: np.ndarray, *, fn_fp_ratio: float = 1.0
) -> tuple[float, float]:
    """Pick the threshold minimizing expected FP + fn_fp_ratio * FN per 1,000 rows."""
    if fn_fp_ratio < 0:
        raise ValueError("fn_fp_ratio must be non-negative")
    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    total = len(true)
    if total == 0:
        return 0.5, 0.0

    candidates = np.unique(np.concatenate(([0.0], scores, [float(np.max(scores)) + 1e-9])))
    best_threshold = 0.5
    best_cost = float("inf")
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        counts = confusion_counts(true, predictions)
        cost = float((counts["fp"] + fn_fp_ratio * counts["fn"]) / total * 1000.0)
        if cost < best_cost - 1e-12 or (
            abs(cost - best_cost) <= 1e-12
            and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
        ):
            best_cost = cost
            best_threshold = float(threshold)
    return float(best_threshold), float(best_cost)


def recall_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    """Recall for the positive class at a fixed threshold."""
    true = np.asarray(y_true).astype(int)
    positives = int(np.sum(true == 1))
    if positives == 0:
        return 0.0
    predictions = (np.asarray(y_score, dtype=float) >= threshold).astype(int)
    return float(np.sum((true == 1) & (predictions == 1)) / positives)


def _validate_bootstrap_inputs(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_resamples: int,
) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    if len(true) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    if len(true) == 0:
        raise ValueError("y_true must contain at least one row")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    return true, scores


def _validate_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    names = tuple(str(name) for name in metrics)
    if not names:
        raise ValueError("metrics must contain at least one metric name")
    unknown = sorted(set(names) - _available_metric_names())
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")
    return names


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    metrics: Sequence[str] = ("macro_f1", "pr_auc"),
    n_resamples: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, tuple[float, float]]:
    """Bootstrap 95% percentile CIs for the requested metrics.

    Resamples with a single observed class are skipped because threshold
    metrics and ranking metrics are undefined there. The default keeps the
    original Phase 2 behaviour (macro-F1 and PR-AUC).
    """
    true, scores = _validate_bootstrap_inputs(y_true, y_score, n_resamples=n_resamples)
    names = _validate_metrics(metrics)
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in names}

    for _ in range(n_resamples):
        indices = rng.integers(0, len(true), size=len(true))
        resampled_true = true[indices]
        if len(np.unique(resampled_true)) < 2:
            continue
        resampled = compute_metrics(
            resampled_true, scores[indices], threshold=threshold, metrics=names
        )
        for name in names:
            values[name].append(float(resampled[name]))

    intervals: dict[str, tuple[float, float]] = {}
    for name in names:
        if not values[name]:
            intervals[name] = (float("nan"), float("nan"))
            continue
        intervals[name] = (
            float(np.percentile(values[name], 2.5)),
            float(np.percentile(values[name], 97.5)),
        )
    return intervals


def paired_bootstrap_metric_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    metric: str = "macro_f1",
    n_resamples: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Paired bootstrap for ``metric(a) - metric(b)`` on the same rows.

    The same resample indices are applied to both score vectors, preserving
    the pairing. ``prob_a_better`` is the share of valid resamples with a
    positive difference; it is not a posterior probability.
    """
    names = _validate_metrics((metric,))
    name = names[0]
    true, first = _validate_bootstrap_inputs(y_true, scores_a, n_resamples=n_resamples)
    second = np.asarray(scores_b, dtype=float)
    if len(second) != len(first):
        raise ValueError("scores_a and scores_b must have the same length")

    point_a = compute_metrics(true, first, threshold=threshold, metrics=(name,))[name]
    point_b = compute_metrics(true, second, threshold=threshold, metrics=(name,))[name]
    rng = np.random.default_rng(seed)
    differences: list[float] = []

    for _ in range(n_resamples):
        indices = rng.integers(0, len(true), size=len(true))
        resampled_true = true[indices]
        if len(np.unique(resampled_true)) < 2:
            continue
        value_a = compute_metrics(
            resampled_true, first[indices], threshold=threshold, metrics=(name,)
        )[name]
        value_b = compute_metrics(
            resampled_true, second[indices], threshold=threshold, metrics=(name,)
        )[name]
        differences.append(float(value_a - value_b))

    if not differences:
        return {
            "difference": float(point_a - point_b),
            "low": float("nan"),
            "high": float("nan"),
            "prob_a_better": float("nan"),
            "n_resamples": 0,
        }

    return {
        "difference": float(point_a - point_b),
        "low": float(np.percentile(differences, 2.5)),
        "high": float(np.percentile(differences, 97.5)),
        "prob_a_better": float(np.mean(np.asarray(differences) > 0.0)),
        "n_resamples": len(differences),
    }


def bootstrap_cost_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    fn_fp_ratio: float = 1.0,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap 95% CI for cost per 1,000 at fixed threshold and predictions.

    Rows are resampled with their observed labels and fixed predictions. This
    captures evaluation-row sampling uncertainty; it does not include model
    refit or threshold-selection uncertainty.
    """
    if fn_fp_ratio < 0:
        raise ValueError("fn_fp_ratio must be non-negative")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    true = np.asarray(y_true).astype(int)
    pred = np.asarray(y_pred).astype(int)
    if len(true) != len(pred):
        raise ValueError("y_true and y_pred must have the same length")
    if len(true) == 0:
        raise ValueError("y_true must contain at least one row")

    def _cost(labels: np.ndarray, predictions: np.ndarray) -> float:
        false_positives = int(np.sum((labels == 0) & (predictions == 1)))
        false_negatives = int(np.sum((labels == 1) & (predictions == 0)))
        return float((false_positives + fn_fp_ratio * false_negatives) / len(labels) * 1000.0)

    point = _cost(true, pred)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(true), size=len(true))
        values.append(_cost(true[indices], pred[indices]))

    return (
        point,
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    )
