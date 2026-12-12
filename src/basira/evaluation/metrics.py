"""Imbalance-aware metrics, implemented with numpy only (spec §4 T-204)."""

from __future__ import annotations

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
    """Average ranks (1-based) with stable tie handling."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[index]:
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        ranks[order[index : end + 1]] = average_rank
        index = end + 1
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
    """Average precision (PR-AUC) via descending score thresholds."""
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        return 0.0
    scores = np.asarray(y_score, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    sorted_true = y_true[order]
    sorted_scores = scores[order]
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    index = 0
    while index < len(sorted_true):
        end = index
        while end + 1 < len(sorted_true) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        true_positives += int(np.sum(sorted_true[index : end + 1] == 1))
        false_positives += int(np.sum(sorted_true[index : end + 1] == 0))
        recall = true_positives / positives
        precision = _safe_divide(true_positives, true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return float(average_precision)


def compute_metrics(
    y_true: np.ndarray, y_score: np.ndarray, *, threshold: float = 0.5
) -> dict[str, float]:
    """Compute all imbalance-aware metrics at a fixed decision threshold."""
    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    predictions = (scores >= threshold).astype(int)

    counts = confusion_counts(true, predictions)
    precision_pos, recall_pos, f1_pos = _class_metrics(counts["tp"], counts["fp"], counts["fn"])
    precision_neg, recall_neg, f1_neg = _class_metrics(counts["tn"], counts["fn"], counts["fp"])

    return {
        "accuracy": float(np.mean(predictions == true)),
        "balanced_accuracy": (recall_pos + recall_neg) / 2.0,
        "macro_f1": (f1_pos + f1_neg) / 2.0,
        "precision_neg": precision_neg,
        "recall_neg": recall_neg,
        "f1_neg": f1_neg,
        "precision_pos": precision_pos,
        "recall_pos": recall_pos,
        "f1_pos": f1_pos,
        "roc_auc": _roc_auc(true, scores),
        "pr_auc": _average_precision(true, scores),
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


def recall_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    """Recall for the positive class at a fixed threshold."""
    true = np.asarray(y_true).astype(int)
    positives = int(np.sum(true == 1))
    if positives == 0:
        return 0.0
    predictions = (np.asarray(y_score, dtype=float) >= threshold).astype(int)
    return float(np.sum((true == 1) & (predictions == 1)) / positives)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Bootstrap 95% percentile CIs for macro-F1 and PR-AUC."""
    true = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    rng = np.random.default_rng(seed)
    macro_f1_values: list[float] = []
    pr_auc_values: list[float] = []

    for _ in range(n_resamples):
        indices = rng.integers(0, len(true), size=len(true))
        resampled_true = true[indices]
        if len(np.unique(resampled_true)) < 2:
            continue
        metrics = compute_metrics(resampled_true, scores[indices])
        macro_f1_values.append(metrics["macro_f1"])
        pr_auc_values.append(metrics["pr_auc"])

    if not macro_f1_values:
        return {
            "macro_f1": (float("nan"), float("nan")),
            "pr_auc": (float("nan"), float("nan")),
        }

    return {
        "macro_f1": (
            float(np.percentile(macro_f1_values, 2.5)),
            float(np.percentile(macro_f1_values, 97.5)),
        ),
        "pr_auc": (
            float(np.percentile(pr_auc_values, 2.5)),
            float(np.percentile(pr_auc_values, 97.5)),
        ),
    }
