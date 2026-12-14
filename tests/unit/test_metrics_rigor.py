from __future__ import annotations

import numpy as np
import pytest

from basira.evaluation.metrics import (
    bootstrap_cost_ci,
    bootstrap_metric_ci,
    compute_metrics,
    paired_bootstrap_metric_diff,
)


def _dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    good = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
    return y, good, 1.0 - good


def test_bootstrap_metric_ci_supports_requested_metrics() -> None:
    y, good, _ = _dataset()

    intervals = bootstrap_metric_ci(
        y,
        good,
        metrics=("accuracy", "recall_pos", "brier_score"),
        n_resamples=100,
        seed=7,
    )

    assert set(intervals) == {"accuracy", "recall_pos", "brier_score"}
    point = compute_metrics(y, good)
    for metric, (low, high) in intervals.items():
        assert low <= point[metric] <= high
        assert low <= high


def test_bootstrap_metric_ci_rejects_unknown_metric() -> None:
    y, good, _ = _dataset()

    with pytest.raises(ValueError, match="unknown"):
        bootstrap_metric_ci(y, good, metrics=("not_a_metric",), n_resamples=10)


def test_paired_bootstrap_diff_prefers_better_scores() -> None:
    y, good, bad = _dataset()

    result = paired_bootstrap_metric_diff(y, good, bad, metric="macro_f1", n_resamples=200, seed=7)

    assert result["difference"] > 0.9
    assert result["low"] > 0.0
    assert result["high"] <= 1.0
    assert result["prob_a_better"] == 1.0
    assert result["n_resamples"] > 0


def test_paired_bootstrap_diff_identical_scores_is_zero() -> None:
    y, good, _ = _dataset()

    result = paired_bootstrap_metric_diff(y, good, good, metric="pr_auc", n_resamples=50, seed=7)

    assert result["difference"] == 0.0
    assert result["low"] == 0.0
    assert result["high"] == 0.0
    assert result["prob_a_better"] == 0.0


def test_bootstrap_cost_ci_brackets_point() -> None:
    y, _, bad = _dataset()
    predictions = (bad >= 0.5).astype(int)

    point, low, high = bootstrap_cost_ci(y, predictions, fn_fp_ratio=3.0, n_resamples=100, seed=7)

    assert point == pytest.approx(2000.0)
    assert low <= point <= high
    assert low >= 0.0


def test_bootstrap_cost_ci_rejects_negative_ratio() -> None:
    y, good, _ = _dataset()
    predictions = (good >= 0.5).astype(int)

    with pytest.raises(ValueError, match="non-negative"):
        bootstrap_cost_ci(y, predictions, fn_fp_ratio=-1.0, n_resamples=10)


def _naive_average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    positives = int(np.sum(y == 1))
    order = np.argsort(-scores, kind="mergesort")
    sorted_true = y[order]
    sorted_scores = scores[order]
    tp = fp = 0
    previous_recall = 0.0
    total = 0.0
    index = 0
    while index < len(sorted_true):
        end = index
        while end + 1 < len(sorted_true) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        tp += int(np.sum(sorted_true[index : end + 1] == 1))
        fp += int(np.sum(sorted_true[index : end + 1] == 0))
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 0.0
        total += (recall - previous_recall) * precision
        previous_recall = recall
        index = end + 1
    return total


def _naive_roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    positives = int(np.sum(y == 1))
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    index = 0
    while index < len(sorted_scores):
        end = index
        while end + 1 < len(sorted_scores) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        ranks[order[index : end + 1]] = (index + end) / 2.0 + 1.0
        index = end + 1
    rank_sum = float(np.sum(ranks[y == 1]))
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def test_vectorized_ranking_metrics_match_naive_reference_with_ties() -> None:
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, size=500)
    scores = np.round(rng.random(500), decimals=2)  # forces many ties

    metrics = compute_metrics(y, scores)

    assert metrics["pr_auc"] == pytest.approx(_naive_average_precision(y, scores), abs=1e-12)
    assert metrics["roc_auc"] == pytest.approx(_naive_roc_auc(y, scores), abs=1e-12)
