from __future__ import annotations

import numpy as np

from basira.evaluation.metrics import (
    bootstrap_metric_ci,
    compute_metrics,
    confusion_counts,
    recall_at_threshold,
    threshold_for_recall_at_precision,
)

Y = np.array([0, 0, 1, 1])
S_PERFECT = np.array([0.1, 0.2, 0.8, 0.9])
S_INVERTED = 1 - S_PERFECT


def test_confusion_counts() -> None:
    counts = confusion_counts(Y, np.array([0, 1, 0, 1]))

    assert counts == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}


def test_recall_at_threshold() -> None:
    assert recall_at_threshold(Y, S_PERFECT, 0.8) == 1.0
    assert recall_at_threshold(Y, S_PERFECT, 0.9) == 0.5


def test_perfect_scores() -> None:
    metrics = compute_metrics(Y, S_PERFECT)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_inverted_scores() -> None:
    metrics = compute_metrics(Y, S_INVERTED)

    assert metrics["roc_auc"] == 0.0
    assert metrics["macro_f1"] == 0.0


def test_constant_scores_are_chance() -> None:
    metrics = compute_metrics(Y, np.full(4, 0.5))

    assert metrics["roc_auc"] == 0.5


def test_threshold_for_precision_floor() -> None:
    threshold, precision, recall = threshold_for_recall_at_precision(Y, S_PERFECT, floor=1.0)

    assert precision == 1.0
    assert recall == 1.0
    assert 0.2 < threshold <= 0.8


def test_bootstrap_ci_brackets_point_estimate() -> None:
    confidence_interval = bootstrap_metric_ci(Y, S_PERFECT, n_resamples=50, seed=42)

    assert confidence_interval["macro_f1"][0] <= 1.0 <= confidence_interval["macro_f1"][1]
    assert confidence_interval["pr_auc"][0] <= 1.0 <= confidence_interval["pr_auc"][1]
