from __future__ import annotations

import numpy as np
import pytest

from basira.evaluation.metrics import (
    bootstrap_metric_ci,
    brier_score,
    compute_metrics,
    confusion_counts,
    log_loss,
    recall_at_threshold,
    reliability_curve,
    threshold_for_min_cost,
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


def test_calibration_metrics_known_values() -> None:
    # (0.1^2 + 0.2^2 + 0.2^2 + 0.1^2) / 4 = 0.10 / 4 = 0.025
    assert brier_score(Y, S_PERFECT) == pytest.approx(0.025)
    assert log_loss(Y, S_PERFECT) == pytest.approx(
        -(np.log(0.9) + np.log(0.8) + np.log(0.8) + np.log(0.9)) / 4.0
    )
    assert brier_score(Y, S_INVERTED) > brier_score(Y, S_PERFECT)
    assert log_loss(Y, S_INVERTED) > log_loss(Y, S_PERFECT)

    metrics = compute_metrics(Y, S_PERFECT)
    assert metrics["brier_score"] == pytest.approx(0.025)
    assert metrics["log_loss"] == pytest.approx(log_loss(Y, S_PERFECT))


def test_reliability_curve_uniform_and_quantile() -> None:
    curve = reliability_curve(Y, S_PERFECT, n_bins=5, strategy="uniform")
    assert curve["n_bins"] == 5
    assert curve["strategy"] == "uniform"
    assert sum(bin_row["count"] for bin_row in curve["bins"]) == len(Y)
    assert 0.0 <= curve["ece"] <= 1.0
    assert 0.0 <= curve["mce"] <= 1.0

    q_curve = reliability_curve(Y, S_PERFECT, n_bins=2, strategy="quantile")
    assert q_curve["strategy"] == "quantile"
    assert sum(bin_row["count"] for bin_row in q_curve["bins"]) == len(Y)

    with pytest.raises(ValueError, match="strategy"):
        reliability_curve(Y, S_PERFECT, strategy="invalid")


def test_threshold_for_min_cost_adapts_to_fn_fp_ratio() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.45, 0.35, 0.7, 0.8])
    thresh_high_fn, cost_high_fn = threshold_for_min_cost(y, scores, fn_fp_ratio=10.0)
    thresh_balanced, cost_balanced = threshold_for_min_cost(y, scores, fn_fp_ratio=1.0)

    # Under 10:1 FN:FP penalty, threshold 0.35 gives 2 FP, 0 FN -> 2000/7 vs 10000/7 at 0.7.
    assert thresh_high_fn <= 0.35
    assert cost_high_fn == pytest.approx(2000.0 / 7.0)
    # Under 1:1 penalty, threshold 0.7 gives 0 FP, 1 FN -> 1000/7 < 2000/7.
    assert thresh_balanced > 0.45
    assert cost_balanced == pytest.approx(1000.0 / 7.0)
