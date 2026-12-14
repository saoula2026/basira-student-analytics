from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.evaluation.fairness import (
    group_metric_difference,
    subgroup_calibration,
    subgroup_metrics_with_ci,
    subgroup_threshold_curve,
)


def _fairness_data() -> tuple[np.ndarray, np.ndarray, pd.Series]:
    # Non-holders are perfectly ranked; holders have positives below 0.5.
    y = np.array([1] * 60 + [0] * 60 + [1] * 40 + [0] * 40)
    scores = np.concatenate(
        [
            np.full(60, 0.90),
            np.full(60, 0.10),
            np.full(40, 0.40),
            np.full(40, 0.05),
        ]
    )
    groups = pd.Series(["0"] * 120 + ["1"] * 80)
    return y, scores, groups


def test_subgroup_metrics_with_ci_returns_long_interval_rows() -> None:
    y, scores, groups = _fairness_data()

    table = subgroup_metrics_with_ci(
        y,
        scores,
        {"Scholarship holder": groups},
        metrics=("recall_pos", "precision_pos", "pr_auc"),
        min_rows=30,
        n_resamples=50,
        seed=7,
    )

    assert list(table.columns) == [
        "attribute",
        "group",
        "n",
        "prevalence",
        "metric",
        "value",
        "low",
        "high",
        "n_resamples",
        "suppressed",
    ]
    non_holder = table[
        (table["attribute"] == "Scholarship holder")
        & (table["group"] == "0")
        & (table["metric"] == "recall_pos")
    ].iloc[0]
    holder = table[
        (table["attribute"] == "Scholarship holder")
        & (table["group"] == "1")
        & (table["metric"] == "recall_pos")
    ].iloc[0]

    assert non_holder["value"] == pytest.approx(1.0)
    assert non_holder["low"] == pytest.approx(1.0)
    assert non_holder["high"] == pytest.approx(1.0)
    assert holder["value"] == pytest.approx(0.0)
    assert holder["low"] == pytest.approx(0.0)
    assert holder["high"] == pytest.approx(0.0)
    assert holder["prevalence"] == pytest.approx(0.5)


def test_subgroup_metrics_with_ci_suppresses_tiny_groups() -> None:
    y, scores, groups = _fairness_data()
    labels = groups.tolist() + ["tiny"] * 5
    y = np.concatenate([y, np.zeros(5, dtype=int)])
    scores = np.concatenate([scores, np.full(5, 0.2)])

    table = subgroup_metrics_with_ci(
        y,
        scores,
        {"Scholarship holder": pd.Series(labels)},
        metrics=("recall_pos",),
        min_rows=30,
        n_resamples=10,
        seed=7,
    )

    tiny = table[table["group"] == "tiny"]
    assert len(tiny) == 1
    assert bool(tiny.iloc[0]["suppressed"]) is True
    assert pd.isna(tiny.iloc[0]["value"])
    assert pd.isna(tiny.iloc[0]["low"])
    assert pd.isna(tiny.iloc[0]["high"])


def test_group_metric_difference_detects_recall_gap() -> None:
    y, scores, groups = _fairness_data()

    result = group_metric_difference(
        y,
        scores,
        groups.to_numpy() == "1",
        groups.to_numpy() == "0",
        metric="recall_pos",
        n_resamples=100,
        seed=7,
        n_permutations=100,
        permutation_seed=7,
    )

    assert result["difference"] == pytest.approx(-1.0)
    assert result["high"] < 0.0
    assert result["p_value"] < 0.05
    assert result["prob_a_higher"] == 0.0


def test_subgroup_threshold_curve_tracks_recall_and_flag_rate() -> None:
    y, scores, groups = _fairness_data()

    table = subgroup_threshold_curve(
        y,
        scores,
        {"Scholarship holder": groups},
        thresholds=(0.2, 0.5, 0.9),
        min_rows=30,
    )

    holder = table[
        (table["attribute"] == "Scholarship holder") & (table["group"] == "1")
    ].set_index("threshold")
    assert holder.loc[0.2, "recall_pos"] == pytest.approx(1.0)
    assert holder.loc[0.5, "recall_pos"] == pytest.approx(0.0)
    assert holder.loc[0.9, "recall_pos"] == pytest.approx(0.0)
    assert holder["flag_rate"].is_monotonic_decreasing
    assert set(table["group"]) == {"0", "1", "all"}


def test_subgroup_calibration_reports_ece_and_bins() -> None:
    y = np.array([1] * 20 + [0] * 80 + [1] * 50 + [0] * 50)
    scores = np.full(200, 0.2)
    groups = pd.Series(["calibrated"] * 100 + ["miscalibrated"] * 100)

    summary, bins = subgroup_calibration(
        y,
        scores,
        {"Group": groups},
        n_bins=5,
        min_rows=30,
    )

    calibrated = summary[summary["group"] == "calibrated"].iloc[0]
    miscalibrated = summary[summary["group"] == "miscalibrated"].iloc[0]
    assert calibrated["ece"] == pytest.approx(0.0, abs=1e-12)
    assert miscalibrated["ece"] == pytest.approx(0.3, abs=1e-12)
    assert int(bins[bins["group"] == "calibrated"]["count"].sum()) == 100
    assert int(bins[bins["group"] == "miscalibrated"]["count"].sum()) == 100
