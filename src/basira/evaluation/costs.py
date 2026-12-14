"""Relative FN:FP cost sensitivity, numpy only (spec §4 T-204)."""

from __future__ import annotations

import numpy as np

from basira.evaluation.metrics import confusion_counts


def cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray, *, fn_fp_ratio: float) -> float:
    """Cost per 1,000 students: FP weight 1, FN weight ``fn_fp_ratio``."""
    counts = confusion_counts(y_true, y_pred)
    total = counts["fp"] + fn_fp_ratio * counts["fn"]
    return float(total / len(np.asarray(y_true)) * 1000.0)


def cost_table(
    y_true: np.ndarray, y_pred: np.ndarray, ratios: tuple[int, ...] = (1, 3, 5, 10)
) -> dict[int, float]:
    """Return cost per 1,000 for each FN:FP ratio."""
    return {ratio: cost_per_1000(y_true, y_pred, fn_fp_ratio=ratio) for ratio in ratios}
