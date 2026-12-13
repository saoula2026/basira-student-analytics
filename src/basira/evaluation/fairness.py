"""Subgroup performance screening for the Phase 4 fairness check (T-402)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from basira.evaluation.metrics import compute_metrics

_METRIC_COLUMNS = ["accuracy", "macro_f1", "precision_pos", "recall_pos"]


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
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    if len(y_values) != len(score_values):
        raise ValueError("y_true and scores must have the same length")
    if len(y_values) == 0:
        raise ValueError("y_true must contain at least one row")
    for attribute, series in groups.items():
        if len(series) != len(y_values):
            raise ValueError(f"group series {attribute!r} must match y_true length")

    def _row(attribute: str, group: str, mask: np.ndarray) -> dict[str, object]:
        n = int(mask.sum())
        row: dict[str, object] = {
            "attribute": attribute,
            "group": group,
            "n": n,
            "prevalence": float(y_values[mask].mean()) if n else float("nan"),
        }
        if n < min_rows or len(np.unique(y_values[mask])) < 2:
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
