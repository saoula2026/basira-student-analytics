"""Stage E comparison helpers (V2, D-025): Platt calibration and cost measures.

Platt fitting here is a two-argument helper (fit on one labelled score set,
apply to another). Leak-free *evaluation* comes from the caller fitting on
outer-training/inner-OOF scores only — see `run_v2_model_comparison.py` and
`cross_fitted_platt_scores` for the cross-fitted variant.
"""

from __future__ import annotations

import pickle
import time
from typing import Any

import numpy as np
import pandas as pd

from basira.evaluation.metrics import compute_metrics, reliability_curve


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_platt(y_true: np.ndarray, scores: np.ndarray) -> Any:
    """Fit a Platt calibrator (logistic regression on logit(score))."""
    from sklearn.linear_model import LogisticRegression

    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    if len(y_values) != len(score_values):
        raise ValueError("y_true and scores must have the same length")
    if len(np.unique(y_values)) < 2:
        raise ValueError("Platt calibration requires both classes")
    calibrator = LogisticRegression(max_iter=1000)
    calibrator.fit(_logit(score_values).reshape(-1, 1), y_values)
    return calibrator


def apply_platt(calibrator: Any, scores: np.ndarray) -> np.ndarray:
    """Apply a fitted Platt calibrator to scores."""
    return np.asarray(
        calibrator.predict_proba(_logit(np.asarray(scores, dtype=float)).reshape(-1, 1))
    )[:, 1]


def summarize_strategy(
    y_true: np.ndarray,
    scores: np.ndarray,
    scholarship: np.ndarray,
    *,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, float]:
    """Overall + scholarship-subgroup summary for one OOF score vector."""
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    holder = np.asarray(scholarship).astype(int) == 1
    metrics = compute_metrics(y_values, score_values, threshold=threshold)
    curve = reliability_curve(y_values, score_values, n_bins=n_bins)
    out: dict[str, float] = {
        "macro_f1": float(metrics["macro_f1"]),
        "pr_auc": float(metrics["pr_auc"]),
        "roc_auc": float(metrics["roc_auc"]),
        "brier_score": float(metrics["brier_score"]),
        "log_loss": float(metrics["log_loss"]),
        "recall_pos": float(metrics["recall_pos"]),
        "precision_pos": float(metrics["precision_pos"]),
        "ece": float(curve["ece"]),
        "mce": float(curve["mce"]),
    }
    for label, mask in (("holder", holder), ("non_holder", ~holder)):
        if mask.sum() == 0 or len(np.unique(y_values[mask])) < 2:
            out[f"{label}_recall"] = float("nan")
            out[f"{label}_precision"] = float("nan")
            out[f"{label}_roc_auc"] = float("nan")
            continue
        sub = compute_metrics(
            y_values[mask],
            score_values[mask],
            threshold=threshold,
            metrics=("recall_pos", "precision_pos", "roc_auc"),
        )
        out[f"{label}_recall"] = float(sub["recall_pos"])
        out[f"{label}_precision"] = float(sub["precision_pos"])
        out[f"{label}_roc_auc"] = float(sub["roc_auc"])
    out["recall_gap"] = out["holder_recall"] - out["non_holder_recall"]
    return out


def measure_latency_ms(
    pipeline: Any, probe: pd.DataFrame, *, repeats: int = 10
) -> dict[str, float]:
    """Median predict latency on a fixed probe set (batch and per-row)."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if len(probe) == 0:
        raise ValueError("probe must contain at least one row")
    times_ms: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        pipeline.predict_proba(probe)
        times_ms.append((time.perf_counter() - started) * 1000.0)
    median = float(np.median(times_ms))
    return {
        "median_ms_batch": median,
        "median_ms_per_row": median / len(probe),
        "repeats": int(repeats),
        "probe_rows": int(len(probe)),
    }


def serialized_size_bytes(pipeline: Any) -> int:
    """Pickle size in bytes (measurement only; models are never committed)."""
    return len(pickle.dumps(pipeline))
