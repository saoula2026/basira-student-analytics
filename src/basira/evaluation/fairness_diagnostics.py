"""Stage D fairness diagnostics (V2, D-025): distributions, conditional SHAP,
feature-block ablations, and outlier profiles.

Every function is descriptive. SHAP output here is model attribution in the
selected model's units (shares for cross-group comparison within one model);
it is never causal evidence about dropout. Diagnosis precedes intervention:
nothing here tunes a threshold, calibrator, or model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from basira.evaluation.metrics import compute_metrics, reliability_curve
from basira.explain.shap_analysis import aggregate_importance, normalize_importance

_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def _validate(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, Sequence[Any] | pd.Series],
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


def _group_specs(
    groups: Mapping[str, Sequence[Any] | pd.Series],
) -> list[tuple[str, str, np.ndarray]]:
    specs: list[tuple[str, str, np.ndarray]] = []
    for attribute, series in groups.items():
        values = np.asarray(series)
        for group in sorted(set(values.tolist()), key=str):
            specs.append((attribute, str(group), values == group))
    return specs


def score_distribution_table(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, Sequence[Any] | pd.Series],
    *,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Score quantiles by group x outcome: where do the scores actually sit?"""
    y_values, score_values = _validate(y_true, scores, groups)
    rows: list[dict[str, Any]] = []
    for attribute, group, mask in _group_specs(groups):
        for outcome in (1, 0):
            subset = score_values[mask & (y_values == outcome)]
            if len(subset) == 0:
                continue
            quantiles = np.quantile(subset, _QUANTILES)
            rows.append(
                {
                    "attribute": attribute,
                    "group": group,
                    "outcome": int(outcome),
                    "n": int(len(subset)),
                    "mean": float(subset.mean()),
                    "std": float(subset.std(ddof=1)) if len(subset) > 1 else 0.0,
                    "q10": float(quantiles[0]),
                    "q25": float(quantiles[1]),
                    "median": float(quantiles[2]),
                    "q75": float(quantiles[3]),
                    "q90": float(quantiles[4]),
                    "min": float(subset.min()),
                    "max": float(subset.max()),
                    "share_at_or_above_0.5": float(np.mean(subset >= threshold)),
                }
            )
    return pd.DataFrame(rows)


def ranking_calibration_by_group(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Mapping[str, Sequence[Any] | pd.Series],
    *,
    min_rows: int = 30,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Within-group ranking (ROC/PR-AUC) and calibration (ECE/MCE/Brier/log-loss)."""
    y_values, score_values = _validate(y_true, scores, groups)
    rows: list[dict[str, Any]] = []
    for attribute, group, mask in _group_specs(groups):
        n = int(mask.sum())
        suppressed = n < min_rows or len(np.unique(y_values[mask])) < 2
        row: dict[str, Any] = {
            "attribute": attribute,
            "group": group,
            "n": n,
            "prevalence": float(y_values[mask].mean()) if n else float("nan"),
            "suppressed": suppressed,
        }
        if suppressed:
            row.update(
                {k: np.nan for k in ("roc_auc", "pr_auc", "brier_score", "log_loss", "ece", "mce")}
            )
        else:
            metrics = compute_metrics(
                y_values[mask],
                score_values[mask],
                metrics=("roc_auc", "pr_auc", "brier_score", "log_loss"),
            )
            curve = reliability_curve(y_values[mask], score_values[mask], n_bins=n_bins)
            row.update(
                {
                    "roc_auc": float(metrics["roc_auc"]),
                    "pr_auc": float(metrics["pr_auc"]),
                    "brier_score": float(metrics["brier_score"]),
                    "log_loss": float(metrics["log_loss"]),
                    "ece": float(curve["ece"]),
                    "mce": float(curve["mce"]),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def conditional_shap_importance(
    values: np.ndarray,
    transformed_names: list[str],
    groups: Mapping[str, Sequence[str]],
    mask: np.ndarray,
) -> pd.DataFrame:
    """Normalized SHAP shares computed on subset rows only (one fitted model).

    Shares are within-model and subset-specific: they describe what the
    fitted model relied on for those rows, not what causes dropout.
    """
    array = np.asarray(values, dtype=float)
    mask_values = np.asarray(mask, dtype=bool)
    if array.ndim != 2 or len(mask_values) != len(array):
        raise ValueError("values and mask must have the same length")
    if not mask_values.any():
        raise ValueError("mask must select at least one row")
    subset = array[mask_values]
    grouped: dict[str, list[str]] = {str(k): [str(c) for c in v] for k, v in groups.items()}
    importance = aggregate_importance(subset, transformed_names, grouped)
    return normalize_importance(importance)


def feature_block_variants(
    features: pd.DataFrame,
    blocks: Mapping[str, Sequence[str]],
) -> dict[str, pd.DataFrame]:
    """Return column-drop variants (ablation inputs); original frame untouched."""
    variants: dict[str, pd.DataFrame] = {}
    for name, columns in blocks.items():
        unknown = [str(c) for c in columns if str(c) not in features.columns]
        if unknown:
            raise ValueError(f"variant {name!r} references unknown columns: {unknown}")
        variants[str(name)] = features.drop(columns=list(columns)).copy()
    return variants


def outlier_profile_table(
    y_true: np.ndarray,
    scholarship: np.ndarray,
    flagged: np.ndarray,
) -> pd.DataFrame:
    """Flag rates by scholarship x outcome (descriptive detector profiling)."""
    y_values = np.asarray(y_true).astype(int)
    scholarship_values = np.asarray(scholarship).astype(int)
    flag_values = np.asarray(flagged, dtype=bool)
    if not (len(y_values) == len(scholarship_values) == len(flag_values)):
        raise ValueError("y_true, scholarship, and flagged must have the same length")
    rows: list[dict[str, Any]] = []
    for group in sorted(set(scholarship_values.tolist())):
        for outcome in (1, 0):
            mask = (scholarship_values == group) & (y_values == outcome)
            n = int(mask.sum())
            rows.append(
                {
                    "scholarship": int(group),
                    "outcome": int(outcome),
                    "n": n,
                    "flagged_n": int(flag_values[mask].sum()) if n else 0,
                    "flag_rate": float(flag_values[mask].mean()) if n else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def recall_by_flag(
    y_true: np.ndarray,
    scores: np.ndarray,
    flagged: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, dict[str, float]]:
    """OOF recall/precision on flagged vs unflagged rows (fixed threshold)."""
    y_values = np.asarray(y_true).astype(int)
    score_values = np.asarray(scores, dtype=float)
    flag_values = np.asarray(flagged, dtype=bool)
    if not (len(y_values) == len(score_values) == len(flag_values)):
        raise ValueError("y_true, scores, and flagged must have the same length")
    result: dict[str, dict[str, float]] = {}
    for label, mask in (("flagged", flag_values), ("unflagged", ~flag_values)):
        if mask.sum() == 0 or len(np.unique(y_values[mask])) < 2:
            result[label] = {
                "n": int(mask.sum()),
                "recall_pos": float("nan"),
                "precision_pos": float("nan"),
            }
            continue
        metrics = compute_metrics(
            y_values[mask],
            score_values[mask],
            threshold=threshold,
            metrics=("recall_pos", "precision_pos"),
        )
        result[label] = {
            "n": int(mask.sum()),
            "recall_pos": float(metrics["recall_pos"]),
            "precision_pos": float(metrics["precision_pos"]),
        }
    return result
