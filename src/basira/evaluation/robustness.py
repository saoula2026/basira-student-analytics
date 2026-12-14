"""Stage G robustness helpers (V2, D-025): controlled input perturbations.

Perturbations are applied to held-out validation rows using scales fitted on
the corresponding training fold (model level) — never fitted on the rows being
perturbed. Product-level handling (API omission/unknown rejection rules) is
evaluated separately by the runner through the real `Predictor`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from basira.evaluation.metrics import compute_metrics


def add_gaussian_noise(
    features: pd.DataFrame,
    numeric_features: Sequence[str],
    *,
    levels: Sequence[float],
    scales: pd.Series,
    seed: int,
) -> dict[float, pd.DataFrame]:
    """Return perturbed copies with Gaussian noise ∝ level × per-column scale.

    ``scales`` must come from training rows only. Level 0.0 is the identity.
    Only ``numeric_features`` columns change; other columns are copied verbatim.
    """
    unknown = [c for c in numeric_features if c not in features.columns]
    if unknown:
        raise ValueError(f"unknown numeric features: {unknown}")
    rng = np.random.default_rng(seed)
    result: dict[float, pd.DataFrame] = {}
    base = features.copy()
    for level in levels:
        perturbed = base.copy()
        noise_scale = float(level)
        if noise_scale > 0:
            for column in numeric_features:
                scale = float(scales.loc[column])
                noise = rng.normal(0.0, noise_scale * scale, size=len(perturbed))
                perturbed[column] = perturbed[column].astype(float) + noise
        result[float(level)] = perturbed
    return result


def corrupt_category(
    features: pd.DataFrame,
    column: str,
    *,
    unseen_value: object,
) -> pd.DataFrame:
    """Return a copy with one categorical column set to an unseen value."""
    if column not in features.columns:
        raise ValueError(f"unknown column: {column!r}")
    corrupted = features.copy()
    corrupted[column] = unseen_value
    return corrupted


def degradation_table(
    y_true: np.ndarray,
    clean_scores: np.ndarray,
    perturbed_scores: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Metrics per perturbation scenario with deltas vs the clean scores."""
    y_values = np.asarray(y_true).astype(int)
    clean = np.asarray(clean_scores, dtype=float)
    clean_metrics = compute_metrics(y_values, clean)
    rows: list[dict[str, object]] = []
    for scenario, scores in perturbed_scores.items():
        values = np.asarray(scores, dtype=float)
        if len(values) != len(y_values):
            raise ValueError(f"scenario {scenario!r} scores must match y_true length")
        metrics = compute_metrics(y_values, values)
        rows.append(
            {
                "scenario": str(scenario),
                "macro_f1": float(metrics["macro_f1"]),
                "pr_auc": float(metrics["pr_auc"]),
                "recall_pos": float(metrics["recall_pos"]),
                "brier_score": float(metrics["brier_score"]),
                "delta_macro_f1": float(metrics["macro_f1"] - clean_metrics["macro_f1"]),
                "delta_pr_auc": float(metrics["pr_auc"] - clean_metrics["pr_auc"]),
            }
        )
    return pd.DataFrame(rows)
