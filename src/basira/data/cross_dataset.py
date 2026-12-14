"""Cross-dataset harmonization, transfer evaluation, and shift reporting (RQ2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from basira.config import SEED
from basira.evaluation.metrics import bootstrap_metric_ci, compute_metrics
from basira.pipelines.preprocessing import build_pipeline

HARMONIZED_FEATURES: tuple[str, ...] = (
    "age",
    "early_score",
    "early_pass_rate",
    "study_load",
    "support_need",
)

# Fixed, documented scales keep both datasets comparable without target leakage.
_UCI_CREDITS_PER_SEMESTER = 12.0
_OULAD_CREDITS_PER_YEAR = 120.0
_UCI_GRADE_MAX = 20.0


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(
        age.astype(float),
        bins=[-np.inf, 35.0, 55.0, np.inf],
        right=False,
        labels=[22.0, 45.0, 62.0],
    ).astype(float)


def harmonize_uci(features: pd.DataFrame) -> pd.DataFrame:
    """Map UCI #697 prediction-point features to the 5 transfer features."""
    enrolled = features["Curricular units 1st sem (enrolled)"].astype(float)
    approved = features["Curricular units 1st sem (approved)"].astype(float)
    grade = features["Curricular units 1st sem (grade)"].astype(float)

    pass_rate = np.where(enrolled > 0, approved / enrolled.replace(0, np.nan), 0.0)
    harmonized = pd.DataFrame(
        {
            "age": _age_band(features["Age at enrollment"]),
            "early_score": grade * (100.0 / _UCI_GRADE_MAX),
            "early_pass_rate": pass_rate,
            "study_load": enrolled / _UCI_CREDITS_PER_SEMESTER,
            "support_need": features["Educational special needs"].astype(int),
        }
    )
    return harmonized.reset_index(drop=True)


def harmonize_oulad(features: pd.DataFrame) -> pd.DataFrame:
    """Map OULAD prediction-point features to the same 5 transfer features."""
    age_map = {"0-35": 22.0, "35-55": 45.0, "55<=": 62.0}
    harmonized = pd.DataFrame(
        {
            "age": features["age_band"].map(age_map).astype(float),
            "early_score": features["early_mean_score"].astype(float),
            "early_pass_rate": features["early_pass_rate"].fillna(0.0).astype(float),
            "study_load": features["studied_credits"].astype(float) / _OULAD_CREDITS_PER_YEAR,
            "support_need": (features["disability"] == "Y").astype(int),
        }
    )
    return harmonized.reset_index(drop=True)


def evaluate_transfer(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    seed: int = SEED,
    bootstrap: bool = False,
    n_resamples: int = 2000,
    bootstrap_seed: int | None = None,
) -> dict[str, float | int]:
    """Fit a LogReg on the source train split and score the target test split.

    Preprocessing is fitted on the source training rows only. With
    ``bootstrap=True``, 95% percentile CIs are added for each metric; they
    resample target test rows at the fixed fitted model and do not include
    source-training or cross-dataset uncertainty.
    """
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=seed),
        scale_numeric=True,
        numeric_features=HARMONIZED_FEATURES,
        categorical_features=(),
    )
    pipeline.fit(X_train, y_train)
    scores = np.asarray(pipeline.predict_proba(X_test))[:, 1]
    metrics = compute_metrics(y_test.to_numpy(), scores)
    result: dict[str, float | int] = {
        "macro_f1": metrics["macro_f1"],
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
        "recall_pos": metrics["recall_pos"],
        "accuracy": metrics["accuracy"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    if bootstrap:
        intervals = bootstrap_metric_ci(
            y_test.to_numpy(),
            scores,
            metrics=("macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy"),
            n_resamples=n_resamples,
            seed=seed if bootstrap_seed is None else bootstrap_seed,
        )
        for metric, (low, high) in intervals.items():
            result[f"{metric}_low"] = low
            result[f"{metric}_high"] = high
    return result


def distribution_shift_table(source: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    """Standardized mean differences and missingness for harmonized features."""
    rows: list[dict[str, float | str]] = []
    for feature in HARMONIZED_FEATURES:
        source_values = source[feature].astype(float)
        target_values = target[feature].astype(float)
        source_mean = float(source_values.mean())
        target_mean = float(target_values.mean())
        pooled = float(np.sqrt((source_values.var(ddof=1) + target_values.var(ddof=1)) / 2.0))
        difference = (target_mean - source_mean) / pooled if pooled > 0 else 0.0
        rows.append(
            {
                "feature": feature,
                "source_mean": source_mean,
                "target_mean": target_mean,
                "standardized_mean_diff": float(difference),
                "source_missing": float(source_values.isna().mean()),
                "target_missing": float(target_values.isna().mean()),
            }
        )
    return pd.DataFrame(rows)
