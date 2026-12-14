"""Baseline model factory and train-CV tuning: LogReg -> RF -> XGBoost (D-002)."""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from basira.config import SEED
from basira.evaluation.metrics import compute_metrics
from basira.pipelines.preprocessing import build_pipeline
from basira.pipelines.splitting import repeated_cv_splits

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")
_HIGHER_IS_BETTER = {"macro_f1", "pr_auc", "roc_auc"}
_LOWER_IS_BETTER = {"brier_score", "log_loss"}


def normalize_model_params(name: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalize hyperparameter aliases (e.g. ``C`` / ``penalty``) for the installed runtime."""
    overrides = dict(params or {})
    if name != "logistic_regression":
        return overrides

    lr_params = inspect.signature(LogisticRegression).parameters
    if "alpha" in lr_params and "C" in overrides and "alpha" not in overrides:
        c_value = float(overrides.pop("C"))
        if c_value <= 0:
            raise ValueError(f"LogisticRegression C must be positive; got {c_value}")
        overrides["alpha"] = 1.0 / c_value

    if "penalty" in overrides and "penalty" not in lr_params:
        penalty = overrides.pop("penalty")
        if penalty is None or str(penalty).lower() == "none":
            overrides.setdefault("alpha", 0.0)
            overrides.setdefault("l1_ratio", 0.0)
        else:
            key = str(penalty).lower()
            if key == "l1":
                overrides["l1_ratio"] = 1.0
            elif key == "l2":
                overrides["l1_ratio"] = 0.0
            elif key == "elasticnet":
                overrides.setdefault("l1_ratio", 0.5)
            else:
                raise ValueError(f"unsupported LogisticRegression penalty: {penalty!r}")

    if float(overrides.get("l1_ratio", 0.0)) > 0.0 and "solver" not in overrides:
        overrides["solver"] = "newton-cd" if "alpha" in lr_params else "saga"
    return overrides


def build_model(
    name: str,
    params: Mapping[str, Any] | None = None,
    *,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    encoding: str = "refined",
) -> Pipeline:
    """Build a preprocessing + baseline estimator pipeline.

    ``params`` override the built-in defaults, so experiment configs control
    hyperparameters while the factory keeps safe defaults. ``numeric_features``
    and ``categorical_features`` override the UCI #697 defaults for sensitivity
    and ablation variants without changing the model family. ``encoding``
    selects the Part 5 refined representation (default) or the legacy full
    one-hot representation used for the Phase 2 committed results.
    """
    overrides = normalize_model_params(name, params)
    if name == "logistic_regression":
        settings: dict[str, Any] = {
            "max_iter": 1000,
            "random_state": SEED,
            **overrides,
        }
        return build_pipeline(
            LogisticRegression(**settings),
            scale_numeric=True,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            encoding=encoding,
        )
    if name == "random_forest":
        settings = {
            "n_estimators": 300,
            "random_state": SEED,
            "n_jobs": -1,
            **overrides,
        }
        return build_pipeline(
            RandomForestClassifier(**settings),
            scale_numeric=False,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            encoding=encoding,
        )
    if name == "xgboost":
        settings = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 4,
            "random_state": SEED,
            "n_jobs": -1,
            "eval_metric": "logloss",
            **overrides,
        }
        return build_pipeline(
            XGBClassifier(**settings),
            scale_numeric=False,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            encoding=encoding,
        )
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")


def expand_param_grid(
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expand a parameter grid mapping or candidate list into concrete parameter dicts."""
    if isinstance(param_grid, Mapping):
        if not param_grid:
            raise ValueError("param_grid must not be empty")
        candidates = [dict(item) for item in ParameterGrid(dict(param_grid))]
    else:
        candidates = [dict(item) for item in param_grid]
    if not candidates:
        raise ValueError("param_grid produced zero candidate configurations")
    return candidates


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean()) if len(array) else float("nan")
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return mean, std


def tune_model_cv(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    base_params: Mapping[str, Any] | None = None,
    seeds: Sequence[int] = (SEED,),
    n_splits: int = 5,
    scoring: str = "macro_f1",
) -> dict[str, Any]:
    """Tune hyperparameters strictly on training CV folds (never touches test rows)."""
    if scoring not in _HIGHER_IS_BETTER and scoring not in _LOWER_IS_BETTER:
        allowed = sorted(_HIGHER_IS_BETTER | _LOWER_IS_BETTER)
        raise ValueError(f"unsupported tuning scoring {scoring!r}; expected one of {allowed}")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same length")

    candidates = expand_param_grid(param_grid)
    folds = repeated_cv_splits(
        y_train, seeds=tuple(int(seed) for seed in seeds), n_splits=int(n_splits)
    )
    y_values = y_train.to_numpy()
    base = dict(base_params or {})

    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        merged = {**base, **candidate}
        scores_by_metric: dict[str, list[float]] = {
            "macro_f1": [],
            "pr_auc": [],
            "roc_auc": [],
            "brier_score": [],
            "log_loss": [],
        }
        fit_times: list[float] = []
        for _, train_index, validation_index in folds:
            started = time.perf_counter()
            pipeline = build_model(name, merged).fit(
                X_train.iloc[train_index], y_train.iloc[train_index]
            )
            fit_times.append(time.perf_counter() - started)
            probs = np.asarray(pipeline.predict_proba(X_train.iloc[validation_index]))[:, 1]
            fold_metrics = compute_metrics(y_values[validation_index], probs)
            for metric_name in scores_by_metric:
                scores_by_metric[metric_name].append(fold_metrics[metric_name])

        f1_mean, f1_std = _mean_std(scores_by_metric["macro_f1"])
        pr_mean, pr_std = _mean_std(scores_by_metric["pr_auc"])
        roc_mean, roc_std = _mean_std(scores_by_metric["roc_auc"])
        brier_mean, brier_std = _mean_std(scores_by_metric["brier_score"])
        loss_mean, loss_std = _mean_std(scores_by_metric["log_loss"])
        rows.append(
            {
                "model": name,
                "params_json": json.dumps(candidate, sort_keys=True),
                "params": candidate,
                "cv_macro_f1_mean": f1_mean,
                "cv_macro_f1_std": f1_std,
                "cv_pr_auc_mean": pr_mean,
                "cv_pr_auc_std": pr_std,
                "cv_roc_auc_mean": roc_mean,
                "cv_roc_auc_std": roc_std,
                "cv_brier_mean": brier_mean,
                "cv_brier_std": brier_std,
                "cv_log_loss_mean": loss_mean,
                "cv_log_loss_std": loss_std,
                "fit_seconds_mean": float(np.mean(fit_times)),
                "n_folds": len(folds),
                "selected": False,
            }
        )

    score_col = {
        "macro_f1": "cv_macro_f1_mean",
        "pr_auc": "cv_pr_auc_mean",
        "roc_auc": "cv_roc_auc_mean",
        "brier_score": "cv_brier_mean",
        "log_loss": "cv_log_loss_mean",
    }[scoring]
    std_col = score_col[:-5] + "_std"

    if scoring in _HIGHER_IS_BETTER:
        best_idx = max(range(len(rows)), key=lambda i: (rows[i][score_col], -rows[i][std_col], -i))
    else:
        best_idx = min(range(len(rows)), key=lambda i: (rows[i][score_col], rows[i][std_col], i))

    rows[best_idx]["selected"] = True
    table = pd.DataFrame(rows)
    return {
        "model": name,
        "scoring": scoring,
        "best_params": dict(rows[best_idx]["params"]),
        "best_score": float(rows[best_idx][score_col]),
        "candidates": table,
    }
