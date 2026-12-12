"""Baseline model factory: LogReg -> RF -> XGBoost (D-002, spec §4 T-203)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from basira.config import SEED
from basira.pipelines.preprocessing import build_pipeline

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost")


def build_model(name: str, params: Mapping[str, Any] | None = None) -> Pipeline:
    """Build a preprocessing + baseline estimator pipeline.

    ``params`` override the built-in defaults, so experiment configs control
    hyperparameters while the factory keeps safe defaults.
    """
    overrides = dict(params or {})
    if name == "logistic_regression":
        settings: dict[str, Any] = {
            "max_iter": 1000,
            "random_state": SEED,
            **overrides,
        }
        return build_pipeline(LogisticRegression(**settings), scale_numeric=True)
    if name == "random_forest":
        settings = {
            "n_estimators": 300,
            "random_state": SEED,
            "n_jobs": -1,
            **overrides,
        }
        return build_pipeline(RandomForestClassifier(**settings), scale_numeric=False)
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
        return build_pipeline(XGBClassifier(**settings), scale_numeric=False)
    raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
