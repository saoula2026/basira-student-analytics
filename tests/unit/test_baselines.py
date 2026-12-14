from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from basira.features.prediction_point import PREDICTION_POINT_FEATURES  # noqa: E402
from basira.models.baselines import (  # noqa: E402
    MODEL_NAMES,
    build_model,
    expand_param_grid,
    tune_model_cv,
)


def _synthetic() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    features = pd.DataFrame(
        {column: rng.integers(0, 4, size=40) for column in PREDICTION_POINT_FEATURES}
    )
    target = pd.Series([0, 1] * 20)
    return features, target


def test_all_models_fit_and_predict() -> None:
    features, target = _synthetic()
    for name in MODEL_NAMES:
        predictions = build_model(name, {}).fit(features, target).predict(features)
        assert set(np.unique(predictions)) <= {0, 1}


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        build_model("nearest_neighbour")


def test_params_override_builtin_defaults() -> None:
    pipeline = build_model("random_forest", {"n_estimators": 10})

    assert pipeline.named_steps["model"].n_estimators == 10


def test_feature_lists_override_preprocessing_columns() -> None:
    features, target = _synthetic()
    features["pass_rate"] = np.linspace(0.0, 1.0, len(features))

    pipeline = build_model(
        "logistic_regression",
        {},
        numeric_features=["Age at enrollment", "pass_rate"],
        categorical_features=["Gender"],
    ).fit(features[["Age at enrollment", "pass_rate", "Gender"]], target)

    transformers = pipeline.named_steps["preprocess"].transformers
    assert list(transformers[0][2]) == ["Age at enrollment", "pass_rate"]
    assert list(transformers[1][2]) == ["Gender"]
    assert set(
        np.unique(pipeline.predict(features[["Age at enrollment", "pass_rate", "Gender"]]))
    ) <= {
        0,
        1,
    }


def test_experiment_config_models_match_factory() -> None:
    config = yaml.safe_load(
        Path("experiments/configs/phase2_baselines.yaml").read_text(encoding="utf-8")
    )

    assert set(config["models"]) == set(MODEL_NAMES)
    assert config["seed"] == 42
    assert config["cost_ratios"] == [1, 3, 5, 10]


def test_regularization_params_across_model_families() -> None:
    features, target = _synthetic()

    lr_l1 = build_model("logistic_regression", {"C": 0.25, "penalty": "l1"}).fit(features, target)
    lr_l2 = build_model("logistic_regression", {"C": 0.5, "penalty": "l2"}).fit(features, target)
    rf = build_model("random_forest", {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 3})
    rf.fit(features, target)
    xgb = build_model(
        "xgboost", {"n_estimators": 10, "max_depth": 3, "reg_lambda": 5.0, "reg_alpha": 1.0}
    ).fit(features, target)

    assert set(np.unique(lr_l1.predict(features))) <= {0, 1}
    assert set(np.unique(lr_l2.predict(features))) <= {0, 1}
    assert rf.named_steps["model"].max_depth == 4
    assert rf.named_steps["model"].min_samples_leaf == 3
    assert xgb.named_steps["model"].reg_lambda == 5.0


def test_tune_model_cv_evaluates_candidates_and_selects_best() -> None:
    features, target = _synthetic()
    grid = {"C": [0.1, 1.0], "penalty": ["l1", "l2"]}
    assert len(expand_param_grid(grid)) == 4

    result = tune_model_cv(
        "logistic_regression",
        features,
        target,
        grid,
        seeds=(42,),
        n_splits=2,
        scoring="log_loss",
    )
    table = result["candidates"]
    assert len(table) == 4
    assert int(table["selected"].sum()) == 1
    assert set(result["best_params"]).issubset({"C", "penalty"})
    assert result["best_score"] == pytest.approx(float(table["cv_log_loss_mean"].min()))
