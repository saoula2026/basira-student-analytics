from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from basira.features.prediction_point import PREDICTION_POINT_FEATURES  # noqa: E402
from basira.models.baselines import MODEL_NAMES, build_model  # noqa: E402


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


def test_experiment_config_models_match_factory() -> None:
    config = yaml.safe_load(
        Path("experiments/configs/phase2_baselines.yaml").read_text(encoding="utf-8")
    )

    assert set(config["models"]) == set(MODEL_NAMES)
    assert config["seed"] == 42
    assert config["cost_ratios"] == [1, 3, 5, 10]
