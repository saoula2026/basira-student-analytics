from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")
pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

from basira.data.schema import (  # noqa: E402
    UCI697_FLOAT_FEATURES,
    UCI697_INT_FEATURES,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_phase2.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_phase2", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_synthetic_csv(path: Path) -> None:
    rng = np.random.default_rng(42)
    rows = 300
    data: dict[str, object] = {}
    for column in UCI697_INT_FEATURES:
        data[column] = rng.integers(0, 5, size=rows)
    for column in UCI697_FLOAT_FEATURES:
        data[column] = rng.normal(10.0, 2.0, size=rows)
    data["Target"] = ["Dropout"] * 120 + ["Graduate"] * 120 + ["Enrolled"] * 60
    pd.DataFrame(data).to_csv(path, sep=";", index=False)


def test_synthetic_phase2_run_writes_guarded_outputs(tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    _write_synthetic_csv(data_path)
    config = {
        "experiment_id": "synthetic_smoke",
        "seed": 42,
        "data_path": str(data_path),
        "test_size": 0.2,
        "cv": {"n_splits": 3, "seeds": [42]},
        "bootstrap": {"n_resamples": 50},
        "precision_floor": 0.5,
        "cost_ratios": [1, 3, 5, 10],
        "models": {
            "logistic_regression": {"params": {}},
            "random_forest": {"params": {"n_estimators": 10}},
            "xgboost": {"params": {"n_estimators": 10}},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out_dir = tmp_path / "run"

    exit_code = _load_script().main(["--config", str(config_path), "--out-dir", str(out_dir)])

    assert exit_code == 0
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    feature_columns = results["data"]["features"]
    assert len(feature_columns) == 30
    assert not [column for column in feature_columns if "2nd sem" in column]
    assert results["split"]["train_size"] == 192
    assert results["split"]["test_size"] == 48

    summary = pd.read_csv(out_dir / "summary.csv")
    assert set(summary["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert "model_size" in summary.columns
    assert (summary["model_size"] > 0).all()
    assert all(model["model_size"] > 0 for model in results["models"].values())
    for column in (
        "macro_f1",
        "pr_auc",
        "roc_auc",
        "balanced_accuracy",
        "brier_score",
        "log_loss",
        "ece",
        "precision_pos",
        "recall_pos",
        "macro_f1_low",
        "macro_f1_high",
        "macro_f1_at_oof_threshold",
        "precision_at_oof_threshold",
        "recall_at_oof_threshold",
    ):
        assert column in summary.columns

    costs = pd.read_csv(out_dir / "costs.csv")
    assert set(costs["ratio"]) == {1, 3, 5, 10}
    assert "cost_per_1000_at_oof_threshold" in costs.columns
    assert len(costs) == 12
    assert (out_dir / "cv_stability.csv").exists()
    calibration = pd.read_csv(out_dir / "calibration.csv")
    assert set(calibration["model"]) == {"logistic_regression", "random_forest", "xgboost"}
    thresholds = pd.read_csv(out_dir / "thresholds.csv")
    assert {"default_0.500", "oof_precision_floor", "oof_cost_optimal_10:1"}.issubset(
        set(thresholds["operating_point"])
    )
    figures = list((out_dir / "figures").glob("phase2_*.png"))
    # Part 5: duplicate cost frontier removed (canonical figure is RQ3's).
    assert len(figures) == 4


def test_synthetic_phase2_run_supports_train_cv_param_grid(tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    _write_synthetic_csv(data_path)
    config = {
        "experiment_id": "synthetic_tuned",
        "seed": 42,
        "data_path": str(data_path),
        "test_size": 0.2,
        "cv": {"n_splits": 2, "seeds": [42]},
        "bootstrap": {"n_resamples": 20},
        "precision_floor": 0.5,
        "cost_ratios": [1, 10],
        "tuning": {"scoring": "macro_f1", "n_splits": 2, "cv_seeds": [42]},
        "models": {
            "logistic_regression": {
                "params": {},
                "param_grid": {"C": [0.1, 1.0], "penalty": ["l1", "l2"]},
            },
        },
    }
    config_path = tmp_path / "config_tuned.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out_dir = tmp_path / "run_tuned"

    assert _load_script().main(["--config", str(config_path), "--out-dir", str(out_dir)]) == 0
    tuning_cv = pd.read_csv(out_dir / "cv_tuning.csv")
    assert len(tuning_cv) == 4
    assert int(tuning_cv["selected"].sum()) == 1
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    assert results["split"]["train_size"] == 192
    assert set(results["models"]["logistic_regression"]["params"]).issubset({"C", "penalty"})
