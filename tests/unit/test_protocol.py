from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.data.loaders import frame_hash
from basira.data.schema import UCI697_FLOAT_FEATURES, UCI697_INT_FEATURES
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.pipelines.splitting import stratified_split


def _write_synthetic_csv(path: Path, rows: int = 120) -> None:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for column in UCI697_INT_FEATURES:
        data[column] = rng.integers(0, 5, size=rows)
    for column in UCI697_FLOAT_FEATURES:
        data[column] = rng.normal(10.0, 2.0, size=rows)
    data["Target"] = ["Dropout"] * 60 + ["Graduate"] * 60
    pd.DataFrame(data).to_csv(path, sep=";", index=False)


def _synthetic_results(data_path: Path) -> dict[str, object]:
    from basira.data.loaders import load_uci697_dropout

    frame, labels = load_uci697_dropout(data_path, apply_cutoff=True)
    split = stratified_split(frame, labels, test_size=0.2, seed=42)
    return {
        "config": {
            "seed": 42,
            "test_size": 0.2,
            "models": {"logistic_regression": {"params": {"C": 0.2}}},
        },
        "data": {"features": list(frame.columns)},
        "split": {
            "train_hash": frame_hash(split.X_train),
            "test_hash": frame_hash(split.X_test),
        },
        "models": {
            "logistic_regression": {"params": {"C": 0.2}},
        },
    }


def test_load_phase2_results_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Run `make phase2`"):
        load_phase2_results(tmp_path)


def test_load_phase2_results_rejects_invalid_structure(tmp_path: Path) -> None:
    (tmp_path / "results.json").write_text(json.dumps({"models": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected"):
        load_phase2_results(tmp_path)


def test_phase2_model_params_returns_recorded_params() -> None:
    results = {"models": {"random_forest": {"params": {"max_depth": 6}}}}

    assert phase2_model_params(results, "random_forest") == {"max_depth": 6}


def test_phase2_model_params_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="not present"):
        phase2_model_params({"models": {}}, "xgboost")


def test_reconstruct_split_verifies_hashes(tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    _write_synthetic_csv(data_path)
    results = _synthetic_results(data_path)

    split = reconstruct_split(data_path, results)

    assert len(split.X_train) == 96
    assert len(split.X_test) == 24
    assert frame_hash(split.X_train) == results["split"]["train_hash"]


def test_reconstruct_split_rejects_hash_mismatch(tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    _write_synthetic_csv(data_path)
    results = _synthetic_results(data_path)
    results["split"]["test_hash"] = "0" * 64

    with pytest.raises(ValueError, match="test split hash"):
        reconstruct_split(data_path, results)
