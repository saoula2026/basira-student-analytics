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

from basira.data.schema import (  # noqa: E402
    UCI697_FLOAT_FEATURES,
    UCI697_INT_FEATURES,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_p2_validity.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_p2_validity", SCRIPT)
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


def test_synthetic_p2_validity_run_writes_audit_and_sensitivity_outputs(tmp_path: Path) -> None:
    data_path = tmp_path / "synthetic.csv"
    _write_synthetic_csv(data_path)
    config = {
        "experiment_id": "synthetic_p2_validity",
        "seed": 42,
        "data_path": str(data_path),
        "test_size": 0.2,
        "cv": {"n_splits": 2, "seeds": [42]},
        "correlation_threshold": 0.7,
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
    assert results["data"]["rows"] == 300
    assert results["split"]["train_size"] == 192
    assert results["split"]["test_size"] == 48
    assert results["split"]["locked_split_verified"] is False

    tables = out_dir / "tables"
    zero_grade = pd.read_csv(tables / "zero_grade_breakdown.csv")
    assert len(zero_grade) == 5
    assert int(zero_grade["n"].sum()) == 300

    ratios = pd.read_csv(tables / "participation_ratios.csv")
    assert set(ratios["ratio"]) == {"pass_rate", "eval_rate"}
    assert (ratios["n_defined"] + ratios["n_missing"] == 300).all()

    variants = pd.read_csv(tables / "feature_variants_cv.csv")
    assert len(variants) == 4 * 3 * 2
    assert set(variants["variant"]) == {
        "base",
        "base_plus_ratios",
        "base_plus_ratios_zero_fill",
        "base_without_macro",
    }
    assert (tables / "macro_cohorts.csv").exists()
    assert (tables / "correlation_pairs.csv").exists()
    assert (tables / "correlation_clusters.csv").exists()
    redundancy = pd.read_csv(tables / "redundancy_summary.csv")
    assert "check" in redundancy.columns

    sensitivity_binary = pd.read_csv(tables / "sensitivity_binary.csv")
    assert len(sensitivity_binary) == 3
    sensitivity_3class = pd.read_csv(tables / "sensitivity_3class.csv")
    assert len(sensitivity_3class) == 3
    per_class = pd.read_csv(tables / "sensitivity_3class_per_class.csv")
    assert len(per_class) == 9
    confusion = pd.read_csv(tables / "sensitivity_3class_confusion.csv")
    assert len(confusion) == 9

    figures = sorted((out_dir / "figures").glob("p2_*.png"))
    assert len(figures) == 2
