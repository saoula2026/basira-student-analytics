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

from basira.data.loaders import load_uci697_dropout  # noqa: E402
from basira.data.schema import (  # noqa: E402
    UCI697_FLOAT_FEATURES,
    UCI697_INT_FEATURES,
)
from basira.pipelines.splitting import stratified_split  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "run_rq1_outliers.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_rq1_outliers", SCRIPT)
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


def test_rq1_evaluates_train_split_only_and_ignores_test_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_csv = tmp_path / "clean.csv"
    corrupt_csv = tmp_path / "corrupt.csv"
    _write_synthetic_csv(clean_csv)

    features, target = load_uci697_dropout(clean_csv, apply_cutoff=True)
    split = stratified_split(features, target, test_size=0.2, seed=42)

    # Corrupt every test row in the raw CSV while keeping training rows intact.
    raw_df = pd.read_csv(clean_csv, sep=";")
    binary_indices = raw_df.index[raw_df["Target"].isin(["Dropout", "Graduate"])]
    from sklearn.model_selection import train_test_split

    _, test_pos = train_test_split(
        np.arange(len(binary_indices)),
        test_size=0.2,
        random_state=42,
        stratify=target.to_numpy(),
        shuffle=True,
    )
    corrupt_raw = raw_df.copy()
    corrupt_raw.loc[binary_indices[test_pos], "Curricular units 1st sem (grade)"] = 9999.0
    corrupt_raw.to_csv(corrupt_csv, sep=";", index=False)

    module = _load_script()
    report_clean = tmp_path / "rq1_clean.md"
    report_corrupt = tmp_path / "rq1_corrupt.md"

    def _run_for(data_path: Path, out_dir: Path, report_path: Path) -> dict[str, object]:
        cfg = {
            "experiment_id": "rq1_synthetic",
            "seed": 42,
            "data_path": str(data_path),
            "test_size": 0.2,
            "cv": {"n_splits": 3, "seeds": [42]},
            "models": ["logistic_regression"],
            "detectors": ["none", "isolation_forest", "pca_dbscan"],
            "contamination": 0.05,
            "dbscan": {"variance": 0.90, "min_samples": 5, "eps_quantile": 0.95},
        }
        cfg_path = out_dir.parent / f"{out_dir.name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        monkeypatch.setattr(module, "REPORT_PATH", report_path)
        assert module.main(["--config", str(cfg_path), "--out-dir", str(out_dir)]) == 0
        return json.loads((out_dir / "results.json").read_text(encoding="utf-8"))

    clean_out = tmp_path / "run_clean"
    corrupt_out = tmp_path / "run_corrupt"
    clean_results = _run_for(clean_csv, clean_out, report_clean)
    corrupt_results = _run_for(corrupt_csv, corrupt_out, report_corrupt)

    assert clean_results["split"]["train_size"] == len(split.X_train) == 192
    assert clean_results["split"]["test_size"] == len(split.X_test) == 48
    assert clean_results["split"]["train_hash"] == corrupt_results["split"]["train_hash"]
    assert pd.read_csv(clean_out / "results.csv").equals(pd.read_csv(corrupt_out / "results.csv"))

    report_text = report_clean.read_text(encoding="utf-8")
    assert "192 training rows" in report_text
    assert "48" in report_text
