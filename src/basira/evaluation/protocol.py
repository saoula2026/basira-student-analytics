"""Shared locked-protocol helpers for Phase 2-derived analyses.

These helpers reconstruct the exact Phase 2 split and read the recorded model
parameters. They verify the committed split hashes before returning data, so a
downstream analysis cannot silently drift onto a different test set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.pipelines.splitting import SplitData, stratified_split


def load_phase2_results(run_dir: str | Path) -> dict[str, Any]:
    """Read and validate a Phase 2 ``results.json``."""
    results_path = Path(run_dir) / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 results not found: {results_path}. Run `make phase2` first."
        )
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict) or "models" not in results or "split" not in results:
        raise ValueError(f"unexpected Phase 2 results structure: {results_path}")
    return results


def phase2_model_params(results: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Return the exact recorded parameters for one Phase 2 model."""
    models = results.get("models", {})
    if model_name not in models:
        raise ValueError(f"model {model_name!r} is not present in the Phase 2 results")
    config_models = results.get("config", {}).get("models", {})
    model_params = models[model_name].get("params")
    if model_params is None:
        model_params = config_models.get(model_name, {}).get("params", {})
    return dict(model_params)


def reconstruct_split(
    data_path: str | Path,
    phase2_results: dict[str, Any],
) -> SplitData:
    """Reconstruct the locked Phase 2 split and verify its feature order/hashes."""
    phase2_config = dict(phase2_results.get("config", {}))
    seed = int(phase2_config.get("seed", 42))
    test_size = float(phase2_config.get("test_size", 0.2))

    features, target = load_uci697_dropout(data_path, apply_cutoff=True)
    assert_prediction_point_cutoff(features.columns)
    expected_features = phase2_results.get("data", {}).get("features")
    if expected_features and list(features.columns) != list(expected_features):
        raise ValueError("feature columns do not match the Phase 2 run")

    split = stratified_split(features, target, test_size=test_size, seed=seed)
    expected_split = dict(phase2_results.get("split", {}))
    if (
        expected_split.get("train_hash")
        and frame_hash(split.X_train) != expected_split["train_hash"]
    ):
        raise ValueError("reconstructed train split hash does not match the Phase 2 run")
    if expected_split.get("test_hash") and frame_hash(split.X_test) != expected_split["test_hash"]:
        raise ValueError("reconstructed test split hash does not match the Phase 2 run")
    return split
