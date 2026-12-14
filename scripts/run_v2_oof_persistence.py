"""V2 Stage C: persist row-linked OOF predictions on the locked training split.

Usage:
    python scripts/run_v2_oof_persistence.py --config experiments/configs/v2_oof_persistence.yaml

Scores reproduce the V1 fairness screen exactly (same StratifiedKFold, same
Phase 2 parameters, `cross_val_predict` on the locked training split only).
The locked test split is never scored. Cross-fitted Platt scores are computed
with `cross_fitted_platt_scores` (each fold's calibrator fitted without that
fold); they are persisted alongside the raw scores, never fitted-and-scored
on the same rows.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from basira.cli_common import (
    build_standard_parser,
    config_hash,
    resolve_standard_paths,
    write_json,
)
from basira.config import ROOT
from basira.evaluation.fairness import build_oof_frame, cross_fitted_platt_scores
from basira.evaluation.metrics import compute_metrics
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.models.baselines import build_model

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "v2_oof_persistence.yaml"
V1_FAIRNESS_TABLE = ROOT / "reports" / "tables" / "phase4_fairness.csv"
CALIBRATION_EPS = 1e-6


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_standard_parser(
        __doc__,
        default_config=DEFAULT_CONFIG,
        include_data=True,
        include_phase2_run=True,
    ).parse_args(argv)


def _fold_assignment(
    y_train: pd.Series, *, n_splits: int, seed: int
) -> tuple[np.ndarray, Path | None]:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(y_train), dtype=int)
    for fold_index, (_, valid_index) in enumerate(splitter.split(y_train, y_train)):
        folds[valid_index] = fold_index
    return folds, None


def _check_v1_reproduction(model_name: str, y_values: np.ndarray, scores: np.ndarray) -> None:
    """Assert LR overall metrics match the committed V1 fairness screen."""
    if model_name != "logistic_regression" or not V1_FAIRNESS_TABLE.is_file():
        return
    table = pd.read_csv(V1_FAIRNESS_TABLE)
    overall = table[table["attribute"] == "overall"].iloc[0]
    metrics = compute_metrics(y_values, scores, threshold=0.5)
    for column in ("macro_f1", "precision_pos", "recall_pos"):
        expected = float(overall[column])
        if abs(metrics[column] - expected) > 1e-6:
            raise ValueError(
                f"OOF reproduction mismatch for {column}: {metrics[column]} != V1 {expected}"
            )


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    n_splits = int(config.get("n_splits", 5))
    model_names = [str(value) for value in config["models"]]

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    y_values = split.y_train.to_numpy()
    folds, _ = _fold_assignment(split.y_train, n_splits=n_splits, seed=seed)
    row_ids = np.arange(len(split.X_train))

    frames: list[pd.DataFrame] = []
    protocol = {
        "seed": seed,
        "n_splits": n_splits,
        "models": model_names,
        "train_rows": int(len(split.X_train)),
        "evaluation_data": "locked training split only (OOF); test split not scored",
        "row_id": "locked-train position (hash-verified reconstruction)",
    }
    overall_metrics: dict[str, Any] = {}

    for model_name in model_names:
        params = phase2_model_params(phase2_results, model_name)
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = np.asarray(
            cross_val_predict(
                build_model(model_name, params),
                split.X_train,
                split.y_train,
                cv=splitter,
                method="predict_proba",
            )
        )[:, 1]
        _check_v1_reproduction(model_name, y_values, scores)
        frame = build_oof_frame(
            row_ids=row_ids, y_true=y_values, scores=scores, folds=folds, model=model_name
        )
        calibrated = cross_fitted_platt_scores(y_values, scores, folds)
        frame["score_platt_crossfitted"] = calibrated[frame["row_id"].to_numpy()]
        frames.append(frame)
        metrics = compute_metrics(y_values, scores)
        overall_metrics[model_name] = {
            key: float(metrics[key])
            for key in ("macro_f1", "pr_auc", "roc_auc", "recall_pos", "brier_score", "log_loss")
        }
        print(f"{model_name}: OOF persisted (macro_f1={metrics['macro_f1']:.4f})")

    persisted = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    persisted.to_csv(out_dir / "oof_predictions.csv", index=False)

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": config_hash(config),
        "seed": seed,
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "phase2_config_hash": phase2_results.get("config_hash"),
        "phase2_split": phase2_results.get("split"),
        "protocol": protocol,
        "overall_oof_metrics": overall_metrics,
        "rows": int(len(persisted)),
    }
    write_json(out_dir / "results.json", results)
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = resolve_standard_paths(args, require_data=True, require_phase2_run=True)
    if paths.data_path is None or paths.phase2_run_dir is None:  # pragma: no cover
        raise ValueError("data path and phase2 run are required")
    results = run(paths.config, paths.data_path, paths.phase2_run_dir, paths.out_dir)
    print(f"wrote {paths.out_dir} ({results['rows']} OOF rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
