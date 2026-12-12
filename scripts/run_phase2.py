"""Phase 2 orchestrator: locked test set, repeated CV, costs, figures, JSON.

Usage:
    python scripts/run_phase2.py --config experiments/configs/phase2_baselines.yaml

The test split is created once and evaluated once per model for the final
comparison; all thresholds are chosen on training out-of-fold predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from basira.config import ROOT
from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.evaluation.costs import cost_table
from basira.evaluation.metrics import (
    bootstrap_metric_ci,
    compute_metrics,
    recall_at_threshold,
    threshold_for_recall_at_precision,
)
from basira.evaluation.selection import model_size
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.models.baselines import build_model
from basira.pipelines.splitting import repeated_cv_splits, stratified_split
from basira.reporting.plots import (
    plot_confusion_matrices,
    plot_cost_frontier,
    plot_metric_bars,
    plot_precision_recall_curves,
    plot_roc_curves,
)

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase2_baselines.yaml"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", default=None, help="override config data_path")
    parser.add_argument("--out-dir", default=None, help="run output directory")
    return parser.parse_args(argv)


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return config


def _config_hash(config: dict[str, Any]) -> str:
    canonical = yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _positive_scores(pipeline: Any, features: pd.DataFrame) -> np.ndarray:
    return np.asarray(pipeline.predict_proba(features))[:, 1]


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return mean, std


def run(config: dict[str, Any], data_path: Path, out_dir: Path) -> dict[str, Any]:
    """Run the Phase 2 comparison and write tables, figures, and results.json."""
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    features, target = load_uci697_dropout(data_path, apply_cutoff=True)
    assert_prediction_point_cutoff(features.columns)
    split = stratified_split(features, target, test_size=float(config["test_size"]), seed=seed)

    cv_config = config["cv"]
    cv_seeds = tuple(int(value) for value in cv_config["seeds"])
    n_splits = int(cv_config["n_splits"])
    precision_floor = float(config["precision_floor"])
    bootstrap_resamples = int(config["bootstrap"]["n_resamples"])
    cost_ratios = tuple(int(value) for value in config["cost_ratios"])

    y_train = split.y_train.to_numpy()
    y_test = split.y_test.to_numpy()

    summary_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    test_scores: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    model_results: dict[str, Any] = {}

    for name, model_config in config["models"].items():
        params = dict(model_config.get("params", {}))

        fold_macro_f1: list[float] = []
        fold_pr_auc: list[float] = []
        for _, train_index, validation_index in repeated_cv_splits(
            split.y_train, seeds=cv_seeds, n_splits=n_splits
        ):
            fold_pipeline = build_model(name, params).fit(
                split.X_train.iloc[train_index], split.y_train.iloc[train_index]
            )
            fold_metrics = compute_metrics(
                y_train[validation_index],
                _positive_scores(fold_pipeline, split.X_train.iloc[validation_index]),
            )
            fold_macro_f1.append(fold_metrics["macro_f1"])
            fold_pr_auc.append(fold_metrics["pr_auc"])

        macro_f1_mean, macro_f1_std = _mean_std(fold_macro_f1)
        pr_auc_mean, pr_auc_std = _mean_std(fold_pr_auc)

        oof_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_scores = cross_val_predict(
            build_model(name, params),
            split.X_train,
            split.y_train,
            cv=oof_splitter,
            method="predict_proba",
        )[:, 1]
        threshold, oof_precision, oof_recall = threshold_for_recall_at_precision(
            y_train, oof_scores, floor=precision_floor
        )

        started = time.perf_counter()
        final_pipeline = build_model(name, params).fit(split.X_train, split.y_train)
        fit_seconds = time.perf_counter() - started
        fitted_model_size = model_size(final_pipeline)

        scores = _positive_scores(final_pipeline, split.X_test)
        metrics = compute_metrics(y_test, scores)
        confidence = bootstrap_metric_ci(y_test, scores, n_resamples=bootstrap_resamples, seed=seed)
        predictions = (scores >= 0.5).astype(int)
        costs = cost_table(y_test, predictions, ratios=cost_ratios)
        recall_at_oof_threshold = recall_at_threshold(y_test, scores, threshold)

        test_scores[name] = scores
        test_predictions[name] = predictions
        summary_rows.append(
            {
                "model": name,
                **metrics,
                "macro_f1_low": confidence["macro_f1"][0],
                "macro_f1_high": confidence["macro_f1"][1],
                "pr_auc_low": confidence["pr_auc"][0],
                "pr_auc_high": confidence["pr_auc"][1],
                "oof_threshold": threshold,
                "oof_precision": oof_precision,
                "oof_recall": oof_recall,
                "recall_at_oof_threshold": recall_at_oof_threshold,
                "fit_seconds": fit_seconds,
                "model_size": fitted_model_size,
            }
        )
        stability_rows.extend(
            [
                {
                    "model": name,
                    "metric": "macro_f1",
                    "mean": macro_f1_mean,
                    "std": macro_f1_std,
                    "n_folds": len(fold_macro_f1),
                },
                {
                    "model": name,
                    "metric": "pr_auc",
                    "mean": pr_auc_mean,
                    "std": pr_auc_std,
                    "n_folds": len(fold_pr_auc),
                },
            ]
        )
        cost_rows.extend(
            {"model": name, "ratio": ratio, "cost_per_1000": cost} for ratio, cost in costs.items()
        )
        model_results[name] = {
            "cv": {
                "macro_f1_mean": macro_f1_mean,
                "macro_f1_std": macro_f1_std,
                "pr_auc_mean": pr_auc_mean,
                "pr_auc_std": pr_auc_std,
                "folds": len(fold_macro_f1),
            },
            "oof": {
                "threshold": threshold,
                "precision": oof_precision,
                "recall": oof_recall,
            },
            "test": {
                **metrics,
                "macro_f1_ci": list(confidence["macro_f1"]),
                "pr_auc_ci": list(confidence["pr_auc"]),
                "recall_at_oof_threshold": recall_at_oof_threshold,
                "costs": {str(ratio): cost for ratio, cost in costs.items()},
            },
            "fit_seconds": fit_seconds,
            "model_size": fitted_model_size,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figure_paths = [
        plot_roc_curves(y_test, test_scores, figures_dir / "phase2_roc_curves.png"),
        plot_precision_recall_curves(
            y_test, test_scores, figures_dir / "phase2_precision_recall.png"
        ),
        plot_confusion_matrices(
            y_test, test_predictions, figures_dir / "phase2_confusion_matrices.png"
        ),
        plot_metric_bars(pd.DataFrame(summary_rows), figures_dir / "phase2_metric_bars.png"),
        plot_cost_frontier(pd.DataFrame(cost_rows), figures_dir / "phase2_cost_frontier.png"),
    ]

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(out_dir / "cv_stability.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(out_dir / "costs.csv", index=False)

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "seed": seed,
        "config": config,
        "data": {
            "path": str(data_path),
            "rows": int(len(features)),
            "features": [str(column) for column in features.columns],
            "target_counts": {
                str(int(label)): int(count) for label, count in target.value_counts().items()
            },
        },
        "split": {
            "test_fraction": float(config["test_size"]),
            "train_size": int(len(split.X_train)),
            "test_size": int(len(split.X_test)),
            "train_hash": frame_hash(split.X_train),
            "test_hash": frame_hash(split.X_test),
        },
        "models": model_results,
        "figures": [str(path) for path in figure_paths],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for row in summary_rows:
        print(
            f"{row['model']}: macro_f1={row['macro_f1']:.3f} "
            f"pr_auc={row['pr_auc']:.3f} roc_auc={row['roc_auc']:.3f} "
            f"threshold={row['oof_threshold']:.3f}"
        )
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _load_config(_resolve(args.config))
    data_path = _resolve(args.data) if args.data else _resolve(config["data_path"])
    if args.out_dir:
        out_dir = _resolve(args.out_dir)
    else:
        out_dir = ROOT / "experiments" / "runs" / f"{config['experiment_id']}-seed{config['seed']}"
    results = run(config, data_path, out_dir)
    print(
        f"wrote {out_dir} ({len(results['models'])} models, "
        f"{len(results['data']['features'])} features)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
