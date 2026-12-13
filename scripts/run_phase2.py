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
from basira.evaluation.costs import cost_per_1000, cost_table
from basira.evaluation.metrics import (
    bootstrap_metric_ci,
    compute_metrics,
    recall_at_threshold,
    reliability_curve,
    threshold_for_min_cost,
    threshold_for_recall_at_precision,
)
from basira.evaluation.selection import model_size
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.models.baselines import build_model, tune_model_cv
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
    calibration_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    tuning_frames: list[pd.DataFrame] = []
    test_scores: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    model_results: dict[str, Any] = {}

    tuning_cfg = dict(config.get("tuning", {}))
    tuning_scoring = str(tuning_cfg.get("scoring", "macro_f1"))
    tuning_seeds = tuple(int(value) for value in tuning_cfg.get("cv_seeds", cv_seeds))
    tuning_splits = int(tuning_cfg.get("n_splits", n_splits))

    for name, model_config in config["models"].items():
        base_params = dict(model_config.get("params", {}))
        param_grid = model_config.get("param_grid")
        if param_grid:
            tuning_result = tune_model_cv(
                name,
                split.X_train,
                split.y_train,
                param_grid,
                base_params=base_params,
                seeds=tuning_seeds,
                n_splits=tuning_splits,
                scoring=tuning_scoring,
            )
            params = {**base_params, **tuning_result["best_params"]}
            tuning_frames.append(tuning_result["candidates"].drop(columns=["params"]))
        else:
            params = base_params

        fold_macro_f1: list[float] = []
        fold_pr_auc: list[float] = []
        fold_brier: list[float] = []
        fold_log_loss: list[float] = []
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
            fold_brier.append(fold_metrics["brier_score"])
            fold_log_loss.append(fold_metrics["log_loss"])

        macro_f1_mean, macro_f1_std = _mean_std(fold_macro_f1)
        pr_auc_mean, pr_auc_std = _mean_std(fold_pr_auc)
        brier_mean, brier_std = _mean_std(fold_brier)
        log_loss_mean, log_loss_std = _mean_std(fold_log_loss)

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
        oof_cost_thresholds = {
            ratio: threshold_for_min_cost(y_train, oof_scores, fn_fp_ratio=ratio)
            for ratio in cost_ratios
        }

        started = time.perf_counter()
        final_pipeline = build_model(name, params).fit(split.X_train, split.y_train)
        fit_seconds = time.perf_counter() - started
        fitted_model_size = model_size(final_pipeline)

        scores = _positive_scores(final_pipeline, split.X_test)
        metrics = compute_metrics(y_test, scores)
        reliability = reliability_curve(y_test, scores, n_bins=10, strategy="uniform")
        confidence = bootstrap_metric_ci(y_test, scores, n_resamples=bootstrap_resamples, seed=seed)
        predictions = (scores >= 0.5).astype(int)
        costs = cost_table(y_test, predictions, ratios=cost_ratios)
        oof_floor_metrics = compute_metrics(y_test, scores, threshold=threshold)
        recall_at_oof_threshold = recall_at_threshold(y_test, scores, threshold)

        for bin_row in reliability["bins"]:
            calibration_rows.append(
                {
                    "model": name,
                    "bin_index": bin_row["bin_index"],
                    "lower": bin_row["lower"],
                    "upper": bin_row["upper"],
                    "count": bin_row["count"],
                    "mean_predicted": bin_row["mean_predicted"],
                    "fraction_positive": bin_row["fraction_positive"],
                    "brier_score": metrics["brier_score"],
                    "log_loss": metrics["log_loss"],
                    "ece": reliability["ece"],
                    "mce": reliability["mce"],
                }
            )

        oof_default_metrics = compute_metrics(y_train, oof_scores, threshold=0.5)
        threshold_rows.append(
            {
                "model": name,
                "operating_point": "default_0.500",
                "ratio": np.nan,
                "threshold": 0.5,
                "oof_precision": oof_default_metrics["precision_pos"],
                "oof_recall": oof_default_metrics["recall_pos"],
                "oof_cost_per_1000": np.nan,
                "test_macro_f1": metrics["macro_f1"],
                "test_balanced_accuracy": metrics["balanced_accuracy"],
                "test_precision_pos": metrics["precision_pos"],
                "test_recall_pos": metrics["recall_pos"],
                "test_cost_per_1000": np.nan,
            }
        )
        threshold_rows.append(
            {
                "model": name,
                "operating_point": "oof_precision_floor",
                "ratio": np.nan,
                "threshold": threshold,
                "oof_precision": oof_precision,
                "oof_recall": oof_recall,
                "oof_cost_per_1000": np.nan,
                "test_macro_f1": oof_floor_metrics["macro_f1"],
                "test_balanced_accuracy": oof_floor_metrics["balanced_accuracy"],
                "test_precision_pos": oof_floor_metrics["precision_pos"],
                "test_recall_pos": oof_floor_metrics["recall_pos"],
                "test_cost_per_1000": np.nan,
            }
        )

        test_scores[name] = scores
        test_predictions[name] = predictions
        summary_rows.append(
            {
                "model": name,
                **metrics,
                "ece": reliability["ece"],
                "mce": reliability["mce"],
                "macro_f1_low": confidence["macro_f1"][0],
                "macro_f1_high": confidence["macro_f1"][1],
                "pr_auc_low": confidence["pr_auc"][0],
                "pr_auc_high": confidence["pr_auc"][1],
                "oof_threshold": threshold,
                "oof_precision": oof_precision,
                "oof_recall": oof_recall,
                "macro_f1_at_oof_threshold": oof_floor_metrics["macro_f1"],
                "balanced_accuracy_at_oof_threshold": oof_floor_metrics["balanced_accuracy"],
                "precision_at_oof_threshold": oof_floor_metrics["precision_pos"],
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
                {
                    "model": name,
                    "metric": "brier_score",
                    "mean": brier_mean,
                    "std": brier_std,
                    "n_folds": len(fold_brier),
                },
                {
                    "model": name,
                    "metric": "log_loss",
                    "mean": log_loss_mean,
                    "std": log_loss_std,
                    "n_folds": len(fold_log_loss),
                },
            ]
        )
        for ratio, cost in costs.items():
            oof_cost_thresh, oof_min_cost = oof_cost_thresholds[ratio]
            oof_cost_preds = (scores >= oof_cost_thresh).astype(int)
            test_cost_at_oof = cost_per_1000(y_test, oof_cost_preds, fn_fp_ratio=ratio)
            test_cost_metrics = compute_metrics(y_test, scores, threshold=oof_cost_thresh)
            oof_cost_metrics = compute_metrics(y_train, oof_scores, threshold=oof_cost_thresh)
            cost_rows.append(
                {
                    "model": name,
                    "ratio": ratio,
                    "cost_per_1000": cost,
                    "oof_cost_threshold": oof_cost_thresh,
                    "cost_per_1000_at_oof_threshold": test_cost_at_oof,
                    "recall_at_oof_cost_threshold": test_cost_metrics["recall_pos"],
                    "precision_at_oof_cost_threshold": test_cost_metrics["precision_pos"],
                }
            )
            threshold_rows.append(
                {
                    "model": name,
                    "operating_point": f"oof_cost_optimal_{ratio}:1",
                    "ratio": ratio,
                    "threshold": oof_cost_thresh,
                    "oof_precision": oof_cost_metrics["precision_pos"],
                    "oof_recall": oof_cost_metrics["recall_pos"],
                    "oof_cost_per_1000": oof_min_cost,
                    "test_macro_f1": test_cost_metrics["macro_f1"],
                    "test_balanced_accuracy": test_cost_metrics["balanced_accuracy"],
                    "test_precision_pos": test_cost_metrics["precision_pos"],
                    "test_recall_pos": test_cost_metrics["recall_pos"],
                    "test_cost_per_1000": test_cost_at_oof,
                }
            )
        model_results[name] = {
            "params": params,
            "cv": {
                "macro_f1_mean": macro_f1_mean,
                "macro_f1_std": macro_f1_std,
                "pr_auc_mean": pr_auc_mean,
                "pr_auc_std": pr_auc_std,
                "brier_score_mean": brier_mean,
                "brier_score_std": brier_std,
                "log_loss_mean": log_loss_mean,
                "log_loss_std": log_loss_std,
                "folds": len(fold_macro_f1),
            },
            "oof": {
                "threshold": threshold,
                "precision": oof_precision,
                "recall": oof_recall,
                "cost_optimal": {
                    str(ratio): {
                        "threshold": oof_cost_thresholds[ratio][0],
                        "oof_cost_per_1000": oof_cost_thresholds[ratio][1],
                    }
                    for ratio in cost_ratios
                },
            },
            "test": {
                **metrics,
                "ece": reliability["ece"],
                "mce": reliability["mce"],
                "macro_f1_ci": list(confidence["macro_f1"]),
                "pr_auc_ci": list(confidence["pr_auc"]),
                "macro_f1_at_oof_threshold": oof_floor_metrics["macro_f1"],
                "precision_at_oof_threshold": oof_floor_metrics["precision_pos"],
                "recall_at_oof_threshold": recall_at_oof_threshold,
                "costs": {str(ratio): cost for ratio, cost in costs.items()},
                "costs_at_oof_threshold": {
                    str(row["ratio"]): row["cost_per_1000_at_oof_threshold"]
                    for row in cost_rows
                    if row["model"] == name
                },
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
    pd.DataFrame(calibration_rows).to_csv(out_dir / "calibration.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out_dir / "thresholds.csv", index=False)
    if tuning_frames:
        pd.concat(tuning_frames, ignore_index=True).to_csv(out_dir / "cv_tuning.csv", index=False)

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
