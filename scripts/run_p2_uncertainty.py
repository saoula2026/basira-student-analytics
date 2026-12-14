"""P2.3: test-set uncertainty — metric CIs, paired model differences, cost CIs.

Usage:
    python scripts/run_p2_uncertainty.py --config experiments/configs/p2_uncertainty.yaml

The Phase 2 split is reconstructed and hash-verified before anything is fitted.
Each baseline is refit once on the locked training split with its recorded Phase 2
parameters, then scored on the locked test split. Bootstrap intervals therefore
describe test-row sampling uncertainty at the fixed fitted models; they do not
include model-refit, hyperparameter, or threshold-selection uncertainty.

Cost intervals are reported at (a) the fixed 0.5 threshold and (b) thresholds
selected on *training* out-of-fold predictions for each FN:FP ratio. No threshold
or decision is selected from test data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from basira.config import ROOT
from basira.evaluation.metrics import (
    bootstrap_cost_ci,
    bootstrap_metric_ci,
    compute_metrics,
    paired_bootstrap_metric_diff,
    threshold_for_min_cost,
)
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.models.baselines import build_model
from basira.reporting.plots import (
    plot_calibration_curve,
    plot_cost_ci,
    plot_paired_differences,
    plot_threshold_curves,
)

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "p2_uncertainty.yaml"
METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "precision_pos",
    "recall_pos",
    "f1_pos",
    "recall_neg",
    "pr_auc",
    "roc_auc",
    "brier_score",
    "log_loss",
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data", default=None, help="override config data_path")
    parser.add_argument("--phase2-run", default=None, help="override config phase2_run")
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
    return hashlib.sha256(yaml.safe_dump(config, sort_keys=True).encode("utf-8")).hexdigest()


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    models = [str(value) for value in config["models"]]

    bootstrap_config = dict(config.get("bootstrap", {}))
    n_resamples = int(bootstrap_config.get("n_resamples", 2000))
    bootstrap_seed = int(bootstrap_config.get("seed", seed))
    ratios = [float(value) for value in config.get("cost", {}).get("ratios", [1, 3, 5, 10])]
    fixed_threshold = float(config.get("cost", {}).get("threshold", 0.5))
    paired_metrics = [str(value) for value in config.get("paired_metrics", ["macro_f1", "pr_auc"])]
    oof_folds = int(config.get("oof_folds", 5))

    y_train = split.y_train.to_numpy(dtype=int)
    y_test = split.y_test.to_numpy(dtype=int)
    scores: dict[str, np.ndarray] = {}
    metric_frames: list[pd.DataFrame] = []
    cost_rows: list[dict[str, Any]] = []

    splitter = StratifiedKFold(n_splits=oof_folds, shuffle=True, random_state=seed)
    for model_name in models:
        params = dict(phase2_model_params(phase2_results, model_name))
        params["random_state"] = seed
        pipeline = build_model(model_name, params).fit(split.X_train, split.y_train)
        test_scores = np.asarray(pipeline.predict_proba(split.X_test))[:, 1]
        scores[model_name] = test_scores

        point = compute_metrics(y_test, test_scores, metrics=METRICS)
        intervals = bootstrap_metric_ci(
            y_test,
            test_scores,
            metrics=METRICS,
            n_resamples=n_resamples,
            seed=bootstrap_seed,
        )
        frame = pd.DataFrame(
            [
                {
                    "model": model_name,
                    "metric": metric,
                    "value": float(point[metric]),
                    "low": float(intervals[metric][0]),
                    "high": float(intervals[metric][1]),
                    "n_resamples": n_resamples,
                    "n_test": int(len(y_test)),
                }
                for metric in METRICS
            ]
        )
        metric_frames.append(frame)

        oof_scores = np.asarray(
            cross_val_predict(
                build_model(model_name, dict(phase2_model_params(phase2_results, model_name))),
                split.X_train,
                split.y_train,
                cv=splitter,
                method="predict_proba",
            )
        )[:, 1]
        for ratio in ratios:
            for operating_point, threshold in [
                ("fixed_0.5", fixed_threshold),
                (
                    "train_oof_min_cost",
                    float(threshold_for_min_cost(y_train, oof_scores, fn_fp_ratio=ratio)[0]),
                ),
            ]:
                predictions = (test_scores >= threshold).astype(int)
                cost, low, high = bootstrap_cost_ci(
                    y_test,
                    predictions,
                    fn_fp_ratio=ratio,
                    n_resamples=n_resamples,
                    seed=bootstrap_seed,
                )
                cost_rows.append(
                    {
                        "model": model_name,
                        "operating_point": operating_point,
                        "fn_fp_ratio": ratio,
                        "threshold": threshold,
                        "cost_per_1000": cost,
                        "cost_low": low,
                        "cost_high": high,
                        "n_resamples": n_resamples,
                        "n_test": int(len(y_test)),
                    }
                )
        print(f"{model_name}: test metrics and cost intervals complete")

    metrics_ci = pd.concat(metric_frames, ignore_index=True)
    paired_rows: list[dict[str, Any]] = []
    for model_a, model_b in combinations(models, 2):
        for metric in paired_metrics:
            result = paired_bootstrap_metric_diff(
                y_test,
                scores[model_a],
                scores[model_b],
                metric=metric,
                n_resamples=n_resamples,
                seed=bootstrap_seed,
            )
            paired_rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    **result,
                    "n_test": int(len(y_test)),
                }
            )
    paired = pd.DataFrame(paired_rows)
    costs = pd.DataFrame(cost_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_ci.to_csv(out_dir / "test_metrics_ci.csv", index=False)
    paired.to_csv(out_dir / "paired_differences.csv", index=False)
    costs.to_csv(out_dir / "cost_ci.csv", index=False)
    paired_figure = plot_paired_differences(
        paired, out_dir / "figures" / "p2_paired_differences.png", metrics=tuple(paired_metrics)
    )
    cost_figure = plot_cost_ci(costs, out_dir / "figures" / "p2_cost_ci.png")
    calibration_figure = plot_calibration_curve(
        y_test, scores, out_dir / "figures" / "p2_calibration_curves.png"
    )
    threshold_figure = plot_threshold_curves(
        y_test, scores, out_dir / "figures" / "p2_threshold_curves.png"
    )

    protocol = {
        "seed": seed,
        "models": models,
        "n_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "ratios": ratios,
        "fixed_threshold": fixed_threshold,
        "paired_metrics": paired_metrics,
        "oof_folds": oof_folds,
        "n_test": int(len(y_test)),
    }
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "experiment_id": config["experiment_id"],
                "config_hash": _config_hash(config),
                "config": config,
                "phase2_run": str(phase2_run_dir),
                "phase2_config_hash": phase2_results.get("config_hash"),
                "phase2_split": phase2_results.get("split"),
                "protocol": protocol,
                "metrics_ci": metrics_ci.where(pd.notna(metrics_ci), None).to_dict(
                    orient="records"
                ),
                "paired_differences": paired.where(pd.notna(paired), None).to_dict(
                    orient="records"
                ),
                "cost_ci": costs.where(pd.notna(costs), None).to_dict(orient="records"),
                "figures": [
                    str(paired_figure),
                    str(cost_figure),
                    str(calibration_figure),
                    str(threshold_figure),
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for row in paired.itertuples(index=False):
        print(
            f"{row.model_a} vs {row.model_b} {row.metric}: {row.difference:+.3f} "
            f"[{row.low:+.3f}, {row.high:+.3f}]"
        )
    print(
        f"wrote {out_dir} ({len(metrics_ci)} metric rows, {len(paired)} paired rows, "
        f"{len(costs)} cost rows)"
    )
    return {
        "protocol": protocol,
        "metrics_ci": metrics_ci,
        "paired": paired,
        "costs": costs,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _load_config(_resolve(args.config))
    data_path = _resolve(args.data) if args.data else _resolve(config["data_path"])
    phase2_run_dir = (
        _resolve(args.phase2_run) if args.phase2_run else _resolve(config["phase2_run"])
    )
    if args.out_dir:
        out_dir = _resolve(args.out_dir)
    else:
        out_dir = ROOT / "experiments" / "runs" / f"{config['experiment_id']}-seed{config['seed']}"
    run(config, data_path, phase2_run_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
