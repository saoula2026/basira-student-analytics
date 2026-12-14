"""V2 Stage E: equal-budget interventions under nested/cross-fitted evaluation.

Usage:
    python scripts/run_v2_model_comparison.py --config experiments/configs/v2_model_comparison.yaml

Outer 5-fold cross-fitting on the locked TRAINING split only. Inner tuning
(3-fold, 6 pre-registered candidates per model) and Platt calibration (fitted
on inner-OOF scores of outer-training rows) never touch the scored outer
fold. The locked test split is not used. Subgroup thresholds are not tuned.
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import date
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
from basira.evaluation.comparison import (
    apply_platt,
    fit_platt,
    measure_latency_ms,
    serialized_size_bytes,
    summarize_strategy,
)
from basira.evaluation.fairness import group_metric_difference
from basira.evaluation.metrics import compute_metrics, paired_bootstrap_metric_diff
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.models.baselines import build_model

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "v2_model_comparison.yaml"
REPORT_PATH = ROOT / "reports" / "v2_model_comparison.md"
MODES = ("baseline", "weighted", "tuned", "calibrated", "tuned_legacy")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_standard_parser(
        __doc__,
        default_config=DEFAULT_CONFIG,
        include_data=True,
        include_phase2_run=True,
    ).parse_args(argv)


def _weighted_params(model_name: str, base: dict[str, Any], y_fit: pd.Series) -> dict[str, Any]:
    params = dict(base)
    if model_name in ("logistic_regression", "random_forest"):
        params["class_weight"] = "balanced"
    elif model_name == "xgboost":
        counts = y_fit.value_counts()
        params["scale_pos_weight"] = float(counts.loc[0] / max(int(counts.loc[1]), 1))
    return params


def _fit_predict(
    model_name: str,
    params: dict[str, Any],
    encoding: str,
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_pred: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    pipeline = build_model(model_name, params, encoding=encoding).fit(X_fit, y_fit)
    seconds = time.perf_counter() - started
    return np.asarray(pipeline.predict_proba(X_pred))[:, 1], seconds


def _inner_select(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    candidates: list[dict[str, Any]],
    *,
    encoding: str,
    seed: int,
    inner_splits: int,
) -> tuple[dict[str, Any], int, float]:
    """Select among pre-registered candidates by inner-CV macro-F1 (outer-train only)."""
    splitter = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    best_params: dict[str, Any] | None = None
    best_score = -np.inf
    fits = 0
    seconds = 0.0
    for candidate in candidates:
        started = time.perf_counter()
        scores = np.asarray(
            cross_val_predict(
                build_model(model_name, candidate, encoding=encoding),
                X,
                y,
                cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed),
                method="predict_proba",
            )
        )[:, 1]
        seconds += time.perf_counter() - started
        fits += inner_splits
        score = compute_metrics(y.to_numpy(), scores, metrics=("macro_f1",))["macro_f1"]
        if score > best_score:
            best_score = float(score)
            best_params = dict(candidate)
    if best_params is None:  # pragma: no cover
        raise ValueError("inner selection produced no candidate")
    _ = splitter
    return best_params, fits, seconds


def _strategy_oof(
    *,
    model_name: str,
    mode: str,
    candidates: list[dict[str, Any]],
    base_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    outer_splits: int,
    inner_splits: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    encoding = "legacy" if mode == "tuned_legacy" else "refined"
    outer = StratifiedKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    scores = np.empty(len(y), dtype=float)
    fits = 0
    seconds = 0.0
    chosen: list[dict[str, Any]] = []
    for train_index, valid_index in outer.split(X, y):
        X_tr, y_tr = X.iloc[train_index], y.iloc[train_index]
        X_va = X.iloc[valid_index]
        if mode == "baseline":
            params = dict(base_params)
            chosen.append(params)
            pred, secs = _fit_predict(model_name, params, encoding, X_tr, y_tr, X_va)
            fits += 1
            seconds += secs
            scores[valid_index] = pred
        elif mode == "weighted":
            params = _weighted_params(model_name, base_params, y_tr)
            chosen.append(params)
            pred, secs = _fit_predict(model_name, params, encoding, X_tr, y_tr, X_va)
            fits += 1
            seconds += secs
            scores[valid_index] = pred
        elif mode in ("tuned", "tuned_legacy"):
            best, inner_fits, inner_secs = _inner_select(
                model_name,
                X_tr,
                y_tr,
                candidates,
                encoding=encoding,
                seed=seed,
                inner_splits=inner_splits,
            )
            fits += inner_fits
            seconds += inner_secs
            chosen.append(best)
            pred, secs = _fit_predict(model_name, best, encoding, X_tr, y_tr, X_va)
            fits += 1
            seconds += secs
            scores[valid_index] = pred
        elif mode == "calibrated":
            best, inner_fits, inner_secs = _inner_select(
                model_name,
                X_tr,
                y_tr,
                candidates,
                encoding=encoding,
                seed=seed,
                inner_splits=inner_splits,
            )
            fits += inner_fits
            seconds += inner_secs
            chosen.append(best)
            inner_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            inner_oof = np.asarray(
                cross_val_predict(
                    build_model(model_name, best, encoding=encoding),
                    X_tr,
                    y_tr,
                    cv=inner_splitter,
                    method="predict_proba",
                )
            )[:, 1]
            fits += 5
            calibrator = fit_platt(y_tr.to_numpy(), inner_oof)
            raw_pred, secs = _fit_predict(model_name, best, encoding, X_tr, y_tr, X_va)
            fits += 1
            seconds += secs
            scores[valid_index] = apply_platt(calibrator, raw_pred)
        else:  # pragma: no cover
            raise ValueError(f"unknown mode {mode!r}")
    return scores, {"fits": fits, "fit_seconds": seconds, "chosen_params": chosen}


def _full_refit(
    *,
    model_name: str,
    mode: str,
    candidates: list[dict[str, Any]],
    base_params: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    seed: int,
    inner_splits: int,
    probe_rows: int,
    latency_repeats: int,
) -> dict[str, Any]:
    encoding = "legacy" if mode == "tuned_legacy" else "refined"
    if mode == "baseline":
        params = dict(base_params)
    elif mode == "weighted":
        params = _weighted_params(model_name, base_params, y)
    elif mode in ("tuned", "tuned_legacy", "calibrated"):
        params, _, _ = _inner_select(
            model_name, X, y, candidates, encoding=encoding, seed=seed, inner_splits=inner_splits
        )
    else:  # pragma: no cover
        raise ValueError(f"unknown mode {mode!r}")
    started = time.perf_counter()
    pipeline = build_model(model_name, params, encoding=encoding).fit(X, y)
    fit_seconds = time.perf_counter() - started
    latency = measure_latency_ms(pipeline, X.head(probe_rows), repeats=latency_repeats)
    return {
        "params": params,
        "full_fit_seconds": float(fit_seconds),
        "serialized_bytes": int(serialized_size_bytes(pipeline)),
        "median_ms_per_row": float(latency["median_ms_per_row"]),
        "median_ms_batch": float(latency["median_ms_batch"]),
    }


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    outer_splits = int(config.get("outer_splits", 5))
    inner_splits = int(config.get("inner_splits", 3))
    paired_resamples = int(config.get("paired_resamples", 1000))
    gap_resamples = int(config.get("gap_resamples", 500))
    model_names = [str(v) for v in config["models"]]
    all_candidates = {str(k): [dict(c) for c in v] for k, v in dict(config["candidates"]).items()}

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    X, y = split.X_train, split.y_train
    y_values = y.to_numpy()
    scholarship = X["Scholarship holder"].astype(int).to_numpy()
    holder_mask = scholarship == 1

    strategies: list[tuple[str, str]] = []
    for model_name in model_names:
        for mode in ("baseline", "weighted", "tuned", "calibrated"):
            strategies.append((f"{mode}_{model_name}", model_name))
    strategies.append(("tuned_legacy_logistic_regression", "logistic_regression"))

    scores_by_strategy: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []

    for strategy_name, model_name in strategies:
        mode = (
            strategy_name[: -len(model_name) - 1]
            if strategy_name.endswith(model_name)
            else strategy_name
        )
        if strategy_name.startswith("tuned_legacy_"):
            mode = "tuned_legacy"
        base_params = phase2_model_params(phase2_results, model_name)
        scores, info = _strategy_oof(
            model_name=model_name,
            mode=mode,
            candidates=all_candidates[model_name],
            base_params=base_params,
            X=X,
            y=y,
            seed=seed,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
        )
        scores_by_strategy[strategy_name] = scores
        summary = summarize_strategy(y_values, scores, scholarship)
        metric_rows.append(
            {"strategy": strategy_name, "model": model_name, "mode": mode, **summary}
        )
        full = _full_refit(
            model_name=model_name,
            mode=mode,
            candidates=all_candidates[model_name],
            base_params=base_params,
            X=X,
            y=y,
            seed=seed,
            inner_splits=inner_splits,
            probe_rows=int(config.get("probe_rows", 500)),
            latency_repeats=int(config.get("latency_repeats", 10)),
        )
        cost_rows.append(
            {
                "strategy": strategy_name,
                "model": model_name,
                "mode": mode,
                "fits": int(info["fits"]),
                "fit_seconds_total": float(info["fit_seconds"]),
                "full_fit_seconds": full["full_fit_seconds"],
                "serialized_bytes": full["serialized_bytes"],
                "median_ms_per_row": full["median_ms_per_row"],
                "median_ms_batch": full["median_ms_batch"],
                "full_params": str(full["params"]),
            }
        )
        oof_frames.append(
            pd.DataFrame(
                {
                    "row_id": np.arange(len(y_values)),
                    "strategy": strategy_name,
                    "model": model_name,
                    "y_true": y_values,
                    "score": scores,
                }
            )
        )
        print(
            f"{strategy_name}: macro_f1={summary['macro_f1']:.4f} "
            f"brier={summary['brier_score']:.4f} "
            f"gap={summary['recall_gap']:.3f} fits={info['fits']}"
        )

    metrics_table = pd.DataFrame(metric_rows)
    costs_table = pd.DataFrame(cost_rows)

    paired_rows: list[dict[str, Any]] = []
    for strategy_name, model_name in strategies:
        mode = (
            "tuned_legacy"
            if strategy_name.startswith("tuned_legacy_")
            else strategy_name[: -len(model_name) - 1]
        )
        if mode == "baseline":
            continue
        baseline_scores = scores_by_strategy[f"baseline_{model_name}"]
        for metric in ("macro_f1", "pr_auc", "brier_score"):
            diff = paired_bootstrap_metric_diff(
                y_values,
                scores_by_strategy[strategy_name],
                baseline_scores,
                metric=metric,
                n_resamples=paired_resamples,
                seed=seed,
            )
            paired_rows.append(
                {
                    "strategy": strategy_name,
                    "baseline": f"baseline_{model_name}",
                    "metric": metric,
                    **diff,
                }
            )
    paired_table = pd.DataFrame(paired_rows)

    gap_rows: list[dict[str, Any]] = []
    for strategy_name, _model in strategies:
        result = group_metric_difference(
            y_values,
            scores_by_strategy[strategy_name],
            holder_mask,
            ~holder_mask,
            metric="recall_pos",
            n_resamples=gap_resamples,
            seed=seed,
            n_permutations=gap_resamples,
            permutation_seed=seed,
        )
        gap_rows.append({"strategy": strategy_name, **result})
    gap_table = pd.DataFrame(gap_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_table.to_csv(out_dir / "metrics.csv", index=False)
    costs_table.to_csv(out_dir / "costs.csv", index=False)
    paired_table.to_csv(out_dir / "paired.csv", index=False)
    gap_table.to_csv(out_dir / "gap_ci.csv", index=False)
    pd.concat(oof_frames, ignore_index=True).to_csv(out_dir / "oof_by_strategy.csv", index=False)

    def _row(strategy: str) -> pd.Series:
        return metrics_table[metrics_table["strategy"] == strategy].iloc[0]

    lines = [
        "# V2 Stage E — Equal-budget interventions and model comparison (train nested OOF)",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Evaluation: outer 5-fold cross-fitting inside the locked training split; "
        "inner tuning/calibration fitted without the scored fold. Test split untouched.",
        "- Equal budget = 6 pre-registered candidates per model in inner 3-fold tuning; "
        "time/latency/size are measured outcomes (see costs table).",
        "- Threshold 0.5 shared; subgroup thresholds are diagnostic only "
        "(not tuned, not proposed).",
        "",
        "| Strategy | Macro-F1 | PR-AUC | Brier | Holder recall | Non-holder recall | Gap | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics_table.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {row.macro_f1:.3f} | {row.pr_auc:.3f} | {row.brier_score:.3f} "
            f"| {row.holder_recall:.3f} | {row.non_holder_recall:.3f} "
            f"| {row.recall_gap:.3f} | {row.ece:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Paired differences vs same-model baseline (bootstrap, same rows)",
            "",
            "| Strategy vs baseline | Metric | Diff | 95% CI | P(diff>0) |",
            "|---|---|---:|---|---:|",
        ]
    )
    for row in paired_table.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {row.metric} | {row.difference:+.3f} "
            f"| [{row.low:+.3f}, {row.high:+.3f}] | {row.prob_a_better:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Costs (measured on this machine; full-train refit)",
            "",
            "| Strategy | Fits | Fit s (total) | Full fit s | Bytes | Median ms/row |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in costs_table.itertuples(index=False):
        lines.append(
            f"| {row.strategy} | {int(row.fits)} | {row.fit_seconds_total:.1f} | "
            f"{row.full_fit_seconds:.2f} | {int(row.serialized_bytes):,} "
            f"| {row.median_ms_per_row:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- A strategy is credited only when its paired CI on held-out folds supports the "
            "gain and the added fits/latency/size are justified under the RQ3 cost rule.",
            "- Calibration claims use Brier/log-loss/ECE on held-out folds (cross-fitted Platt), "
            "overall and within groups (Stage D holder MCE was the tail risk).",
            "- Subgroup behaviour is judged on the recall gap + holder ranking, not only "
            "overall macro-F1. Negative or inconclusive rows are results, not failures.",
            "- The legacy-encoding tuned LR row re-checks Part 5 under the V2 protocol; "
            "refined remains default unless this says otherwise with CI support.",
            "",
            "## Limitations",
            "",
            "- Nested OOF on 2,904 rows: CIs are wide, especially holder subgroup intervals.",
            "- Latency/size are single-machine measurements, not deployment guarantees.",
            "- No test-split (726-row) numbers are reported: that set is potentially "
            "compromised/uncertain (D-025) and untouched by V2.",
            "",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": config_hash(config),
        "seed": seed,
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "protocol": {
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "strategies": [s for s, _ in strategies],
            "paired_resamples": paired_resamples,
            "gap_resamples": gap_resamples,
        },
        "report": str(REPORT_PATH),
    }
    write_json(out_dir / "results.json", results)
    print(f"wrote {out_dir} + {REPORT_PATH}")
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = resolve_standard_paths(args, require_data=True, require_phase2_run=True)
    if paths.data_path is None or paths.phase2_run_dir is None:  # pragma: no cover
        raise ValueError("data path and phase2 run are required")
    run(paths.config, paths.data_path, paths.phase2_run_dir, paths.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
