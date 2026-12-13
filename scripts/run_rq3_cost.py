"""RQ3: simple-vs-complex cost frontier and the Phase 2 selection rule.

Usage:
    python scripts/run_rq3_cost.py --config experiments/configs/phase3_rq3.yaml

The script reuses the locked Phase 2 comparison in
``experiments/runs/phase2_baselines_v1-seed42/results.json``. It refits the
baseline models on the reconstructed training split only to record model size,
and evaluates ``class_weight="balanced"`` variants with repeated training CV.
It does not refit or re-evaluate the locked test split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from basira.config import ROOT
from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.evaluation.metrics import compute_metrics
from basira.evaluation.selection import model_size, select_model
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.models.baselines import MODEL_NAMES, build_model, tune_model_cv
from basira.pipelines.splitting import SplitData, repeated_cv_splits, stratified_split
from basira.reporting.plots import MODEL_LABELS, plot_cost_frontier

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase3_rq3.yaml"
REPORT_PATH = ROOT / "reports" / "rq3_cost_frontier.md"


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
    canonical = yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _label(name: str) -> str:
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean()) if len(array) else float("nan")
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    return mean, std


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_int(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{int(value):,}"


def _load_phase2_results(run_dir: Path) -> dict[str, Any]:
    results_path = run_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 results not found: {results_path}. Run `make phase2` first."
        )
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict) or "models" not in results or "split" not in results:
        raise ValueError(f"unexpected Phase 2 results structure: {results_path}")
    return results


def _reconstruct_train_split(
    data_path: Path, phase2_results: dict[str, Any]
) -> tuple[pd.DataFrame, pd.Series, SplitData, dict[str, Any]]:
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

    cv_config = dict(phase2_config.get("cv", {}))
    protocol = {
        "seed": seed,
        "test_size": test_size,
        "cv_seeds": [int(value) for value in cv_config.get("seeds", [42, 43, 44])],
        "n_splits": int(cv_config.get("n_splits", 5)),
        "cost_ratios": [int(value) for value in phase2_config.get("cost_ratios", [1, 3, 5, 10])],
    }
    return features, target, split, protocol


def _fit_train_model(
    name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[int, float]:
    started = time.perf_counter()
    pipeline = build_model(name, params).fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started
    return model_size(pipeline), fit_seconds


def _evaluate_cv_variant(
    name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    seeds: tuple[int, ...],
    n_splits: int,
) -> dict[str, float | int]:
    macro_f1_values: list[float] = []
    pr_auc_values: list[float] = []
    brier_values: list[float] = []
    log_loss_values: list[float] = []
    y_values = y_train.to_numpy()

    for _, train_index, validation_index in repeated_cv_splits(
        y_train, seeds=seeds, n_splits=n_splits
    ):
        pipeline = build_model(name, params).fit(
            X_train.iloc[train_index], y_train.iloc[train_index]
        )
        scores = np.asarray(pipeline.predict_proba(X_train.iloc[validation_index]))[:, 1]
        metrics = compute_metrics(y_values[validation_index], scores)
        macro_f1_values.append(metrics["macro_f1"])
        pr_auc_values.append(metrics["pr_auc"])
        brier_values.append(metrics["brier_score"])
        log_loss_values.append(metrics["log_loss"])

    macro_f1_mean, macro_f1_std = _mean_std(macro_f1_values)
    pr_auc_mean, pr_auc_std = _mean_std(pr_auc_values)
    brier_mean, brier_std = _mean_std(brier_values)
    log_loss_mean, log_loss_std = _mean_std(log_loss_values)
    return {
        "cv_macro_f1_mean": macro_f1_mean,
        "cv_macro_f1_std": macro_f1_std,
        "cv_pr_auc_mean": pr_auc_mean,
        "cv_pr_auc_std": pr_auc_std,
        "cv_brier_mean": brier_mean,
        "cv_brier_std": brier_std,
        "cv_log_loss_mean": log_loss_mean,
        "cv_log_loss_std": log_loss_std,
        "n_folds": len(macro_f1_values),
    }


def _baseline_rows(
    phase2_results: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    cost_ratios: tuple[int, ...],
) -> list[dict[str, Any]]:
    phase2_config = dict(phase2_results.get("config", {}))
    model_configs = dict(phase2_config.get("models", {}))
    rows: list[dict[str, Any]] = []

    for name in MODEL_NAMES:
        if name not in phase2_results["models"]:
            continue
        model_result = phase2_results["models"][name]
        params = dict(model_result.get("params", model_configs.get(name, {}).get("params", {})))
        size, _ = _fit_train_model(name, params, X_train, y_train)
        cv = dict(model_result.get("cv", {}))
        test = dict(model_result.get("test", {}))
        costs = dict(test.get("costs", {}))
        row: dict[str, Any] = {
            "model": name,
            "variant": "baseline",
            "params_json": json.dumps(params, sort_keys=True),
            "cv_macro_f1_mean": float(cv.get("macro_f1_mean", np.nan)),
            "cv_macro_f1_std": float(cv.get("macro_f1_std", np.nan)),
            "cv_pr_auc_mean": float(cv.get("pr_auc_mean", np.nan)),
            "cv_pr_auc_std": float(cv.get("pr_auc_std", np.nan)),
            "cv_brier_mean": float(cv.get("brier_score_mean", np.nan)),
            "cv_brier_std": float(cv.get("brier_score_std", np.nan)),
            "cv_log_loss_mean": float(cv.get("log_loss_mean", np.nan)),
            "cv_log_loss_std": float(cv.get("log_loss_std", np.nan)),
            "n_folds": int(cv.get("folds", 0)),
            "fit_seconds": float(model_result.get("fit_seconds", np.nan)),
            "model_size": int(size),
            "test_macro_f1": float(test.get("macro_f1", np.nan)),
            "test_pr_auc": float(test.get("pr_auc", np.nan)),
            "test_roc_auc": float(test.get("roc_auc", np.nan)),
            "test_recall_pos": float(test.get("recall_pos", np.nan)),
            "eligible": False,
            "selected": False,
        }
        for ratio in cost_ratios:
            row[f"cost_{ratio}"] = float(costs.get(str(ratio), np.nan))
        rows.append(row)
    return rows


def _balanced_rows(
    baseline_rows: list[dict[str, Any]],
    phase2_results: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    balanced_models: tuple[str, ...],
    seeds: tuple[int, ...],
    n_splits: int,
    cost_ratios: tuple[int, ...],
) -> list[dict[str, Any]]:
    phase2_config = dict(phase2_results.get("config", {}))
    model_configs = dict(phase2_config.get("models", {}))
    baselines = {str(row["model"]): row for row in baseline_rows}
    rows: list[dict[str, Any]] = []

    for name in balanced_models:
        if name not in baselines:
            continue
        params = dict(model_configs.get(name, {}).get("params", {}))
        params["class_weight"] = "balanced"
        cv = _evaluate_cv_variant(name, params, X_train, y_train, seeds=seeds, n_splits=n_splits)
        size, fit_seconds = _fit_train_model(name, params, X_train, y_train)
        row: dict[str, Any] = {
            "model": name,
            "variant": "class_weight_balanced",
            "params_json": json.dumps(params, sort_keys=True),
            "cv_macro_f1_mean": float(cv["cv_macro_f1_mean"]),
            "cv_macro_f1_std": float(cv["cv_macro_f1_std"]),
            "cv_pr_auc_mean": float(cv["cv_pr_auc_mean"]),
            "cv_pr_auc_std": float(cv["cv_pr_auc_std"]),
            "cv_brier_mean": float(cv["cv_brier_mean"]),
            "cv_brier_std": float(cv["cv_brier_std"]),
            "cv_log_loss_mean": float(cv["cv_log_loss_mean"]),
            "cv_log_loss_std": float(cv["cv_log_loss_std"]),
            "n_folds": int(cv["n_folds"]),
            "fit_seconds": float(fit_seconds),
            "model_size": int(size),
            "test_macro_f1": np.nan,
            "test_pr_auc": np.nan,
            "test_roc_auc": np.nan,
            "test_recall_pos": np.nan,
            "eligible": False,
            "selected": False,
        }
        for ratio in cost_ratios:
            row[f"cost_{ratio}"] = np.nan
        rows.append(row)
    return rows


def _tuned_rows(
    baseline_rows: list[dict[str, Any]],
    phase2_results: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    tuning_config: dict[str, Any],
    seeds: tuple[int, ...],
    n_splits: int,
    cost_ratios: tuple[int, ...],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    grids = dict(tuning_config.get("grids", {}))
    if not grids:
        return [], pd.DataFrame()

    scoring = str(tuning_config.get("scoring", "macro_f1"))
    tuning_seeds = tuple(int(value) for value in tuning_config.get("cv_seeds", [seeds[0]]))
    tuning_splits = int(tuning_config.get("n_splits", n_splits))

    phase2_config = dict(phase2_results.get("config", {}))
    model_configs = dict(phase2_config.get("models", {}))
    baselines = {str(row["model"]): row for row in baseline_rows}

    rows: list[dict[str, Any]] = []
    candidate_frames: list[pd.DataFrame] = []

    for name, grid in grids.items():
        if name not in baselines or not grid:
            continue
        base_params = dict(model_configs.get(name, {}).get("params", {}))
        tuning_result = tune_model_cv(
            name,
            X_train,
            y_train,
            grid,
            base_params=base_params,
            seeds=tuning_seeds,
            n_splits=tuning_splits,
            scoring=scoring,
        )
        candidate_frames.append(tuning_result["candidates"].drop(columns=["params"]))
        best_params = {**base_params, **tuning_result["best_params"]}
        cv = _evaluate_cv_variant(
            name, best_params, X_train, y_train, seeds=seeds, n_splits=n_splits
        )
        size, fit_seconds = _fit_train_model(name, best_params, X_train, y_train)
        row: dict[str, Any] = {
            "model": name,
            "variant": "tuned_cv",
            "params_json": json.dumps(best_params, sort_keys=True),
            "cv_macro_f1_mean": float(cv["cv_macro_f1_mean"]),
            "cv_macro_f1_std": float(cv["cv_macro_f1_std"]),
            "cv_pr_auc_mean": float(cv["cv_pr_auc_mean"]),
            "cv_pr_auc_std": float(cv["cv_pr_auc_std"]),
            "cv_brier_mean": float(cv["cv_brier_mean"]),
            "cv_brier_std": float(cv["cv_brier_std"]),
            "cv_log_loss_mean": float(cv["cv_log_loss_mean"]),
            "cv_log_loss_std": float(cv["cv_log_loss_std"]),
            "n_folds": int(cv["n_folds"]),
            "fit_seconds": float(fit_seconds),
            "model_size": int(size),
            "test_macro_f1": np.nan,
            "test_pr_auc": np.nan,
            "test_roc_auc": np.nan,
            "test_recall_pos": np.nan,
            "eligible": False,
            "selected": False,
        }
        for ratio in cost_ratios:
            row[f"cost_{ratio}"] = np.nan
        rows.append(row)

    candidates = (
        pd.concat(candidate_frames, ignore_index=True) if candidate_frames else pd.DataFrame()
    )
    return rows, candidates


def _apply_selection(
    baseline_rows: list[dict[str, Any]], selection_config: dict[str, Any]
) -> dict[str, Any]:
    summary = pd.DataFrame(baseline_rows)[
        ["model", "cv_macro_f1_mean", "cv_macro_f1_std", "fit_seconds", "model_size"]
    ]
    decision = select_model(
        summary,
        metric=str(selection_config.get("metric", "cv_macro_f1_mean")),
        tolerance_std=float(selection_config.get("tolerance_std", 1.0)),
        cost_column=str(selection_config.get("cost_column", "fit_seconds")),
    )
    eligible = set(decision["eligible"])
    for row in baseline_rows:
        row["eligible"] = bool(row["model"] in eligible)
        row["selected"] = bool(row["model"] == decision["model"])
    return decision


def _cost_rows(baseline_rows: list[dict[str, Any]], cost_ratios: tuple[int, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in baseline_rows:
        for ratio in cost_ratios:
            rows.append(
                {
                    "model": str(row["model"]),
                    "ratio": int(ratio),
                    "cost_per_1000": float(row[f"cost_{ratio}"]),
                }
            )
    return pd.DataFrame(rows)


def render_report(
    table: pd.DataFrame,
    decision: dict[str, Any],
    *,
    rows_total: int,
    features_count: int,
    phase2_results: dict[str, Any],
    protocol: dict[str, Any],
) -> str:
    """Render the RQ3 report with the selection rule and honest caveats."""
    baseline = table[table["variant"] == "baseline"].copy()
    balanced = table[table["variant"] == "class_weight_balanced"].copy()
    tuned = table[table["variant"] == "tuned_cv"].copy()
    cv_range = float(baseline["cv_macro_f1_mean"].max() - baseline["cv_macro_f1_mean"].min())
    best_std = float(baseline.loc[baseline["cv_macro_f1_mean"].idxmax(), "cv_macro_f1_std"])

    lines = [
        "# RQ3 — Simple vs complex models: cost frontier and selection rule",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Prediction point: end of 1st semester",
        f"- Data: UCI #697, {rows_total:,} rows, {features_count} features, "
        f"seed {protocol['seed']}",
        f"- Phase 2 run: {phase2_results.get('experiment_id', 'phase2_baselines_v1')} "
        f"(config hash `{(phase2_results.get('config_hash') or '')[:12]}`)",
        "- Selection rule: cheapest model within 1.0 std of the best repeated-CV macro-F1, "
        "cost = final-fit seconds from Phase 2.",
        "- Model size is refitted on the locked training split only; balanced variants use "
        "training CV only. Test metrics/costs below are the Phase 2 locked-test values.",
        "",
        "## Baseline frontier",
        "",
        "| Model | CV macro-F1 | CV PR-AUC | Fit (s) | Size | Test macro-F1 | Test PR-AUC "
        "| Cost 1:1 | Cost 3:1 | Cost 5:1 | Cost 10:1 | Eligible | Selected |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in baseline.itertuples(index=False):
        lines.append(
            f"| {_label(row.model)} | {_fmt(row.cv_macro_f1_mean)} ± {_fmt(row.cv_macro_f1_std)} "
            f"| {_fmt(row.cv_pr_auc_mean)} ± {_fmt(row.cv_pr_auc_std)} "
            f"| {_fmt(row.fit_seconds)} | {_fmt_int(row.model_size)} "
            f"| {_fmt(row.test_macro_f1)} | {_fmt(row.test_pr_auc)} "
            f"| {_fmt(row.cost_1)} | {_fmt(row.cost_3)} | {_fmt(row.cost_5)} | {_fmt(row.cost_10)} "
            f"| {'yes' if row.eligible else 'no'} | {'yes' if row.selected else 'no'} |"
        )

    lines.extend(
        [
            "",
            "![Cost frontier](figures/rq3_cost_frontier.png)",
            "",
            "## Class-weight check (training CV only)",
            "",
            "| Model | CV macro-F1 | Δ vs baseline | CV PR-AUC | Δ vs baseline "
            "| Fit (s) | Size | Folds |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    baseline_by_model = baseline.set_index("model")
    for row in balanced.itertuples(index=False):
        reference = baseline_by_model.loc[row.model]
        lines.append(
            f"| {_label(row.model)} (balanced) | {_fmt(row.cv_macro_f1_mean)} "
            f"| {float(row.cv_macro_f1_mean - reference['cv_macro_f1_mean']):+.3f} "
            f"| {_fmt(row.cv_pr_auc_mean)} "
            f"| {float(row.cv_pr_auc_mean - reference['cv_pr_auc_mean']):+.3f} "
            f"| {_fmt(row.fit_seconds)} | {_fmt_int(row.model_size)} | {row.n_folds} |"
        )

    if not tuned.empty:
        lines.extend(
            [
                "",
                "## Hyperparameter & regularization tuning (training CV only)",
                "",
                "| Model | Best params (train CV) | CV macro-F1 | Δ vs baseline | CV PR-AUC "
                "| CV Brier | CV Log-loss | Fit (s) | Size | Folds |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in tuned.itertuples(index=False):
            reference = baseline_by_model.loc[row.model]
            lines.append(
                f"| {_label(row.model)} (tuned) | `{row.params_json}` "
                f"| {_fmt(row.cv_macro_f1_mean)} "
                f"| {float(row.cv_macro_f1_mean - reference['cv_macro_f1_mean']):+.3f} "
                f"| {_fmt(row.cv_pr_auc_mean)} | {_fmt(row.cv_brier_mean)} "
                f"| {_fmt(row.cv_log_loss_mean)} | {_fmt(row.fit_seconds)} "
                f"| {_fmt_int(row.model_size)} | {row.n_folds} |"
            )

    lines.extend(
        [
            "",
            "## Calibration & operating-point reconciliation (Phase 2)",
            "",
            "| Model | Test Brier | Test Log-loss | Test ECE | OOF floor thresh "
            "| Recall@OOF | Macro-F1@OOF | Cost@0.5 (10:1) "
            "| OOF cost thresh (10:1) | Cost@OOF (10:1) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for name in MODEL_NAMES:
        if name not in phase2_results.get("models", {}):
            continue
        m_res = phase2_results["models"][name]
        m_test = dict(m_res.get("test", {}))
        m_oof = dict(m_res.get("oof", {}))
        m_cost_opt = dict(m_oof.get("cost_optimal", {})).get("10", {})
        m_costs_oof = dict(m_test.get("costs_at_oof_threshold", {}))
        m_costs_05 = dict(m_test.get("costs", {}))
        lines.append(
            f"| {_label(name)} | {_fmt(m_test.get('brier_score'))} "
            f"| {_fmt(m_test.get('log_loss'))} | {_fmt(m_test.get('ece'))} "
            f"| {_fmt(m_oof.get('threshold'))} | {_fmt(m_test.get('recall_at_oof_threshold'))} "
            f"| {_fmt(m_test.get('macro_f1_at_oof_threshold'))} "
            f"| {_fmt(m_costs_05.get('10'), 1)} "
            f"| {_fmt(m_cost_opt.get('threshold'))} "
            f"| {_fmt(m_costs_oof.get('10'), 1)} |"
        )

    cheapest_by_ratio: list[str] = []
    for ratio in (1, 3, 5, 10):
        column = f"cost_{ratio}"
        cheapest = baseline.loc[baseline[column].idxmin()]
        cheapest_by_ratio.append(
            f"{ratio}:1 {_label(str(cheapest['model']))} ({float(cheapest[column]):.1f})"
        )

    lines.extend(
        [
            "",
            "## Reading",
            "",
            f"- Selection: {decision['reason']}.",
            f"- Complexity buys no clear CV macro-F1 gain here: the three-model range is "
            f"{cv_range:.3f}, below the best model's fold std ({best_std:.3f}); all baseline "
            "models are within the 1-std eligibility band.",
            f"- Misclassification-cost ranking depends on the FN:FP assumption; cheapest per "
            f"1,000 at fixed threshold 0.5 is {'; '.join(cheapest_by_ratio)}.",
        ]
    )

    for row in balanced.itertuples(index=False):
        reference = baseline_by_model.loc[row.model]
        delta = float(row.cv_macro_f1_mean - reference["cv_macro_f1_mean"])
        reference_std = float(reference["cv_macro_f1_std"])
        if abs(delta) <= reference_std:
            lines.append(
                f"- **{_label(row.model)} balanced:** no clear training-CV change "
                f"(Δ macro-F1 {delta:+.3f} vs baseline fold std {reference_std:.3f}); "
                "it does not change the fit-time ranking."
            )
        else:
            direction = "higher" if delta > 0 else "lower"
            lines.append(
                f"- **{_label(row.model)} balanced:** {direction} training-CV macro-F1 by "
                f"{delta:+.3f} versus its baseline (fold std {reference_std:.3f}); treat this "
                "as a screening signal, not a significance test."
            )

    for row in tuned.itertuples(index=False):
        reference = baseline_by_model.loc[row.model]
        delta = float(row.cv_macro_f1_mean - reference["cv_macro_f1_mean"])
        reference_std = float(reference["cv_macro_f1_std"])
        if abs(delta) <= reference_std:
            lines.append(
                f"- **{_label(row.model)} tuned (`{row.params_json}`):** no clear training-CV "
                f"change (Δ macro-F1 {delta:+.3f} vs baseline fold std {reference_std:.3f}); "
                "default complexity remains sufficient."
            )
        else:
            direction = "higher" if delta > 0 else "lower"
            lines.append(
                f"- **{_label(row.model)} tuned (`{row.params_json}`):** {direction} training-CV "
                f"macro-F1 by {delta:+.3f} versus baseline (fold std {reference_std:.3f})."
            )

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Fit seconds are lab-hardware timings for one final fit, not a production latency",
            "  estimate. Model size counts coefficients/tree nodes, not serialized bytes.",
            "- The selection rule is a documented heuristic. It does not prove statistical",
            "  superiority and it does not optimize a monetary cost matrix.",
            "- FN:FP costs are relative units per 1,000 students. Both fixed 0.500 and train-OOF",
            "  operating points (precision-floor and cost-optimal) are reported without tuning",
            "  thresholds on the locked test split.",
            "- Balanced and tuned variants were evaluated on training CV only (locked test split",
            "  untouched). No causal interpretation is attached to model choice.",
            "",
        ]
    )
    return "\n".join(lines)


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    phase2_results = _load_phase2_results(phase2_run_dir)
    features, target, split, protocol = _reconstruct_train_split(data_path, phase2_results)
    # From here on, only the training rows are used for fitting or CV.
    X_train = split.X_train
    y_train = split.y_train
    cost_ratios = tuple(int(value) for value in config.get("cost_ratios", protocol["cost_ratios"]))
    seeds = tuple(int(value) for value in protocol["cv_seeds"])
    n_splits = int(protocol["n_splits"])

    rows = _baseline_rows(phase2_results, X_train, y_train, cost_ratios=cost_ratios)
    balanced_models = tuple(str(value) for value in config.get("balanced_models", []))
    rows.extend(
        _balanced_rows(
            rows,
            phase2_results,
            X_train,
            y_train,
            balanced_models=balanced_models,
            seeds=seeds,
            n_splits=n_splits,
            cost_ratios=cost_ratios,
        )
    )
    tuned_rows, tuning_candidates = _tuned_rows(
        rows,
        phase2_results,
        X_train,
        y_train,
        tuning_config=dict(config.get("tuning", {})),
        seeds=seeds,
        n_splits=n_splits,
        cost_ratios=cost_ratios,
    )
    rows.extend(tuned_rows)
    baseline_count = len([row for row in rows if row["variant"] == "baseline"])
    baseline_rows = rows[:baseline_count]
    decision = _apply_selection(baseline_rows, dict(config.get("selection", {})))

    table = pd.DataFrame(rows)
    costs = _cost_rows(baseline_rows, cost_ratios)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "frontier.csv", index=False)
    costs.to_csv(out_dir / "costs.csv", index=False)
    if not tuning_candidates.empty:
        tuning_candidates.drop(columns=["params"], errors="ignore").to_csv(
            out_dir / "tuning_cv.csv", index=False
        )
    figure = plot_cost_frontier(costs, out_dir / "figures" / "rq3_cost_frontier.png")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(
            table,
            decision,
            rows_total=len(features),
            features_count=len(features.columns),
            phase2_results=phase2_results,
            protocol=protocol,
        ),
        encoding="utf-8",
    )

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "seed": seed,
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "phase2_config_hash": phase2_results.get("config_hash"),
        "phase2_split": phase2_results.get("split"),
        "protocol": protocol,
        "selection": decision,
        "rows": table.where(pd.notna(table), None).to_dict(orient="records"),
        "figure": str(figure),
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for row in baseline_rows:
        print(
            f"{row['model']}: cv_f1={row['cv_macro_f1_mean']:.3f}±{row['cv_macro_f1_std']:.3f} "
            f"fit={row['fit_seconds']:.3f}s size={row['model_size']} "
            f"eligible={row['eligible']} selected={row['selected']}"
        )
    print(f"selection: {decision['model']} — {decision['reason']}")
    return results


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
    results = run(config, data_path, phase2_run_dir, out_dir)
    print(f"wrote {out_dir} ({len(results['rows'])} frontier rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
