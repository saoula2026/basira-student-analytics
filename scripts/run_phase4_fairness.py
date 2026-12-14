"""Phase 4 fairness screen on training out-of-fold predictions (T-402, P2.2).

Usage:
    python scripts/run_phase4_fairness.py --config experiments/configs/phase4_fairness.yaml

The RQ3-selected Logistic Regression pipeline is scored with 5-fold
out-of-fold predictions on the locked **training** split only. The locked test
split is not touched by this screen, and no threshold or model choice is made
from these results; it is a screening diagnostic, not a fairness certification.

Part 4 extends the screen with within-group bootstrap CIs, a scholarship-holder
gap test (bootstrap CI + permutation p-value), shared threshold curves, and
within-group calibration for all Phase 2 baseline models. All additions remain
on the locked training split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from basira.config import ROOT
from basira.evaluation.fairness import (
    group_metric_difference,
    subgroup_calibration,
    subgroup_metrics,
    subgroup_metrics_with_ci,
    subgroup_threshold_curve,
)
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.models.baselines import build_model
from basira.reporting.plots import (
    plot_fairness,
    plot_fairness_calibration,
    plot_fairness_ci,
    plot_fairness_thresholds,
)

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase4_fairness.yaml"
REPORT_PATH = ROOT / "reports" / "phase4_fairness.md"
SELECTED_MODEL = "logistic_regression"
DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CI_METRICS = (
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
GAP_METRICS = ("recall_pos", "precision_pos", "balanced_accuracy", "macro_f1")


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


def _age_band(ages: pd.Series) -> pd.Series:
    bands = pd.cut(
        ages.astype(float),
        bins=[-np.inf, 21.0, 30.0, np.inf],
        right=False,
        labels=["<21", "21-30", ">30"],
    )
    return pd.Series(bands.astype(str).to_numpy(), index=ages.index)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _oof_scores(
    model_name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_predict(
        build_model(model_name, params),
        X_train,
        y_train,
        cv=splitter,
        method="predict_proba",
    )
    return np.asarray(scores)[:, 1]


def _group_ok(y_values: np.ndarray, mask: np.ndarray, min_rows: int) -> bool:
    return int(mask.sum()) >= min_rows and len(np.unique(y_values[mask])) >= 2


def _scholarship_gaps(
    y_values: np.ndarray,
    scores: np.ndarray,
    groups: dict[str, pd.Series],
    *,
    model_name: str,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    labels = groups["Scholarship holder"].to_numpy()
    holder = labels == "1"
    non_holder = labels == "0"
    if not _group_ok(y_values, holder, 30) or not _group_ok(y_values, non_holder, 30):
        return []

    rows: list[dict[str, Any]] = []
    for metric in GAP_METRICS:
        result = group_metric_difference(
            y_values,
            scores,
            holder,
            non_holder,
            metric=metric,
            n_resamples=n_resamples,
            seed=seed,
            n_permutations=n_resamples,
            permutation_seed=seed,
        )
        rows.append(
            {
                "model": model_name,
                "attribute": "Scholarship holder",
                "group_a": "1",
                "group_b": "0",
                "n_a": int(holder.sum()),
                "n_b": int(non_holder.sum()),
                "prevalence_a": float(y_values[holder].mean()),
                "prevalence_b": float(y_values[non_holder].mean()),
                "metric": metric,
                **result,
            }
        )
    return rows


def _low_prevalence_table(ci_table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    eligible = ci_table[
        (ci_table["prevalence"] < threshold) & (~ci_table["suppressed"].astype(bool))
    ].copy()
    if eligible.empty:
        return eligible
    lift = eligible[eligible["metric"] == "pr_auc"].copy()
    lift["metric"] = "pr_auc_lift"
    lift["value"] = lift["value"] - lift["prevalence"]
    lift["low"] = lift["low"] - lift["prevalence"]
    lift["high"] = lift["high"] - lift["prevalence"]
    combined = pd.concat([eligible, lift], ignore_index=True)
    return combined.sort_values(
        ["model", "attribute", "group", "metric"], kind="mergesort"
    ).reset_index(drop=True)


def render_report(
    table: pd.DataFrame,
    gaps: dict[str, dict[str, float]],
    *,
    train_rows: int,
    protocol: dict[str, Any],
) -> str:
    """Render the fairness screening report with explicit non-certification caveats."""
    lines = [
        "# Phase 4 — Fairness screening (train out-of-fold)",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Prediction point: end of 1st semester",
        f"- Model: RQ3-selected `{SELECTED_MODEL}` pipeline, 5-fold out-of-fold scores on the",
        f"  locked training split only ({train_rows:,} rows, seed {protocol['seed']}).",
        f"- Threshold: {protocol['threshold']}; groups with < {protocol['min_rows']} rows or a",
        "  single observed class are counted but their metrics are suppressed (—).",
        "- Part 4 follow-up: expanded CIs, across-model gap tests, threshold curves, and",
        "  within-group calibration are in",
        "  [`p2_fairness_explainability.md`](p2_fairness_explainability.md).",
        "",
        "## Subgroup metrics (train OOF)",
        "",
        "| Attribute | Group | n | Prevalence | Accuracy | Macro-F1 | Precision (dropout) "
        "| Recall (dropout) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.attribute} | {row.group} | {row.n:,} | {_fmt(row.prevalence)} "
            f"| {_fmt(row.accuracy)} | {_fmt(row.macro_f1)} | {_fmt(row.precision_pos)} "
            f"| {_fmt(row.recall_pos)} |"
        )

    lines.extend(
        [
            "",
            "![Fairness screening](figures/phase4_fairness.png)",
            "",
            "## Reading",
            "",
        ]
    )
    for attribute, values in gaps.items():
        lines.append(
            f"- **{attribute}:** recall spread across reported groups is "
            f"{values['recall_range']:.3f} and precision spread is {values['precision_range']:.3f} "
            f"(train OOF, threshold {protocol['threshold']})."
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is a screening diagnostic on training out-of-fold predictions. It is not a",
            "  fairness certification and it must not be used to tune thresholds per group.",
            "- UCI `Gender` coding (0/1) is reported as stored; no semantic label is assumed.",
            "- Suppressed groups are too small or single-class in train to score responsibly;",
            "  absence of a metric is not evidence of equal treatment.",
            "- Equal overall metrics can still hide unequal error costs. Any advisor-facing use",
            "  needs a dedicated fairness review, human oversight, and an appeal route.",
            "- No causal interpretation attaches to subgroup differences.",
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

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    n_splits = int(config.get("n_splits", 5))
    min_rows = int(config.get("min_rows", 30))
    threshold = float(config.get("threshold", 0.5))
    model_names = [str(value) for value in config.get("models", [SELECTED_MODEL])]
    if SELECTED_MODEL not in model_names:
        raise ValueError(f"config models must include the selected model {SELECTED_MODEL!r}")
    n_resamples = int(config.get("bootstrap", {}).get("n_resamples", 2000))
    thresholds = tuple(float(value) for value in config.get("thresholds", DEFAULT_THRESHOLDS))
    calibration_bins = int(config.get("calibration_bins", 10))
    low_prevalence_threshold = float(config.get("low_prevalence_threshold", 0.30))

    y_train = split.y_train.to_numpy()
    groups = {
        "Gender": split.X_train["Gender"].astype(int).astype(str),
        "Scholarship holder": split.X_train["Scholarship holder"].astype(int).astype(str),
        "Debtor": split.X_train["Debtor"].astype(int).astype(str),
        "Age band": _age_band(split.X_train["Age at enrollment"]),
    }

    primary_table: pd.DataFrame | None = None
    primary_gaps: dict[str, dict[str, float]] = {}
    ci_frames: list[pd.DataFrame] = []
    threshold_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    calibration_bin_frames: list[pd.DataFrame] = []
    gap_rows: list[dict[str, Any]] = []

    for model_name in model_names:
        params = phase2_model_params(phase2_results, model_name)
        scores = _oof_scores(
            model_name,
            params,
            split.X_train,
            split.y_train,
            n_splits=n_splits,
            seed=seed,
        )

        if model_name == SELECTED_MODEL:
            primary_table = subgroup_metrics(
                y_train,
                scores,
                groups,
                min_rows=min_rows,
                threshold=threshold,
            )
            for attribute, subset in primary_table[primary_table["attribute"] != "overall"].groupby(
                "attribute", sort=False
            ):
                primary_gaps[str(attribute)] = {
                    "recall_range": float(subset["recall_pos"].max() - subset["recall_pos"].min()),
                    "precision_range": float(
                        subset["precision_pos"].max() - subset["precision_pos"].min()
                    ),
                }

        ci_table = subgroup_metrics_with_ci(
            y_train,
            scores,
            groups,
            metrics=CI_METRICS,
            min_rows=min_rows,
            threshold=threshold,
            n_resamples=n_resamples,
            seed=seed,
        )
        ci_table.insert(0, "model", model_name)
        ci_frames.append(ci_table)

        threshold_table = subgroup_threshold_curve(
            y_train,
            scores,
            groups,
            thresholds=thresholds,
            min_rows=min_rows,
        )
        threshold_table.insert(0, "model", model_name)
        threshold_frames.append(threshold_table)

        calibration_table, calibration_bins_table = subgroup_calibration(
            y_train,
            scores,
            groups,
            n_bins=calibration_bins,
            min_rows=min_rows,
        )
        calibration_table.insert(0, "model", model_name)
        calibration_frames.append(calibration_table)
        if not calibration_bins_table.empty:
            calibration_bins_table.insert(0, "model", model_name)
            calibration_bin_frames.append(calibration_bins_table)

        gap_rows.extend(
            _scholarship_gaps(
                y_train,
                scores,
                groups,
                model_name=model_name,
                n_resamples=n_resamples,
                seed=seed,
            )
        )
        print(f"{model_name}: train OOF fairness screen complete")

    if primary_table is None:
        raise ValueError(f"selected model {SELECTED_MODEL!r} was not scored")

    metrics_ci = pd.concat(ci_frames, ignore_index=True)
    threshold_table = pd.concat(threshold_frames, ignore_index=True)
    calibration_table = pd.concat(calibration_frames, ignore_index=True)
    calibration_bins_table = (
        pd.concat(calibration_bin_frames, ignore_index=True)
        if calibration_bin_frames
        else pd.DataFrame(
            columns=[
                "model",
                "attribute",
                "group",
                "bin_index",
                "lower",
                "upper",
                "count",
                "mean_predicted",
                "fraction_positive",
            ]
        )
    )
    gap_table = pd.DataFrame(gap_rows)
    low_prevalence = _low_prevalence_table(metrics_ci, low_prevalence_threshold)

    out_dir.mkdir(parents=True, exist_ok=True)
    primary_table.to_csv(out_dir / "fairness.csv", index=False)
    metrics_ci.to_csv(out_dir / "p2_fairness_metrics_ci.csv", index=False)
    gap_table.to_csv(out_dir / "p2_fairness_gap_tests.csv", index=False)
    threshold_table.to_csv(out_dir / "p2_fairness_thresholds.csv", index=False)
    calibration_table.to_csv(out_dir / "p2_fairness_calibration.csv", index=False)
    calibration_bins_table.to_csv(out_dir / "p2_fairness_calibration_bins.csv", index=False)
    low_prevalence.to_csv(out_dir / "p2_low_prevalence_subgroups.csv", index=False)

    figure = plot_fairness(primary_table, out_dir / "figures" / "phase4_fairness.png")
    gap_figure = plot_fairness_ci(metrics_ci, out_dir / "figures" / "p2_fairness_gap_ci.png")
    threshold_figure = plot_fairness_thresholds(
        threshold_table, out_dir / "figures" / "p2_fairness_thresholds.png"
    )
    calibration_figure = plot_fairness_calibration(
        calibration_bins_table, out_dir / "figures" / "p2_fairness_calibration.png"
    )

    protocol = {
        "seed": seed,
        "n_splits": n_splits,
        "min_rows": min_rows,
        "threshold": threshold,
        "model": SELECTED_MODEL,
        "models": model_names,
        "train_rows": int(len(split.X_train)),
        "n_resamples": n_resamples,
        "thresholds": list(thresholds),
        "calibration_bins": calibration_bins,
        "low_prevalence_threshold": low_prevalence_threshold,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(
            primary_table, primary_gaps, train_rows=len(split.X_train), protocol=protocol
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
        "rows": primary_table.where(pd.notna(primary_table), None).to_dict(orient="records"),
        "gaps": primary_gaps,
        "metrics_ci": metrics_ci.where(pd.notna(metrics_ci), None).to_dict(orient="records"),
        "gap_tests": gap_table.where(pd.notna(gap_table), None).to_dict(orient="records"),
        "thresholds": threshold_table.where(pd.notna(threshold_table), None).to_dict(
            orient="records"
        ),
        "calibration": calibration_table.where(pd.notna(calibration_table), None).to_dict(
            orient="records"
        ),
        "low_prevalence": low_prevalence.where(pd.notna(low_prevalence), None).to_dict(
            orient="records"
        ),
        "figures": [str(figure), str(gap_figure), str(threshold_figure), str(calibration_figure)],
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    overall = primary_table[primary_table["attribute"] == "overall"].iloc[0]
    print(
        f"overall (train OOF): macro_f1={overall['macro_f1']:.3f} "
        f"precision={overall['precision_pos']:.3f} recall={overall['recall_pos']:.3f}"
    )
    for attribute, values in primary_gaps.items():
        print(
            f"{attribute}: recall_range={values['recall_range']:.3f} "
            f"precision_range={values['precision_range']:.3f}"
        )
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
    print(f"wrote {out_dir} ({len(results['rows'])} fairness rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
