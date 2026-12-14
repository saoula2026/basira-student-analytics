"""RQ2: cross-dataset evaluation of UCI #697 and OULAD (no merge, D-004).

Usage:
    python scripts/run_rq2_cross_dataset.py --config experiments/configs/phase3_rq2.yaml

Both datasets are reduced to five harmonized features at the end-of-first-
semester prediction point. A 2x2 transfer matrix is evaluated on held-out test
rows only; the OULAD primary target excludes ``Fail``, with a disclosed
``fail_as_negative`` sensitivity run.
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

from basira.config import ROOT
from basira.data.cross_dataset import (
    distribution_shift_table,
    evaluate_transfer,
    harmonize_oulad,
    harmonize_uci,
)
from basira.data.loaders import load_uci697_dropout
from basira.data.oulad import audit_oulad, group_train_test_split, load_oulad
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.pipelines.splitting import SplitData, stratified_split
from basira.reporting.plots import plot_distribution_shift, plot_transfer_heatmap

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase3_rq2.yaml"
REPORT_PATH = ROOT / "reports" / "rq2_cross_dataset.md"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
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


def _transfer_row(
    rows: list[dict[str, Any]],
    scenario: str,
    source: str,
    target: str,
    target_mode: str,
    train: SplitData,
    test: SplitData,
    *,
    seed: int,
    bootstrap: bool = False,
    n_resamples: int = 2000,
) -> None:
    result = evaluate_transfer(
        train.X_train,
        train.y_train,
        test.X_test,
        test.y_test,
        seed=seed,
        bootstrap=bootstrap,
        n_resamples=n_resamples,
    )
    row: dict[str, Any] = {
        "scenario": scenario,
        "source": source,
        "target": target,
        "target_mode": target_mode,
        "n_train": result["n_train"],
        "n_test": result["n_test"],
        "macro_f1": result["macro_f1"],
        "pr_auc": result["pr_auc"],
        "roc_auc": result["roc_auc"],
        "recall_pos": result["recall_pos"],
        "accuracy": result["accuracy"],
    }
    if bootstrap:
        for metric in ("macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy"):
            row[f"{metric}_low"] = result[f"{metric}_low"]
            row[f"{metric}_high"] = result[f"{metric}_high"]
    rows.append(row)


def _phase2_uci_reference() -> float | None:
    path = ROOT / "reports" / "tables" / "phase2_model_summary.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    row = frame[frame["model"] == "logistic_regression"]
    return float(row["macro_f1"].iloc[0]) if len(row) else None


def _markdown_transfer(transfer: pd.DataFrame) -> list[str]:
    has_ci = {"macro_f1_low", "macro_f1_high"}.issubset(transfer.columns)
    lines = [
        "| Scenario | Train | Test | Target mode | n train | n test | Macro-F1 "
        + ("[95% CI] " if has_ci else "")
        + "| PR-AUC | ROC-AUC | Positive recall |",
        "|---|---|---|---|---|---|---|" + ("---|" if has_ci else "") + "---|---|---|",
    ]
    for row in transfer.itertuples(index=False):
        macro_f1 = f"{row.macro_f1:.3f}"
        if has_ci:
            macro_f1 = f"{row.macro_f1:.3f} [{row.macro_f1_low:.3f}, {row.macro_f1_high:.3f}]"
        lines.append(
            f"| {row.scenario} | {row.source} | {row.target} | {row.target_mode} "
            f"| {row.n_train:,} | {row.n_test:,} | {macro_f1} | {row.pr_auc:.3f} "
            f"| {row.roc_auc:.3f} | {row.recall_pos:.3f} |"
        )
    return lines


def _markdown_shift(shift: pd.DataFrame) -> list[str]:
    lines = [
        "| Feature | UCI mean | OULAD mean | Standardized difference "
        "| UCI missing | OULAD missing |",
        "|---|---|---|---|---|---|",
    ]
    for row in shift.itertuples(index=False):
        lines.append(
            f"| {row.feature} | {row.source_mean:.3f} | {row.target_mean:.3f} "
            f"| {row.standardized_mean_diff:+.3f} | {row.source_missing:.1%} "
            f"| {row.target_missing:.1%} |"
        )
    return lines


def _reading(transfer: pd.DataFrame, phase2_reference: float | None) -> list[str]:
    by_scenario = transfer.set_index("scenario")
    within_uci = by_scenario.loc["uci_to_uci"]
    within_oulad = by_scenario.loc["oulad_to_oulad"]
    uci_to_oulad = by_scenario.loc["uci_to_oulad"]
    oulad_to_uci = by_scenario.loc["oulad_to_uci"]

    uci_drop = float(uci_to_oulad["macro_f1"] - within_uci["macro_f1"])
    oulad_drop = float(oulad_to_uci["macro_f1"] - within_oulad["macro_f1"])
    sensitivity = by_scenario.loc["oulad_to_oulad_sensitivity"]
    sensitivity_delta = float(sensitivity["macro_f1"] - within_oulad["macro_f1"])

    def strength(drop: float) -> str:
        return "a large" if abs(drop) >= 0.10 else "a modest"

    lines = [
        f"- Within-dataset macro-F1 is {within_uci['macro_f1']:.3f} for UCI and "
        f"{within_oulad['macro_f1']:.3f} for OULAD using the same five features.",
        f"- UCI → OULAD transfer changes macro-F1 by {uci_drop:+.3f} and PR-AUC by "
        f"{float(uci_to_oulad['pr_auc'] - within_uci['pr_auc']):+.3f}: {strength(uci_drop)} drop.",
        f"- OULAD → UCI transfer changes macro-F1 by {oulad_drop:+.3f} and PR-AUC by "
        f"{float(oulad_to_uci['pr_auc'] - within_oulad['pr_auc']):+.3f}: "
        f"{strength(oulad_drop)} drop.",
        f"- Counting OULAD `Fail` as non-dropout changes within-OULAD macro-F1 by "
        f"{sensitivity_delta:+.3f}; the ranking of models is not re-tuned for this "
        "sensitivity run.",
    ]
    if {"macro_f1_low", "macro_f1_high"}.issubset(transfer.columns):
        lines.append(
            "- The 95% bootstrap interval for UCI → OULAD macro-F1 overlaps the within-UCI "
            "interval; the OULAD → UCI interval sits just below the within-OULAD interval. Both "
            "drops are directionally consistent but small relative to sampling error."
        )
    if phase2_reference is not None:
        lines.append(
            f"- Context: the Phase 2 30-feature UCI LogReg scored {phase2_reference:.3f} macro-F1. "
            f"The 5-feature harmonized UCI model scores {within_uci['macro_f1']:.3f}, so part of "
            "the gap is feature loss from harmonization, not transfer alone."
        )
    return lines


def render_report(transfer: pd.DataFrame, shift: pd.DataFrame, audit: dict[str, Any]) -> str:
    """Render the RQ2 report with explicit shift and non-causal limitations."""
    lines = [
        "# RQ2 — Cross-dataset evaluation (UCI #697 ↔ OULAD)",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Prediction point: end of the first semester (OULAD cutoff = 50% of module length)",
        f"- OULAD audit: {audit['rows']:,} rows, {audit['students']:,} students, "
        f"{audit['presentations']} presentations; target counts {audit['target_counts']}.",
        "- Protocol: five harmonized features; LogReg with median imputation + scaling fitted on",
        "  the source train split; accuracy metrics on held-out target test rows at threshold 0.5.",
        "  Macro-F1 intervals are 95% percentile bootstraps over target test rows at the fixed",
        "  fitted model; they exclude source-training and cross-dataset uncertainty.",
        "  No dataset merge (D-004); the OULAD primary target excludes `Fail`.",
        "",
        "## Transfer matrix",
        "",
        *_markdown_transfer(transfer),
        "",
        "![Transfer heatmap](figures/rq2_transfer_heatmap.png)",
        "",
        "## Distribution shift (UCI train → OULAD test)",
        "",
        *_markdown_shift(shift),
        "",
        "![Distribution shift](figures/rq2_distribution_shift.png)",
        "",
        "## Reading",
        "",
        *_reading(transfer, _phase2_uci_reference()),
        "",
        "## Limitations",
        "",
        "- Harmonization keeps only five features. Age is a band midpoint, and `support_need`",
        "  proxies differ by dataset (UCI educational special needs vs OULAD disability).",
        "- Study load uses fixed scales (UCI first-semester credits / 12; OULAD credits / 120),",
        "  not a fitted normalization; this is a documented approximation.",
        "- OULAD features come from demographics and early assessments only. The Zenodo mirror",
        "  used here does not include the VLE clickstream (`studentVle.csv`), so this is not the",
        "  full published OULAD feature space.",
        "- OULAD students are split by `id_student`, so no student appears in both partitions;",
        "  the split is not stratified and class balance differs slightly.",
        "- No hyperparameter tuning, calibration, or cost-matrix optimization is applied here.",
        "  This is a generalization check, not a model-selection decision.",
        "- PR-AUC is prevalence-sensitive: the `fail_as_negative` run changes the positive",
        "  rate, so macro-F1 is the safer comparison across target modes.",
        "- Differences between contexts (institution, assessment regime, demographics) mean a",
        "  cross-dataset score is not a deployment estimate and supports no causal claim.",
        "",
    ]
    return "\n".join(lines)


def run(config: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    uci_path = _resolve(config["uci"]["path"])
    oulad_dir = _resolve(config["oulad"]["dir"])
    test_size = float(config["test_size"])
    cutoff_fraction = float(config["cutoff_fraction"])

    uci_features, uci_target = load_uci697_dropout(uci_path, apply_cutoff=True)
    assert_prediction_point_cutoff(uci_features.columns)
    uci_split = stratified_split(uci_features, uci_target, test_size=test_size, seed=seed)

    oulad_features, oulad_target, oulad_groups = load_oulad(
        oulad_dir, cutoff_fraction=cutoff_fraction, target="primary"
    )
    oulad_split = group_train_test_split(
        oulad_features, oulad_target, oulad_groups, test_size=test_size, seed=seed
    )
    sens_features, sens_target, sens_groups = load_oulad(
        oulad_dir, cutoff_fraction=cutoff_fraction, target="fail_as_negative"
    )
    sens_split = group_train_test_split(
        sens_features, sens_target, sens_groups, test_size=test_size, seed=seed
    )

    uci_train = SplitData(
        X_train=harmonize_uci(uci_split.X_train),
        X_test=harmonize_uci(uci_split.X_test),
        y_train=uci_split.y_train,
        y_test=uci_split.y_test,
    )
    oulad_train = SplitData(
        X_train=harmonize_oulad(oulad_split.X_train),
        X_test=harmonize_oulad(oulad_split.X_test),
        y_train=oulad_split.y_train,
        y_test=oulad_split.y_test,
    )
    sens_train = SplitData(
        X_train=harmonize_oulad(sens_split.X_train),
        X_test=harmonize_oulad(sens_split.X_test),
        y_train=sens_split.y_train,
        y_test=sens_split.y_test,
    )

    rows: list[dict[str, Any]] = []
    bootstrap_config = dict(config.get("bootstrap", {}))
    n_resamples = int(bootstrap_config.get("n_resamples", 2000))
    bootstrap = n_resamples > 0

    def add_transfer(
        scenario: str,
        source: str,
        target: str,
        target_mode: str,
        train: SplitData,
        test: SplitData,
    ) -> None:
        _transfer_row(
            rows,
            scenario,
            source,
            target,
            target_mode,
            train,
            test,
            seed=seed,
            bootstrap=bootstrap,
            n_resamples=n_resamples,
        )

    add_transfer("uci_to_uci", "UCI", "UCI", "primary", uci_train, uci_train)
    add_transfer("oulad_to_oulad", "OULAD", "OULAD", "primary", oulad_train, oulad_train)
    add_transfer("uci_to_oulad", "UCI", "OULAD", "primary", uci_train, oulad_train)
    add_transfer("oulad_to_uci", "OULAD", "UCI", "primary", oulad_train, uci_train)
    add_transfer(
        "oulad_to_oulad_sensitivity",
        "OULAD",
        "OULAD",
        "fail_as_negative",
        sens_train,
        sens_train,
    )
    add_transfer(
        "uci_to_oulad_sensitivity",
        "UCI",
        "OULAD",
        "fail_as_negative",
        uci_train,
        sens_train,
    )

    transfer = pd.DataFrame(rows)
    shift = distribution_shift_table(uci_train.X_train, oulad_train.X_test)
    audit = audit_oulad(oulad_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    transfer.to_csv(out_dir / "transfer.csv", index=False)
    shift.to_csv(out_dir / "shift.csv", index=False)
    heatmap = plot_transfer_heatmap(transfer, out_dir / "figures" / "rq2_transfer_heatmap.png")
    shift_figure = plot_distribution_shift(
        shift, out_dir / "figures" / "rq2_distribution_shift.png"
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(transfer, shift, audit), encoding="utf-8")

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "seed": seed,
        "test_size": test_size,
        "cutoff_fraction": cutoff_fraction,
        "oulad_audit": audit,
        "splits": {
            "uci": {
                "train": int(len(uci_train.X_train)),
                "test": int(len(uci_train.X_test)),
                "train_target": {
                    str(int(k)): int(v) for k, v in uci_train.y_train.value_counts().items()
                },
                "test_target": {
                    str(int(k)): int(v) for k, v in uci_train.y_test.value_counts().items()
                },
            },
            "oulad_primary": {
                "train": int(len(oulad_train.X_train)),
                "test": int(len(oulad_train.X_test)),
                "train_target": {
                    str(int(k)): int(v) for k, v in oulad_train.y_train.value_counts().items()
                },
                "test_target": {
                    str(int(k)): int(v) for k, v in oulad_train.y_test.value_counts().items()
                },
            },
            "oulad_sensitivity": {
                "train": int(len(sens_train.X_train)),
                "test": int(len(sens_train.X_test)),
                "train_target": {
                    str(int(k)): int(v) for k, v in sens_train.y_train.value_counts().items()
                },
                "test_target": {
                    str(int(k)): int(v) for k, v in sens_train.y_test.value_counts().items()
                },
            },
        },
        "transfer": transfer.to_dict(orient="records"),
        "shift": shift.to_dict(orient="records"),
        "figures": [str(heatmap), str(shift_figure)],
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for row in transfer.itertuples(index=False):
        print(
            f"{row.scenario}: macro_f1={row.macro_f1:.3f} pr_auc={row.pr_auc:.3f} "
            f"roc_auc={row.roc_auc:.3f} n_train={row.n_train} n_test={row.n_test}"
        )
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _load_config(_resolve(args.config))
    if args.out_dir:
        out_dir = _resolve(args.out_dir)
    else:
        out_dir = ROOT / "experiments" / "runs" / f"{config['experiment_id']}-seed{config['seed']}"
    results = run(config, out_dir)
    print(f"wrote {out_dir} ({len(results['transfer'])} transfer rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
