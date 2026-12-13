"""RQ1: does outlier removal improve performance and stability?

Usage:
    python scripts/run_rq1_outliers.py --config experiments/configs/phase3_rq1.yaml

Detectors are fitted inside each training fold; validation folds are never
filtered. The test split is not touched by this experiment.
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

from basira.anomaly.outliers import evaluate_outlier_policies
from basira.config import ROOT
from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.pipelines.splitting import stratified_split
from basira.reporting.plots import DETECTOR_LABELS, MODEL_LABELS, plot_outlier_effect

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase3_rq1.yaml"
REPORT_PATH = ROOT / "reports" / "rq1_outliers.md"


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


def _label(name: str) -> str:
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def _markdown_table(table: pd.DataFrame) -> list[str]:
    lines = [
        "| Model | Policy | Removed (train) | Macro-F1 (mean ± std) "
        "| PR-AUC (mean ± std) | Folds |",
        "|---|---|---|---|---|---|",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {_label(row.model)} | {DETECTOR_LABELS.get(row.detector, row.detector)} "
            f"| {row.removed_fraction:.1%} "
            f"| {row.macro_f1_mean:.3f} ± {row.macro_f1_std:.3f} "
            f"| {row.pr_auc_mean:.3f} ± {row.pr_auc_std:.3f} "
            f"| {row.n_folds} |"
        )
    return lines


def _reading(table: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for model in table["model"].drop_duplicates():
        subset = table[table["model"] == model]
        baseline = subset[subset["detector"] == "none"]
        if baseline.empty:
            continue
        reference = baseline.iloc[0]
        alternatives = subset[subset["detector"] != "none"]
        if alternatives.empty:
            continue
        best = alternatives.sort_values("macro_f1_mean", ascending=False).iloc[0]
        delta = float(best["macro_f1_mean"] - reference["macro_f1_mean"])
        noise = float(reference["macro_f1_std"])
        if abs(delta) <= noise:
            lines.append(
                f"- **{_label(model)}:** no removal policy beats the reference beyond fold noise "
                f"(best alternative: {DETECTOR_LABELS.get(best['detector'], best['detector'])}, "
                f"Δ macro-F1 {delta:+.3f} vs fold std {noise:.3f})."
            )
        else:
            direction = "higher" if delta > 0 else "lower"
            lines.append(
                f"- **{_label(model)}:** {DETECTOR_LABELS.get(best['detector'], best['detector'])} "
                f"has {direction} macro-F1 by {delta:+.3f} versus no removal (fold std "
                f"{noise:.3f}); this is a screening signal, not a significance test."
            )
    return lines


def render_report(
    table: pd.DataFrame,
    *,
    train_rows: int,
    test_rows: int,
    total_rows: int,
    seed: int,
    seeds: tuple[int, ...],
    n_splits: int,
) -> str:
    """Render a reproducible RQ1 report with an explicit non-causal reading."""
    lines = [
        "# RQ1 — Outlier removal experiment",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Prediction point: end of 1st semester",
        f"- Data: UCI #697, {train_rows:,} training rows "
        f"(locked test split of {test_rows:,} rows excluded; {total_rows:,} total binary rows), "
        f"30 features, seed {seed}",
        f"- Protocol: {n_splits}-fold stratified CV repeated with seeds {list(seeds)} on the "
        "training split only; detectors fitted inside each training fold; "
        "validation folds unfiltered.",
        "",
        "## Results",
        "",
        *_markdown_table(table),
        "",
        "![Outlier effect](figures/rq1_outlier_effect.png)",
        "",
        "## Reading",
        "",
        *_reading(table),
        "",
        "## Limitations",
        "",
        "- Removal is an experiment, not a default. D-003 keeps flagging as the reference",
        "  behavior because outliers may be the at-risk students the system exists to find.",
        "- Fold standard deviation is not a confidence interval and no significance test is",
        "  claimed; overlapping spreads mean small differences are not interpretable.",
        "- Detectors use the 12 numeric features only; categorical structure is ignored.",
        "- The locked test split is not used here. These are training-CV results.",
        "- No causal claim is made about outlier handling or dropout.",
        "",
    ]
    return "\n".join(lines)


def run(config: dict[str, Any], data_path: Path, out_dir: Path) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    features, target = load_uci697_dropout(data_path, apply_cutoff=True)
    assert_prediction_point_cutoff(features.columns)
    test_size = float(config.get("test_size", 0.2))
    split = stratified_split(features, target, test_size=test_size, seed=seed)

    cv_config = config["cv"]
    seeds = tuple(int(value) for value in cv_config["seeds"])
    n_splits = int(cv_config["n_splits"])
    models = tuple(str(value) for value in config["models"])
    detectors = tuple(str(value) for value in config["detectors"])
    dbscan = dict(config.get("dbscan", {}))

    table = evaluate_outlier_policies(
        split.X_train,
        split.y_train,
        model_names=models,
        seeds=seeds,
        detectors=detectors,
        contamination=float(config["contamination"]),
        n_splits=n_splits,
        variance=float(dbscan.get("variance", 0.90)),
        min_samples=int(dbscan.get("min_samples", 5)),
        eps_quantile=float(dbscan.get("eps_quantile", 0.95)),
    )

    model_order = {name: index for index, name in enumerate(models)}
    detector_order = {name: index for index, name in enumerate(detectors)}
    table = (
        table.assign(
            _model_order=table["model"].map(model_order),
            _detector_order=table["detector"].map(detector_order),
        )
        .sort_values(["_model_order", "_detector_order"])
        .drop(columns=["_model_order", "_detector_order"])
        .reset_index(drop=True)
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "results.csv", index=False)
    figure = plot_outlier_effect(table, out_dir / "figures" / "rq1_outlier_effect.png")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(
            table,
            train_rows=len(split.X_train),
            test_rows=len(split.X_test),
            total_rows=len(features),
            seed=seed,
            seeds=seeds,
            n_splits=n_splits,
        ),
        encoding="utf-8",
    )

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "seed": seed,
        "data": {
            "path": str(data_path),
            "rows": int(len(features)),
            "train_rows": int(len(split.X_train)),
            "features": [str(column) for column in features.columns],
            "target_counts": {
                str(int(label)): int(count) for label, count in target.value_counts().items()
            },
            "train_target_counts": {
                str(int(label)): int(count) for label, count in split.y_train.value_counts().items()
            },
        },
        "split": {
            "test_fraction": test_size,
            "train_size": int(len(split.X_train)),
            "test_size": int(len(split.X_test)),
            "train_hash": frame_hash(split.X_train),
            "test_hash": frame_hash(split.X_test),
        },
        "protocol": {
            "seeds": list(seeds),
            "n_splits": n_splits,
            "models": list(models),
            "detectors": list(detectors),
        },
        "results": table.to_dict(orient="records"),
        "figure": str(figure),
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for row in table.itertuples(index=False):
        print(
            f"{row.model}/{row.detector}: macro_f1={row.macro_f1_mean:.3f}"
            f"±{row.macro_f1_std:.3f} pr_auc={row.pr_auc_mean:.3f}"
            f" removed={row.removed_fraction:.1%}"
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
    print(f"wrote {out_dir} ({len(results['results'])} comparison rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
