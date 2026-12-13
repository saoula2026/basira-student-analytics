"""Phase 4 fairness screen on training out-of-fold predictions (T-402).

Usage:
    python scripts/run_phase4_fairness.py --config experiments/configs/phase4_fairness.yaml

The RQ3-selected Logistic Regression pipeline is scored with 5-fold
out-of-fold predictions on the locked **training** split only. The locked test
split is not touched by this screen, and no threshold or model choice is made
from these results; it is a screening diagnostic, not a fairness certification.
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
from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.evaluation.fairness import subgroup_metrics
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.models.baselines import build_model
from basira.pipelines.splitting import stratified_split
from basira.reporting.plots import plot_fairness

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase4_fairness.yaml"
REPORT_PATH = ROOT / "reports" / "phase4_fairness.md"
SELECTED_MODEL = "logistic_regression"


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


def _reconstruct_train_split(data_path: Path, phase2_results: dict[str, Any]) -> Any:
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

    phase2_results = _load_phase2_results(phase2_run_dir)
    split = _reconstruct_train_split(data_path, phase2_results)
    phase2_config = dict(phase2_results.get("config", {}))
    params = dict(phase2_config.get("models", {}).get(SELECTED_MODEL, {}).get("params", {}))
    n_splits = int(config.get("n_splits", 5))
    min_rows = int(config.get("min_rows", 30))
    threshold = float(config.get("threshold", 0.5))

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_predict(
        build_model(SELECTED_MODEL, params),
        split.X_train,
        split.y_train,
        cv=splitter,
        method="predict_proba",
    )[:, 1]

    groups = {
        "Gender": split.X_train["Gender"].astype(int).astype(str),
        "Scholarship holder": split.X_train["Scholarship holder"].astype(int).astype(str),
        "Debtor": split.X_train["Debtor"].astype(int).astype(str),
        "Age band": _age_band(split.X_train["Age at enrollment"]),
    }
    table = subgroup_metrics(
        split.y_train.to_numpy(),
        scores,
        groups,
        min_rows=min_rows,
        threshold=threshold,
    )

    gaps: dict[str, dict[str, float]] = {}
    for attribute, subset in table[table["attribute"] != "overall"].groupby(
        "attribute", sort=False
    ):
        gaps[str(attribute)] = {
            "recall_range": float(subset["recall_pos"].max() - subset["recall_pos"].min()),
            "precision_range": float(subset["precision_pos"].max() - subset["precision_pos"].min()),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "fairness.csv", index=False)
    figure = plot_fairness(table, out_dir / "figures" / "phase4_fairness.png")

    protocol = {
        "seed": seed,
        "n_splits": n_splits,
        "min_rows": min_rows,
        "threshold": threshold,
        "model": SELECTED_MODEL,
        "train_rows": int(len(split.X_train)),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(table, gaps, train_rows=len(split.X_train), protocol=protocol),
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
        "rows": table.where(pd.notna(table), None).to_dict(orient="records"),
        "gaps": gaps,
        "figure": str(figure),
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    overall = table[table["attribute"] == "overall"].iloc[0]
    print(
        f"overall (train OOF): macro_f1={overall['macro_f1']:.3f} "
        f"precision={overall['precision_pos']:.3f} recall={overall['recall_pos']:.3f}"
    )
    for attribute, values in gaps.items():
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
