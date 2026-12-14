"""P3.1: compare legacy vs refined encoding with training CV only.

Usage:
    python scripts/run_p3_encoding.py --config experiments/configs/p3_encoding.yaml

The locked Phase 2 split is hash-verified, then only training rows are used:
repeated stratified CV (seeds 42/43/44, 5 folds) compares the legacy full
one-hot encoding, the refined encoding (drop="if_binary", ordinal
Application order, redundant International excluded), and the refined
encoding plus participation ratios. No test row is scored here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from basira.config import ROOT
from basira.evaluation.metrics import compute_metrics
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from basira.models.baselines import build_model
from basira.pipelines.splitting import repeated_cv_splits

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "p3_encoding.yaml"
RATIO_COLUMNS = ("pass_rate", "eval_rate")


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


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Participation ratios; undefined (NaN) when not enrolled in 1st semester."""
    enriched = frame.copy()
    enrolled = enriched["Curricular units 1st sem (enrolled)"].astype(float)
    safe = enrolled.where(enrolled > 0)
    enriched["pass_rate"] = enriched["Curricular units 1st sem (approved)"].astype(float) / safe
    enriched["eval_rate"] = enriched["Curricular units 1st sem (evaluations)"].astype(float) / safe
    return enriched


def _variants(
    X_train: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, tuple[str, ...], tuple[str, ...], str]]:
    return {
        "legacy": (X_train, NUMERIC_FEATURES, CATEGORICAL_FEATURES, "legacy"),
        "refined": (X_train, NUMERIC_FEATURES, CATEGORICAL_FEATURES, "refined"),
        "refined_plus_ratios": (
            add_ratios(X_train),
            tuple(NUMERIC_FEATURES) + RATIO_COLUMNS,
            CATEGORICAL_FEATURES,
            "refined",
        ),
    }


def run(
    config: dict[str, Any], data_path: Path, phase2_run_dir: Path, out_dir: Path
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    models = [str(value) for value in config["models"]]
    cv_seeds = [int(value) for value in config.get("cv_seeds", [42, 43, 44])]
    n_splits = int(config.get("cv_splits", 5))
    folds = list(repeated_cv_splits(split.y_train, seeds=tuple(cv_seeds), n_splits=n_splits))
    y_values = split.y_train.to_numpy(dtype=int)
    variants = _variants(split.X_train)

    rows: list[dict[str, Any]] = []
    transformed_widths: dict[str, dict[str, int]] = {}
    for variant_name, (frame, numeric, categorical, encoding) in variants.items():
        transformed_widths[variant_name] = {}
        for model_name in models:
            params = dict(phase2_model_params(phase2_results, model_name))
            params.setdefault("random_state", seed)
            probe = build_model(
                model_name,
                params,
                numeric_features=numeric,
                categorical_features=categorical,
                encoding=encoding,
            ).fit(frame, split.y_train)
            transformed_widths[variant_name][model_name] = int(
                len(probe.named_steps["preprocess"].get_feature_names_out())
            )
            for fold_seed, train_index, valid_index in folds:
                pipeline = build_model(
                    model_name,
                    params,
                    numeric_features=numeric,
                    categorical_features=categorical,
                    encoding=encoding,
                ).fit(frame.iloc[train_index], split.y_train.iloc[train_index])
                scores = np.asarray(pipeline.predict_proba(frame.iloc[valid_index]))[:, 1]
                metrics = compute_metrics(
                    y_values[valid_index], scores, metrics=("macro_f1", "pr_auc")
                )
                rows.append(
                    {
                        "variant": variant_name,
                        "model": model_name,
                        "seed": int(fold_seed),
                        "macro_f1": float(metrics["macro_f1"]),
                        "pr_auc": float(metrics["pr_auc"]),
                    }
                )
            print(f"{variant_name}/{model_name}: CV complete")

    cv_table = pd.DataFrame(rows)
    # Pair folds by (model, seed, position of fold in the shared fold list).
    cv_table["fold_position"] = cv_table.groupby(["variant", "model", "seed"]).cumcount()
    summary = (
        cv_table.groupby(["variant", "model"], as_index=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            pr_auc_std=("pr_auc", "std"),
            n_folds=("macro_f1", "size"),
        )
        .reset_index(drop=True)
    )

    legacy = cv_table[cv_table["variant"] == "legacy"].set_index(["model", "seed", "fold_position"])
    delta_rows: list[dict[str, Any]] = []
    for variant_name in ("refined", "refined_plus_ratios"):
        subset = cv_table[cv_table["variant"] == variant_name].set_index(
            ["model", "seed", "fold_position"]
        )
        joined = subset.join(legacy[["macro_f1", "pr_auc"]], rsuffix="_legacy")
        for model_name, group in joined.groupby(level="model"):
            for metric in ("macro_f1", "pr_auc"):
                deltas = (group[metric] - group[f"{metric}_legacy"]).to_numpy(dtype=float)
                delta_rows.append(
                    {
                        "variant": variant_name,
                        "model": str(model_name),
                        "metric": metric,
                        "mean_delta": float(np.mean(deltas)),
                        "low": float(np.percentile(deltas, 2.5)),
                        "high": float(np.percentile(deltas, 97.5)),
                        "n_folds": int(len(deltas)),
                    }
                )
    deltas = pd.DataFrame(delta_rows)

    adoption = dict(config.get("adoption", {}))
    lr_min = float(adoption.get("lr_macro_f1_min_delta", -0.002))
    any_min = float(adoption.get("any_model_min_delta", -0.005))
    refined_f1 = deltas[
        (deltas["variant"] == "refined") & (deltas["metric"] == "macro_f1")
    ].set_index("model")
    lr_delta = float(refined_f1.loc["logistic_regression", "mean_delta"])
    worst_delta = float(refined_f1["mean_delta"].min())
    adopted = bool(lr_delta >= lr_min and worst_delta >= any_min)
    decision = {
        "refined_adopted": adopted,
        "lr_macro_f1_delta": lr_delta,
        "worst_model_macro_f1_delta": worst_delta,
        "lr_min_delta": lr_min,
        "any_model_min_delta": any_min,
        "rule": (
            "Adopt refined encoding if LR CV macro-F1 delta vs legacy >= "
            f"{lr_min} and every model delta >= {any_min} (training CV only)."
        ),
        "ratios_adopted": False,
        "ratios_note": (
            "Ratios stay out of the default pipeline: Part 3 showed a small "
            "RF-only gain and inconclusive LR/XGBoost effects; see deltas table."
        ),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    cv_table.to_csv(out_dir / "cv.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    deltas.to_csv(out_dir / "deltas.csv", index=False)
    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "phase2_split": phase2_results.get("split"),
        "transformed_widths": transformed_widths,
        "summary": summary.to_dict(orient="records"),
        "deltas": deltas.to_dict(orient="records"),
        "decision": decision,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"refined adopted (training-CV rule): {adopted} (LR delta {lr_delta:+.4f})")
    print(f"wrote {out_dir} ({len(cv_table)} CV rows)")
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = _load_config(_resolve(args.config))
    data_path = _resolve(args.data) if args.data else _resolve(config["data_path"])
    phase2_run_dir = (
        _resolve(args.phase2_run) if args.phase2_run else _resolve(config["phase2_run"])
    )
    out_dir = (
        _resolve(args.out_dir)
        if args.out_dir
        else ROOT / "experiments" / "runs" / f"{config['experiment_id']}-seed{config['seed']}"
    )
    run(config, data_path, phase2_run_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
