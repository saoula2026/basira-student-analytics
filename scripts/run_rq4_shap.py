"""RQ4/RQ5: SHAP global importance, stability, and local case explanations.

Usage:
    python scripts/run_rq4_shap.py --config experiments/configs/phase3_rq4.yaml

Models are refitted on the locked Phase 2 training split only. SHAP is computed
on the locked test features for explanation; test labels are used only to select
the disclosed true-positive/false-negative/true-negative case studies. No
threshold, hyperparameter, or model-selection decision is made from SHAP here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from basira.config import ROOT
from basira.data.loaders import frame_hash, load_uci697_dropout
from basira.explain.shap_analysis import (
    aggregate_importance,
    explain_model,
    local_drivers,
    rank_stability,
)
from basira.features.prediction_point import assert_prediction_point_cutoff
from basira.models.baselines import build_model
from basira.pipelines.splitting import SplitData, stratified_split
from basira.reporting.plots import MODEL_LABELS, plot_shap_importance, plot_shap_local

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase3_rq4.yaml"
REPORT_PATH = ROOT / "reports" / "rq4_shap.md"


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


def _reconstruct_split(data_path: Path, phase2_results: dict[str, Any]) -> SplitData:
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


def _feature_groups(
    transformed_names: list[str], original_features: list[str]
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for feature in original_features:
        columns = [
            name
            for name in transformed_names
            if name == f"num__{feature}" or name.startswith(f"cat__{feature}_")
        ]
        if not columns:
            raise ValueError(f"no transformed columns found for feature {feature!r}")
        groups[feature] = columns

    assigned = [column for columns in groups.values() for column in columns]
    if set(assigned) != set(transformed_names) or len(assigned) != len(transformed_names):
        raise ValueError("transformed feature groups do not partition the transformed names")
    return groups


def _ranking(importance: pd.DataFrame) -> pd.Series:
    return importance.set_index("feature")["mean_abs_shap"].astype(float)


def _select_case_position(
    category: str, candidates: np.ndarray, scores: np.ndarray, *, choose: str
) -> int:
    if len(candidates) == 0:
        raise ValueError(f"no test case available for category {category!r}")
    if choose == "max":
        return int(min(candidates.tolist(), key=lambda idx: (-float(scores[idx]), int(idx))))
    return int(min(candidates.tolist(), key=lambda idx: (float(scores[idx]), int(idx))))


def _local_cases(
    *,
    local_model: str,
    pipeline: Any,
    values: np.ndarray,
    transformed_names: list[str],
    groups: dict[str, list[str]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_k: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    scores = np.asarray(pipeline.predict_proba(X_test))[:, 1]
    y_values = y_test.to_numpy(dtype=int)
    specifications = [
        (
            "true_positive_high_risk",
            "True positive — high-risk dropout correctly flagged",
            np.where((y_values == 1) & (scores >= 0.5))[0],
            "max",
        ),
        (
            "false_negative_missed_dropout",
            "False negative — dropout missed by the model",
            np.where((y_values == 1) & (scores < 0.5))[0],
            "min",
        ),
        (
            "true_negative_low_risk",
            "True negative — graduate correctly low risk",
            np.where((y_values == 0) & (scores < 0.5))[0],
            "min",
        ),
    ]

    cases: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    for category, title, candidates, choose in specifications:
        position = _select_case_position(category, candidates, scores, choose=choose)
        probability = float(scores[position])
        predicted = int(probability >= 0.5)
        case_label = (
            f"{_label(local_model)} — {title} "
            f"(test row {position}, p={probability:.3f}, y={int(y_values[position])})"
        )
        drivers = local_drivers(values[position], transformed_names, groups, top_k=top_k)
        cases.append(
            {
                "category": category,
                "case_label": case_label,
                "model": local_model,
                "test_position": int(position),
                "y_true": int(y_values[position]),
                "predicted_probability": probability,
                "predicted_label": predicted,
                "drivers": [
                    {"feature": feature, "contribution": float(contribution)}
                    for feature, contribution in drivers
                ],
            }
        )
        for rank, (feature, contribution) in enumerate(drivers, start=1):
            long_rows.append(
                {
                    "case_label": case_label,
                    "category": category,
                    "test_position": int(position),
                    "feature": feature,
                    "contribution": float(contribution),
                    "rank": int(rank),
                }
            )
    return cases, pd.DataFrame(long_rows)


def render_report(
    importance: pd.DataFrame,
    stability: pd.DataFrame,
    cases: list[dict[str, Any]],
    *,
    rows_total: int,
    features_count: int,
    phase2_results: dict[str, Any],
    protocol: dict[str, Any],
    cross_model_stability: float,
) -> str:
    """Render the combined RQ4/RQ5 report with explicit non-causal caveats."""
    lines = [
        "# RQ4/RQ5 — SHAP importance, stability, and local insights",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Prediction point: end of 1st semester",
        f"- Data: UCI #697, {rows_total:,} rows, {features_count} features, "
        f"seed {protocol['seed']}",
        f"- Phase 2 run: {phase2_results.get('experiment_id', 'phase2_baselines_v1')} "
        f"(config hash `{(phase2_results.get('config_hash') or '')[:12]}`)",
        "- Protocol: refit on the locked training split for seeds "
        f"{protocol['stability_seeds']}; SHAP computed on locked test features "
        "for explanation only.",
        f"  Local cases use the RQ3-selected {protocol['local_model']} model and the "
        "disclosed criteria in the text.",
        "",
        "## RQ4 — Global importance (seed 42, top 10 per model)",
        "",
    ]

    for model in importance["model"].drop_duplicates():
        subset = importance[importance["model"] == model].head(10)
        lines.extend(
            [
                f"### {_label(str(model))}",
                "",
                "| Rank | Feature | Mean absolute SHAP |",
                "|---:|---|---:|",
            ]
        )
        for row in subset.itertuples(index=False):
            lines.append(f"| {row.rank} | {row.feature} | {row.mean_abs_shap:.4f} |")
        lines.append("")

    lines.extend(
        [
            "![Global SHAP importance](figures/rq4_shap_global.png)",
            "",
            "## RQ4 — Ranking stability across refit seeds",
            "",
            "| Model | Mean pairwise Spearman | Minimum pair | Pairs |",
            "|---|---|---:|---:|",
        ]
    )
    for model, subset in stability.groupby("model", sort=False):
        lines.append(
            f"| {_label(str(model))} | {subset['spearman'].mean():.3f} "
            f"| {subset['spearman'].min():.3f} | {len(subset)} |"
        )
    lines.extend(
        [
            "",
            f"Cross-model agreement at seed 42 (mean pairwise Spearman across model rankings): "
            f"{cross_model_stability:.3f}. Logistic Regression rankings are expected to be "
            "identical across seeds because the deterministic lbfgs solver and fixed "
            "background do not vary.",
            "",
            "## RQ5 — Local case explanations",
            "",
            "Positive contributions push the selected model's dropout score upward; negative "
            "contributions push it downward. Cases were selected from the locked test "
            "split by fixed criteria: highest-probability true positive, "
            "lowest-probability false negative, and "
            "lowest-probability true negative for the local model.",
            "",
        ]
    )

    for case in cases:
        lines.extend(
            [
                f"### {case['case_label']}",
                "",
                "| Rank | Feature | Signed SHAP contribution |",
                "|---:|---|---:|",
            ]
        )
        for rank, driver in enumerate(case["drivers"], start=1):
            lines.append(f"| {rank} | {driver['feature']} | {float(driver['contribution']):+.4f} |")
        lines.append("")

    lines.extend(
        [
            "![Local SHAP drivers](figures/rq4_shap_local.png)",
            "",
            "## Reading — what is actionable, and what is not",
            "",
            "- SHAP can support advisor triage by explaining why the selected model scored a",
            "  student higher or lower and by surfacing records that warrant human review.",
            "- The most useful near-term actions are verification prompts: confirm enrolment,",
            "  approved units, grades, and data quality before any outreach decision.",
            "- A false-negative case is a warning against automation bias: a low model score is",
            "  not evidence that a student needs no support.",
            "- Do not read a driver as an intervention effect. For example, associated first-",
            "  semester outcomes identify risk patterns; they do not prove that changing one",
            "  recorded value would prevent dropout.",
            "- Sensitive or proxy attributes require fairness review before any operational use;",
            "  explanations must not justify differential treatment.",
            "",
            "## Limitations",
            "",
            "- SHAP explains the fitted model output, not the causal dropout process.",
            "  Correlated first-semester variables can share or shift credit across models.",
            "- Importance magnitudes are not directly comparable across model families because",
            "  Logistic Regression explains log-odds while tree explainers use their "
            "native outputs.",
            "- Stability here means refit-seed stability on one locked split. It is not stability",
            "  across cohorts, institutions, or future terms; RQ2 transfer was only modest.",
            "- Local cases are illustrative anecdotes selected by extremes, not a "
            "representative sample.",
            "- No subgroup fairness audit is performed in this script. Deployment would "
            "require one,",
            "  plus calibration, monitoring, human review, and appeal routes.",
            "- This is a research prototype analysis, not an operational decision system.",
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
    split = _reconstruct_split(data_path, phase2_results)
    phase2_config = dict(phase2_results.get("config", {}))
    model_configs = dict(phase2_config.get("models", {}))
    models = [str(value) for value in config["models"]]
    stability_seeds = [int(value) for value in config["stability_seeds"]]
    local_model = str(config["local_model"])
    local_top_k = int(config.get("local_top_k", 6))
    background_rows = int(config.get("background_rows", 500))
    background = split.X_train.head(min(background_rows, len(split.X_train)))

    importance_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    primary_rankings: dict[str, pd.Series] = {}
    local_pipeline: Any | None = None
    local_values: np.ndarray | None = None
    local_names: list[str] | None = None
    local_groups: dict[str, list[str]] | None = None

    for model_name in models:
        base_params = dict(model_configs.get(model_name, {}).get("params", {}))
        rankings: dict[int, pd.Series] = {}
        for refit_seed in stability_seeds:
            params = dict(base_params)
            params["random_state"] = int(refit_seed)
            pipeline = build_model(model_name, params).fit(split.X_train, split.y_train)
            values, transformed_names = explain_model(
                pipeline,
                split.X_test,
                model_name=model_name,
                background=background if model_name == "logistic_regression" else None,
            )
            groups = _feature_groups(transformed_names, list(split.X_test.columns))
            importance = aggregate_importance(values, transformed_names, groups)
            rankings[int(refit_seed)] = _ranking(importance)

            if int(refit_seed) == seed:
                primary_rankings[model_name] = rankings[int(refit_seed)]
                for rank, row in enumerate(importance.itertuples(index=False), start=1):
                    importance_rows.append(
                        {
                            "model": model_name,
                            "feature": str(row.feature),
                            "mean_abs_shap": float(row.mean_abs_shap),
                            "rank": int(rank),
                        }
                    )
                if model_name == local_model:
                    local_pipeline = pipeline
                    local_values = values
                    local_names = transformed_names
                    local_groups = groups

        for seed_a, seed_b in combinations(stability_seeds, 2):
            stability_rows.append(
                {
                    "model": model_name,
                    "seed_a": int(seed_a),
                    "seed_b": int(seed_b),
                    "spearman": float(
                        rank_stability([rankings[int(seed_a)], rankings[int(seed_b)]])
                    ),
                }
            )
        model_stability = np.mean(
            [row["spearman"] for row in stability_rows if row["model"] == model_name]
        )
        print(
            f"{model_name}: seed42 top={primary_rankings[model_name].index[0]!r} "
            f"stability={model_stability:.3f}"
        )

    if (
        local_pipeline is None
        or local_values is None
        or local_names is None
        or local_groups is None
    ):
        raise ValueError(f"local model {local_model!r} was not explained at seed {seed}")
    cases, local_table = _local_cases(
        local_model=local_model,
        pipeline=local_pipeline,
        values=local_values,
        transformed_names=local_names,
        groups=local_groups,
        X_test=split.X_test,
        y_test=split.y_test,
        top_k=local_top_k,
    )

    importance = pd.DataFrame(importance_rows)
    stability = pd.DataFrame(stability_rows)
    cross_model_stability = (
        float(rank_stability(list(primary_rankings.values()))) if len(primary_rankings) > 1 else 1.0
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(out_dir / "importance.csv", index=False)
    stability.to_csv(out_dir / "stability.csv", index=False)
    local_table.to_csv(out_dir / "local_cases.csv", index=False)
    global_figure = plot_shap_importance(
        importance, out_dir / "figures" / "rq4_shap_global.png", top_n=12
    )
    local_figure = plot_shap_local(local_table, out_dir / "figures" / "rq4_shap_local.png")

    protocol = {
        "seed": seed,
        "stability_seeds": stability_seeds,
        "models": models,
        "local_model": local_model,
        "local_top_k": local_top_k,
        "background_rows": int(len(background)),
        "cross_model_rank_stability": cross_model_stability,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(
            importance,
            stability,
            cases,
            rows_total=len(split.X_train) + len(split.X_test),
            features_count=len(split.X_test.columns),
            phase2_results=phase2_results,
            protocol=protocol,
            cross_model_stability=cross_model_stability,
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
        "importance": importance.to_dict(orient="records"),
        "stability": stability.to_dict(orient="records"),
        "cases": cases,
        "figures": [str(global_figure), str(local_figure)],
        "report": str(REPORT_PATH),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out_dir} ({len(importance)} importance rows, {len(cases)} local cases)")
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
    run(config, data_path, phase2_run_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
