"""RQ4/RQ5: SHAP global importance, stability, and local case explanations.

Usage:
    python scripts/run_rq4_shap.py --config experiments/configs/phase3_rq4.yaml

Models are refitted on the locked Phase 2 training split only (split hashes are
verified). SHAP is computed on the locked test features for explanation; test
labels are **never** used to select cases. Local cases are chosen from predicted
scores alone (highest risk, closest to the 0.5 threshold, lowest risk) and the
observed outcome is attached afterwards for disclosure.

P2.2 additions: per-model normalized importance shares (raw SHAP units differ by
explainer), row-bootstrap share CIs, row-bootstrap ranking stability, and CV-fold
ranking stability. No threshold, hyperparameter, or model-selection decision is
made from SHAP here.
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
from sklearn.model_selection import StratifiedKFold

from basira.config import ROOT
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.explain.shap_analysis import (
    aggregate_importance,
    bootstrap_importance_ci,
    bootstrap_rank_stability,
    explain_model,
    local_drivers,
    normalize_importance,
    rank_stability,
    select_explanation_cases,
    shap_scale,
)
from basira.features.prediction_point import REDUNDANT_FEATURES
from basira.models.baselines import build_model
from basira.pipelines.splitting import SplitData
from basira.reporting.plots import MODEL_LABELS, plot_shap_importance, plot_shap_local

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "phase3_rq4.yaml"
REPORT_PATH = ROOT / "reports" / "rq4_shap.md"

_CASE_TITLES = {
    "highest_risk": "Highest predicted dropout risk",
    "borderline_risk": "Prediction closest to the 0.5 threshold",
    "lowest_risk": "Lowest predicted dropout risk",
}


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
            # Part 5 refined encoding excludes redundant features (International)
            # from model features; they have no SHAP group by design.
            if feature in REDUNDANT_FEATURES:
                continue
            raise ValueError(f"no transformed columns found for feature {feature!r}")
        groups[feature] = columns

    assigned = [column for columns in groups.values() for column in columns]
    if set(assigned) != set(transformed_names) or len(assigned) != len(transformed_names):
        raise ValueError("transformed feature groups do not partition the transformed names")
    return groups


def _ranking(importance: pd.DataFrame) -> pd.Series:
    return importance.set_index("feature")["mean_abs_shap"].astype(float)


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
    """Select three illustrative cases from predicted scores only.

    Selection uses no observed labels. The true outcome is attached afterwards
    for transparency and must not be read as a selection criterion.
    """
    scores = np.asarray(pipeline.predict_proba(X_test))[:, 1]
    y_values = y_test.to_numpy(dtype=int)
    positions = select_explanation_cases(scores)

    cases: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    for category, position in positions.items():
        probability = float(scores[position])
        observed = int(y_values[position])
        title = _CASE_TITLES[category]
        case_label = (
            f"{_label(local_model)} — {title} "
            f"(test row {position}, p={probability:.3f}, observed y={observed})"
        )
        drivers = local_drivers(values[position], transformed_names, groups, top_k=top_k)
        cases.append(
            {
                "category": category,
                "case_label": case_label,
                "model": local_model,
                "test_position": int(position),
                "selection": "predicted_score_only",
                "observed_y_true": observed,
                "predicted_probability": probability,
                "predicted_label": int(probability >= 0.5),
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
                    "observed_y_true": observed,
                    "predicted_probability": probability,
                    "feature": feature,
                    "contribution": float(contribution),
                    "rank": int(rank),
                }
            )
    return cases, pd.DataFrame(long_rows)


def _cv_fold_stability(
    model_name: str,
    base_params: dict[str, Any],
    split: SplitData,
    *,
    n_folds: int,
    seed: int,
    background: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """SHAP ranking stability across training-CV folds (validation slices).

    Each fold refits the pipeline on the fold training rows and explains the
    fold validation rows. This measures sensitivity to which students the model
    was fitted on, within the locked training split; the test split is untouched.
    """
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rankings: list[pd.Series] = []
    share_samples: dict[str, list[float]] = {}

    indices = np.arange(len(split.X_train))
    for train_index, valid_index in splitter.split(indices, split.y_train):
        params = dict(base_params)
        params["random_state"] = seed
        pipeline = build_model(model_name, params).fit(
            split.X_train.iloc[train_index], split.y_train.iloc[train_index]
        )
        values, transformed_names = explain_model(
            pipeline,
            split.X_train.iloc[valid_index],
            model_name=model_name,
            background=background if model_name == "logistic_regression" else None,
        )
        groups = _feature_groups(transformed_names, list(split.X_train.columns))
        importance = normalize_importance(aggregate_importance(values, transformed_names, groups))
        rankings.append(_ranking(importance))
        for feature, share in importance.set_index("feature")["mean_abs_shap_share"].items():
            share_samples.setdefault(str(feature), []).append(float(share))

    pair_correlations = [
        rank_stability([first, second]) for first, second in combinations(rankings, 2)
    ]
    overlaps: list[float] = []
    top_sets = [set(ranking.nlargest(10).index) for ranking in rankings]
    for first, second in combinations(top_sets, 2):
        union = first | second
        overlaps.append(len(first & second) / len(union) if union else 0.0)

    summary = {
        "model": model_name,
        "n_folds": int(n_folds),
        "mean_pairwise_spearman": float(np.mean(pair_correlations)) if pair_correlations else 1.0,
        "min_pair_spearman": float(np.min(pair_correlations)) if pair_correlations else 1.0,
        "max_pair_spearman": float(np.max(pair_correlations)) if pair_correlations else 1.0,
        "mean_top10_jaccard": float(np.mean(overlaps)) if overlaps else 1.0,
    }
    rows: list[dict[str, Any]] = []
    for feature, samples in share_samples.items():
        rows.append(
            {
                "model": model_name,
                "feature": feature,
                "mean_share": float(np.mean(samples)),
                "std_share": float(np.std(samples)),
                "min_share": float(np.min(samples)),
                "max_share": float(np.max(samples)),
                "n_folds": len(samples),
            }
        )
    return summary, pd.DataFrame(rows)


def _markdown_importance(importance: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for model in importance["model"].drop_duplicates():
        subset = importance[importance["model"] == model].head(10)
        scale = str(subset["scale"].iloc[0])
        lines.extend(
            [
                f"### {_label(str(model))} — SHAP units: `{scale}`",
                "",
                "| Rank | Feature | Mean absolute SHAP | Share of total |",
                "|---:|---|---:|---:|",
            ]
        )
        for row in subset.itertuples(index=False):
            lines.append(
                f"| {row.rank} | {row.feature} | {row.mean_abs_shap:.4f} "
                f"| {row.mean_abs_shap_share:.1%} |"
            )
        lines.append("")
    return lines


def render_report(
    importance: pd.DataFrame,
    stability: pd.DataFrame,
    bootstrap_ci: pd.DataFrame,
    bootstrap_stability: pd.DataFrame,
    cv_stability: pd.DataFrame,
    cv_importance: pd.DataFrame,
    cases: list[dict[str, Any]],
    *,
    rows_total: int,
    features_count: int,
    phase2_results: dict[str, Any],
    protocol: dict[str, Any],
    cross_model_stability: float,
) -> str:
    """Render the combined RQ4/RQ5 report with explicit non-causal caveats."""
    share_rank = (
        cv_importance.sort_values(["model", "mean_share"], ascending=[True, False])
        .groupby("model", sort=False)
        .head(5)
    )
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
        f"  Local cases use the RQ3-selected {protocol['local_model']} model and are selected "
        "from predicted scores alone (no observed labels).",
        "",
        "## RQ4 — Global importance (seed 42, top 10 per model)",
        "",
        "SHAP units differ by explainer: Logistic Regression uses log-odds, Random Forest",
        "uses predicted probability, and XGBoost uses the tree margin (log-odds scale; SHAP",
        "values plus the base score sum to the margin, not to a probability).",
        "Raw magnitudes are therefore not comparable across model families. The *share*",
        "column divides within-model mean |SHAP| by its total, which is dimensionless and",
        "comparable; rankings are unaffected by the unit change.",
        "",
        *_markdown_importance(importance),
        "![Global SHAP importance](figures/rq4_shap_global.png)",
        "",
        "## RQ4 — Ranking stability",
        "",
        "### Refit seeds (locked training split)",
        "",
        "| Model | Mean pairwise Spearman | Minimum pair | Pairs |",
        "|---|---|---:|---:|",
    ]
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
            "### Row bootstrap (fixed fit, resampled explanation rows)",
            "",
            "| Model | Bootstrap resamples | Mean Spearman vs full ranking | 95% interval "
            "| Worst resample |",
            "|---|---:|---:|---|---:|",
        ]
    )
    for row in bootstrap_stability.itertuples(index=False):
        lines.append(
            f"| {_label(str(row.model))} | {int(row.n_resamples)} | {row.mean_spearman:.3f} "
            f"| [{row.low:.3f}, {row.high:.3f}] | {row.min:.3f} |"
        )
    lines.extend(
        [
            "",
            "These intervals describe which explanation rows were sampled; they hold the fitted",
            "model and its SHAP values fixed, so they do not measure refit uncertainty.",
            "",
            "### Training-CV folds (refit per fold, explain validation slice)",
            "",
            "| Model | Folds | Mean pairwise Spearman | Worst pair | Mean top-10 Jaccard |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in cv_stability.itertuples(index=False):
        lines.append(
            f"| {_label(str(row.model))} | {int(row.n_folds)} | {row.mean_pairwise_spearman:.3f} "
            f"| {row.min_pair_spearman:.3f} | {row.mean_top10_jaccard:.3f} |"
        )
    lines.extend(
        [
            "",
            "Mean share across CV folds (top five per model, same dimensionless scale):",
            "",
            "| Model | Feature | Mean share | Fold SD | Fold range |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in share_rank.itertuples(index=False):
        lines.append(
            f"| {_label(str(row.model))} | {row.feature} | {row.mean_share:.1%} "
            f"| {row.std_share:.1%} | {row.min_share:.1%}–{row.max_share:.1%} |"
        )
    lines.extend(
        [
            "",
            "## RQ4 — Bootstrap share intervals (seed 42 fit, top five per model)",
            "",
            "| Model | Feature | Mean |SHAP| share | 95% bootstrap interval |",
            "|---|---|---:|---|",
        ]
    )
    top_ci = bootstrap_ci.sort_values(["model", "mean_abs_shap"], ascending=[True, False])
    top_ci = top_ci.groupby("model", sort=False).head(5)
    for row in top_ci.itertuples(index=False):
        lines.append(
            f"| {_label(str(row.model))} | {row.feature} | {row.mean_abs_shap_share:.1%} "
            f"| [{row.share_low:.1%}, {row.share_high:.1%}] |"
        )
    lines.extend(
        [
            "",
            "## RQ5 — Local case explanations (outcome-free selection)",
            "",
            "Cases are selected from predicted probabilities only: highest risk, closest to the",
            "0.5 decision threshold, and lowest risk. Observed outcomes were attached *after*",
            "selection and are shown for disclosure; they did not choose the rows. Positive",
            "contributions push the selected model's dropout score upward; negative contributions",
            "push it downward. Contributions are in the model's own SHAP units, not probabilities.",
            "",
        ]
    )

    for case in cases:
        lines.extend(
            [
                f"### {case['case_label']}",
                "",
                f"- Selection: {case['selection']}; "
                f"predicted p={case['predicted_probability']:.3f}; "
                f"observed y={case['observed_y_true']}",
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
            "- A low score is not evidence that a student needs no support; the local cases",
            "  include a borderline and a lowest-risk record precisely to make that visible.",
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
            "- Raw importance magnitudes are not comparable across model families (log-odds vs",
            "  probability vs margin). Only within-model rankings and normalized shares should",
            "  be compared across models; the shares say nothing about causal importance.",
            "- The XGBoost SHAP values are additive to the tree margin once the base score is",
            "  added (verified on the transformed matrix); this is not a probability",
            "  decomposition. Random Forest SHAP is additive to predicted probability.",
            "- Row-bootstrap intervals hold the fitted model fixed. CV-fold stability refits",
            "  within the locked training split only. Neither is stability across cohorts,",
            "  institutions, or future terms; RQ2 transfer was only modest.",
            "- Local cases are illustrative anecdotes selected by score extremes, not a",
            "  representative sample, and observed outcomes are disclosed post hoc.",
            "- No subgroup fairness audit is performed in this script; see",
            "  `phase4_fairness.md` and `p2_fairness_explainability.md` for the train-OOF screen.",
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

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    models = [str(value) for value in config["models"]]
    stability_seeds = [int(value) for value in config["stability_seeds"]]
    local_model = str(config["local_model"])
    local_top_k = int(config.get("local_top_k", 6))
    background_rows = int(config.get("background_rows", 500))
    cv_folds = int(config.get("cv_folds", 5))
    bootstrap_config = dict(config.get("bootstrap", {}))
    n_resamples = int(bootstrap_config.get("n_resamples", 200))
    bootstrap_seed = int(bootstrap_config.get("seed", seed))
    background = split.X_train.head(min(background_rows, len(split.X_train)))

    importance_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    bootstrap_ci_frames: list[pd.DataFrame] = []
    bootstrap_stability_rows: list[dict[str, Any]] = []
    cv_stability_rows: list[dict[str, Any]] = []
    cv_importance_frames: list[pd.DataFrame] = []
    primary_rankings: dict[str, pd.Series] = {}
    local_pipeline: Any | None = None
    local_values: np.ndarray | None = None
    local_names: list[str] | None = None
    local_groups: dict[str, list[str]] | None = None

    for model_name in models:
        base_params = phase2_model_params(phase2_results, model_name)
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
            importance = normalize_importance(
                aggregate_importance(values, transformed_names, groups)
            )
            rankings[int(refit_seed)] = _ranking(importance)

            if int(refit_seed) == seed:
                primary_rankings[model_name] = rankings[int(refit_seed)]
                for rank, row in enumerate(importance.itertuples(index=False), start=1):
                    importance_rows.append(
                        {
                            "model": model_name,
                            "feature": str(row.feature),
                            "mean_abs_shap": float(row.mean_abs_shap),
                            "mean_abs_shap_share": float(row.mean_abs_shap_share),
                            "rank": int(rank),
                            "scale": shap_scale(model_name),
                        }
                    )

                ci_table = bootstrap_importance_ci(
                    values,
                    transformed_names,
                    groups,
                    n_resamples=n_resamples,
                    seed=bootstrap_seed,
                )
                ci_table.insert(0, "model", model_name)
                ci_table["scale"] = shap_scale(model_name)
                bootstrap_ci_frames.append(ci_table)

                stability_summary = bootstrap_rank_stability(
                    values,
                    transformed_names,
                    groups,
                    n_resamples=n_resamples,
                    seed=bootstrap_seed,
                )
                bootstrap_stability_rows.append(
                    {
                        "model": model_name,
                        "n_resamples": int(stability_summary["n_resamples"]),
                        "mean_spearman": float(stability_summary["mean_spearman"]),
                        "low": float(stability_summary["low"]),
                        "high": float(stability_summary["high"]),
                        "min": float(stability_summary["min"]),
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

        cv_summary, cv_importance = _cv_fold_stability(
            model_name,
            base_params,
            split,
            n_folds=cv_folds,
            seed=seed,
            background=background,
        )
        cv_stability_rows.append(cv_summary)
        cv_importance_frames.append(cv_importance)

        model_stability = np.mean(
            [row["spearman"] for row in stability_rows if row["model"] == model_name]
        )
        print(
            f"{model_name}: seed42 top={primary_rankings[model_name].index[0]!r} "
            f"refit_stability={model_stability:.3f} "
            f"cv_stability={cv_summary['mean_pairwise_spearman']:.3f}"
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
    bootstrap_ci = pd.concat(bootstrap_ci_frames, ignore_index=True)
    bootstrap_stability = pd.DataFrame(bootstrap_stability_rows)
    cv_stability = pd.DataFrame(cv_stability_rows)
    cv_importance = pd.concat(cv_importance_frames, ignore_index=True)
    cross_model_stability = (
        float(rank_stability(list(primary_rankings.values()))) if len(primary_rankings) > 1 else 1.0
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(out_dir / "importance.csv", index=False)
    stability.to_csv(out_dir / "stability.csv", index=False)
    bootstrap_ci.to_csv(out_dir / "bootstrap_ci.csv", index=False)
    bootstrap_stability.to_csv(out_dir / "bootstrap_stability.csv", index=False)
    cv_stability.to_csv(out_dir / "cv_stability.csv", index=False)
    cv_importance.to_csv(out_dir / "cv_importance.csv", index=False)
    local_table.to_csv(out_dir / "local_cases.csv", index=False)
    global_figure = plot_shap_importance(
        importance, out_dir / "figures" / "rq4_shap_global.png", top_n=12
    )
    local_figure = plot_shap_local(
        local_table,
        out_dir / "figures" / "rq4_shap_local.png",
        scale=shap_scale(local_model),
    )

    protocol = {
        "seed": seed,
        "stability_seeds": stability_seeds,
        "models": models,
        "local_model": local_model,
        "local_top_k": local_top_k,
        "background_rows": int(len(background)),
        "cv_folds": cv_folds,
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": bootstrap_seed,
        "case_selection": "predicted_score_only",
        "cross_model_rank_stability": cross_model_stability,
        "shap_scales": {model: shap_scale(model) for model in models},
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        render_report(
            importance,
            stability,
            bootstrap_ci,
            bootstrap_stability,
            cv_stability,
            cv_importance,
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
        "bootstrap_ci": bootstrap_ci.where(pd.notna(bootstrap_ci), None).to_dict(orient="records"),
        "bootstrap_stability": bootstrap_stability.where(
            pd.notna(bootstrap_stability), None
        ).to_dict(orient="records"),
        "cv_stability": cv_stability.where(pd.notna(cv_stability), None).to_dict(orient="records"),
        "cv_importance": cv_importance.where(pd.notna(cv_importance), None).to_dict(
            orient="records"
        ),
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
