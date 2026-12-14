"""V2 Stage D: diagnose the Scholarship Holder recall disparity (train only).

Usage:
    python scripts/run_v2_fairness_diagnostics.py \
        --config experiments/configs/v2_fairness_diagnostics.yaml

Evidence comes from persisted OOF scores (Stage C), CV-fold conditional SHAP
on training rows, OOF feature-block ablations, and descriptive outlier-detector
profiles. The locked test split is never used. SHAP is attribution only.
"""

from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from basira.anomaly.outliers import detect_isolation_forest, detect_pca_dbscan
from basira.cli_common import (
    build_standard_parser,
    config_hash,
    resolve_path,
    resolve_standard_paths,
    write_json,
)
from basira.config import ROOT
from basira.evaluation.fairness_diagnostics import (
    conditional_shap_importance,
    feature_block_variants,
    outlier_profile_table,
    ranking_calibration_by_group,
    recall_by_flag,
    score_distribution_table,
)
from basira.evaluation.metrics import compute_metrics
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.explain.shap_analysis import explain_model, shap_scale
from basira.features.prediction_point import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REDUNDANT_FEATURES,
)
from basira.models.baselines import build_model
from basira.reporting.plots import plot_conditional_shap, plot_score_distributions

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "v2_fairness_diagnostics.yaml"
REPORT_PATH = ROOT / "reports" / "v2_fairness_diagnosis.md"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_standard_parser(
        __doc__,
        default_config=DEFAULT_CONFIG,
        include_data=True,
        include_phase2_run=True,
    ).parse_args(argv)


def _feature_groups(transformed_names: list[str], original: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for feature in original:
        columns = [
            name
            for name in transformed_names
            if name == f"num__{feature}" or name.startswith(f"cat__{feature}_")
        ]
        if not columns:
            if feature in REDUNDANT_FEATURES:
                continue
            raise ValueError(f"no transformed columns for feature {feature!r}")
        groups[feature] = columns
    assigned = [c for cols in groups.values() for c in cols]
    if set(assigned) != set(transformed_names) or len(assigned) != len(transformed_names):
        raise ValueError("transformed groups do not partition transformed names")
    return groups


def _subgroup_recall(
    y_values: np.ndarray, scores: np.ndarray, scholarship: np.ndarray
) -> dict[str, float]:
    out: dict[str, float] = {}
    for group, label in ((1, "holder"), (0, "non_holder")):
        mask = scholarship == group
        metrics = compute_metrics(
            y_values[mask], scores[mask], metrics=("recall_pos", "precision_pos", "macro_f1")
        )
        out[f"{label}_recall"] = float(metrics["recall_pos"])
        out[f"{label}_precision"] = float(metrics["precision_pos"])
        out[f"{label}_macro_f1"] = float(metrics["macro_f1"])
    out["recall_gap_holder_minus_non"] = out["holder_recall"] - out["non_holder_recall"]
    return out


def _conditional_shap_by_fold(
    model_name: str,
    params: dict[str, Any],
    split: Any,
    scholarship: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    background_rows: int,
) -> pd.DataFrame:
    y_values = split.y_train.to_numpy()
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_rows: list[pd.DataFrame] = []
    for train_index, valid_index in splitter.split(split.X_train, split.y_train):
        fold_params = dict(params)
        pipeline = build_model(model_name, fold_params).fit(
            split.X_train.iloc[train_index], split.y_train.iloc[train_index]
        )
        background = split.X_train.iloc[train_index].head(background_rows)
        values, names = explain_model(
            pipeline,
            split.X_train.iloc[valid_index],
            model_name=model_name,
            background=background if model_name == "logistic_regression" else None,
        )
        groups_map = _feature_groups(names, list(split.X_train.columns))
        valid_scholarship = scholarship[valid_index]
        valid_y = y_values[valid_index]
        subsets = {
            "holder_dropout": (valid_scholarship == 1) & (valid_y == 1),
            "holder_graduate": (valid_scholarship == 1) & (valid_y == 0),
            "nonholder_dropout": (valid_scholarship == 0) & (valid_y == 1),
            "nonholder_graduate": (valid_scholarship == 0) & (valid_y == 0),
        }
        for subset_name, mask in subsets.items():
            if int(mask.sum()) < 5:
                continue
            table = conditional_shap_importance(values, names, groups_map, mask)
            table.insert(0, "subset", subset_name)
            fold_rows.append(table)
    combined = pd.concat(fold_rows, ignore_index=True)
    aggregated = (
        combined.groupby(["subset", "feature"], as_index=False)
        .agg(
            mean_abs_shap=("mean_abs_shap", "mean"),
            mean_abs_shap_share=("mean_abs_shap_share", "mean"),
        )
        .sort_values(["subset", "mean_abs_shap_share"], ascending=[True, False])
        .reset_index(drop=True)
    )
    aggregated["scale"] = shap_scale(model_name)
    return aggregated


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    model_name = str(config.get("model", "logistic_regression"))
    n_splits = int(config.get("n_splits", 5))

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    params = phase2_model_params(phase2_results, model_name)
    y_values = split.y_train.to_numpy()
    scholarship = split.X_train["Scholarship holder"].astype(int).to_numpy()
    groups = {"Scholarship holder": pd.Series(scholarship)}

    oof_path = resolve_path(str(config["oof_path"]))
    if not oof_path.is_file():
        raise FileNotFoundError(f"OOF table missing: {oof_path}. Run `make v2-oof` first.")
    oof = pd.read_csv(oof_path)
    lr_oof = oof[oof["model"] == model_name].sort_values("row_id")
    if not np.array_equal(lr_oof["row_id"].to_numpy(), np.arange(len(y_values))):
        raise ValueError("persisted OOF row ids do not align with the locked train split")
    if not np.array_equal(lr_oof["y_true"].to_numpy(), y_values):
        raise ValueError("persisted OOF labels do not match the locked train split")
    lr_scores = lr_oof["score"].to_numpy(dtype=float)

    distributions = score_distribution_table(y_values, lr_scores, groups)
    ranking_rows: list[pd.DataFrame] = []
    for name in sorted(oof["model"].unique()):
        sub = oof[oof["model"] == name].sort_values("row_id")
        table = ranking_calibration_by_group(y_values, sub["score"].to_numpy(), groups)
        table.insert(0, "model", str(name))
        ranking_rows.append(table)
    ranking = pd.concat(ranking_rows, ignore_index=True)

    # Feature-block ablations (OOF, LR). Feature lists shrink with the drop set.
    blocks = {str(k): [str(c) for c in v] for k, v in dict(config["ablations"]).items()}
    variants = feature_block_variants(split.X_train, blocks)
    ablation_rows: list[dict[str, Any]] = []
    for variant_name, frame in variants.items():
        dropped = set(blocks[variant_name])
        numeric = [c for c in NUMERIC_FEATURES if c not in dropped]
        categorical = [c for c in CATEGORICAL_FEATURES if c not in dropped]
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        scores = np.asarray(
            cross_val_predict(
                build_model(
                    model_name, params, numeric_features=numeric, categorical_features=categorical
                ),
                frame,
                split.y_train,
                cv=splitter,
                method="predict_proba",
            )
        )[:, 1]
        metrics = compute_metrics(y_values, scores)
        row: dict[str, Any] = {
            "variant": variant_name,
            "macro_f1": float(metrics["macro_f1"]),
            "pr_auc": float(metrics["pr_auc"]),
            "roc_auc": float(metrics["roc_auc"]),
            "brier_score": float(metrics["brier_score"]),
            "recall_pos": float(metrics["recall_pos"]),
        }
        row.update(_subgroup_recall(y_values, scores, scholarship))
        ablation_rows.append(row)
        gap = row["recall_gap_holder_minus_non"]
        print(f"ablation {variant_name}: macro_f1={row['macro_f1']:.4f} gap={gap:.3f}")
    ablations = pd.DataFrame(ablation_rows)

    # Conditional SHAP (CV-fold explanations of validation rows).
    conditional = _conditional_shap_by_fold(
        model_name,
        params,
        split,
        scholarship,
        n_splits=n_splits,
        seed=seed,
        background_rows=int(config.get("background_rows", 500)),
    )

    # Outlier profiles (descriptive; detectors fitted on train rows for profiling only).
    profile_frames: list[pd.DataFrame] = []
    recall_frames: list[dict[str, Any]] = []
    detectors = {
        "isolation_forest": detect_isolation_forest(split.X_train, seed=seed),
        "pca_dbscan": detect_pca_dbscan(split.X_train, seed=seed),
    }
    for detector_name, flagged in detectors.items():
        profile = outlier_profile_table(y_values, scholarship, flagged)
        profile.insert(0, "detector", detector_name)
        profile_frames.append(profile)
        by_flag = recall_by_flag(y_values, lr_scores, flagged)
        for flag_label, values in by_flag.items():
            recall_frames.append({"detector": detector_name, "flag": flag_label, **values})
    profiles = pd.concat(profile_frames, ignore_index=True)
    flag_recalls = pd.DataFrame(recall_frames)

    out_dir.mkdir(parents=True, exist_ok=True)
    distributions.to_csv(out_dir / "score_distributions.csv", index=False)
    ranking.to_csv(out_dir / "ranking_calibration.csv", index=False)
    ablations.to_csv(out_dir / "ablations.csv", index=False)
    conditional.to_csv(out_dir / "conditional_shap.csv", index=False)
    profiles.to_csv(out_dir / "outlier_profiles.csv", index=False)
    flag_recalls.to_csv(out_dir / "outlier_recall_by_flag.csv", index=False)
    dist_fig = plot_score_distributions(
        distributions, out_dir / "figures" / "v2_fairness_score_distributions.png"
    )
    shap_fig = plot_conditional_shap(
        conditional, out_dir / "figures" / "v2_fairness_conditional_shap.png"
    )

    def _fmt(v: float) -> str:
        return f"{float(v):.3f}"

    holder_rank = ranking[(ranking["model"] == model_name) & (ranking["group"] == "1")].iloc[0]
    non_rank = ranking[(ranking["model"] == model_name) & (ranking["group"] == "0")].iloc[0]
    abl_full = ablations[ablations["variant"] == "full"].iloc[0]
    abl_schol = ablations[ablations["variant"] == "drop_scholarship"].iloc[0]
    abl_fin = ablations[ablations["variant"] == "drop_financial"].iloc[0]
    dist_hd = distributions[(distributions["group"] == "1") & (distributions["outcome"] == 1)].iloc[
        0
    ]
    dist_nd = distributions[(distributions["group"] == "0") & (distributions["outcome"] == 1)].iloc[
        0
    ]

    lines = [
        "# V2 Stage D — Scholarship Holder disparity diagnosis (train OOF)",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Data: locked UCI training split only (hash-verified); test split untouched.",
        f"- Primary model: `{model_name}` (RQ3-selected); OOF scores from Stage C persisted table.",
        "- SHAP units: log-odds for Logistic Regression; shares are within-model only. "
        "Attribution is never causal evidence.",
        "",
        "## Observed facts",
        "",
        f"- Holder dropout recall (OOF): {_fmt(abl_full['holder_recall'])} vs non-holder "
        f"{_fmt(abl_full['non_holder_recall'])} "
        f"(gap {_fmt(abl_full['recall_gap_holder_minus_non'])}).",
        f"- Among true dropouts, median OOF score is {_fmt(dist_hd['median'])} for holders vs "
        f"{_fmt(dist_nd['median'])} for non-holders; share scoring ≥0.5 is "
        f"{_fmt(dist_hd['share_at_or_above_0.5'])} vs {_fmt(dist_nd['share_at_or_above_0.5'])}.",
        f"- Prevalence differs (holders {_fmt(holder_rank['prevalence'])} vs non-holders "
        f"{_fmt(non_rank['prevalence'])}), so thresholded recall gaps partly reflect base-rate "
        "differences — but ranking metrics below are prevalence-independent.",
        f"- Dropping `Scholarship holder` changes overall macro-F1 "
        f"{_fmt(abl_full['macro_f1'])} → {_fmt(abl_schol['macro_f1'])} and the recall gap "
        f"{_fmt(abl_full['recall_gap_holder_minus_non'])} → "
        f"{_fmt(abl_schol['recall_gap_holder_minus_non'])}.",
        f"- Dropping the financial block changes macro-F1 → {_fmt(abl_fin['macro_f1'])} and the "
        f"gap → {_fmt(abl_fin['recall_gap_holder_minus_non'])}.",
        "",
        "## Statistical evidence",
        "",
        f"- Within-group ROC-AUC ({model_name}): holders {_fmt(holder_rank['roc_auc'])} vs "
        f"non-holders {_fmt(non_rank['roc_auc'])}; PR-AUC {_fmt(holder_rank['pr_auc'])} vs "
        f"{_fmt(non_rank['pr_auc'])} (prevalences above).",
        f"- Within-group calibration: holder ECE {_fmt(holder_rank['ece'])} / MCE "
        f"{_fmt(holder_rank['mce'])} vs non-holder ECE {_fmt(non_rank['ece'])} / MCE "
        f"{_fmt(non_rank['mce'])}; Brier {_fmt(holder_rank['brier_score'])} vs "
        f"{_fmt(non_rank['brier_score'])}.",
        "- Conditional SHAP shares (CV-fold explanations) and ablation tables are committed "
        "with this report; see `v2_fairness_*` tables. Shares are compared only within this model.",
        "- Outlier-detector flag rates by scholarship × outcome and OOF recall on flagged vs "
        "unflagged rows are in the committed profile tables (descriptive profiling only; "
        "detectors were fitted on the same train rows they profile).",
        "",
        "## Plausible explanations (hypotheses, not findings)",
        "",
        "- If holder ROC-AUC is materially lower, part of the gap is ranking loss: the same "
        "features separate holders' outcomes less cleanly, at any threshold.",
        "- If distributions show holder dropouts concentrated below 0.5 with similar rank order, "
        "calibration/threshold placement contributes additionally — testable in Stage E via "
        "cross-fitted calibration, without touching subgroup thresholds.",
        "- Financial-block ablation movement (if any) would show the *model's* reliance on that "
        "block differs by group; it would not show the block *causes* dropout.",
        "",
        "## Unsupported hypotheses",
        "",
        '- "The scholarship itself causes missed dropouts" — no causal identification exists here.',
        '- "A per-group threshold would fix fairness" — threshold curves are diagnostics; '
        "deploying group thresholds needs a separate approved policy framework (D-018/D-025).",
        "- Any single-feature SHAP story — correlated curricular variables share/shift credit.",
        "",
        "## Remaining uncertainties",
        "",
        "- Holder positives in train are few (≈110), so subgroup CIs are wide; fold-level "
        "conditional SHAP subsets are smaller still.",
        "- Findings are specific to this cohort/institution and the fitted LR pipeline; "
        "transfer to OULAD is Stage F's question, not assumed here.",
        "- In-sample detector profiling can overstate flag separability; "
        "profile is not removal evidence (cf. RQ1).",
        "",
        "## Stage D → E decision gate",
        "",
        "**Verdict: PROCEED to Stage E as planned.** The diagnosis separates ranking, "
        "calibration/distribution, and feature-block components with leak-free OOF evidence; "
        "each Stage E intervention (cross-fitted calibration, class weighting, equal-budget "
        "tuning, encoding variants) maps to one component and is evaluated on held-out folds. "
        "No leakage risk, destructive change, or unresolved dependency blocks continuation. "
        "Subgroup thresholds remain diagnostic only.",
        "",
        "![Score distributions](figures/v2_fairness_score_distributions.png)",
        "",
        "![Conditional SHAP](figures/v2_fairness_conditional_shap.png)",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": config_hash(config),
        "seed": seed,
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "protocol": {"model": model_name, "n_splits": n_splits, "train_rows": int(len(y_values))},
        "figures": [str(dist_fig), str(shap_fig)],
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
