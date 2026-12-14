"""P2.1 validity and target-sensitivity analysis for UCI #697.

Usage:
    python scripts/run_p2_validity.py --config experiments/configs/p2_validity.yaml

The primary binary split is the locked Phase 2 split (2,904 train / 726 test);
feature ablations use training CV only. The three-class and
``Enrolled``-as-non-dropout sensitivity tasks are fitted on their own training
splits and scored once on their own held-out splits. No sensitivity result
changes the primary target, features, or thresholds.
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
from basira.data.loaders import frame_hash, load_uci697_dropout, read_uci697
from basira.data.mapping import (
    THREE_CLASS_LABELS,
    enrolled_as_negative_target,
    three_class_outcome_target,
)
from basira.data.validation import validate_uci697
from basira.data.validity import (
    MACRO_COHORT_COLUMNS,
    add_participation_ratios,
    correlation_clusters,
    duplicate_profile_summary,
    first_semester_zero_breakdown,
    macro_cohort_summary,
    macro_indicator_summary,
    nearest_neighbor_distances,
    participation_ratio_summary,
)
from basira.evaluation.sensitivity import (
    evaluate_binary_sensitivity,
    evaluate_feature_variants,
    evaluate_multiclass_sensitivity,
)
from basira.features.prediction_point import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    assert_prediction_point_cutoff,
    select_prediction_point_features,
)
from basira.pipelines.splitting import SplitData, stratified_split
from basira.reporting.plots import plot_sensitivity_summary, plot_zero_grade_breakdown

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "p2_validity.yaml"
CONTINUOUS_COLUMNS: tuple[str, ...] = (
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)
CV_METRICS: tuple[str, ...] = ("macro_f1", "pr_auc", "brier_score", "log_loss")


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


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _load_phase2_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Phase 2 summary not found: {path}. Run `make phase2` first.")
    frame = pd.read_csv(path)
    required = {"model", "macro_f1", "pr_auc"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Phase 2 summary is missing columns: {sorted(missing)}")
    return frame


def _primary_split(
    features: pd.DataFrame, target: pd.Series, config: dict[str, Any]
) -> tuple[SplitData, dict[str, Any]]:
    seed = int(config["seed"])
    split = stratified_split(features, target, test_size=float(config["test_size"]), seed=seed)
    train_hash = frame_hash(split.X_train)
    test_hash = frame_hash(split.X_test)
    locked = config.get("locked_split")
    verified = False
    if locked:
        verified = train_hash == str(locked["train_hash"]) and test_hash == str(locked["test_hash"])
        if not verified:
            raise ValueError(
                "locked split hash mismatch: "
                f"train={train_hash} expected={locked['train_hash']}; "
                f"test={test_hash} expected={locked['test_hash']}"
            )
    return split, {
        "train_size": int(len(split.X_train)),
        "test_size": int(len(split.X_test)),
        "train_hash": train_hash,
        "test_hash": test_hash,
        "locked_split_verified": verified,
    }


def _model_params(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(name): dict(model.get("params", {})) for name, model in config["models"].items()}


def _feature_variants(
    X_train: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, tuple[str, ...], tuple[str, ...]]]:
    numeric = tuple(NUMERIC_FEATURES)
    categorical = tuple(CATEGORICAL_FEATURES)
    macro = tuple(column for column in MACRO_COHORT_COLUMNS if column in numeric)
    ratio_nan = add_participation_ratios(X_train, zero_denominator="nan")
    ratio_zero = add_participation_ratios(X_train, zero_denominator="zero")
    ratio_columns = ("pass_rate", "eval_rate")
    return {
        "base": (X_train, numeric, categorical),
        "base_plus_ratios": (ratio_nan, numeric + ratio_columns, categorical),
        "base_plus_ratios_zero_fill": (ratio_zero, numeric + ratio_columns, categorical),
        "base_without_macro": (
            X_train,
            tuple(column for column in numeric if column not in macro),
            categorical,
        ),
    }


def _summarise_variants(folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    for (variant, model), group in folds.groupby(["variant", "model"], sort=True):
        for metric in CV_METRICS:
            values = group[metric].to_numpy(dtype=float)
            summary_rows.append(
                {
                    "variant": variant,
                    "model": model,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "n_folds": len(values),
                }
            )
    summary = pd.DataFrame(summary_rows)

    base = folds[folds["variant"] == "base"].set_index(["model", "seed", "fold"])
    delta_rows: list[dict[str, Any]] = []
    for variant in sorted(folds["variant"].unique()):
        if variant == "base":
            continue
        current = folds[folds["variant"] == variant].set_index(["model", "seed", "fold"])
        for model in sorted(folds["model"].unique()):
            for metric in CV_METRICS:
                delta = current.loc[model, metric] - base.loc[model, metric]
                delta = delta.dropna()
                values = delta.to_numpy(dtype=float)
                direction = 1.0 if metric in {"macro_f1", "pr_auc"} else -1.0
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                half_width = 1.96 * std / np.sqrt(len(values)) if len(values) > 1 else 0.0
                delta_rows.append(
                    {
                        "variant": variant,
                        "model": model,
                        "metric": metric,
                        "delta_mean": mean,
                        "delta_std": std,
                        "delta_ci_low": mean - half_width,
                        "delta_ci_high": mean + half_width,
                        "n_folds": len(values),
                        "improved_folds": int(np.sum(values * direction > 0)),
                        "worse_folds": int(np.sum(values * direction < 0)),
                        "tied_folds": int(np.sum(values == 0)),
                    }
                )
    return summary, pd.DataFrame(delta_rows)


def _redundancy_tables(
    raw: pd.DataFrame,
    X_all: pd.DataFrame,
    X_train: pd.DataFrame,
    *,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    duplicate_all = duplicate_profile_summary(X_all)
    duplicate_raw = duplicate_profile_summary(raw.drop(columns=["Target"]))
    duplicate_train = duplicate_profile_summary(X_train)

    distances = nearest_neighbor_distances(X_train, columns=CONTINUOUS_COLUMNS)
    all_columns = tuple(NUMERIC_FEATURES) + tuple(CATEGORICAL_FEATURES)
    all_distances = nearest_neighbor_distances(X_train, columns=all_columns)
    continuous_groups = X_train.groupby(
        list(CONTINUOUS_COLUMNS), dropna=False, observed=True
    ).size()
    continuous_duplicate_groups = continuous_groups[continuous_groups > 1]
    continuous_duplicate_pairs = int(
        sum(size * (size - 1) // 2 for size in continuous_duplicate_groups)
    )
    pearson_pairs, pearson_clusters = correlation_clusters(
        X_train, columns=CONTINUOUS_COLUMNS, threshold=threshold, method="pearson"
    )
    spearman_pairs, spearman_clusters = correlation_clusters(
        X_train, columns=CONTINUOUS_COLUMNS, threshold=threshold, method="spearman"
    )
    pearson_pairs = pearson_pairs.assign(method="pearson")
    spearman_pairs = spearman_pairs.assign(method="spearman")
    pairs = pd.concat([pearson_pairs, spearman_pairs], ignore_index=True)
    pearson_clusters = pearson_clusters.assign(method="pearson")
    spearman_clusters = spearman_clusters.assign(method="spearman")
    clusters = pd.concat([pearson_clusters, spearman_clusters], ignore_index=True)

    nationality = X_all["Nacionality"]
    international = X_all["International"]
    mismatches = int((international != (nationality != 1).astype(int)).sum())
    continuous = X_train.loc[:, CONTINUOUS_COLUMNS]
    correlation = continuous.corr().abs().to_numpy(copy=True)
    np.fill_diagonal(correlation, 0.0)
    max_correlation = float(np.nanmax(correlation)) if correlation.size else 0.0

    curricular_members = ""
    for _, row in pearson_clusters.iterrows():
        if "Curricular units 1st sem (enrolled)" in str(row["members"]):
            curricular_members = str(row["members"])
            break

    rows = [
        {
            "check": "exact_duplicate_profiles_30_features_all",
            "value": duplicate_all["duplicate_rows"],
            "detail": (
                f"{duplicate_all['duplicate_groups']} groups, "
                f"largest {duplicate_all['largest_group']}"
            ),
        },
        {
            "check": "exact_duplicate_profiles_36_raw_columns_all",
            "value": duplicate_raw["duplicate_rows"],
            "detail": (
                f"{duplicate_raw['duplicate_groups']} groups, "
                f"largest {duplicate_raw['largest_group']}"
            ),
        },
        {
            "check": "exact_duplicate_profiles_30_features_train",
            "value": duplicate_train["duplicate_rows"],
            "detail": f"{duplicate_train['duplicate_groups']} groups",
        },
        {
            "check": "continuous_profile_duplicate_pairs_train",
            "value": continuous_duplicate_pairs,
            "detail": "share 12 continuous/count features; categorical fields may differ",
        },
        {
            "check": "near_duplicate_pairs_train_continuous_lt_0.01",
            "value": int(np.sum(distances < 0.01) // 2),
            "detail": "standardized Euclidean distance on continuous/count features",
        },
        {
            "check": "near_duplicate_pairs_train_all_30_lt_0.01",
            "value": int(np.sum(all_distances < 0.01) // 2),
            "detail": "standardized Euclidean distance on all 30 coded features",
        },
        {
            "check": "nearest_neighbor_distance_min_train_continuous",
            "value": float(distances.min()),
            "detail": "standardized Euclidean distance, 12 continuous/count features",
        },
        {
            "check": "nearest_neighbor_distance_median_train_continuous",
            "value": float(np.median(distances)),
            "detail": "standardized Euclidean distance, 12 continuous/count features",
        },
        {
            "check": "nearest_neighbor_distance_p99_train_continuous",
            "value": float(np.percentile(distances, 99)),
            "detail": "standardized Euclidean distance, 12 continuous/count features",
        },
        {
            "check": "nearest_neighbor_distance_min_train_all_30",
            "value": float(all_distances.min()),
            "detail": "standardized Euclidean distance, all 30 coded features",
        },
        {
            "check": "nationality_international_mismatches",
            "value": mismatches,
            "detail": "International equals the complement of Nacionality == 1 in every row",
        },
        {
            "check": "max_abs_correlation_continuous_train",
            "value": max_correlation,
            "detail": "Pearson, continuous/count features only",
        },
        {
            "check": "curricular_correlation_cluster",
            "value": curricular_members,
            "detail": f"Pearson absolute correlation >= {threshold}",
        },
        {
            "check": "correlation_pairs_pearson",
            "value": int(len(pearson_pairs)),
            "detail": f"threshold {threshold}",
        },
        {
            "check": "correlation_pairs_spearman",
            "value": int(len(spearman_pairs)),
            "detail": f"threshold {threshold}",
        },
    ]
    summary = pd.DataFrame(rows)
    details = {
        "duplicates_30_features_all": duplicate_all,
        "duplicates_raw_all": duplicate_raw,
        "duplicates_train": duplicate_train,
        "nearest_neighbor_distance_min": float(distances.min()),
        "nearest_neighbor_distance_median": float(np.median(distances)),
        "nearest_neighbor_distance_p99": float(np.percentile(distances, 99)),
        "nearest_neighbor_distance_min_all_30": float(all_distances.min()),
        "near_duplicate_pairs": int(np.sum(distances < 0.01) // 2),
        "near_duplicate_pairs_all_30": int(np.sum(all_distances < 0.01) // 2),
        "continuous_profile_duplicate_pairs": continuous_duplicate_pairs,
        "nationality_international_mismatches": mismatches,
        "max_abs_correlation_continuous": max_correlation,
        "curricular_correlation_cluster": curricular_members,
        "n_correlation_pairs_pearson": int(len(pearson_pairs)),
        "n_correlation_pairs_spearman": int(len(spearman_pairs)),
    }
    return summary, pairs, clusters, details


def _sensitivity_tables(
    raw: pd.DataFrame, X_all: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seed = int(config["seed"])
    test_size = float(config["test_size"])
    model_params = _model_params(config)

    three_target = three_class_outcome_target(raw)
    three_split = stratified_split(X_all, three_target, test_size=test_size, seed=seed)
    three_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    for name, params in model_params.items():
        result = evaluate_multiclass_sensitivity(
            three_split.X_train,
            three_split.y_train,
            three_split.X_test,
            three_split.y_test,
            model_name=name,
            labels=(0, 1, 2),
            params=params,
        )
        three_rows.append(
            {
                "model": name,
                "n_train": int(len(three_split.X_train)),
                "n_test": int(len(three_split.X_test)),
                **result["metrics"],
            }
        )
        for row in result["per_class"]:
            label = int(row["label"])
            per_class_rows.append(
                {
                    "model": name,
                    "label": label,
                    "label_name": THREE_CLASS_LABELS[label],
                    **{key: value for key, value in row.items() if key != "label"},
                }
            )
        matrix = np.asarray(result["confusion"], dtype=int)
        for index, label in enumerate(result["labels"]):
            row = {
                "model": name,
                "true_label": int(label),
                "true_label_name": THREE_CLASS_LABELS[int(label)],
            }
            row.update(
                {
                    f"predicted_{label_name}": int(matrix[index, column])
                    for column, label_name in enumerate(THREE_CLASS_LABELS)
                }
            )
            confusion_rows.append(row)

    binary_target = enrolled_as_negative_target(raw)
    binary_split = stratified_split(X_all, binary_target, test_size=test_size, seed=seed)
    binary_rows: list[dict[str, Any]] = []
    for name, params in model_params.items():
        result = evaluate_binary_sensitivity(
            binary_split.X_train,
            binary_split.y_train,
            binary_split.X_test,
            binary_split.y_test,
            model_name=name,
            params=params,
        )
        binary_rows.append(
            {
                "model": name,
                "target_definition": "enrolled_as_negative",
                "n_train": int(len(binary_split.X_train)),
                "n_test": int(len(binary_split.X_test)),
                "positive_prevalence": float(binary_split.y_test.mean()),
                **{key: value for key, value in result.items() if key != "model"},
            }
        )
    return (
        pd.DataFrame(binary_rows),
        pd.DataFrame(three_rows),
        pd.DataFrame(per_class_rows),
        pd.DataFrame(confusion_rows),
    )


def run(config: dict[str, Any], data_path: Path, out_dir: Path) -> dict[str, Any]:
    """Run the validity audit and sensitivity analyses, then write artifacts."""
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)

    raw = validate_uci697(read_uci697(data_path))
    features, target = load_uci697_dropout(data_path, apply_cutoff=True)
    assert_prediction_point_cutoff(features.columns)
    split, split_info = _primary_split(features, target, config)
    X_all = select_prediction_point_features(raw)
    labels_all = raw["Target"]

    zero_grade = first_semester_zero_breakdown(X_all, labels_all)
    ratio_summary = participation_ratio_summary(X_all, labels_all)
    macro_indicators = macro_indicator_summary(X_all)
    macro_cohorts = macro_cohort_summary(X_all, labels=labels_all).sort_values(
        "n_students", ascending=False
    )
    macro_cohorts = macro_cohorts.reset_index(drop=True)

    threshold = float(config.get("correlation_threshold", 0.70))
    redundancy, correlation_pairs, correlation_cluster_table, redundancy_details = (
        _redundancy_tables(raw, X_all, split.X_train, threshold=threshold)
    )

    variants = _feature_variants(split.X_train)
    cv_config = config["cv"]
    folds = evaluate_feature_variants(
        variants,
        split.y_train,
        model_params=_model_params(config),
        seeds=tuple(int(value) for value in cv_config["seeds"]),
        n_splits=int(cv_config["n_splits"]),
    )
    variant_summary, variant_deltas = _summarise_variants(folds)

    binary_sensitivity, three_class, three_class_per_class, three_class_confusion = (
        _sensitivity_tables(raw, X_all, config)
    )

    summary_path = config.get("phase2_summary")
    if summary_path:
        phase2_summary = _load_phase2_summary(_resolve(summary_path))
        primary_rows = phase2_summary.loc[:, ["model", "macro_f1", "pr_auc"]].copy()
        primary_rows["target_definition"] = "primary_binary"
    else:
        primary_rows = pd.DataFrame(columns=["model", "macro_f1", "pr_auc", "target_definition"])
    enrolled_rows = binary_sensitivity.loc[:, ["model", "macro_f1", "pr_auc"]].copy()
    enrolled_rows["target_definition"] = "enrolled_as_negative"
    three_rows = three_class.loc[:, ["model", "macro_f1"]].copy()
    three_rows["pr_auc"] = np.nan
    three_rows["target_definition"] = "three_class"
    target_summary = pd.concat([primary_rows, enrolled_rows, three_rows], ignore_index=True).loc[
        :, ["target_definition", "model", "macro_f1", "pr_auc"]
    ]

    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    table_paths = {
        "zero_grade_breakdown": tables_dir / "zero_grade_breakdown.csv",
        "participation_ratios": tables_dir / "participation_ratios.csv",
        "macro_indicators": tables_dir / "macro_indicators.csv",
        "macro_cohorts": tables_dir / "macro_cohorts.csv",
        "feature_variants_cv": tables_dir / "feature_variants_cv.csv",
        "feature_variant_summary": tables_dir / "feature_variant_summary.csv",
        "feature_variant_deltas": tables_dir / "feature_variant_deltas.csv",
        "correlation_pairs": tables_dir / "correlation_pairs.csv",
        "correlation_clusters": tables_dir / "correlation_clusters.csv",
        "redundancy_summary": tables_dir / "redundancy_summary.csv",
        "sensitivity_binary": tables_dir / "sensitivity_binary.csv",
        "sensitivity_3class": tables_dir / "sensitivity_3class.csv",
        "sensitivity_3class_per_class": tables_dir / "sensitivity_3class_per_class.csv",
        "sensitivity_3class_confusion": tables_dir / "sensitivity_3class_confusion.csv",
        "sensitivity_target_summary": tables_dir / "sensitivity_target_summary.csv",
    }
    zero_grade.to_csv(table_paths["zero_grade_breakdown"], index=False)
    ratio_summary.to_csv(table_paths["participation_ratios"], index=False)
    macro_indicators.to_csv(table_paths["macro_indicators"], index=False)
    macro_cohorts.to_csv(table_paths["macro_cohorts"], index=False)
    folds.to_csv(table_paths["feature_variants_cv"], index=False)
    variant_summary.to_csv(table_paths["feature_variant_summary"], index=False)
    variant_deltas.to_csv(table_paths["feature_variant_deltas"], index=False)
    correlation_pairs.to_csv(table_paths["correlation_pairs"], index=False)
    correlation_cluster_table.to_csv(table_paths["correlation_clusters"], index=False)
    redundancy.to_csv(table_paths["redundancy_summary"], index=False)
    binary_sensitivity.to_csv(table_paths["sensitivity_binary"], index=False)
    three_class.to_csv(table_paths["sensitivity_3class"], index=False)
    three_class_per_class.to_csv(table_paths["sensitivity_3class_per_class"], index=False)
    three_class_confusion.to_csv(table_paths["sensitivity_3class_confusion"], index=False)
    target_summary.to_csv(table_paths["sensitivity_target_summary"], index=False)

    figure_paths = [
        plot_zero_grade_breakdown(zero_grade, figures_dir / "p2_zero_grade_breakdown.png"),
        plot_sensitivity_summary(
            target_summary, three_class_per_class, figures_dir / "p2_sensitivity_targets.png"
        ),
    ]

    cohort_sizes = macro_cohorts["n_students"]
    cohort_dropout = macro_cohorts["dropout_share"]
    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": _config_hash(config),
        "seed": seed,
        "config": config,
        "data": {
            "path": str(data_path),
            "rows": int(len(raw)),
            "target_counts": {
                str(label): int(count) for label, count in raw["Target"].value_counts().items()
            },
            "modeling_rows": int(len(features)),
            "modeling_target_counts": {
                str(int(label)): int(count) for label, count in target.value_counts().items()
            },
        },
        "split": {
            "test_fraction": float(config["test_size"]),
            **split_info,
        },
        "validity": {
            "zero_grade_breakdown": zero_grade.to_dict(orient="records"),
            "participation_ratios": ratio_summary.to_dict(orient="records"),
            "macro_cohorts": {
                "n_cohorts": int(len(macro_cohorts)),
                "min_size": int(cohort_sizes.min()),
                "max_size": int(cohort_sizes.max()),
                "largest_share": float(cohort_sizes.max() / len(raw)),
                "dropout_share_min": float(cohort_dropout.min()),
                "dropout_share_max": float(cohort_dropout.max()),
            },
            "redundancy": redundancy_details,
        },
        "feature_variants": {
            "n_folds_per_variant_model": int(
                len(folds) / max(len(variants) * len(config["models"]), 1)
            ),
            "summary": variant_summary.to_dict(orient="records"),
            "deltas": variant_deltas.to_dict(orient="records"),
        },
        "sensitivity": {
            "three_class": three_class.to_dict(orient="records"),
            "three_class_per_class": three_class_per_class.to_dict(orient="records"),
            "three_class_confusion": three_class_confusion.to_dict(orient="records"),
            "enrolled_as_negative": binary_sensitivity.to_dict(orient="records"),
            "primary_reference": primary_rows.to_dict(orient="records"),
        },
        "tables": [str(path) for path in table_paths.values()],
        "figures": [str(path) for path in figure_paths],
    }
    (out_dir / "results.json").write_text(
        json.dumps(_jsonable(results), indent=2), encoding="utf-8"
    )

    print(
        f"validity: {len(raw)} audit rows, {split_info['train_size']} train / "
        f"{split_info['test_size']} test, locked={split_info['locked_split_verified']}"
    )
    print(
        f"macro cohorts: {len(macro_cohorts)} "
        f"({cohort_sizes.min()}–{cohort_sizes.max()} students each)"
    )
    for row in binary_sensitivity.itertuples():
        print(
            f"enrolled-as-negative {row.model}: macro_f1={row.macro_f1:.3f} "
            f"pr_auc={row.pr_auc:.3f} recall={row.recall_pos:.3f}"
        )
    for row in three_class.itertuples():
        print(
            f"three-class {row.model}: macro_f1={row.macro_f1:.3f} "
            f"balanced_accuracy={row.balanced_accuracy:.3f}"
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
    print(f"wrote {out_dir} ({len(results['tables'])} tables, {len(results['figures'])} figures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
