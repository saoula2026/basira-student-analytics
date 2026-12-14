"""Seaborn figures for EDA and model comparison (spec §4 T-201/T-204).

Every figure is written as a PNG at 150 dpi. Titles name the
end-of-1st-semester prediction point so figures are never read out of context.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

PREDICTION_POINT_LABEL = "end of 1st semester"
sns.set_theme(style="whitegrid", context="notebook")
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
# Canonical model colors (Part 5): every chart that encodes model identity
# must use these so colors never swap meaning between figures.
MODEL_COLORS = {
    "logistic_regression": "#1e40af",
    "random_forest": "#b45309",
    "xgboost": "#0b7a58",
}
DETECTOR_COLORS = {
    "none": "#475569",
    "isolation_forest": "#b45309",
    "pca_dbscan": "#0b7a58",
}
SHAP_SCALE_LABELS = {
    "log_odds": "log-odds units",
    "probability": "probability units",
    "margin": "tree-margin units",
}


def _clean_label(name: str) -> str:
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def _save(fig: plt.Figure, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return target


def _model_subplots(count: int, *, height: float = 4.0) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(1, count, figsize=(height * count, height), squeeze=False)
    return fig, axes.ravel()


def plot_roc_curves(y_true: np.ndarray, scores: Mapping[str, np.ndarray], path: str | Path) -> Path:
    """One ROC curve per model score vector."""
    true = np.asarray(y_true).astype(int)
    fig, axis = plt.subplots(figsize=(6, 5))
    for name, values in scores.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(true, np.asarray(values))
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=MODEL_COLORS.get(name),
            label=f"{_clean_label(name)} (AUC {auc(false_positive_rate, true_positive_rate):.3f})",
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(f"ROC curves — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_precision_recall_curves(
    y_true: np.ndarray, scores: Mapping[str, np.ndarray], path: str | Path
) -> Path:
    """One precision-recall curve per model score vector."""
    true = np.asarray(y_true).astype(int)
    fig, axis = plt.subplots(figsize=(6, 5))
    baseline = float(true.mean()) if len(true) else 0.0
    for name, values in scores.items():
        precision, recall, _ = precision_recall_curve(true, np.asarray(values))
        average_precision = average_precision_score(true, np.asarray(values))
        axis.plot(
            recall,
            precision,
            color=MODEL_COLORS.get(name),
            label=f"{_clean_label(name)} (AP {average_precision:.3f})",
        )
    axis.axhline(baseline, linestyle="--", color="grey", label=f"Chance ({baseline:.3f})")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"Precision-recall curves — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(loc="lower left", fontsize=8)
    return _save(fig, path)


def plot_confusion_matrices(
    y_true: np.ndarray, preds: Mapping[str, np.ndarray], path: str | Path
) -> Path:
    """Confusion-matrix heatmaps, one panel per model."""
    true = np.asarray(y_true).astype(int)
    fig, axes = _model_subplots(len(preds))
    for axis, (name, values) in zip(axes, preds.items(), strict=True):
        matrix = confusion_matrix(true, np.asarray(values).astype(int), labels=[0, 1])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Graduate", "Dropout"],
            yticklabels=["Graduate", "Dropout"],
            ax=axis,
        )
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(_clean_label(name))
    fig.suptitle(f"Confusion matrices — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_metric_bars(summary: pd.DataFrame, path: str | Path) -> Path:
    """Macro-F1 and PR-AUC per model with bootstrap-CI whiskers."""
    frame = summary.set_index("model")
    labels = [_clean_label(name) for name in frame.index]
    positions = np.arange(len(frame))
    width = 0.38

    fig, axis = plt.subplots(figsize=(8, 5))
    metric_style = {"macro_f1": ("Macro-F1", -width / 2), "pr_auc": ("PR-AUC", width / 2)}
    for metric, (label, offset) in metric_style.items():
        values = frame[metric].to_numpy()
        lower = np.clip(values - frame[f"{metric}_low"].to_numpy(), 0.0, None)
        upper = np.clip(frame[f"{metric}_high"].to_numpy() - values, 0.0, None)
        axis.bar(
            positions + offset,
            values,
            width,
            yerr=np.vstack([lower, upper]),
            capsize=4,
            label=label,
        )
    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Score (95% bootstrap CI)")
    axis.set_title(f"Test metrics — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(loc="lower right")
    return _save(fig, path)


def plot_cost_frontier(costs: pd.DataFrame, path: str | Path) -> Path:
    """Cost per 1,000 students for each FN:FP ratio, one line per model.

    This is the canonical cost-frontier figure (RQ3). When the table carries
    ``cost_low``/``cost_high`` bootstrap intervals they are drawn as error bars.
    """
    frame = costs.copy()
    if frame.empty:
        raise ValueError("cost frontier table is empty")
    has_ci = {"cost_low", "cost_high"}.issubset(frame.columns)
    models = list(frame["model"].drop_duplicates())
    fig, axis = plt.subplots(figsize=(7, 5))
    for model in models:
        subset = frame[frame["model"] == model].sort_values("ratio")
        color = MODEL_COLORS.get(model)
        if has_ci:
            axis.errorbar(
                subset["ratio"],
                subset["cost_per_1000"],
                yerr=[
                    subset["cost_per_1000"] - subset["cost_low"],
                    subset["cost_high"] - subset["cost_per_1000"],
                ],
                fmt="o-",
                capsize=3,
                color=color,
                label=_clean_label(model),
            )
        else:
            axis.plot(
                subset["ratio"],
                subset["cost_per_1000"],
                marker="o",
                color=color,
                label=_clean_label(model),
            )
    ratios = sorted(frame["ratio"].unique())
    axis.set_xticks(ratios, [f"{ratio:g}:1" for ratio in ratios])
    axis.set_xlabel("FN:FP cost ratio")
    axis.set_ylabel(
        "Cost per 1,000 students (FP=1, 95% CI)" if has_ci else "Cost per 1,000 students (FP=1)"
    )
    axis.set_title(f"Cost frontier — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(title="Model", fontsize=8)
    return _save(fig, path)


DETECTOR_LABELS = {
    "none": "No removal",
    "isolation_forest": "Isolation Forest",
    "pca_dbscan": "PCA + DBSCAN",
}


def plot_outlier_effect(table: pd.DataFrame, path: str | Path) -> Path:
    """CV macro-F1 and PR-AUC by outlier policy, one point per model."""
    models = list(table["model"].drop_duplicates())
    detectors = [name for name in DETECTOR_LABELS if name in set(table["detector"])]
    offsets = np.linspace(-0.18, 0.18, len(detectors)) if len(detectors) > 1 else np.zeros(1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, metric, label in (
        (axes[0], "macro_f1", "Macro-F1"),
        (axes[1], "pr_auc", "PR-AUC"),
    ):
        for offset, detector in zip(offsets, detectors, strict=True):
            subset = table[table["detector"] == detector].set_index("model").reindex(models)
            axis.errorbar(
                np.arange(len(models)) + offset,
                subset[f"{metric}_mean"],
                yerr=subset[f"{metric}_std"],
                fmt="o",
                capsize=4,
                color=DETECTOR_COLORS.get(detector),
                label=DETECTOR_LABELS[detector],
            )
        axis.set_xticks(np.arange(len(models)), [_clean_label(name) for name in models])
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel(f"{label} (CV mean ± std)")
        axis.set_title(label)
        axis.legend(title="Outlier policy", fontsize=8)
    fig.suptitle(f"Outlier removal experiment — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_transfer_heatmap(transfer: pd.DataFrame, path: str | Path) -> Path:
    """Within- vs cross-dataset macro-F1 and PR-AUC heatmaps (primary target)."""
    frame = transfer[transfer["target_mode"] == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, metric, label in (
        (axes[0], "macro_f1", "Macro-F1"),
        (axes[1], "pr_auc", "PR-AUC"),
    ):
        pivot = frame.pivot(index="source", columns="target", values=metric)
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            vmin=0.5,
            vmax=1.0,
            cmap="Blues",
            ax=axis,
        )
        axis.set_xlabel("Test dataset")
        axis.set_ylabel("Train dataset")
        axis.set_title(label)
    fig.suptitle(f"Cross-dataset transfer — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_distribution_shift(shift: pd.DataFrame, path: str | Path) -> Path:
    """Standardized mean differences between source and target features."""
    frame = shift.copy()
    frame["direction"] = np.where(
        frame["standardized_mean_diff"] >= 0, "Target higher", "Target lower"
    )
    fig, axis = plt.subplots(figsize=(7, 4))
    sns.barplot(
        data=frame,
        x="standardized_mean_diff",
        y="feature",
        hue="direction",
        dodge=False,
        ax=axis,
    )
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Standardized mean difference (target − source)")
    axis.set_ylabel("Harmonized feature")
    axis.set_title(f"Distribution shift — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(title="", fontsize=8, loc="lower right")
    return _save(fig, path)


def plot_shap_importance(table: pd.DataFrame, path: str | Path, *, top_n: int = 12) -> Path:
    """Top original-feature SHAP importances, one panel per model.

    Panel titles and axes state the SHAP scale (log-odds / probability /
    tree-margin) when the table carries a ``scale`` column, because raw
    magnitudes are not comparable across explainers.
    """
    models = list(table["model"].drop_duplicates())
    fig, axes = plt.subplots(len(models), 1, figsize=(9, 3.2 * len(models)), squeeze=False)
    for axis, model in zip(axes.ravel(), models, strict=True):
        subset = (
            table[table["model"] == model].sort_values("mean_abs_shap", ascending=True).tail(top_n)
        )
        axis.barh(
            subset["feature"],
            subset["mean_abs_shap"],
            color=MODEL_COLORS.get(model),
        )
        scale_token = str(subset["scale"].iloc[0]) if "scale" in subset.columns else ""
        scale_label = SHAP_SCALE_LABELS.get(scale_token, scale_token)
        if scale_label:
            axis.set_xlabel(f"Mean absolute SHAP ({scale_label}, summed over one-hot columns)")
            axis.set_title(f"{_clean_label(model)} — SHAP units: {scale_label}")
        else:
            axis.set_xlabel("Mean absolute SHAP (summed over one-hot columns)")
            axis.set_title(_clean_label(model))
    fig.suptitle(f"Global SHAP importance — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_shap_local(cases: pd.DataFrame, path: str | Path, *, scale: str | None = None) -> Path:
    """Signed local drivers for selected cases, one panel per case."""
    labels = list(cases["case_label"].drop_duplicates())
    fig, axes = plt.subplots(len(labels), 1, figsize=(9, 3.0 * len(labels)), squeeze=False)
    positive_color = "#b85450"
    negative_color = "#4f81bd"
    for axis, label in zip(axes.ravel(), labels, strict=True):
        subset = cases[cases["case_label"] == label].copy()
        subset["_abs"] = subset["contribution"].abs()
        subset = subset.sort_values("_abs", ascending=True)
        colors = np.where(subset["contribution"] >= 0, positive_color, negative_color)
        axis.barh(subset["feature"], subset["contribution"], color=colors)
        axis.axvline(0.0, color="black", linewidth=0.8)
        scale_label = SHAP_SCALE_LABELS.get(scale, scale) if scale else None
        axis.set_xlabel(
            f"Signed SHAP contribution to dropout score ({scale_label})"
            if scale_label
            else "Signed SHAP contribution to dropout score"
        )
        axis.set_title(label)
    fig.suptitle(f"Local SHAP drivers — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


ZERO_GRADE_CATEGORY_LABELS = {
    "positive_grade": "Grade > 0",
    "zero_no_enrollment": "0: no enrollment",
    "zero_enrolled_no_evaluations": "0: enrolled, no evaluations",
    "zero_assessed_no_approvals": "0: assessed, no approvals",
    "zero_assessed_with_approvals": "0: assessed, with approvals",
}

TARGET_DEFINITION_LABELS = {
    "primary_binary": "Primary binary\n(Dropout vs Graduate)",
    "enrolled_as_negative": "Enrolled as\nnon-dropout",
    "three_class": "Three-class\nmacro-F1",
}


def plot_zero_grade_breakdown(breakdown: pd.DataFrame, path: str | Path) -> Path:
    """Stacked outcome shares for the first-semester zero-grade categories."""
    frame = breakdown.copy()
    label_columns = [
        column
        for column in frame.columns
        if column.endswith("_n") and column not in {"n", "share_of_rows"}
    ]
    if not label_columns:
        raise ValueError("breakdown has no '<label>_n' outcome columns")

    frame["category_label"] = frame["category"].map(
        lambda value: ZERO_GRADE_CATEGORY_LABELS.get(value, str(value))
    )
    totals = frame["n"].to_numpy(dtype=float)
    left = np.zeros(len(frame))
    colors = sns.color_palette("Set2", len(label_columns))

    fig, axis = plt.subplots(figsize=(9, 4.5))
    for color, column in zip(colors, label_columns, strict=True):
        counts = frame[column].to_numpy(dtype=float)
        shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
        axis.barh(
            frame["category_label"],
            shares,
            left=left,
            color=color,
            label=column[: -len("_n")],
        )
        left += shares

    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Share of students in category")
    axis.set_ylabel("")
    axis.set_title(f"First-semester zero grades — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(title="Outcome", loc="lower right", fontsize=8)
    for index, total in enumerate(totals):
        axis.text(1.01, index, f"n={int(total)}", va="center", fontsize=8)
    return _save(fig, path)


def plot_sensitivity_summary(
    summary: pd.DataFrame, per_class: pd.DataFrame, path: str | Path
) -> Path:
    """Per-class recall and macro-F1 across target definitions and models."""
    summary_frame = summary.copy()
    per_class_frame = per_class.copy()
    for frame in (summary_frame, per_class_frame):
        if "model" not in frame.columns:
            raise ValueError("sensitivity frames must include a 'model' column")
        frame["model_label"] = frame["model"].map(_clean_label)

    summary_frame["target_label"] = summary_frame["target_definition"].map(
        lambda value: TARGET_DEFINITION_LABELS.get(value, str(value))
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    model_palette = {
        MODEL_LABELS.get(model, model): MODEL_COLORS.get(model)
        for model in summary_frame["model"].drop_duplicates()
    }
    sns.barplot(
        data=per_class_frame,
        x="label_name",
        y="recall",
        hue="model_label",
        palette=model_palette,
        ax=axes[0],
    )
    axes[0].set_xlabel("True outcome")
    axes[0].set_ylabel("Recall")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Three-class sensitivity: per-class recall")
    axes[0].legend(title="Model", fontsize=8)

    sns.barplot(
        data=summary_frame,
        x="target_label",
        y="macro_f1",
        hue="model_label",
        palette=model_palette,
        ax=axes[1],
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Target-definition sensitivity: macro-F1")
    if axes[1].legend_ is not None:
        axes[1].legend_.remove()

    fig.suptitle(f"Target sensitivity — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_fairness(table: pd.DataFrame, path: str | Path) -> Path:
    """Dropout precision/recall by subgroup attribute (suppressed groups omitted)."""
    frame = table[table["attribute"] != "overall"].dropna(subset=["precision_pos", "recall_pos"])
    attributes = list(frame["attribute"].drop_duplicates())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    width = 0.35
    for index, (axis, attribute) in enumerate(zip(axes.ravel(), attributes, strict=False)):
        subset = frame[frame["attribute"] == attribute].reset_index(drop=True)
        positions = np.arange(len(subset))
        axis.bar(
            positions - width / 2,
            subset["precision_pos"],
            width=width,
            label="Precision (dropout)",
        )
        axis.bar(
            positions + width / 2,
            subset["recall_pos"],
            width=width,
            label="Recall (dropout)",
        )
        axis.set_xticks(positions, subset["group"].astype(str))
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel("Score at threshold 0.5 (train OOF)")
        axis.set_title(str(attribute))
        if index == 0:
            axis.legend(fontsize=8)
    for axis in axes.ravel()[len(attributes) :]:
        axis.set_visible(False)
    fig.suptitle(f"Subgroup screening — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_fairness_ci(table: pd.DataFrame, path: str | Path) -> Path:
    """Recall with 95% bootstrap CIs for scholarship holders vs non-holders."""
    subset = table[
        (table["attribute"] == "Scholarship holder") & (table["metric"] == "recall_pos")
    ].copy()
    if subset.empty:
        raise ValueError("fairness CI table has no scholarship-holder recall rows")
    models = list(subset["model"].drop_duplicates())
    groups = ["0", "1"]
    labels = {"0": "Non-holder (0)", "1": "Holder (1)"}
    colors = {"0": "#1e40af", "1": "#b42318"}
    fig, axis = plt.subplots(figsize=(8, 1.6 + 0.9 * len(models)))
    offsets = {"0": -0.12, "1": 0.12}
    for group in groups:
        rows = subset[subset["group"].astype(str) == group].set_index("model")
        y_positions = [
            models.index(model) + offsets[group] for model in models if model in rows.index
        ]
        values = [float(rows.loc[model, "value"]) for model in models if model in rows.index]
        lower = [
            float(rows.loc[model, "value"] - rows.loc[model, "low"])
            for model in models
            if model in rows.index
        ]
        upper = [
            float(rows.loc[model, "high"] - rows.loc[model, "value"])
            for model in models
            if model in rows.index
        ]
        axis.errorbar(
            values,
            y_positions,
            xerr=[lower, upper],
            fmt="o",
            color=colors[group],
            label=labels[group],
            capsize=3,
        )
    axis.set_yticks(range(len(models)), [_clean_label(model) for model in models])
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Dropout recall at threshold 0.5 (95% bootstrap CI, train OOF)")
    axis.set_title("Scholarship-holder recall gap")
    axis.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_fairness_thresholds(table: pd.DataFrame, path: str | Path) -> Path:
    """Recall and flag rate across shared thresholds for scholarship groups."""
    subset = table[table["attribute"] == "Scholarship holder"].copy()
    if subset.empty:
        raise ValueError("fairness threshold table has no scholarship-holder rows")
    models = list(subset["model"].drop_duplicates())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.0), squeeze=False)
    colors = {"0": "#1e40af", "1": "#b42318"}
    for axis, model in zip(axes.ravel(), models, strict=True):
        model_rows = subset[subset["model"] == model]
        for group in ("0", "1"):
            rows = model_rows[model_rows["group"].astype(str) == group].sort_values("threshold")
            if rows.empty:
                continue
            axis.plot(
                rows["threshold"],
                rows["recall_pos"],
                marker="o",
                color=colors[group],
                label=f"Group {group} recall",
            )
            axis.plot(
                rows["threshold"],
                rows["flag_rate"],
                linestyle="--",
                color=colors[group],
                alpha=0.7,
                label=f"Group {group} flag rate",
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.05)
        axis.set_xlabel("Shared decision threshold")
        axis.set_ylabel("Rate (train OOF)")
        axis.set_title(_clean_label(model))
        axis.legend(fontsize=7)
    fig.suptitle(f"Threshold curves — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_fairness_calibration(bins: pd.DataFrame, path: str | Path) -> Path:
    """Within-group reliability curves for scholarship holders vs non-holders."""
    subset = bins[bins["attribute"] == "Scholarship holder"].copy()
    if subset.empty:
        raise ValueError("fairness calibration table has no scholarship-holder rows")
    models = list(subset["model"].drop_duplicates())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4.0), squeeze=False)
    colors = {"0": "#1e40af", "1": "#b42318"}
    for axis, model in zip(axes.ravel(), models, strict=True):
        model_rows = subset[subset["model"] == model]
        for group in ("0", "1"):
            rows = model_rows[model_rows["group"].astype(str) == group].sort_values(
                "mean_predicted"
            )
            if rows.empty:
                continue
            axis.plot(
                rows["mean_predicted"],
                rows["fraction_positive"],
                marker="o",
                color=colors[group],
                label=f"Group {group}",
            )
        axis.plot([0.0, 1.0], [0.0, 1.0], color="black", linewidth=0.8, linestyle=":")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel("Mean predicted dropout probability")
        axis.set_ylabel("Observed dropout fraction")
        axis.set_title(_clean_label(model))
        axis.legend(fontsize=8)
    fig.suptitle(f"Within-group calibration — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_paired_differences(
    table: pd.DataFrame,
    path: str | Path,
    *,
    metrics: tuple[str, ...] | None = None,
) -> Path:
    """Forest plot of paired bootstrap differences between two models."""
    if table.empty:
        raise ValueError("paired-difference table is empty")
    subset = table if metrics is None else table[table["metric"].isin(metrics)]
    if subset.empty:
        raise ValueError("paired-difference table has no requested metrics")
    metric_labels = {
        "macro_f1": "Macro-F1",
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "recall_pos": "Dropout recall",
        "balanced_accuracy": "Balanced accuracy",
        "accuracy": "Accuracy",
    }
    ordered = subset.reset_index(drop=True)
    labels = [
        f"{_clean_label(row.model_a)} vs {_clean_label(row.model_b)} · "
        f"{metric_labels.get(row.metric, row.metric)}"
        for row in ordered.itertuples(index=False)
    ]
    positions = np.arange(len(ordered))
    colors = ["#1e40af" if metric == "macro_f1" else "#0b7a58" for metric in ordered["metric"]]
    fig, axis = plt.subplots(figsize=(9.5, 0.55 * len(ordered) + 2.0))
    axis.errorbar(
        ordered["difference"],
        positions,
        xerr=[
            ordered["difference"] - ordered["low"],
            ordered["high"] - ordered["difference"],
        ],
        fmt="o",
        ecolor="#334155",
        capsize=3,
        linestyle="none",
    )
    for position, (_, row), color in zip(positions, ordered.iterrows(), colors, strict=True):
        axis.plot(float(row["difference"]), position, marker="o", color=color)
    axis.axvline(0.0, color="#b42318", linewidth=1.0, linestyle="--")
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Paired bootstrap difference (95% CI), test split")
    axis.set_title(f"Model differences — prediction point: {PREDICTION_POINT_LABEL}")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_cost_ci(table: pd.DataFrame, path: str | Path) -> Path:
    """Cost per 1,000 with 95% bootstrap intervals across FN:FP ratios."""
    subset = table[table["operating_point"] == "fixed_0.5"].copy()
    if subset.empty:
        raise ValueError("cost table has no fixed_0.5 rows")
    models = list(subset["model"].drop_duplicates())
    ratios = sorted(subset["fn_fp_ratio"].unique())
    positions = np.arange(len(ratios))
    colors = MODEL_COLORS
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else np.zeros(1)
    fig, axis = plt.subplots(figsize=(8.5, 4.6))
    for offset, model in zip(offsets, models, strict=True):
        rows = subset[subset["model"] == model].set_index("fn_fp_ratio").loc[ratios]
        axis.errorbar(
            positions + offset,
            rows["cost_per_1000"],
            yerr=[
                rows["cost_per_1000"] - rows["cost_low"],
                rows["cost_high"] - rows["cost_per_1000"],
            ],
            fmt="o-",
            capsize=3,
            color=colors.get(model, "#475569"),
            label=_clean_label(model),
        )
    axis.set_xticks(positions, [f"{ratio:g}:1" for ratio in ratios])
    axis.set_xlabel("FN:FP cost ratio")
    axis.set_ylabel("Cost per 1,000 students (threshold 0.5)")
    axis.set_title(f"Cost uncertainty — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)


def plot_calibration_curve(
    y_true: np.ndarray,
    scores: Mapping[str, np.ndarray],
    path: str | Path,
    *,
    n_bins: int = 10,
) -> Path:
    """Reliability curves (observed fraction vs mean predicted) per model."""
    true = np.asarray(y_true).astype(int)
    fig, axis = plt.subplots(figsize=(6.5, 5))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for name, values in scores.items():
        predicted = np.asarray(values, dtype=float)
        centers: list[float] = []
        observed: list[float] = []
        for lower, upper in zip(edges[:-1], edges[1:], strict=True):
            mask = (predicted >= lower) & (predicted < upper if upper < 1.0 else predicted <= upper)
            if not mask.any():
                continue
            centers.append(float(predicted[mask].mean()))
            observed.append(float(true[mask].mean()))
        axis.plot(
            centers,
            observed,
            marker="o",
            color=MODEL_COLORS.get(name),
            label=_clean_label(name),
        )
    axis.plot([0.0, 1.0], [0.0, 1.0], color="black", linewidth=0.8, linestyle=":")
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Mean predicted dropout probability")
    axis.set_ylabel("Observed dropout fraction")
    axis.set_title(f"Calibration curves — prediction point: {PREDICTION_POINT_LABEL}")
    axis.legend(fontsize=8)
    return _save(fig, path)


def plot_threshold_curves(
    y_true: np.ndarray,
    scores: Mapping[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Dropout precision and recall across shared thresholds, one panel per metric."""
    true = np.asarray(y_true).astype(int)
    thresholds = np.arange(0.05, 1.0, 0.05)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for axis, metric, title in (
        (axes[0], "precision", "Precision (dropout)"),
        (axes[1], "recall", "Recall (dropout)"),
    ):
        for name, values in scores.items():
            predicted = np.asarray(values, dtype=float)
            rates: list[float] = []
            for threshold in thresholds:
                flagged = predicted >= threshold
                if metric == "precision":
                    denom = int(flagged.sum())
                    rates.append(float(np.sum((true == 1) & flagged) / denom) if denom else np.nan)
                else:
                    denom = int(np.sum(true == 1))
                    rates.append(float(np.sum((true == 1) & flagged) / denom) if denom else np.nan)
            axis.plot(
                thresholds,
                rates,
                color=MODEL_COLORS.get(name),
                label=_clean_label(name),
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.05)
        axis.set_xlabel("Decision threshold")
        axis.set_ylabel("Rate at threshold")
        axis.set_title(title)
        axis.legend(fontsize=8)
    fig.suptitle(f"Threshold curves — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_score_distributions(table: pd.DataFrame, path: str | Path) -> Path:
    """Median OOF score by scholarship group and outcome (Stage D diagnosis)."""
    frame = table[table["attribute"] == "Scholarship holder"].copy()
    if frame.empty:
        raise ValueError("score distribution table has no scholarship-holder rows")
    frame["label"] = frame.apply(
        lambda row: (
            f"{'Holder' if str(row['group']) == '1' else 'Non-holder'} · "
            f"{'Dropout' if int(row['outcome']) == 1 else 'Graduate'}"
        ),
        axis=1,
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for axis, column, title in (
        (axes[0], "median", "Median OOF score"),
        (axes[1], "share_at_or_above_0.5", "Share scoring ≥ 0.5"),
    ):
        colors = [
            "#b42318" if "Holder ·" in label and "Non" not in label else "#1e40af"
            for label in frame["label"]
        ]
        axis.bar(frame["label"], frame[column], color=colors)
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
    fig.suptitle(f"Score distributions by subgroup — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def plot_conditional_shap(table: pd.DataFrame, path: str | Path, *, top_n: int = 10) -> Path:
    """Mean conditional SHAP shares per subset (Stage D; within-model shares only)."""
    subsets = list(table["subset"].drop_duplicates())
    fig, axes = plt.subplots(len(subsets), 1, figsize=(9, 2.8 * len(subsets)), squeeze=False)
    for axis, subset in zip(axes.ravel(), subsets, strict=True):
        rows = (
            table[table["subset"] == subset]
            .sort_values("mean_abs_shap_share", ascending=True)
            .tail(top_n)
        )
        axis.barh(rows["feature"], rows["mean_abs_shap_share"], color="#1e40af")
        axis.set_xlabel("Mean |SHAP| share within subset (log-odds units, LR model)")
        axis.set_title(str(subset))
    fig.suptitle(f"Conditional SHAP shares — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)
