"""EDA figures and summary table at the end-of-1st-semester prediction point.

The summary conditions dropout rates on a simple two-group split per feature:
numeric features are split at their median, categorical features are grouped by
value (groups smaller than ``MIN_GROUP_SIZE`` are ignored). This is a
descriptive view, not evidence of a causal effect.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from basira.features.prediction_point import (  # noqa: E402
    NUMERIC_FEATURES,
    PREDICTION_POINT_FEATURES,
)
from basira.reporting.plots import PREDICTION_POINT_LABEL, _save  # noqa: E402

TARGET_LABELS = {0: "Graduate", 1: "Dropout"}
DROPOUT_RATE_FEATURES: tuple[str, ...] = (
    "Course",
    "Application mode",
    "Gender",
    "Scholarship holder",
    "Debtor",
    "Tuition fees up to date",
    "Marital status",
)
MIN_GROUP_SIZE = 10


def _target_frame(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    frame = features.loc[:, list(PREDICTION_POINT_FEATURES)].copy()
    frame["__target__"] = np.asarray(target).astype(int)
    return frame


def _plot_target_distribution(frame: pd.DataFrame, path: Path) -> Path:
    counts = frame["__target__"].value_counts().sort_index()
    shares = counts / counts.sum()
    labels = [TARGET_LABELS.get(int(index), str(index)) for index in counts.index]

    fig, axis = plt.subplots(figsize=(5, 4))
    bars = axis.bar(labels, counts.to_numpy(), color=["#4c72b0", "#c44e52"])
    for bar, share in zip(bars, shares, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())} ({share:.1%})",
            ha="center",
            va="bottom",
        )
    axis.set_ylabel("Students")
    axis.set_title(f"Target distribution — prediction point: {PREDICTION_POINT_LABEL}")
    return _save(fig, path)


def _plot_numeric_by_target(frame: pd.DataFrame, path: Path) -> Path:
    columns = len(NUMERIC_FEATURES)
    n_cols = 4
    n_rows = int(np.ceil(columns / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 2.6 * n_rows))
    for axis, column in zip(axes.ravel(), NUMERIC_FEATURES, strict=False):
        sns.histplot(
            data=frame,
            x=column,
            hue="__target__",
            bins=20,
            element="step",
            common_norm=False,
            stat="density",
            ax=axis,
        )
        axis.set_title(column, fontsize=8)
        axis.set_xlabel("")
        axis.set_ylabel("Density")
    for axis in axes.ravel()[columns:]:
        axis.set_visible(False)
    fig.suptitle(f"Numeric features by target — prediction point: {PREDICTION_POINT_LABEL}")
    fig.tight_layout()
    return _save(fig, path)


def _plot_categorical_dropout_rates(frame: pd.DataFrame, path: Path) -> Path:
    columns = len(DROPOUT_RATE_FEATURES)
    n_cols = 3
    n_rows = int(np.ceil(columns / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.0 * n_rows))
    for axis, column in zip(axes.ravel(), DROPOUT_RATE_FEATURES, strict=False):
        grouped = (
            frame.groupby(column, dropna=False)["__target__"].agg(["mean", "size"]).reset_index()
        )
        sns.barplot(data=grouped, x=column, y="mean", ax=axis, color="#4c72b0")
        for patch, size in zip(axis.patches, grouped["size"], strict=True):
            axis.text(
                patch.get_x() + patch.get_width() / 2,
                patch.get_height(),
                f"n={int(size)}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        axis.set_title(column, fontsize=9)
        axis.set_xlabel("")
        axis.set_ylabel("Dropout rate")
        axis.set_ylim(0.0, 1.0)
        axis.tick_params(axis="x", labelsize=7)
        if len(grouped) > 5:
            axis.tick_params(axis="x", rotation=45)
    for axis in axes.ravel()[columns:]:
        axis.set_visible(False)
    fig.suptitle(
        "Dropout rate by category — prediction point: "
        f"{PREDICTION_POINT_LABEL} (target: Dropout vs Graduate)"
    )
    fig.tight_layout()
    return _save(fig, path)


def generate_eda_figures(
    features: pd.DataFrame, target: pd.Series, figures_dir: str | Path
) -> list[Path]:
    """Write target/numeric/categorical EDA figures and return their paths."""
    directory = Path(figures_dir)
    directory.mkdir(parents=True, exist_ok=True)
    frame = _target_frame(features, target)
    return [
        _plot_target_distribution(frame, directory / "eda_target_distribution.png"),
        _plot_numeric_by_target(frame, directory / "eda_numeric_by_target.png"),
        _plot_categorical_dropout_rates(frame, directory / "eda_categorical_dropout.png"),
    ]


def _dropout_rate_range(frame: pd.DataFrame, column: str) -> tuple[float, float]:
    if column in NUMERIC_FEATURES:
        median = frame[column].median()
        below = frame.loc[frame[column] <= median, "__target__"]
        above = frame.loc[frame[column] > median, "__target__"]
        rates = [values.mean() for values in (below, above) if len(values) > 0]
    else:
        grouped = frame.groupby(column, dropna=False)["__target__"].agg(["mean", "size"])
        rates = grouped.loc[grouped["size"] >= MIN_GROUP_SIZE, "mean"].tolist()
    if not rates:
        return float("nan"), float("nan")
    return float(np.min(rates)), float(np.max(rates))


def eda_summary_table(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Per-feature descriptive summary used by the EDA report.

    ``dropout_rate_min``/``dropout_rate_max`` come from the two-group split
    described in the module docstring. Numeric means are NaN for categorical
    features and vice versa.
    """
    frame = _target_frame(features, target)
    dropout_rows = frame["__target__"] == 1
    graduate_rows = frame["__target__"] == 0
    records: list[dict[str, object]] = []
    for column in PREDICTION_POINT_FEATURES:
        series = frame[column]
        is_numeric = column in NUMERIC_FEATURES
        rate_min, rate_max = _dropout_rate_range(frame, column)
        records.append(
            {
                "feature": column,
                "kind": "numeric" if is_numeric else "categorical",
                "missing_count": int(series.isna().sum()),
                "n_unique": int(series.nunique(dropna=False)),
                "mean": float(series.mean()) if is_numeric else float("nan"),
                "std": float(series.std()) if is_numeric else float("nan"),
                "dropout_mean": (
                    float(series[dropout_rows].mean()) if is_numeric else float("nan")
                ),
                "graduate_mean": (
                    float(series[graduate_rows].mean()) if is_numeric else float("nan")
                ),
                "dropout_rate_min": rate_min,
                "dropout_rate_max": rate_max,
                "dropout_rate_gap": rate_max - rate_min,
            }
        )
    return pd.DataFrame.from_records(records)
