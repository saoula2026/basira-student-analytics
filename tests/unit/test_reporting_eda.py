from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

from basira.features.prediction_point import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PREDICTION_POINT_FEATURES,
)
from basira.reporting.eda import eda_summary_table, generate_eda_figures  # noqa: E402
from basira.reporting.plots import (  # noqa: E402
    plot_confusion_matrices,
    plot_cost_frontier,
    plot_metric_bars,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_sensitivity_summary,
    plot_zero_grade_breakdown,
)


def _frame(rows: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for column in NUMERIC_FEATURES:
        data[column] = rng.normal(10.0, 3.0, size=rows)
    for column in CATEGORICAL_FEATURES:
        data[column] = rng.integers(1, 4, size=rows)
    target = pd.Series([0, 1] * (rows // 2), name="target")
    return pd.DataFrame(data), target


def _scores(rows: int = 60) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    target = np.array([0, 1] * (rows // 2))
    scores = {
        "logistic_regression": rng.uniform(0, 1, size=rows),
        "random_forest": rng.uniform(0, 1, size=rows),
    }
    predictions = {name: (values >= 0.5).astype(int) for name, values in scores.items()}
    return target, scores, predictions


def test_generate_eda_figures_writes_three_pngs(tmp_path: Path) -> None:
    features, target = _frame()

    paths = generate_eda_figures(features, target, tmp_path)

    assert len(paths) >= 3
    assert all(path.exists() and path.suffix == ".png" for path in paths)


def test_eda_summary_table_has_one_row_per_feature() -> None:
    features, target = _frame()

    summary = eda_summary_table(features, target)

    assert len(summary) == len(PREDICTION_POINT_FEATURES)
    assert set(summary["feature"]) == set(PREDICTION_POINT_FEATURES)
    assert {
        "kind",
        "missing_count",
        "dropout_rate_min",
        "dropout_rate_max",
    }.issubset(summary.columns)


def test_plot_roc_curves_writes_png(tmp_path: Path) -> None:
    target, scores, _ = _scores()
    path = tmp_path / "roc.png"

    plot_roc_curves(target, scores, path)

    assert path.exists()


def test_plot_precision_recall_curves_writes_png(tmp_path: Path) -> None:
    target, scores, _ = _scores()
    path = tmp_path / "pr.png"

    plot_precision_recall_curves(target, scores, path)

    assert path.exists()


def test_plot_confusion_matrices_writes_png(tmp_path: Path) -> None:
    target, _, predictions = _scores()
    path = tmp_path / "confusion.png"

    plot_confusion_matrices(target, predictions, path)

    assert path.exists()


def test_plot_metric_bars_writes_png(tmp_path: Path) -> None:
    summary = pd.DataFrame(
        {
            "model": ["logistic_regression", "random_forest"],
            "macro_f1": [0.70, 0.75],
            "macro_f1_low": [0.65, 0.70],
            "macro_f1_high": [0.75, 0.80],
            "pr_auc": [0.72, 0.78],
            "pr_auc_low": [0.66, 0.72],
            "pr_auc_high": [0.78, 0.84],
        }
    )
    path = tmp_path / "metrics.png"

    plot_metric_bars(summary, path)

    assert path.exists()


def test_plot_cost_frontier_writes_png(tmp_path: Path) -> None:
    costs = pd.DataFrame(
        {
            "model": ["logistic_regression"] * 4 + ["random_forest"] * 4,
            "ratio": [1, 3, 5, 10] * 2,
            "cost_per_1000": [10.0, 30.0, 50.0, 100.0, 12.0, 28.0, 44.0, 80.0],
        }
    )
    path = tmp_path / "costs.png"

    plot_cost_frontier(costs, path)

    assert path.exists()


def test_plot_zero_grade_breakdown_writes_png(tmp_path: Path) -> None:
    table = pd.DataFrame(
        {
            "category": [
                "positive_grade",
                "zero_no_enrollment",
                "zero_enrolled_no_evaluations",
                "zero_assessed_no_approvals",
                "zero_assessed_with_approvals",
            ],
            "n": [80, 10, 10, 10, 0],
            "Dropout_n": [20, 4, 10, 9, 0],
            "Enrolled_n": [10, 2, 0, 1, 0],
            "Graduate_n": [50, 4, 0, 0, 0],
        }
    )
    path = tmp_path / "zero_grade.png"

    plot_zero_grade_breakdown(table, path)

    assert path.exists()


def test_plot_sensitivity_summary_writes_png(tmp_path: Path) -> None:
    summary = pd.DataFrame(
        {
            "target_definition": ["primary_binary"] * 3
            + ["enrolled_as_negative"] * 3
            + ["three_class"] * 3,
            "model": ["logistic_regression", "random_forest", "xgboost"] * 3,
            "macro_f1": [0.89, 0.89, 0.89, 0.84, 0.82, 0.83, 0.68, 0.65, 0.66],
        }
    )
    per_class = pd.DataFrame(
        {
            "model": ["logistic_regression"] * 3 + ["random_forest"] * 3 + ["xgboost"] * 3,
            "label_name": ["Graduate", "Enrolled", "Dropout"] * 3,
            "recall": [0.87, 0.35, 0.80, 0.91, 0.27, 0.75, 0.90, 0.33, 0.73],
        }
    )
    path = tmp_path / "sensitivity.png"

    plot_sensitivity_summary(summary, per_class, path)

    assert path.exists()
