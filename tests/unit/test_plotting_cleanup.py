from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("seaborn")

from basira.reporting.plots import (  # noqa: E402
    MODEL_COLORS,
    plot_calibration_curve,
    plot_cost_frontier,
    plot_shap_importance,
    plot_threshold_curves,
)

ROOT = Path(__file__).resolve().parents[2]


def test_model_colors_cover_all_baselines() -> None:
    assert set(MODEL_COLORS) == {"logistic_regression", "random_forest", "xgboost"}
    assert all(color.startswith("#") and len(color) == 7 for color in MODEL_COLORS.values())
    assert len(set(MODEL_COLORS.values())) == 3


def test_cost_frontier_accepts_optional_ci_columns(tmp_path: Path) -> None:
    costs = pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "ratio": 1,
                "cost_per_1000": 100.0,
                "cost_low": 80.0,
                "cost_high": 120.0,
            },
            {
                "model": "logistic_regression",
                "ratio": 10,
                "cost_per_1000": 500.0,
                "cost_low": 400.0,
                "cost_high": 620.0,
            },
            {
                "model": "random_forest",
                "ratio": 1,
                "cost_per_1000": 110.0,
                "cost_low": 90.0,
                "cost_high": 130.0,
            },
            {
                "model": "random_forest",
                "ratio": 10,
                "cost_per_1000": 550.0,
                "cost_low": 430.0,
                "cost_high": 700.0,
            },
        ]
    )
    path = plot_cost_frontier(costs, tmp_path / "cost.png")
    assert path.exists() and path.stat().st_size > 0


def _scores() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    y_true = rng.binomial(1, 0.4, 200)
    scores = {
        "logistic_regression": np.clip(y_true * 0.5 + rng.random(200) * 0.4, 0, 1),
        "xgboost": np.clip(y_true * 0.4 + rng.random(200) * 0.5, 0, 1),
    }
    return y_true, scores


def test_calibration_and_threshold_curves_write_pngs(tmp_path: Path) -> None:
    y_true, scores = _scores()
    calibration = plot_calibration_curve(y_true, scores, tmp_path / "cal.png")
    thresholds = plot_threshold_curves(y_true, scores, tmp_path / "thr.png")
    assert calibration.exists() and thresholds.exists()


def test_shap_importance_accepts_scale_column(tmp_path: Path) -> None:
    table = pd.DataFrame(
        [
            {
                "model": "logistic_regression",
                "feature": "approved",
                "mean_abs_shap": 2.0,
                "scale": "log_odds",
            },
            {
                "model": "logistic_regression",
                "feature": "enrolled",
                "mean_abs_shap": 1.0,
                "scale": "log_odds",
            },
            {"model": "xgboost", "feature": "tuition", "mean_abs_shap": 1.5, "scale": "margin"},
            {"model": "xgboost", "feature": "approved", "mean_abs_shap": 0.5, "scale": "margin"},
        ]
    )
    path = plot_shap_importance(table, tmp_path / "shap.png")
    assert path.exists() and path.stat().st_size > 0


def test_algorithm_plots_reuse_shared_model_colors() -> None:
    text = (ROOT / "scripts" / "plot_algorithm_tables.py").read_text(encoding="utf-8")
    assert "MODEL_COLORS" in text
    assert "from basira.reporting.plots import" in text


def test_phase2_runner_has_no_duplicate_cost_frontier() -> None:
    text = (ROOT / "scripts" / "run_phase2.py").read_text(encoding="utf-8")
    assert "phase2_cost_frontier" not in text
