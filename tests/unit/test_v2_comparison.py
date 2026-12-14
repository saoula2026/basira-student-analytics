"""Stage E helpers: Platt fit/apply, strategy summary, latency/size measures."""

from __future__ import annotations

import numpy as np
import pytest

from basira.evaluation.comparison import (
    apply_platt,
    fit_platt,
    measure_latency_ms,
    serialized_size_bytes,
    summarize_strategy,
)


def _toy(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    scores = rng.uniform(0.02, 0.98, size=n)
    y = (rng.uniform(size=n) < scores**1.5).astype(int)  # miscalibrated scores
    return y, scores


def test_platt_roundtrip_valid_and_deterministic() -> None:
    pytest.importorskip("sklearn")
    y, scores = _toy()
    calibrator = fit_platt(y, scores)
    out = apply_platt(calibrator, scores)
    assert out.shape == scores.shape
    assert np.all((out >= 0.0) & (out <= 1.0))
    assert np.array_equal(out, apply_platt(calibrator, scores))


def test_platt_improves_brier_on_fit_data() -> None:
    pytest.importorskip("sklearn")
    from basira.evaluation.metrics import brier_score

    y, scores = _toy(400)
    calibrated = apply_platt(fit_platt(y, scores), scores)
    assert brier_score(y, calibrated) <= brier_score(y, scores) + 1e-9


def test_fit_platt_rejects_single_class() -> None:
    pytest.importorskip("sklearn")
    with pytest.raises(ValueError, match="both classes"):
        fit_platt(np.zeros(10, dtype=int), np.linspace(0.1, 0.9, 10))


def test_summarize_strategy_keys_and_gap() -> None:
    y, scores = _toy(120)
    scholarship = np.array([1] * 60 + [0] * 60)
    summary = summarize_strategy(y, scores, scholarship)
    for key in (
        "macro_f1",
        "pr_auc",
        "roc_auc",
        "brier_score",
        "log_loss",
        "recall_pos",
        "holder_recall",
        "non_holder_recall",
        "recall_gap",
        "ece",
        "mce",
    ):
        assert key in summary
    assert summary["recall_gap"] == pytest.approx(
        summary["holder_recall"] - summary["non_holder_recall"]
    )


def test_latency_and_size_measure_a_fitted_pipeline() -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    import pandas as pd

    from basira.models.baselines import build_model

    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        rng.normal(size=(60, 4)),
        columns=[
            "Previous qualification (grade)",
            "Admission grade",
            "Age at enrollment",
            "Curricular units 1st sem (grade)",
        ],
    )
    # Build a minimal pipeline over these numeric columns only.
    y = pd.Series(rng.integers(0, 2, size=60))
    pipeline = build_model(
        "logistic_regression",
        numeric_features=list(frame.columns),
        categorical_features=(),
    ).fit(frame, y)
    latency = measure_latency_ms(pipeline, frame.head(20), repeats=3)
    assert latency["median_ms_per_row"] > 0
    assert latency["repeats"] == 3
    assert serialized_size_bytes(pipeline) > 0
