"""Stage C leakage guards: cross-fitted calibration/threshold isolation (V2, D-025).

A calibrator or threshold scored on fold k must be fitted without fold k.
Flipping every label inside the held-out fold must therefore leave that
fold's calibrated scores and selected threshold unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.evaluation.fairness import (
    build_oof_frame,
    cross_fitted_platt_scores,
    cross_fitted_thresholds,
)

RNG = np.random.default_rng(7)


def _toy(n: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = RNG.uniform(0.05, 0.95, size=n)
    y = (RNG.uniform(size=n) < scores).astype(int)
    folds = np.arange(n) % 4
    return y, scores, folds


def test_oof_frame_links_row_fold_label_and_score() -> None:
    y, scores, folds = _toy(8)
    frame = build_oof_frame(
        row_ids=np.arange(100, 108),
        y_true=y,
        scores=scores,
        folds=folds,
        model="logistic_regression",
    )
    assert list(frame.columns) == ["row_id", "model", "fold", "y_true", "score"]
    by_row = frame.sort_values("row_id").reset_index(drop=True)
    assert by_row["row_id"].tolist() == list(range(100, 108))
    assert by_row["fold"].tolist() == folds.tolist()
    assert by_row["y_true"].tolist() == y.tolist()
    assert np.allclose(by_row["score"].to_numpy(), scores)


def test_oof_frame_rejects_length_mismatch_and_duplicate_rows() -> None:
    y, scores, folds = _toy(6)
    with pytest.raises(ValueError, match="same length"):
        build_oof_frame(row_ids=np.arange(5), y_true=y, scores=scores, folds=folds, model="m")
    with pytest.raises(ValueError, match="unique"):
        build_oof_frame(
            row_ids=np.array([1, 1, 2, 3, 4, 5]), y_true=y, scores=scores, folds=folds, model="m"
        )


def test_cross_fitted_platt_returns_valid_probabilities() -> None:
    pytest.importorskip("sklearn")
    y, scores, folds = _toy()
    calibrated = cross_fitted_platt_scores(y, scores, folds)
    assert calibrated.shape == scores.shape
    assert np.all((calibrated >= 0.0) & (calibrated <= 1.0))
    assert np.all(np.isfinite(calibrated))


def test_platt_for_fold_is_invariant_to_that_folds_labels() -> None:
    pytest.importorskip("sklearn")
    y, scores, folds = _toy()
    base = cross_fitted_platt_scores(y, scores, folds)
    flipped = y.copy()
    flipped[folds == 2] = 1 - flipped[folds == 2]
    rerun = cross_fitted_platt_scores(flipped, scores, folds)
    # Fold 2's calibrator never saw fold 2 labels: scores there are identical.
    assert np.allclose(rerun[folds == 2], base[folds == 2])
    # Other folds' calibrators did see fold 2, so they are allowed to move.
    assert not np.allclose(rerun[folds == 0], base[folds == 0])


def test_threshold_for_fold_is_invariant_to_that_folds_labels() -> None:
    y, scores, folds = _toy()
    row_thresholds, by_fold = cross_fitted_thresholds(y, scores, folds, fn_fp_ratio=3.0)
    flipped = y.copy()
    flipped[folds == 1] = 1 - flipped[folds == 1]
    row_thresholds2, by_fold2 = cross_fitted_thresholds(flipped, scores, folds, fn_fp_ratio=3.0)
    assert by_fold2[1] == by_fold[1]
    assert np.allclose(row_thresholds2[folds == 1], row_thresholds[folds == 1])
    assert set(by_fold) == {0, 1, 2, 3}
    assert row_thresholds.shape == scores.shape


def test_cross_fitted_helpers_reject_single_fold_and_bad_lengths() -> None:
    pytest.importorskip("sklearn")
    y, scores, folds = _toy(20)
    with pytest.raises(ValueError, match="at least two folds"):
        cross_fitted_platt_scores(y, scores, np.zeros(20, dtype=int))
    with pytest.raises(ValueError, match="same length"):
        cross_fitted_platt_scores(y, scores[:-1], folds)
    with pytest.raises(ValueError, match="at least two folds"):
        cross_fitted_thresholds(y, scores, np.ones(20, dtype=int))


def test_platt_is_deterministic() -> None:
    pytest.importorskip("sklearn")
    y, scores, folds = _toy()
    first = cross_fitted_platt_scores(y, scores, folds)
    second = cross_fitted_platt_scores(y, scores, folds)
    assert np.array_equal(first, second)


def test_oof_frame_sorts_by_model_fold_row() -> None:
    y, scores, folds = _toy(8)
    frame = build_oof_frame(row_ids=np.arange(8), y_true=y, scores=scores, folds=folds, model="m")
    assert frame["fold"].is_monotonic_increasing
    assert isinstance(frame, pd.DataFrame)
