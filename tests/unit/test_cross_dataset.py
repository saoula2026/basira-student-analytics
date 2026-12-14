from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.data.cross_dataset import (  # noqa: E402
    HARMONIZED_FEATURES,
    distribution_shift_table,
    evaluate_transfer,
    harmonize_oulad,
    harmonize_uci,
)


def test_harmonize_uci_maps_to_comparable_scale() -> None:
    features = pd.DataFrame(
        {
            "Age at enrollment": [20, 40, 60],
            "Curricular units 1st sem (grade)": [10.0, 12.0, 0.0],
            "Curricular units 1st sem (approved)": [3, 6, 0],
            "Curricular units 1st sem (enrolled)": [6, 6, 0],
            "Educational special needs": [0, 1, 0],
        }
    )

    harmonized = harmonize_uci(features)

    assert list(harmonized.columns) == list(HARMONIZED_FEATURES)
    assert harmonized["age"].tolist() == [22.0, 45.0, 62.0]
    assert harmonized["early_score"].tolist() == [50.0, 60.0, 0.0]
    assert harmonized["early_pass_rate"].tolist() == [0.5, 1.0, 0.0]
    assert harmonized["study_load"].tolist() == [0.5, 0.5, 0.0]
    assert harmonized["support_need"].tolist() == [0, 1, 0]
    assert not harmonized.isna().any().any()


def test_harmonize_oulad_maps_to_comparable_scale() -> None:
    features = pd.DataFrame(
        {
            "age_band": ["0-35", "35-55", "55<="],
            "early_mean_score": [80.0, 40.0, 0.0],
            "early_pass_rate": [1.0, 0.0, 0.0],
            "studied_credits": [120, 60, 240],
            "disability": ["Y", "N", "N"],
        }
    )

    harmonized = harmonize_oulad(features)

    assert list(harmonized.columns) == list(HARMONIZED_FEATURES)
    assert harmonized["age"].tolist() == [22.0, 45.0, 62.0]
    assert harmonized["early_score"].tolist() == [80.0, 40.0, 0.0]
    assert harmonized["early_pass_rate"].tolist() == [1.0, 0.0, 0.0]
    assert harmonized["study_load"].tolist() == [1.0, 0.5, 2.0]
    assert harmonized["support_need"].tolist() == [1, 0, 0]
    assert not harmonized.isna().any().any()


def test_transfer_metrics_are_finite_and_deterministic() -> None:
    rng = np.random.default_rng(42)
    train = pd.DataFrame(
        rng.normal(size=(40, len(HARMONIZED_FEATURES))), columns=HARMONIZED_FEATURES
    )
    train_target = pd.Series([0, 1] * 20)
    test = pd.DataFrame(
        rng.normal(size=(20, len(HARMONIZED_FEATURES))), columns=HARMONIZED_FEATURES
    )
    test_target = pd.Series([0, 1] * 10)

    first = evaluate_transfer(train, train_target, test, test_target)
    second = evaluate_transfer(train, train_target, test, test_target)

    expected = {"macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy", "n_train", "n_test"}
    assert expected.issubset(first)
    assert first["n_train"] == 40
    assert first["n_test"] == 20
    for metric in ("macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy"):
        assert 0.0 <= float(first[metric]) <= 1.0
        assert first[metric] == second[metric]


def test_distribution_shift_table_reports_direction_and_missingness() -> None:
    source = pd.DataFrame(
        {
            "age": [19.0, 21.0, 19.0, 21.0],
            "early_score": [59.0, 61.0, 59.0, 61.0],
            "early_pass_rate": [0.4, 0.6, 0.4, 0.6],
            "study_load": [0.4, 0.6, 0.4, 0.6],
            "support_need": [0.0, 0.0, 0.0, 1.0],
        }
    )
    target = pd.DataFrame(
        {
            "age": [39.0, 41.0, 39.0, 41.0],
            "early_score": [79.0, 81.0, 79.0, 81.0],
            "early_pass_rate": [0.9, 1.0, 0.9, 1.0],
            "study_load": [0.9, 1.1, 0.9, 1.1],
            "support_need": [0.0, 1.0, 1.0, 1.0],
        }
    )

    table = distribution_shift_table(source, target)

    assert list(table["feature"]) == list(HARMONIZED_FEATURES)
    assert set(table.columns) == {
        "feature",
        "source_mean",
        "target_mean",
        "standardized_mean_diff",
        "source_missing",
        "target_missing",
    }
    assert (table["standardized_mean_diff"] > 0).all()
