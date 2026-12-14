from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.evaluation.fairness import subgroup_metrics  # noqa: E402


def test_subgroup_metrics_perfect_scores() -> None:
    y_true = np.array([0, 1] * 40)
    scores = np.where(y_true == 1, 0.95, 0.05)
    groups = {"Gender": pd.Series(["f"] * 40 + ["m"] * 40)}

    table = subgroup_metrics(y_true, scores, groups, min_rows=30)

    assert list(table.columns) == [
        "attribute",
        "group",
        "n",
        "prevalence",
        "accuracy",
        "macro_f1",
        "precision_pos",
        "recall_pos",
    ]
    overall = table[table["attribute"] == "overall"].iloc[0]
    assert overall["n"] == 80
    assert overall["prevalence"] == pytest.approx(0.5)
    assert overall["macro_f1"] == pytest.approx(1.0)

    female = table[(table["attribute"] == "Gender") & (table["group"] == "f")].iloc[0]
    assert female["n"] == 40
    assert female["recall_pos"] == pytest.approx(1.0)
    assert female["precision_pos"] == pytest.approx(1.0)


def test_subgroup_metrics_suppresses_tiny_and_single_class_groups() -> None:
    y_true = np.array([0, 1] * 20 + [0, 0] + [0] * 40)
    scores = np.full(len(y_true), 0.25)
    labels = ["big"] * 40 + ["tiny"] * 2 + ["single"] * 40
    groups = {"Attribute": pd.Series(labels)}

    table = subgroup_metrics(y_true, scores, groups, min_rows=30)

    tiny = table[table["group"] == "tiny"].iloc[0]
    assert tiny["n"] == 2
    assert pd.isna(tiny["macro_f1"])

    single = table[table["group"] == "single"].iloc[0]
    assert single["n"] == 40
    assert single["prevalence"] == pytest.approx(0.0)
    assert pd.isna(single["recall_pos"])
