from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.data.mapping import enrolled_as_negative_target, three_class_outcome_target
from basira.evaluation.metrics import multiclass_metrics


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [20, 21, 19, 22],
            "Target": ["Dropout", "Enrolled", "Graduate", "Enrolled"],
        }
    )


def test_three_class_target_maps_success_ambiguity_and_dropout() -> None:
    target = three_class_outcome_target(_frame())

    assert list(target) == [2, 1, 0, 1]
    assert target.name == "outcome_3class"
    assert target.dtype == "int8"
    assert target.index.tolist() == [0, 1, 2, 3]


def test_enrolled_as_negative_target_keeps_all_rows() -> None:
    target = enrolled_as_negative_target(_frame())

    assert list(target) == [1, 0, 0, 0]
    assert target.name == "dropout"
    assert target.dtype == "int8"


def test_sensitivity_targets_reject_unknown_labels_and_missing_target() -> None:
    unknown = pd.DataFrame({"Target": ["Withdrawn"]})
    with pytest.raises(ValueError, match="unknown target labels"):
        three_class_outcome_target(unknown)
    with pytest.raises(ValueError, match="unknown target labels"):
        enrolled_as_negative_target(unknown)
    with pytest.raises(ValueError, match="target column"):
        three_class_outcome_target(pd.DataFrame({"Age": [20]}))
    with pytest.raises(ValueError, match="target column"):
        enrolled_as_negative_target(pd.DataFrame({"Age": [20]}))


def test_multiclass_metrics_known_values() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2, 2, 2])

    metrics = multiclass_metrics(y_true, y_pred, labels=(0, 1, 2))

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] == pytest.approx((2.0 / 3.0 + 0.5 + 1.0) / 3.0)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0.5 + 6.0 / 7.0) / 3.0)
    per_class = {row["label"]: row for row in metrics["per_class"]}
    assert per_class[0]["support"] == 3
    assert per_class[1]["precision"] == pytest.approx(0.5)
    assert per_class[1]["recall"] == pytest.approx(0.5)
    assert per_class[2]["recall"] == pytest.approx(1.0)


def test_multiclass_metrics_perfect_predictions_and_missing_class() -> None:
    perfect = multiclass_metrics(np.array([0, 1, 2]), np.array([0, 1, 2]), labels=(0, 1, 2))
    assert perfect["accuracy"] == 1.0
    assert perfect["macro_f1"] == 1.0
    assert perfect["balanced_accuracy"] == 1.0

    partial = multiclass_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), labels=(0, 1, 2))
    per_class = {row["label"]: row for row in partial["per_class"]}
    assert per_class[2]["support"] == 0
    assert partial["balanced_accuracy"] == pytest.approx((0.5 + 1.0) / 2.0)
    assert partial["macro_f1"] == pytest.approx((2.0 / 3.0 + 4.0 / 5.0) / 2.0)

    with pytest.raises(ValueError, match="labels"):
        multiclass_metrics(np.array([0, 3]), np.array([0, 3]), labels=(0, 1, 2))
    with pytest.raises(ValueError, match="unique"):
        multiclass_metrics(np.array([0, 1]), np.array([0, 1]), labels=(0, 0))
