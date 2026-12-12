from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from tests.unit.test_oulad import _write_dataset  # noqa: E402

from basira.data.oulad import load_oulad  # noqa: E402


def test_loader_never_exposes_outcome_or_deregistration_columns(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    features, _, _ = load_oulad(directory)

    forbidden = {
        "final_result",
        "date_unregistration",
        "id_student",
        "code_module",
        "code_presentation",
    }
    assert not forbidden & set(features.columns)


def test_post_cutoff_assessment_does_not_change_features(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")
    original, _, _ = load_oulad(directory)

    assessment_path = directory / "studentAssessment.csv"
    altered = pd.read_csv(assessment_path)
    # Student 3 submits assessment 10 late (after the 50-day cutoff) with a perfect score.
    late_score = pd.DataFrame(
        {
            "id_assessment": [10],
            "id_student": [3],
            "date_submitted": [70],
            "is_banked": [0],
            "score": [100.0],
        }
    )
    pd.concat([altered, late_score], ignore_index=True).to_csv(assessment_path, index=False)
    changed, _, _ = load_oulad(directory)

    pd.testing.assert_frame_equal(original, changed)
