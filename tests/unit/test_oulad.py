from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("sklearn")

from basira.data.oulad import (  # noqa: E402
    OULAD_CATEGORICAL_FEATURES,
    OULAD_NUMERIC_FEATURES,
    audit_oulad,
    group_train_test_split,
    load_oulad,
)

STUDENT_INFO = pd.DataFrame(
    {
        "code_module": ["AAA"] * 4,
        "code_presentation": ["2020J"] * 4,
        "id_student": [1, 2, 3, 4],
        "gender": ["M", "F", "M", "F"],
        "region": ["Region A", "Region B", "Region A", "Region B"],
        "highest_education": ["HE Qualification", "A Level", "HE Qualification", "A Level"],
        "imd_band": ["10-20%", "20-30%", None, "90-100%"],
        "age_band": ["0-35", "35-55", "55<=", "0-35"],
        "num_of_prev_attempts": [0, 1, 0, 0],
        "studied_credits": [60, 120, 60, 240],
        "disability": ["N", "Y", "N", "N"],
        "final_result": ["Pass", "Withdrawn", "Fail", "Distinction"],
    }
)
COURSES = pd.DataFrame(
    {"code_module": ["AAA"], "code_presentation": ["2020J"], "module_presentation_length": [100]}
)
ASSESSMENTS = pd.DataFrame(
    {
        "code_module": ["AAA", "AAA"],
        "code_presentation": ["2020J", "2020J"],
        "id_assessment": [10, 11],
        "assessment_type": ["TMA", "TMA"],
        "date": [20, 80],
        "weight": [50.0, 50.0],
    }
)
STUDENT_ASSESSMENT = pd.DataFrame(
    {
        "id_assessment": [10, 10, 10, 11, 11],
        "id_student": [1, 1, 2, 2, 3],
        "date_submitted": [15, 25, 20, 10, 70],
        "is_banked": [0, 0, 0, 0, 0],
        "score": [80.0, 60.0, 30.0, 100.0, 90.0],
    }
)
REGISTRATION = pd.DataFrame(
    {
        "code_module": ["AAA"] * 4,
        "code_presentation": ["2020J"] * 4,
        "id_student": [1, 2, 3, 4],
        "date_registration": [-10, -5, -8, -9],
        "date_unregistration": [None, None, None, None],
    }
)


def _write_dataset(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    STUDENT_INFO.to_csv(directory / "studentInfo.csv", index=False)
    COURSES.to_csv(directory / "courses.csv", index=False)
    ASSESSMENTS.to_csv(directory / "assessments.csv", index=False)
    STUDENT_ASSESSMENT.to_csv(directory / "studentAssessment.csv", index=False)
    REGISTRATION.to_csv(directory / "studentRegistration.csv", index=False)
    return directory


def test_audit_counts_and_checksums(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    audit = audit_oulad(directory)

    assert audit["rows"] == 4
    assert audit["students"] == 4
    assert audit["presentations"] == 1
    assert audit["target_counts"] == {
        "Pass": 1,
        "Withdrawn": 1,
        "Fail": 1,
        "Distinction": 1,
    }
    assert set(audit["checksums"]) == {
        "studentInfo.csv",
        "courses.csv",
        "assessments.csv",
        "studentAssessment.csv",
        "studentRegistration.csv",
    }


def test_primary_target_excludes_fail_rows(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    features, target, groups = load_oulad(directory)

    assert len(features) == 3
    assert target.tolist() == [0, 1, 0]
    assert groups.tolist() == [1, 2, 4]
    assert "final_result" not in features.columns
    assert "date_unregistration" not in features.columns
    assert "id_student" not in features.columns


def test_sensitivity_target_keeps_fail_as_negative(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    features, target, _ = load_oulad(directory, target="fail_as_negative")

    assert len(features) == 4
    assert target.tolist() == [0, 1, 0, 0]


def test_early_assessment_aggregation_respects_cutoff(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    features, _, _ = load_oulad(directory)

    student_one = features.iloc[0]
    assert student_one["early_assessments"] == 2
    assert student_one["early_mean_score"] == pytest.approx(70.0)
    assert student_one["early_min_score"] == pytest.approx(60.0)
    assert student_one["early_pass_rate"] == pytest.approx(1.0)
    # Assessment 11 is due after the 50-day cutoff: its early submission (10) and
    # post-cutoff submission (70) must both be ignored.
    student_two = features.iloc[1]
    assert student_two["early_assessments"] == 1
    assert student_two["early_mean_score"] == pytest.approx(30.0)
    # Student 4 has no early submissions: recorded as zero evidence, not NaN.
    student_four = features.iloc[2]
    assert student_four["early_assessments"] == 0
    assert student_four["early_mean_score"] == pytest.approx(0.0)
    assert student_four["early_pass_rate"] == pytest.approx(0.0)


def test_features_expose_expected_columns(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    features, _, _ = load_oulad(directory)

    assert set(features.columns) == set(OULAD_NUMERIC_FEATURES) | set(OULAD_CATEGORICAL_FEATURES)


def test_group_split_keeps_students_together(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")
    features, target, groups = load_oulad(directory, target="fail_as_negative")
    tagged = features.assign(_student=groups.to_numpy())

    first = group_train_test_split(tagged, target, groups, test_size=0.5, seed=42)
    second = group_train_test_split(tagged, target, groups, test_size=0.5, seed=42)

    assert len(first.X_train) + len(first.X_test) == len(features)
    pd.testing.assert_frame_equal(first.X_train, second.X_train)
    pd.testing.assert_series_equal(first.y_test, second.y_test)
    train_groups = set(first.X_train["_student"])
    test_groups = set(first.X_test["_student"])
    assert not train_groups & test_groups
    assert train_groups | test_groups == set(groups)


def test_unknown_target_mode_is_rejected(tmp_path: Path) -> None:
    directory = _write_dataset(tmp_path / "oulad")

    with pytest.raises(ValueError, match="target"):
        load_oulad(directory, target="three_class")
