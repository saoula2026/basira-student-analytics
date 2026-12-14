from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basira.data.validity import (
    ZERO_GRADE_BREAKDOWN_CATEGORIES,
    add_participation_ratios,
    correlation_clusters,
    duplicate_profile_summary,
    first_semester_zero_breakdown,
    macro_cohort_summary,
    macro_indicator_summary,
    nearest_neighbor_distances,
    participation_ratio_summary,
)

GRADE = "Curricular units 1st sem (grade)"
ENROLLED = "Curricular units 1st sem (enrolled)"
EVALUATIONS = "Curricular units 1st sem (evaluations)"
APPROVED = "Curricular units 1st sem (approved)"


def _zero_grade_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            GRADE: [10.0, 0.0, 0.0, 0.0, 0.0],
            ENROLLED: [5, 0, 4, 4, 3],
            EVALUATIONS: [6, 0, 0, 5, 4],
            APPROVED: [4, 0, 0, 0, 1],
            "Target": ["Graduate", "Graduate", "Dropout", "Dropout", "Enrolled"],
        }
    )


def test_zero_grade_breakdown_separates_non_participation_from_failure() -> None:
    table = first_semester_zero_breakdown(_zero_grade_frame(), _zero_grade_frame()["Target"])
    indexed = table.set_index("category")

    assert list(table["category"]) == list(ZERO_GRADE_BREAKDOWN_CATEGORIES)
    assert int(table["n"].sum()) == 5
    assert indexed.loc["positive_grade", "Graduate_n"] == 1
    assert indexed.loc["zero_no_enrollment", "Graduate_n"] == 1
    assert indexed.loc["zero_enrolled_no_evaluations", "Dropout_n"] == 1
    assert indexed.loc["zero_assessed_no_approvals", "Dropout_n"] == 1
    assert indexed.loc["zero_assessed_with_approvals", "Enrolled_n"] == 1
    assert indexed.loc["zero_enrolled_no_evaluations", "Dropout_share"] == pytest.approx(1.0)


def test_zero_grade_breakdown_rejects_missing_columns_and_length_mismatch() -> None:
    frame = _zero_grade_frame()
    with pytest.raises(ValueError, match="required columns"):
        first_semester_zero_breakdown(frame.drop(columns=[GRADE]), frame["Target"])
    with pytest.raises(ValueError, match="same length"):
        first_semester_zero_breakdown(frame, frame["Target"].iloc[:-1])


def test_participation_ratios_support_nan_and_zero_denominator() -> None:
    frame = pd.DataFrame(
        {
            ENROLLED: [4, 0, 2],
            APPROVED: [2, 0, 1],
            EVALUATIONS: [3, 0, 4],
        }
    )

    nan_ratios = add_participation_ratios(frame)
    zero_ratios = add_participation_ratios(frame, zero_denominator="zero")

    assert nan_ratios.loc[0, "pass_rate"] == pytest.approx(0.5)
    assert nan_ratios.loc[0, "eval_rate"] == pytest.approx(0.75)
    assert np.isnan(nan_ratios.loc[1, "pass_rate"])
    assert np.isnan(nan_ratios.loc[1, "eval_rate"])
    assert zero_ratios.loc[1, "pass_rate"] == 0.0
    assert zero_ratios.loc[1, "eval_rate"] == 0.0
    assert zero_ratios.loc[2, "eval_rate"] == pytest.approx(2.0)
    assert list(frame.columns) == [ENROLLED, APPROVED, EVALUATIONS]


def test_participation_ratio_summary_reports_missing_zero_handling_and_group_means() -> None:
    frame = pd.DataFrame(
        {
            ENROLLED: [4, 0, 2, 2],
            APPROVED: [2, 0, 1, 0],
            EVALUATIONS: [3, 0, 2, 1],
            GRADE: [10.0, 0.0, 5.0, 0.0],
            "Target": ["Graduate", "Graduate", "Dropout", "Dropout"],
        }
    )

    summary = participation_ratio_summary(frame, frame["Target"]).set_index("ratio")
    pass_row = summary.loc["pass_rate"]
    assert pass_row["n_defined"] == 3
    assert pass_row["n_missing"] == 1
    assert pass_row["mean"] == pytest.approx(1.0 / 3.0)
    assert pass_row["Dropout_mean"] == pytest.approx(0.25)
    assert pass_row["Graduate_mean"] == pytest.approx(0.5)
    assert -1.0 <= pass_row["pearson_grade"] <= 1.0
    assert -1.0 <= pass_row["spearman_grade"] <= 1.0

    zero_filled = participation_ratio_summary(
        frame, frame["Target"], zero_denominator="zero"
    ).set_index("ratio")
    assert zero_filled.loc["pass_rate", "n_missing"] == 0
    assert zero_filled.loc["pass_rate", "mean"] == pytest.approx(0.25)

    with pytest.raises(ValueError, match="same length"):
        participation_ratio_summary(frame, frame["Target"].iloc[:-1])


def test_participation_ratios_validate_inputs() -> None:
    frame = pd.DataFrame({ENROLLED: [4], APPROVED: [2], EVALUATIONS: [3]})

    with pytest.raises(ValueError, match="zero_denominator"):
        add_participation_ratios(frame, zero_denominator="drop")
    with pytest.raises(ValueError, match="required columns"):
        add_participation_ratios(frame.drop(columns=[APPROVED]))

    negative = frame.copy()
    negative.loc[0, APPROVED] = -1
    with pytest.raises(ValueError, match="non-negative"):
        add_participation_ratios(negative)


def test_macro_indicator_and_cohort_summaries() -> None:
    frame = pd.DataFrame(
        {
            "Unemployment rate": [10.0, 10.0, 12.0, 12.0],
            "Inflation rate": [1.0, 1.0, 2.0, 2.0],
            "GDP": [0.0, 0.0, 1.0, 1.0],
            "Course": [1, 1, 2, 2],
            "Target": ["Dropout", "Graduate", "Dropout", "Graduate"],
        }
    )

    indicators = macro_indicator_summary(
        frame, columns=("Unemployment rate", "Inflation rate", "GDP")
    )
    cohorts = macro_cohort_summary(
        frame,
        labels=frame["Target"],
        columns=("Unemployment rate", "Inflation rate", "GDP"),
    )

    assert set(indicators["indicator"]) == {"Unemployment rate", "Inflation rate", "GDP"}
    assert (indicators["n_unique"] == 2).all()
    assert len(cohorts) == 2
    assert int(cohorts["n_students"].sum()) == 4
    assert (cohorts["n_courses"] == 1).all()
    assert np.allclose(cohorts["dropout_share"], 0.5)


def test_macro_helpers_require_configured_columns() -> None:
    frame = pd.DataFrame({"GDP": [0.0, 1.0], "Target": ["Dropout", "Graduate"]})

    with pytest.raises(ValueError, match="required columns"):
        macro_indicator_summary(frame, columns=("Unemployment rate", "GDP"))
    with pytest.raises(ValueError, match="required columns"):
        macro_cohort_summary(frame, columns=("Unemployment rate", "GDP"))


def test_duplicate_profile_summary_counts_groups_and_largest_group() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2, 3], "b": [1, 1, 2, 3]})

    summary = duplicate_profile_summary(frame)

    assert summary["n_rows"] == 4
    assert summary["duplicate_rows"] == 2
    assert summary["duplicate_groups"] == 1
    assert summary["largest_group"] == 2
    assert summary["duplicate_share"] == pytest.approx(0.5)

    unique = duplicate_profile_summary(frame.drop_duplicates())
    assert unique["duplicate_rows"] == 0
    assert unique["duplicate_groups"] == 0
    assert unique["duplicate_share"] == 0.0


def test_correlation_clusters_returns_pairs_and_connected_components() -> None:
    frame = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [2.0, 4.0, 6.0, 8.0, 10.0],
            "z": [-1.0, -2.0, -3.0, -4.0, -5.0],
            "w": [0.0, 1.0, 0.0, 1.0, 0.0],
        }
    )

    pairs, clusters = correlation_clusters(frame, threshold=0.95)

    assert len(pairs) == 3
    assert set(pairs["column_a"]) | set(pairs["column_b"]) == {"x", "y", "z"}
    assert len(clusters) == 1
    cluster = clusters.iloc[0]
    assert cluster["size"] == 3
    assert cluster["members"] == "x; y; z"

    spearman_pairs, spearman_clusters = correlation_clusters(
        frame, threshold=0.95, method="spearman"
    )
    assert len(spearman_pairs) == 3
    assert len(spearman_clusters) == 1


def test_correlation_clusters_ignores_constant_columns_and_validates_options() -> None:
    frame = pd.DataFrame({"constant": [1, 1, 1], "x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})

    pairs, clusters = correlation_clusters(frame, threshold=0.9)

    assert list(pairs[["column_a", "column_b"]].iloc[0]) == ["x", "y"]
    assert len(clusters) == 1
    with pytest.raises(ValueError, match="method"):
        correlation_clusters(frame, method="kendall")
    with pytest.raises(ValueError, match="threshold"):
        correlation_clusters(frame, threshold=0.0)


def test_nearest_neighbor_distances_match_across_chunk_sizes() -> None:
    frame = pd.DataFrame({"x": [0.0, 0.0, 5.0], "y": [0.0, 0.0, 5.0]})

    small = nearest_neighbor_distances(frame, chunk_size=1)
    large = nearest_neighbor_distances(frame, chunk_size=10)

    assert np.allclose(small, large)
    assert small[0] == pytest.approx(0.0)
    assert small[1] == pytest.approx(0.0)
    assert small[2] > 0.0


def test_nearest_neighbor_distances_handles_constant_columns_and_validates() -> None:
    frame = pd.DataFrame({"constant": [0.0, 0.0, 0.0], "x": [0.0, 1.0, 3.0]})

    distances = nearest_neighbor_distances(frame)

    assert np.isfinite(distances).all()
    assert distances.min() > 0.0

    with pytest.raises(ValueError, match="at least two rows"):
        nearest_neighbor_distances(frame.iloc[:1])
    with pytest.raises(ValueError, match="finite"):
        bad = frame.copy()
        bad.loc[0, "x"] = np.nan
        nearest_neighbor_distances(bad)
