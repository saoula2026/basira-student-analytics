"""Descriptive validity checks for UCI #697 at the prediction point.

These helpers are deliberately descriptive: they never fit a model, never
select a threshold, and never touch the locked test labels. The analysis
orchestrator applies them to audit data or to the locked training split.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

GRADE_1ST_SEM = "Curricular units 1st sem (grade)"
ENROLLED_1ST_SEM = "Curricular units 1st sem (enrolled)"
EVALUATIONS_1ST_SEM = "Curricular units 1st sem (evaluations)"
APPROVED_1ST_SEM = "Curricular units 1st sem (approved)"
MACRO_COHORT_COLUMNS: tuple[str, ...] = ("Unemployment rate", "Inflation rate", "GDP")

ZERO_GRADE_BREAKDOWN_CATEGORIES: tuple[str, ...] = (
    "positive_grade",
    "zero_no_enrollment",
    "zero_enrolled_no_evaluations",
    "zero_assessed_no_approvals",
    "zero_assessed_with_approvals",
)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"required columns missing: {missing}")


def _require_non_negative(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    for column in columns:
        if (frame[column] < 0).any():
            raise ValueError(f"column {column!r} must be non-negative")


def _numeric_frame(frame: pd.DataFrame, columns: Sequence[str] | None) -> pd.DataFrame:
    if columns is None:
        selected = frame.select_dtypes(include=[np.number])
    else:
        _require_columns(frame, columns)
        selected = frame.loc[:, list(columns)]
        non_numeric = [
            column
            for column in selected.columns
            if not pd.api.types.is_numeric_dtype(selected[column])
        ]
        if non_numeric:
            raise ValueError(f"columns must be numeric: {non_numeric}")
    return selected


def first_semester_zero_breakdown(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    grade_column: str = GRADE_1ST_SEM,
    enrolled_column: str = ENROLLED_1ST_SEM,
    evaluations_column: str = EVALUATIONS_1ST_SEM,
    approved_column: str = APPROVED_1ST_SEM,
) -> pd.DataFrame:
    """Split zero first-semester grades into participation categories by label.

    A recorded ``0`` grade is not missing data. It can mean (a) no curricular
    enrollment in the semester, (b) enrollment without evaluations, (c) assessed
    but no approvals, or (d) the defensive assessed-with-approvals case. The
    breakdown makes those meanings explicit and reports label counts/shares.
    """
    columns = (grade_column, enrolled_column, evaluations_column, approved_column)
    _require_columns(features, columns)
    _require_non_negative(features, columns)
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length")
    if labels.isna().any():
        raise ValueError("labels must not contain missing values")

    grade = features[grade_column]
    enrolled = features[enrolled_column]
    evaluations = features[evaluations_column]
    approved = features[approved_column]
    zero = grade == 0

    category = pd.Series("positive_grade", index=features.index, dtype=object)
    category.loc[zero & (enrolled == 0)] = "zero_no_enrollment"
    category.loc[zero & (enrolled > 0) & (evaluations == 0)] = "zero_enrolled_no_evaluations"
    category.loc[zero & (enrolled > 0) & (evaluations > 0) & (approved == 0)] = (
        "zero_assessed_no_approvals"
    )
    category.loc[zero & (enrolled > 0) & (evaluations > 0) & (approved > 0)] = (
        "zero_assessed_with_approvals"
    )

    label_values = sorted(labels.dropna().unique().tolist())
    total = len(features)
    rows: list[dict[str, Any]] = []
    for name in ZERO_GRADE_BREAKDOWN_CATEGORIES:
        mask = category == name
        count = int(mask.sum())
        row: dict[str, Any] = {
            "category": name,
            "n": count,
            "share_of_rows": (count / total) if total else 0.0,
        }
        for label in label_values:
            label_count = int((labels[mask] == label).sum())
            row[f"{label}_n"] = label_count
            row[f"{label}_share"] = (label_count / count) if count else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def add_participation_ratios(
    features: pd.DataFrame,
    *,
    zero_denominator: str = "nan",
    enrolled_column: str = ENROLLED_1ST_SEM,
    approved_column: str = APPROVED_1ST_SEM,
    evaluations_column: str = EVALUATIONS_1ST_SEM,
) -> pd.DataFrame:
    """Add ``pass_rate`` (approved/enrolled) and ``eval_rate`` (evaluations/enrolled).

    ``zero_denominator`` controls rows with zero enrollment: ``"nan"`` leaves the
    ratio undefined for train-only imputation, while ``"zero"`` encodes it as 0.
    No clipping is applied; values are returned exactly as computed.
    """
    if zero_denominator not in {"nan", "zero"}:
        raise ValueError("zero_denominator must be 'nan' or 'zero'")
    columns = (enrolled_column, approved_column, evaluations_column)
    _require_columns(features, columns)
    _require_non_negative(features, columns)

    result = features.copy()
    denominator = features[enrolled_column].to_numpy(dtype=float)
    fill_value = np.nan if zero_denominator == "nan" else 0.0
    for name, numerator_column in (
        ("pass_rate", approved_column),
        ("eval_rate", evaluations_column),
    ):
        numerator = features[numerator_column].to_numpy(dtype=float)
        values = np.full(len(features), fill_value, dtype=float)
        np.divide(numerator, denominator, out=values, where=denominator > 0)
        result[name] = values
    return result


def participation_ratio_summary(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    zero_denominator: str = "nan",
    grade_column: str = GRADE_1ST_SEM,
) -> pd.DataFrame:
    """Describe ``pass_rate`` and ``eval_rate`` and their link to grades/outcomes.

    Missing ratios (zero enrollment) are counted, never silently imputed. Group
    means are reported for every label present in ``labels``.
    """
    _require_columns(features, (grade_column,))
    if len(features) != len(labels):
        raise ValueError("features and labels must have the same length")
    if labels.isna().any():
        raise ValueError("labels must not contain missing values")

    ratios = add_participation_ratios(features, zero_denominator=zero_denominator)
    grade = features[grade_column].to_numpy(dtype=float)
    label_values = labels.to_numpy()
    rows: list[dict[str, Any]] = []
    for name in ("pass_rate", "eval_rate"):
        values = ratios[name].to_numpy(dtype=float)
        defined_mask = ~np.isnan(values)
        defined = values[defined_mask]
        defined_grade = grade[defined_mask]
        row: dict[str, Any] = {
            "ratio": name,
            "n_defined": int(defined.size),
            "n_missing": int(values.size - defined.size),
            "mean": float(defined.mean()) if defined.size else float("nan"),
            "std": float(defined.std(ddof=1)) if defined.size > 1 else 0.0,
            "median": float(np.median(defined)) if defined.size else float("nan"),
            "min": float(defined.min()) if defined.size else float("nan"),
            "max": float(defined.max()) if defined.size else float("nan"),
            "pearson_grade": float("nan"),
            "spearman_grade": float("nan"),
        }
        if defined.size > 1 and np.std(defined) > 0.0 and np.std(defined_grade) > 0.0:
            row["pearson_grade"] = float(np.corrcoef(defined, defined_grade)[0, 1])
            ranked_ratio = pd.Series(defined).rank().to_numpy()
            ranked_grade = pd.Series(defined_grade).rank().to_numpy()
            row["spearman_grade"] = float(np.corrcoef(ranked_ratio, ranked_grade)[0, 1])
        for label in sorted(pd.unique(label_values)):
            subset = defined[label_values[defined_mask] == label]
            row[f"{label}_mean"] = float(subset.mean()) if subset.size else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def macro_indicator_summary(
    features: pd.DataFrame, *, columns: Sequence[str] = MACRO_COHORT_COLUMNS
) -> pd.DataFrame:
    """Summarize macroeconomic indicators as cohort-level context variables."""
    _require_columns(features, columns)
    if len(features) == 0:
        raise ValueError("features must not be empty")

    rows: list[dict[str, Any]] = []
    for column in columns:
        values = features[column]
        shares = values.value_counts(normalize=True, dropna=False)
        rows.append(
            {
                "indicator": column,
                "n_unique": int(values.nunique(dropna=False)),
                "min": float(values.min()),
                "max": float(values.max()),
                "largest_value": shares.index[0],
                "largest_share": float(shares.iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def macro_cohort_summary(
    features: pd.DataFrame,
    *,
    labels: pd.Series | None = None,
    columns: Sequence[str] = MACRO_COHORT_COLUMNS,
    positive_label: str = "Dropout",
) -> pd.DataFrame:
    """Group students by macro-indicator combination and describe each cohort."""
    _require_columns(features, columns)
    if len(features) == 0:
        raise ValueError("features must not be empty")
    if labels is not None and len(features) != len(labels):
        raise ValueError("features and labels must have the same length")

    keys = list(columns)
    cohorts = (
        features.groupby(keys, dropna=False, observed=True).size().reset_index(name="n_students")
    )
    cohorts["share"] = cohorts["n_students"] / len(features)

    if "Course" in features.columns:
        courses = (
            features.groupby(keys, dropna=False, observed=True)["Course"]
            .nunique()
            .reset_index(name="n_courses")
        )
        cohorts = cohorts.merge(courses, on=keys, how="left")

    if labels is not None:
        if labels.isna().any():
            raise ValueError("labels must not contain missing values")
        if positive_label not in set(labels):
            raise ValueError(f"positive label {positive_label!r} not present in labels")
        with_labels = features.loc[:, keys].copy()
        with_labels["_label"] = labels.to_numpy()
        dropout = (
            with_labels.groupby(keys, dropna=False, observed=True)["_label"]
            .apply(lambda values: float((values == positive_label).mean()))
            .reset_index(name="dropout_share")
        )
        cohorts = cohorts.merge(dropout, on=keys, how="left")
    return cohorts


def duplicate_profile_summary(features: pd.DataFrame) -> dict[str, Any]:
    """Count exact duplicate feature profiles (no identifiers, no target)."""
    total = int(len(features))
    if total == 0:
        return {
            "n_rows": 0,
            "duplicate_rows": 0,
            "duplicate_groups": 0,
            "largest_group": 0,
            "duplicate_share": 0.0,
        }

    counts = features.value_counts(dropna=False)
    duplicated = counts[counts > 1]
    duplicate_rows = int(duplicated.sum())
    return {
        "n_rows": total,
        "duplicate_rows": duplicate_rows,
        "duplicate_groups": int(len(duplicated)),
        "largest_group": int(counts.max()),
        "duplicate_share": duplicate_rows / total,
    }


def correlation_clusters(
    features: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    threshold: float = 0.8,
    method: str = "pearson",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return high-correlation pairs and connected components among numeric columns.

    ``method="spearman"`` ranks the columns first and then applies Pearson
    correlation, avoiding a hard scipy dependency. Constant columns produce
    undefined correlations and are ignored.
    """
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")

    selected = _numeric_frame(features, columns)
    pair_columns = ["column_a", "column_b", "correlation"]
    cluster_columns = ["cluster_id", "size", "members"]
    if selected.shape[1] < 2 or len(selected) < 2:
        return pd.DataFrame(columns=pair_columns), pd.DataFrame(columns=cluster_columns)

    working = selected.rank(method="average") if method == "spearman" else selected
    correlation = working.corr(method="pearson").abs()
    names = list(selected.columns)

    pairs: list[dict[str, Any]] = []
    adjacency: dict[str, set[str]] = {name: set() for name in names}
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            value = correlation.iloc[left, right]
            if pd.isna(value) or float(value) < threshold:
                continue
            name_a, name_b = names[left], names[right]
            pairs.append({"column_a": name_a, "column_b": name_b, "correlation": float(value)})
            adjacency[name_a].add(name_b)
            adjacency[name_b].add(name_a)

    pairs_frame = pd.DataFrame(pairs, columns=pair_columns)
    if not pairs_frame.empty:
        pairs_frame = pairs_frame.sort_values(
            ["correlation", "column_a", "column_b"], ascending=[False, True, True]
        ).reset_index(drop=True)

    seen: set[str] = set()
    clusters: list[dict[str, Any]] = []
    for name in names:
        if name in seen or not adjacency[name]:
            continue
        stack = [name]
        members: list[str] = []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            members.append(node)
            stack.extend(sorted(adjacency[node] - seen))
        members.sort(key=names.index)
        clusters.append(
            {
                "cluster_id": len(clusters) + 1,
                "size": len(members),
                "members": "; ".join(members),
            }
        )
    return pairs_frame, pd.DataFrame(clusters, columns=cluster_columns)


def nearest_neighbor_distances(
    features: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    chunk_size: int = 128,
) -> np.ndarray:
    """Return each row's nearest-neighbor Euclidean distance in standardized space.

    The computation is row-wise and chunked to keep memory bounded. It is a
    descriptive redundancy check (are profiles nearly identical?), not a model
    or threshold procedure.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    selected = _numeric_frame(features, columns)
    if selected.shape[1] == 0:
        raise ValueError("at least one numeric column is required")
    if len(selected) < 2:
        raise ValueError("at least two rows are required")

    values = selected.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite numeric values")

    mean = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    standardized = (values - mean) / scale

    n_rows = len(standardized)
    distances = np.empty(n_rows, dtype=float)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        block = standardized[start:end]
        differences = block[:, None, :] - standardized[None, :, :]
        squared = np.einsum("ijk,ijk->ij", differences, differences)
        local_rows = np.arange(end - start)
        squared[local_rows, np.arange(start, end)] = np.inf
        distances[start:end] = np.sqrt(squared.min(axis=1))
    return distances
