"""OULAD loader with a strict pre-cutoff feature set (RQ2, D-004/D-016).

The Open University Learning Analytics Dataset is used for cross-dataset
evaluation only; Basira does not merge it with UCI #697.

Prediction point: ``cutoff_fraction`` (default 50%) of each module
presentation's length. Only assessments whose due date *and* submission date
fall on or before the cutoff are aggregated. ``date_unregistration`` and
``final_result`` never enter the feature frame.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from basira.config import SEED
from basira.pipelines.splitting import SplitData

OULAD_NUMERIC_FEATURES: tuple[str, ...] = (
    "num_of_prev_attempts",
    "studied_credits",
    "early_assessments",
    "early_mean_score",
    "early_min_score",
    "early_pass_rate",
    "early_on_time_share",
)
OULAD_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
)
OULAD_FEATURES: tuple[str, ...] = OULAD_NUMERIC_FEATURES + OULAD_CATEGORICAL_FEATURES

_REQUIRED_FILES: tuple[str, ...] = (
    "studentInfo.csv",
    "courses.csv",
    "assessments.csv",
    "studentAssessment.csv",
    "studentRegistration.csv",
)
_TARGET_MAP: dict[str, int] = {
    "Withdrawn": 1,
    "Pass": 0,
    "Distinction": 0,
    "Fail": 0,  # only used by the fail_as_negative sensitivity mode
}
_EARLY_COLUMNS = (
    "early_assessments",
    "early_mean_score",
    "early_min_score",
    "early_pass_rate",
    "early_on_time_share",
)


def _read(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"missing OULAD file: {path}")
    return pd.read_csv(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_oulad(data_dir: str | Path) -> dict[str, Any]:
    """Return row/student/presentation counts, target counts, and checksums."""
    directory = Path(data_dir)
    info = _read(directory, "studentInfo.csv")
    courses = _read(directory, "courses.csv")
    assessments = _read(directory, "assessments.csv")

    required = {
        "code_module",
        "code_presentation",
        "id_student",
        "final_result",
        "age_band",
        "disability",
    }
    missing = required - set(info.columns)
    if missing:
        raise ValueError(f"studentInfo.csv is missing columns: {sorted(missing)}")
    if not {"code_module", "code_presentation", "module_presentation_length"} <= set(
        courses.columns
    ):
        raise ValueError("courses.csv is missing code/presentation/length columns")
    if not {"id_assessment", "date"} <= set(assessments.columns):
        raise ValueError("assessments.csv is missing id_assessment/date columns")

    merged = info.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    if merged["module_presentation_length"].isna().any():
        raise ValueError("studentInfo rows without a matching course length")

    return {
        "data_dir": str(directory),
        "rows": int(len(info)),
        "students": int(info["id_student"].nunique()),
        "presentations": int(info.groupby(["code_module", "code_presentation"]).ngroups),
        "target_counts": {
            str(label): int(count) for label, count in info["final_result"].value_counts().items()
        },
        "missing_share": {
            str(column): float(info[column].isna().mean()) for column in info.columns
        },
        "checksums": {name: _sha256(directory / name) for name in _REQUIRED_FILES},
    }


def _early_assessment_features(data_dir: Path, cutoff_fraction: float) -> pd.DataFrame:
    courses = _read(data_dir, "courses.csv")
    assessments = _read(data_dir, "assessments.csv")
    submissions = _read(data_dir, "studentAssessment.csv")

    required = {"id_assessment", "id_student", "date_submitted", "score"}
    if not required <= set(submissions.columns):
        raise ValueError(f"studentAssessment.csv is missing columns {sorted(required)}")

    merged = submissions.merge(
        assessments[["id_assessment", "code_module", "code_presentation", "date"]],
        on="id_assessment",
        how="left",
        validate="many_to_one",
    )
    merged = merged.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    merged["cutoff_day"] = merged["module_presentation_length"] * cutoff_fraction
    # Conservative cutoff: both the due date and the submission must be observable.
    merged = merged[
        (merged["date"] <= merged["cutoff_day"])
        & (merged["date_submitted"] <= merged["cutoff_day"])
    ].copy()
    merged["on_time"] = merged["date_submitted"] <= merged["date"]

    grouped = merged.groupby(
        ["code_module", "code_presentation", "id_student"], as_index=False
    ).agg(
        early_assessments=("score", "count"),
        early_mean_score=("score", "mean"),
        early_min_score=("score", "min"),
        early_pass_rate=(
            "score",
            lambda scores: float((scores.dropna() >= 40.0).mean()) if scores.notna().any() else 0.0,
        ),
        early_on_time_share=("on_time", "mean"),
    )
    return grouped


def load_oulad(
    data_dir: str | Path,
    *,
    cutoff_fraction: float = 0.5,
    target: str = "primary",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load OULAD features, binary target, and student groups at the cutoff.

    ``target="primary"`` maps ``Withdrawn`` to 1 and ``Pass``/``Distinction`` to
    0, excluding ``Fail`` (an ambiguous completed attempt) just as UCI
    ``Enrolled`` is excluded. ``target="fail_as_negative"`` is the disclosed
    sensitivity run that counts ``Fail`` as non-dropout.

    Students without early submissions get zero assessment evidence, matching
    UCI students enrolled in zero first-semester units. ``date_registration``
    is excluded because late registrations can fall after the cutoff.
    """
    if target not in {"primary", "fail_as_negative"}:
        raise ValueError(f"unknown target {target!r}; expected 'primary' or 'fail_as_negative'")
    if not 0.0 < cutoff_fraction < 1.0:
        raise ValueError("cutoff_fraction must be between 0 and 1")

    directory = Path(data_dir)
    info = _read(directory, "studentInfo.csv")
    courses = _read(directory, "courses.csv")
    info = info.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left",
        validate="many_to_one",
    )
    if info["module_presentation_length"].isna().any():
        raise ValueError("studentInfo rows without a matching course length")

    known_labels = set(_TARGET_MAP)
    unknown = set(info["final_result"].unique()) - known_labels
    if unknown:
        raise ValueError(f"unknown OULAD final_result labels: {sorted(unknown)}")

    mapping = dict(_TARGET_MAP)
    if target == "primary":
        mapping.pop("Fail")
    info["target"] = info["final_result"].map(mapping)
    info = info[info["target"].notna()].copy()
    info["target"] = info["target"].astype(int)

    early = _early_assessment_features(directory, cutoff_fraction)
    features = info.merge(
        early,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
        validate="one_to_one",
    )
    if "early_assessments" not in features:
        features["early_assessments"] = 0
    features["early_assessments"] = features["early_assessments"].fillna(0).astype(int)
    for column in _EARLY_COLUMNS[1:]:
        if column not in features:
            features[column] = 0.0
        features[column] = features[column].fillna(0.0).astype(float)

    X = features.loc[:, list(OULAD_FEATURES)].reset_index(drop=True)
    y = features["target"].reset_index(drop=True)
    groups = features["id_student"].reset_index(drop=True)
    return X, y, groups


def group_train_test_split(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    *,
    test_size: float = 0.2,
    seed: int = SEED,
) -> SplitData:
    """Split by student so no student appears in both train and test."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1")
    if len(features) != len(target) or len(target) != len(groups):
        raise ValueError("features, target, and groups must have the same length")

    unique_groups = np.asarray(sorted(groups.unique()))
    if len(unique_groups) < 2:
        raise ValueError("at least two student groups are required")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_groups)
    n_test = max(1, min(len(unique_groups) - 1, int(round(len(unique_groups) * test_size))))
    test_groups = set(shuffled[:n_test].tolist())
    test_mask = groups.isin(test_groups).to_numpy()

    return SplitData(
        X_train=features.loc[~test_mask].reset_index(drop=True),
        X_test=features.loc[test_mask].reset_index(drop=True),
        y_train=target.loc[~test_mask].reset_index(drop=True),
        y_test=target.loc[test_mask].reset_index(drop=True),
    )
