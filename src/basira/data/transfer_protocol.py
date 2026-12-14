"""Stage F transfer protocol (V2, D-016/D-025): OULAD dictionary + mapping grades.

OULAD is used for cross-dataset evaluation only; it is never merged with UCI.
The five-feature harmonization embeds scaling assumptions. Each mapping is
graded (high/medium/low) with its failure mode stated, so transfer numbers
are never read as if the features were identical measurements.
"""

from __future__ import annotations

import pandas as pd

from basira.data.oulad import OULAD_FEATURES

CUTOFF_RULE = "assessments due and submitted on/before 50% of module-presentation length"

# field -> (source file, type, harmonized target or "— (not in transfer set)")
_DICTIONARY: dict[str, tuple[str, str, str]] = {
    "num_of_prev_attempts": ("studentInfo.csv", "numeric", "—"),
    "studied_credits": ("studentInfo.csv", "numeric", "study_load"),
    "early_assessments": ("studentAssessment.csv (aggregated pre-cutoff)", "numeric", "—"),
    "early_mean_score": ("studentAssessment.csv (aggregated pre-cutoff)", "numeric", "early_score"),
    "early_min_score": ("studentAssessment.csv (aggregated pre-cutoff)", "numeric", "—"),
    "early_pass_rate": (
        "studentAssessment.csv (aggregated pre-cutoff)",
        "numeric",
        "early_pass_rate",
    ),
    "early_on_time_share": (
        "studentAssessment.csv (aggregated pre-cutoff)",
        "numeric",
        "—",
    ),
    "gender": ("studentInfo.csv", "categorical", "—"),
    "region": ("studentInfo.csv", "categorical", "—"),
    "highest_education": ("studentInfo.csv", "categorical", "—"),
    "imd_band": ("studentInfo.csv", "categorical", "—"),
    "age_band": ("studentInfo.csv", "categorical", "age"),
    "disability": ("studentInfo.csv", "categorical", "support_need"),
}

# harmonized feature -> (confidence, uci source, oulad source, limitation)
MAPPING_CONFIDENCE: dict[str, tuple[str, str, str, str]] = {
    "age": (
        "medium",
        "Age at enrollment banded (<35/35–55/55+) with midpoints 22/45/62",
        "age_band (0-35/35-55/55<=) mapped to the same midpoints",
        "Band midpoints are invented constants; within-band age distributions differ "
        "between datasets, so equal mapped values need not mean equal ages.",
    ),
    "early_score": (
        "medium",
        "Curricular units 1st sem (grade) on 0–20, rescaled ×5 to 0–100",
        "early_mean_score: mean % score of pre-cutoff assessments",
        "UCI grade is an end-of-semester course grade; OULAD early_score averages "
        "whatever assessments fell pre-cutoff. Assessment mix and weighting differ.",
    ),
    "early_pass_rate": (
        "medium",
        "approved / enrolled units in 1st sem (0 when none enrolled)",
        "share of pre-cutoff assessment scores ≥ 40 (0 when none submitted)",
        "Denominators differ (enrolled units vs submitted assessments) and the "
        "pass thresholds (UCI approved units vs OULAD score ≥40) are not equivalent.",
    ),
    "study_load": (
        "low",
        "Curricular units 1st sem (enrolled) / 12",
        "studied_credits / 120",
        "Credit systems are incomparable; the divisors encode an assumed "
        "12-credits-per-semester vs 120-per-year scaling that neither dataset validates.",
    ),
    "support_need": (
        "low",
        "Educational special needs (binary flag)",
        "disability == Y (binary flag)",
        "Different constructs (special educational needs vs registered disability) "
        "with different prevalences; treat as a rough support proxy, not the same variable.",
    ),
}


def dictionary_table() -> pd.DataFrame:
    """OULAD model-feature dictionary with source, type, and cutoff rule."""
    rows = []
    for field in OULAD_FEATURES:
        source_file, dtype, harmonized = _DICTIONARY[field]
        rows.append(
            {
                "field": field,
                "source_file": source_file,
                "type": dtype,
                "harmonized_feature": harmonized,
                "cutoff_rule": CUTOFF_RULE,
            }
        )
    return pd.DataFrame(rows)


def harmonized_mapping_table() -> pd.DataFrame:
    """Per-feature harmonization mapping with confidence grade and limitation."""
    rows = []
    for feature, (confidence, uci_source, oulad_source, limitation) in MAPPING_CONFIDENCE.items():
        rows.append(
            {
                "harmonized_feature": feature,
                "confidence": confidence,
                "uci_source": uci_source,
                "oulad_source": oulad_source,
                "limitation": limitation,
            }
        )
    return pd.DataFrame(rows)
