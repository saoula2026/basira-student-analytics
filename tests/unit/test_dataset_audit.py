from __future__ import annotations

import pandas as pd

from basira.data.audit import audit_frame


def make_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [20, 21, 21, 22],
            "Debtor": [0, 0, 0, 0],
            "Curricular units 1st sem (approved)": [3, 0, 2, 1],
            "Target": ["Graduate", "Dropout", "Enrolled", "Dropout"],
        }
    ).astype({"Age": "int64"})


def test_audit_counts_rows_duplicates_and_missing() -> None:
    frame = make_frame()
    frame.loc[3, "Age"] = None
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    audit = audit_frame(frame)

    assert audit["n_rows"] == 5
    assert audit["duplicate_rows"] == 1
    assert audit["missing_total"] == 1
    assert audit["missing_by_column"] == {"Age": 1}


def test_audit_reports_target_and_binary_class_balance() -> None:
    audit = audit_frame(make_frame())

    assert audit["target_counts"] == {"Graduate": 1, "Dropout": 2, "Enrolled": 1}
    assert audit["binary_target"] == {
        "positive_label": "Dropout",
        "negative_label": "Graduate",
        "excluded_label": "Enrolled",
        "excluded_rows": 1,
        "n": 3,
        "positive": 2,
        "negative": 1,
    }


def test_audit_flags_constant_and_timing_sensitive_columns() -> None:
    audit = audit_frame(make_frame())

    assert audit["constant_columns"] == ["Debtor"]
    assert audit["timing_sensitive_columns"] == ["Curricular units 1st sem (approved)"]
