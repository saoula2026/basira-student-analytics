"""Dataset audit helpers.

The audit is descriptive: it reports shape, dtypes, missingness, duplicates,
class balance, constant columns, and timing-sensitive columns. It makes no
causal or leakage claims beyond flagging when a feature is measured.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from basira.data.mapping import EXCLUDED_LABELS, NEGATIVE_LABEL, POSITIVE_LABEL


def audit_frame(frame: pd.DataFrame, target: str = "Target") -> dict[str, Any]:
    """Return a JSON-serializable descriptive audit for a dataframe."""
    if target not in frame.columns:
        raise ValueError(f"missing target column {target!r}")

    missing = frame.isna().sum()
    target_counts = {
        str(label): int(count) for label, count in frame[target].value_counts(dropna=False).items()
    }
    binary = frame[frame[target].isin([POSITIVE_LABEL, NEGATIVE_LABEL])]
    timing_sensitive = [
        str(column) for column in frame.columns if str(column).startswith("Curricular units")
    ]

    return {
        "n_rows": int(len(frame)),
        "n_columns": int(len(frame.columns)),
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_total": int(missing.sum()),
        "missing_by_column": {
            str(column): int(count) for column, count in missing.items() if int(count) > 0
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_counts": target_counts,
        "target_missing": int(frame[target].isna().sum()),
        "constant_columns": [
            str(column)
            for column in frame.columns
            if column != target and frame[column].nunique(dropna=False) <= 1
        ],
        "timing_sensitive_columns": timing_sensitive,
        "binary_target": {
            "positive_label": POSITIVE_LABEL,
            "negative_label": NEGATIVE_LABEL,
            "excluded_label": ", ".join(sorted(EXCLUDED_LABELS)),
            "excluded_rows": int(len(frame) - len(binary)),
            "n": int(len(binary)),
            "positive": int((binary[target] == POSITIVE_LABEL).sum()),
            "negative": int((binary[target] == NEGATIVE_LABEL).sum()),
        },
    }
