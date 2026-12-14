"""Train-only preprocessing pipeline (spec §4 T-202, Part 5 encoding cleanup)."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from basira.features.prediction_point import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    REDUNDANT_FEATURES,
)

ENCODINGS: tuple[str, ...] = ("refined", "legacy")


def build_pipeline(
    estimator: BaseEstimator,
    *,
    scale_numeric: bool,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    ordinal_features: Sequence[str] | None = None,
    redundant_features: Sequence[str] | None = None,
    encoding: str = "refined",
) -> Pipeline:
    """Build a preprocessing + estimator pipeline.

    Numeric columns: median imputation (+ standard scaling when the estimator needs it).
    Observed zeros are real values and are never imputed; only missing values are.
    Categorical columns: most-frequent imputation + one-hot encoding that ignores unseen
    categories. All statistics are fitted on training data only.

    ``encoding="refined"`` (default) additionally applies the Part 5 cleanup:
    binary indicators keep a single column (``drop="if_binary"``), ordinal
    features move to the numeric branch as single ordered codes, and redundant
    features are excluded from the model features (the input schema is
    unchanged; extra columns are ignored by the ColumnTransformer).
    ``encoding="legacy"`` reproduces the original full one-hot representation
    used for the Phase 2 committed results.

    ``numeric_features`` / ``categorical_features`` override the UCI #697 defaults so
    other datasets (OULAD, harmonized transfer features) reuse the same leakage-safe
    machinery. ``ordinal_features`` / ``redundant_features`` default to the UCI
    Part 5 lists when refined; pass an explicit tuple (possibly empty) to override.
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}; got {encoding!r}")

    numeric = list(NUMERIC_FEATURES if numeric_features is None else numeric_features)
    categorical = list(
        CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    )

    drop: str | None = None
    if encoding == "refined":
        drop = "if_binary"
        ordinal_requested = (
            ORDINAL_FEATURES if ordinal_features is None else tuple(ordinal_features)
        )
        redundant_requested = (
            REDUNDANT_FEATURES if redundant_features is None else tuple(redundant_features)
        )
        if ordinal_features is not None:
            missing_ordinal = [name for name in ordinal_requested if name not in categorical]
            if missing_ordinal:
                raise ValueError(
                    f"ordinal_features must be in categorical_features: {missing_ordinal}"
                )
        if redundant_features is not None:
            available = set(numeric) | set(categorical)
            missing_redundant = [name for name in redundant_requested if name not in available]
            if missing_redundant:
                raise ValueError(
                    f"redundant_features must be in numeric/categorical features: "
                    f"{missing_redundant}"
                )
        ordinal = [name for name in ordinal_requested if name in categorical]
        redundant = [name for name in redundant_requested if name in categorical or name in numeric]
        overlap = sorted(set(ordinal) & set(redundant))
        if overlap:
            raise ValueError(f"features cannot be both ordinal and redundant: {overlap}")

        numeric = numeric + [name for name in ordinal if name not in numeric]
        moved = set(ordinal) | set(redundant)
        categorical = [name for name in categorical if name not in moved]
        numeric = [name for name in numeric if name not in set(redundant)]

    if not numeric and not categorical:
        raise ValueError("at least one numeric or categorical feature is required")

    transformers: list[tuple[str, BaseEstimator, list[str]]] = []
    if numeric:
        numeric_steps: list[tuple[str, BaseEstimator]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if scale_numeric:
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", drop=drop)),
                    ]
                ),
                categorical,
            )
        )

    preprocess = ColumnTransformer(transformers)
    return Pipeline([("preprocess", preprocess), ("model", estimator)])
