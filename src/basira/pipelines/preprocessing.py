"""Train-only preprocessing pipeline (spec §4 T-202)."""

from __future__ import annotations

from collections.abc import Sequence

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline(
    estimator: BaseEstimator,
    *,
    scale_numeric: bool,
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
) -> Pipeline:
    """Build a preprocessing + estimator pipeline.

    Numeric columns: median imputation (+ standard scaling when the estimator needs it).
    Categorical columns: most-frequent imputation + one-hot encoding that ignores unseen
    categories. All statistics are fitted on training data only.

    ``numeric_features`` / ``categorical_features`` override the UCI #697 defaults so
    other datasets (OULAD, harmonized transfer features) reuse the same leakage-safe
    machinery.
    """
    numeric = list(NUMERIC_FEATURES if numeric_features is None else numeric_features)
    categorical = list(
        CATEGORICAL_FEATURES if categorical_features is None else categorical_features
    )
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
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )

    preprocess = ColumnTransformer(transformers)
    return Pipeline([("preprocess", preprocess), ("model", estimator)])
