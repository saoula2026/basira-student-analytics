"""Train-only preprocessing pipeline (spec §4 T-202)."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from basira.features.prediction_point import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline(estimator: BaseEstimator, *, scale_numeric: bool) -> Pipeline:
    """Build a preprocessing + estimator pipeline.

    Numeric columns: median imputation (+ standard scaling when the estimator needs it).
    Categorical columns: most-frequent imputation + one-hot encoding that ignores unseen
    categories. All statistics are fitted on training data only.
    """
    numeric_steps: list[tuple[str, BaseEstimator]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    preprocess = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), list(NUMERIC_FEATURES)),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])
