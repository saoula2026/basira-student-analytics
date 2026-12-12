"""Model-size proxy and the cost-aware selection rule for RQ3."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pandas as pd


def _count_tree_nodes(node: Mapping[str, Any]) -> int:
    count = 1
    for child in node.get("children", []):
        if isinstance(child, Mapping):
            count += _count_tree_nodes(child)
    return count


def _xgboost_node_count(model: Any) -> int:
    booster = model.get_booster()
    dump = booster.get_dump(dump_format="json")
    total = 0
    for tree_json in dump:
        tree = json.loads(tree_json)
        if isinstance(tree, Mapping):
            total += _count_tree_nodes(tree)
    return total


def model_size(pipeline: Any) -> int:
    """Return a fitted-model size proxy.

    Linear models report coefficient plus intercept count. Random forests sum
    fitted tree node counts. XGBoost counts nodes in the serialized trees. The
    value is comparable within a model family and useful as a relative cost
    proxy across the Phase 2 ladder.
    """
    estimator = pipeline.named_steps["model"] if hasattr(pipeline, "named_steps") else pipeline

    if hasattr(estimator, "estimators_"):
        return int(sum(tree.tree_.node_count for tree in estimator.estimators_))
    if hasattr(estimator, "get_booster"):
        return int(_xgboost_node_count(estimator))
    if hasattr(estimator, "coef_"):
        intercept = getattr(estimator, "intercept_", 0)
        intercept_size = int(intercept.size) if hasattr(intercept, "size") else 1
        return int(estimator.coef_.size + intercept_size)
    raise TypeError(f"unsupported fitted estimator for model_size: {type(estimator).__name__}")


def _std_column(metric: str) -> str:
    if metric.endswith("_mean"):
        return f"{metric[:-5]}_std"
    return f"{metric}_std"


def select_model(
    summary: pd.DataFrame,
    *,
    metric: str = "cv_macro_f1_mean",
    tolerance_std: float = 1.0,
    cost_column: str = "fit_seconds",
) -> dict[str, Any]:
    """Select the cheapest model within ``tolerance_std`` of the best metric.

    Eligibility uses the best model's standard deviation. Cost ties retain the
    input summary order, making the rule deterministic for a fixed table.
    """
    if summary.empty:
        raise ValueError("summary must contain at least one model")
    if tolerance_std < 0:
        raise ValueError("tolerance_std must be non-negative")

    std_column = _std_column(metric)
    required = {"model", metric, std_column, cost_column}
    missing = required.difference(summary.columns)
    if missing:
        raise ValueError(f"summary is missing required columns: {sorted(missing)}")

    for column in (metric, std_column, cost_column):
        values = pd.to_numeric(summary[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"summary column {column!r} contains missing or non-numeric values")
        summary = summary.assign(**{column: values})

    best_position = int(summary[metric].idxmax())
    best_row = summary.loc[best_position]
    best_value = float(best_row[metric])
    threshold = best_value - tolerance_std * float(best_row[std_column])
    eligible_frame = summary[summary[metric] >= threshold]

    eligible = [str(model) for model in eligible_frame["model"].tolist()]
    eligible_with_order = list(enumerate(eligible_frame.itertuples(index=False)))
    _, selected = min(
        eligible_with_order,
        key=lambda item: (float(item[1].__getattribute__(cost_column)), item[0]),
    )
    selected_model = str(selected.__getattribute__("model"))
    selected_cost = float(selected.__getattribute__(cost_column))

    reason = (
        f"selected {selected_model} because it is the cheapest eligible model "
        f"({cost_column}={selected_cost:.3f}) within {tolerance_std:.1f} std of the "
        f"best {metric} ({best_value:.3f})"
    )
    return {"model": selected_model, "reason": reason, "eligible": eligible}
