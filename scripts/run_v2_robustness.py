"""V2 Stage G: robustness under omission, unknown categories, and noise.

Usage:
    python scripts/run_v2_robustness.py --config experiments/configs/v2_robustness.yaml

Two levels, never conflated:
- Model level: cross-fitted LR on the locked TRAINING split. Held-out folds are
  perturbed (Gaussian noise scaled by training-fold stds; unseen categories).
  Scales/unseen values derive from training folds only.
- Product level: the real API `Predictor` scored on a locked-train median
  profile with omission/unknown/post-cutoff scenarios (handling, not accuracy).
"""

from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from basira.api.service import Predictor
from basira.cli_common import (
    build_standard_parser,
    config_hash,
    resolve_standard_paths,
    write_json,
)
from basira.config import ROOT
from basira.evaluation.protocol import (
    load_phase2_results,
    phase2_model_params,
    reconstruct_split,
)
from basira.evaluation.robustness import (
    add_gaussian_noise,
    corrupt_category,
    degradation_table,
)
from basira.features.prediction_point import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OPTIONAL_FEATURES,
    PREDICTION_POINT_FEATURES,
)
from basira.models.baselines import build_model

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "v2_robustness.yaml"
REPORT_PATH = ROOT / "reports" / "v2_robustness.md"
_UNKNOWN_COLUMNS = ("Course", "Marital status")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_standard_parser(
        __doc__,
        default_config=DEFAULT_CONFIG,
        include_data=True,
        include_phase2_run=True,
    ).parse_args(argv)


def _unseen_value(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce")
    base = int(numeric.dropna().max()) if numeric.notna().any() else 0
    return base + 1000


def _model_level(
    model_name: str,
    params: dict[str, Any],
    split: Any,
    *,
    n_splits: int,
    seed: int,
    noise_levels: list[float],
) -> pd.DataFrame:
    X, y = split.X_train, split.y_train
    y_values = y.to_numpy()
    scenario_names = (
        ["clean"]
        + [f"noise_{int(level * 100)}pct" for level in noise_levels]
        + [f"unknown_{c.lower().replace(' ', '_')}" for c in _UNKNOWN_COLUMNS]
    )
    scores: dict[str, np.ndarray] = {name: np.empty(len(y_values)) for name in scenario_names}
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_index, (train_index, valid_index) in enumerate(outer.split(X, y)):
        X_tr, y_tr = X.iloc[train_index], y.iloc[train_index]
        X_va = X.iloc[valid_index]
        pipeline = build_model(model_name, params).fit(X_tr, y_tr)
        fold_seed = seed + fold_index
        scales = X_tr.loc[:, list(NUMERIC_FEATURES)].astype(float).std(ddof=1)
        noisy = add_gaussian_noise(
            X_va, list(NUMERIC_FEATURES), levels=noise_levels, scales=scales, seed=fold_seed
        )
        frames: dict[str, pd.DataFrame] = {"clean": X_va}
        for level in noise_levels:
            frames[f"noise_{int(level * 100)}pct"] = noisy[float(level)]
        for column in _UNKNOWN_COLUMNS:
            frames[f"unknown_{column.lower().replace(' ', '_')}"] = corrupt_category(
                X_va, column, unseen_value=_unseen_value(X_tr[column])
            )
        for name, frame in frames.items():
            scores[name][valid_index] = np.asarray(pipeline.predict_proba(frame))[:, 1]
    perturbed = {name: vals for name, vals in scores.items() if name != "clean"}
    return degradation_table(y_values, scores["clean"], perturbed)


def _median_profile(split: Any) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    for column in PREDICTION_POINT_FEATURES:
        series = split.X_train[column]
        value = series.median() if column in NUMERIC_FEATURES else series.mode().iloc[0]
        profile[column] = value.item() if hasattr(value, "item") else value
    return profile


def _product_level(data_path: Path, split: Any) -> pd.DataFrame:
    predictor = Predictor(data_path)
    base_profile = _median_profile(split)
    scenarios: dict[str, dict[str, Any]] = {"complete": dict(base_profile)}
    for optional in OPTIONAL_FEATURES:
        variant = dict(base_profile)
        variant.pop(optional)
        scenarios[f"omit_optional:{optional}"] = variant
    all_omitted = dict(base_profile)
    for optional in OPTIONAL_FEATURES:
        all_omitted.pop(optional)
    scenarios["omit_all_optional"] = all_omitted
    null_optional = dict(base_profile)
    null_optional[OPTIONAL_FEATURES[0]] = None
    scenarios[f"null_optional:{OPTIONAL_FEATURES[0]}"] = null_optional
    core_missing = dict(base_profile)
    core_missing.pop("Age at enrollment")
    scenarios["omit_core:Age at enrollment"] = core_missing
    unknown_course = dict(base_profile)
    unknown_course["Course"] = 9999
    scenarios["unknown:Course=9999"] = unknown_course
    unknown_all = dict(base_profile)
    for column in CATEGORICAL_FEATURES:
        unknown_all[column] = 9999
    scenarios["unknown:all_categorical=9999"] = unknown_all
    post_cutoff = dict(base_profile)
    post_cutoff["Curricular units 2nd sem (grade)"] = 10
    scenarios["post_cutoff_key"] = post_cutoff

    complete_prob: float | None = None
    scored: dict[str, tuple[float, int]] = {}
    statuses: dict[str, str] = {}
    for name, payload in scenarios.items():
        try:
            probability, imputed = predictor.predict_detailed(payload)
        except ValueError:
            statuses[name] = "rejected"
            continue
        statuses[name] = "scored"
        scored[name] = (float(probability), len(imputed))
        if name == "complete":
            complete_prob = float(probability)
    rows: list[dict[str, Any]] = []
    for name in scenarios:
        if statuses[name] == "rejected":
            rows.append(
                {
                    "scenario": name,
                    "status": "rejected",
                    "probability": np.nan,
                    "delta_vs_complete": np.nan,
                    "imputed_count": np.nan,
                }
            )
        else:
            probability, imputed_count = scored[name]
            rows.append(
                {
                    "scenario": name,
                    "status": "scored",
                    "probability": probability,
                    "delta_vs_complete": probability - complete_prob
                    if complete_prob is not None
                    else np.nan,
                    "imputed_count": imputed_count,
                }
            )
    return pd.DataFrame(rows)


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    model_name = str(config.get("model", "logistic_regression"))
    noise_levels = [float(v) for v in config.get("noise_levels", [0.05, 0.10, 0.20])]

    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)
    params = phase2_model_params(phase2_results, model_name)

    model_table = _model_level(
        model_name,
        params,
        split,
        n_splits=int(config.get("n_splits", 5)),
        seed=seed,
        noise_levels=noise_levels,
    )
    product_table = _product_level(data_path, split)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_table.to_csv(out_dir / "model_robustness.csv", index=False)
    product_table.to_csv(out_dir / "product_robustness.csv", index=False)

    lines = [
        "# V2 Stage G — Robustness: omission, unknown categories, noise",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Model level: cross-fitted `{model_name}` on the locked training split "
        "(held-out folds perturbed; scales from training folds).",
        "- Product level: real API `Predictor` on a locked-train median profile "
        "(handling behaviour, not accuracy). The two levels are reported separately.",
        "",
        "## Model-level degradation (held-out folds, vs clean OOF)",
        "",
        "| Scenario | Macro-F1 | Δ Macro-F1 | PR-AUC | Δ PR-AUC | Recall | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in model_table.itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {row.macro_f1:.3f} | {row.delta_macro_f1:+.3f} "
            f"| {row.pr_auc:.3f} | {row.delta_pr_auc:+.3f} "
            f"| {row.recall_pos:.3f} | {row.brier_score:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Product-level handling (median profile through the API Predictor)",
            "",
            "| Scenario | Status | Probability | Δ vs complete | Imputed |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in product_table.itertuples(index=False):
        prob = "—" if pd.isna(row.probability) else f"{row.probability:.3f}"
        delta = "—" if pd.isna(row.delta_vs_complete) else f"{row.delta_vs_complete:+.3f}"
        imputed = "—" if pd.isna(row.imputed_count) else str(int(row.imputed_count))
        lines.append(f"| {row.scenario} | {row.status} | {prob} | {delta} | {imputed} |")
    lines.extend(
        [
            "",
            "## Reading",
            "",
            "- Model-level rows measure predictive degradation on held-out students; "
            "product-level rows measure contract behaviour on one profile. "
            "Neither substitutes for the other.",
            "- Omission of optional features is *handled* (train-baseline imputation, reported "
            "as imputed) — the probability shift is the information cost of that handling.",
            "- Core omission and post-cutoff keys must be rejected; unknown categories are scored "
            "by the ignore-unknown encoder (visibility in the API response is Stage H).",
            "- Noise degradation is a stress curve, not a claim that real input "
            "errors are Gaussian "
            "at these levels.",
            "",
            "## Limitations",
            "",
            "- Single median profile for product rows; handling of individual profiles varies.",
            "- Perturbations are synthetic and feature-independent; correlated "
            "real-world errors may differ.",
            "- Cross-fitted LR only; RF/XGBoost robustness may differ (not measured here).",
            "",
        ]
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    results = {
        "experiment_id": config["experiment_id"],
        "config_hash": config_hash(config),
        "seed": seed,
        "config": config,
        "phase2_run": str(phase2_run_dir),
        "report": str(REPORT_PATH),
    }
    write_json(out_dir / "results.json", results)
    print(f"wrote {out_dir} + {REPORT_PATH}")
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = resolve_standard_paths(args, require_data=True, require_phase2_run=True)
    if paths.data_path is None or paths.phase2_run_dir is None:  # pragma: no cover
        raise ValueError("data path and phase2 run are required")
    run(paths.config, paths.data_path, paths.phase2_run_dir, paths.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
