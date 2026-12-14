"""V2 Stage F: formalized OULAD external transfer (no merge, D-004/D-016).

Usage:
    python scripts/run_v2_transfer.py --config experiments/configs/v2_transfer.yaml

Zero-shot UCI-train -> OULAD-test transfer with calibration, a student-disjoint
diagnostic recalibration variant, subgroup transfer, and a reverse-direction
check scored on UCI locked-train rows (external to the OULAD-trained model).
The compromised 726-row UCI set is never scored. OULAD is never merged into UCI.
"""

from __future__ import annotations

import argparse
import random
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from basira.cli_common import (
    build_standard_parser,
    config_hash,
    resolve_path,
    resolve_standard_paths,
    write_json,
)
from basira.config import ROOT
from basira.data.cross_dataset import (
    HARMONIZED_FEATURES,
    distribution_shift_table,
    evaluate_transfer,
    harmonize_oulad,
    harmonize_uci,
)
from basira.data.oulad import audit_oulad, group_train_test_split, load_oulad
from basira.data.transfer_protocol import dictionary_table, harmonized_mapping_table
from basira.evaluation.comparison import apply_platt, fit_platt
from basira.evaluation.fairness_diagnostics import ranking_calibration_by_group
from basira.evaluation.metrics import compute_metrics, reliability_curve
from basira.evaluation.protocol import (
    load_phase2_results,
    reconstruct_split,
)
from basira.pipelines.preprocessing import build_pipeline

DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "v2_transfer.yaml"
REPORT_PATH = ROOT / "reports" / "v2_transfer.md"
_TRANSFER_METRICS = ("macro_f1", "pr_auc", "roc_auc", "recall_pos", "accuracy")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_standard_parser(
        __doc__,
        default_config=DEFAULT_CONFIG,
        include_data=True,
        include_phase2_run=True,
    ).parse_args(argv)


def _fit_harmonized(X_train: pd.DataFrame, y_train: pd.Series, seed: int) -> Any:
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000, random_state=seed),
        scale_numeric=True,
        numeric_features=HARMONIZED_FEATURES,
        categorical_features=(),
    )
    return pipeline.fit(X_train, y_train)


def _calibration_row(label: str, y_values: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    metrics = compute_metrics(
        y_values, scores, metrics=("brier_score", "log_loss", "macro_f1", "recall_pos")
    )
    curve = reliability_curve(y_values, scores, n_bins=10)
    return {
        "evaluation": label,
        "n": int(len(y_values)),
        "prevalence": float(y_values.mean()),
        "brier_score": float(metrics["brier_score"]),
        "log_loss": float(metrics["log_loss"]),
        "ece": float(curve["ece"]),
        "mce": float(curve["mce"]),
        "macro_f1": float(metrics["macro_f1"]),
        "recall_pos": float(metrics["recall_pos"]),
    }


def run(
    config: dict[str, Any],
    data_path: Path,
    phase2_run_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    n_resamples = int(config.get("bootstrap", {}).get("n_resamples", 1000))
    oulad_dir = resolve_path(str(config["oulad_dir"]))

    audit = audit_oulad(oulad_dir)
    phase2_results = load_phase2_results(phase2_run_dir)
    split = reconstruct_split(data_path, phase2_results)

    X_oulad, y_oulad, groups = load_oulad(
        oulad_dir, cutoff_fraction=float(config.get("cutoff_fraction", 0.5)), target="primary"
    )
    oulad_split = group_train_test_split(
        X_oulad, y_oulad, groups, test_size=float(config.get("test_size", 0.2)), seed=seed
    )

    uci_train_h = harmonize_uci(split.X_train)
    oulad_train_h = harmonize_oulad(oulad_split.X_train)
    oulad_test_h = harmonize_oulad(oulad_split.X_test)

    # Zero-shot transfer: UCI locked-train -> OULAD student-disjoint test.
    zero_shot = evaluate_transfer(
        uci_train_h,
        split.y_train.reset_index(drop=True),
        oulad_test_h,
        oulad_split.y_test.reset_index(drop=True),
        seed=seed,
        bootstrap=True,
        n_resamples=n_resamples,
    )
    # Within-OULAD reference.
    within = evaluate_transfer(
        oulad_train_h,
        oulad_split.y_train.reset_index(drop=True),
        oulad_test_h,
        oulad_split.y_test.reset_index(drop=True),
        seed=seed,
        bootstrap=True,
        n_resamples=n_resamples,
    )
    # Reverse direction scored on UCI locked-train rows (never fitted on them).
    reverse = evaluate_transfer(
        oulad_train_h,
        oulad_split.y_train.reset_index(drop=True),
        uci_train_h,
        split.y_train.reset_index(drop=True),
        seed=seed,
        bootstrap=True,
        n_resamples=n_resamples,
    )

    results_table = pd.DataFrame(
        [
            {"direction": "uci_train_to_oulad_test (zero-shot)", **zero_shot},
            {"direction": "oulad_train_to_oulad_test (within)", **within},
            {"direction": "oulad_train_to_uci_train (reverse, UCI train rows)", **reverse},
        ]
    )

    # Transfer calibration + diagnostic recalibration.
    uci_model = _fit_harmonized(uci_train_h, split.y_train.reset_index(drop=True), seed)
    y_test = oulad_split.y_test.to_numpy()
    raw_test_scores = np.asarray(uci_model.predict_proba(oulad_test_h))[:, 1]
    raw_train_scores = np.asarray(uci_model.predict_proba(oulad_train_h))[:, 1]
    calibrator = fit_platt(oulad_split.y_train.to_numpy(), raw_train_scores)
    recal_test_scores = apply_platt(calibrator, raw_test_scores)
    calibration_table = pd.DataFrame(
        [
            _calibration_row("zero_shot_raw_on_oulad_test", y_test, raw_test_scores),
            _calibration_row("diagnostic_recalibrated_on_oulad_test", y_test, recal_test_scores),
            _calibration_row(
                "oulad_train_scores (calibrator fit data)",
                oulad_split.y_train.to_numpy(),
                raw_train_scores,
            ),
        ]
    )

    # Subgroup transfer on OULAD test (fields available pre-harmonization).
    subgroup_groups = {
        "disability": oulad_split.X_test["disability"].astype(str),
        "gender": oulad_split.X_test["gender"].astype(str),
        "age_band": oulad_split.X_test["age_band"].astype(str),
    }
    subgroup_table = ranking_calibration_by_group(y_test, raw_test_scores, subgroup_groups)

    shift_table = distribution_shift_table(uci_train_h, oulad_test_h)
    dictionary = dictionary_table()
    mapping = harmonized_mapping_table()

    flow = {
        "oulad_studentinfo_rows": int(audit["rows"]),
        "oulad_students": int(audit["students"]),
        "oulad_target_counts": audit["target_counts"],
        "oulad_primary_rows": int(len(X_oulad)),
        "oulad_train_rows": int(len(oulad_split.X_train)),
        "oulad_test_rows": int(len(oulad_split.X_test)),
        "uci_train_rows": int(len(split.X_train)),
        "checksums_sha256": audit["checksums"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    dictionary.to_csv(out_dir / "dictionary.csv", index=False)
    mapping.to_csv(out_dir / "mapping_confidence.csv", index=False)
    results_table.to_csv(out_dir / "transfer.csv", index=False)
    calibration_table.to_csv(out_dir / "transfer_calibration.csv", index=False)
    subgroup_table.to_csv(out_dir / "transfer_subgroups.csv", index=False)
    shift_table.to_csv(out_dir / "shift.csv", index=False)

    def _m(row_idx: int, col: str) -> str:
        return f"{float(results_table.iloc[row_idx][col]):.3f}"

    lines = [
        "# V2 Stage F — OULAD external transfer formalization",
        "",
        f"- Date: {date.today().isoformat()}",
        "- Protocol: cross-dataset evaluation only (D-004/D-016); **no merge**. "
        "Cutoff = 50% of module-presentation length; primary target excludes `Fail`.",
        "- UCI side: locked training split only (726-row set never scored).",
        "- OULAD side: student-disjoint group split (seed 42).",
        "",
        "## Sample selection (reproducible)",
        "",
        f"- studentInfo rows: {flow['oulad_studentinfo_rows']:,} "
        f"({flow['oulad_students']:,} students); primary-target rows kept: "
        f"{flow['oulad_primary_rows']:,}; train/test: {flow['oulad_train_rows']:,} / "
        f"{flow['oulad_test_rows']:,}.",
        f"- Target counts in source: `{flow['oulad_target_counts']}`. "
        "SHA-256 checksums per source file are recorded in the run `results.json`.",
        "",
        "## Transfer results (5 harmonized features, LR)",
        "",
        "| Direction | Macro-F1 | PR-AUC | ROC-AUC | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results_table.itertuples(index=False):
        lines.append(
            f"| {row.direction} | {row.macro_f1:.3f} | {row.pr_auc:.3f} "
            f"| {row.roc_auc:.3f} | {row.recall_pos:.3f} |"
        )
    raw_cal = calibration_table.iloc[0]
    recal_cal = calibration_table.iloc[1]
    lines.extend(
        [
            "",
            f"Zero-shot UCI→OULAD macro-F1 {_m(0, 'macro_f1')} "
            f"(95% CI [{_m(0, 'macro_f1_low')}, {_m(0, 'macro_f1_high')}]) vs within-OULAD "
            f"{_m(1, 'macro_f1')}: a transfer drop, as in RQ2, now with calibration detail.",
            f"Transfer calibration (zero-shot, OULAD test): "
            f"Brier {float(raw_cal['brier_score']):.3f}, "
            f"ECE {float(raw_cal['ece']):.3f}, MCE {float(raw_cal['mce']):.3f}.",
            f"Diagnostic recalibration (Platt fitted on **OULAD-train** scores, applied to the "
            f"student-disjoint OULAD test — adaptation, not zero-shot): Brier "
            f"{float(recal_cal['brier_score']):.3f}, ECE {float(recal_cal['ece']):.3f}. "
            "Any gain uses target-train labels and must be described as such.",
            "",
            "## Mapping confidence (per harmonized feature)",
            "",
            "| Feature | Confidence | Limitation |",
            "|---|---|---|",
        ]
    )
    for row in mapping.itertuples(index=False):
        lines.append(f"| {row.harmonized_feature} | {row.confidence} | {row.limitation} |")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Five harmonized features only; the full OULAD VLE clickstream "
            "(`studentVle.csv`) is absent from the Zenodo source used (D-016).",
            "- `study_load` and `support_need` mappings are low-confidence constructs; "
            "transfer performance partly measures mapping adequacy, not only model transfer.",
            "- Subgroup transfer rows are suppressed where target-test slices are small; "
            "absence of a subgroup metric is not evidence of subgroup parity.",
            "- Reverse-direction scores use UCI locked-train rows (external to the "
            "OULAD-trained model) — deliberately avoiding the potentially compromised "
            "726-row set (D-025).",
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
        "sample_flow": flow,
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
