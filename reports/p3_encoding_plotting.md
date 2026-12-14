# P3.1/P3.3 — Feature encoding & plotting cleanup

_Owner-requested remediation Part 5. Date: 2026-12-14._

This part refines feature preprocessing to a non-redundant representation and cleans up the
plotting layer (one canonical cost frontier, unified model colors, error bars,
calibration/threshold views, labelled SHAP scales). The encoding decision was made on
**training CV only**; the locked test split was scored once per regenerated final run.
No target, model family, hyperparameter, or threshold-selection rule was changed.

## 1. Protocol

- Locked Phase 2 split unchanged and hash-verified by every runner: 2,904 train / 726 test.
- Pre-registered adoption rule (`experiments/configs/p3_encoding.yaml`): adopt the refined
  encoding if its repeated-CV (seeds 42/43/44, 5 folds) macro-F1 delta vs legacy is
  ≥ −0.002 for Logistic Regression and ≥ −0.005 for every model.
- Reproduce: `make encoding` (decision evidence), then `make phase2`, `make phase3`,
  `make fairness`, `make uncertainty`, `make validity` (regenerated final tables).

## 2. Encoding changes (P3.1)

Implemented in `src/basira/pipelines/preprocessing.py` (`encoding="refined"`, now the
default; `encoding="legacy"` reproduces the Phase 2 representation exactly):

| Change | Rule | Effect |
|---|---|---|
| Binary indicators | `OneHotEncoder(drop="if_binary")` | One column per binary feature instead of a redundant complement pair (e.g. `cat__Gender_1` only) |
| Ordinal handling | `Application order` (preference rank) moves to the numeric branch as one ordered code | 8 one-hot columns → 1 numeric column; other UCI codes stay nominal one-hot because course/qualification/occupation codes are identifiers, not ordered levels |
| Redundant feature | `International` excluded from model features | Exact complement of `Nacionality == 1` on all 4,424 audited rows (Part 3, 0 mismatches). The 30-feature input/API schema is unchanged; the column is accepted and ignored |
| Zero grades | Observed zeros are never imputed (median imputer touches missing values only) | Part 3's heterogeneous zero states stay distinguishable; covered by a dedicated test |
| Macro indicators | Kept in the numeric branch | Cohort-level context (10 combinations); Part 3 showed removal costs a little PR-AUC. Importance must still be read as cohort context, not individual effects |
| Curricular counters | Kept | Correlated block (|r| 0.71–0.79) but structurally distinct counts, not duplicates |
| Participation ratios | **Not adopted** into the default pipeline | See §3 |

Transformed width on the locked training split: **234 (legacy) → 220 (refined)**;
Logistic Regression size 235 → 221 parameters.

## 3. Training-CV evidence (`make encoding`)

Source: `reports/tables/p3_encoding_summary.csv`, `p3_encoding_deltas.csv` (15 folds each;
deltas are paired per fold vs legacy).

| Variant vs legacy | LR Δ macro-F1 [95% CI] | RF Δ macro-F1 | XGB Δ macro-F1 |
|---|---:|---:|---:|
| Refined | −0.0000 [−0.0038, +0.0065] | +0.0021 | −0.0002 |
| Refined + ratios | +0.0005 [−0.0050, +0.0087] | +0.0062 | −0.0004 |

**Verified fact:** the refined encoding satisfies the pre-registered adoption rule
(LR delta ≈ 0.0000 ≥ −0.002; worst model −0.0002 ≥ −0.005) while removing 14 redundant
columns. **Observation:** participation ratios again help only Random Forest
(+0.0062, CI includes 0 here) with no LR/XGBoost gain, so they stay out of the default
pipeline; adding them would also complicate SHAP grouping for zero gain on the selected model.

## 4. Final evaluation with refined encoding (locked test, scored once per run)

Source: `reports/tables/phase2_model_summary.csv`, `p2_test_metrics_ci.csv`,
`p2_paired_differences.csv`.

| Model | Macro-F1 [95% CI] | PR-AUC | ROC-AUC | Dropout recall |
|---|---|---|---|---|
| Logistic Regression | 0.893 [0.870, 0.916] | 0.945 | 0.952 | 0.873 |
| Random Forest | 0.890 [0.867, 0.913] | 0.942 | 0.948 | 0.838 |
| XGBoost | 0.894 [0.871, 0.917] | 0.951 | 0.956 | 0.863 |

**Observation:** headline numbers are essentially unchanged from the legacy encoding
(LR macro-F1 0.8915 → 0.8931); every paired macro-F1/PR-AUC difference still crosses or
touches zero except RF-vs-XGB PR-AUC. RQ3 still selects Logistic Regression under the
cheapest-within-1-std rule (CV macro-F1 0.8793 ± 0.0155, 221 parameters). The
scholarship-holder train-OOF recall gap persists under refined encoding
(LR −0.395 [−0.492, −0.296]; holder recall 0.454 vs 0.848) — encoding cleanup does not
fix the fairness finding, and no per-group threshold was introduced.
RQ2 transfer values are unchanged (harmonized 5 numeric features; encoding rules do not apply).

## 5. Plotting cleanup (P3.3)

- **Canonical colors:** `MODEL_COLORS` in `src/basira/reporting/plots.py`
  (LR `#1e40af`, RF `#b45309`, XGB `#0b7a58`) now drives ROC/PR curves, cost frontier,
  sensitivity bars, SHAP importance, and cost-CI plots; `scripts/plot_algorithm_tables.py`
  imports the same palette instead of defining its own (RF/XGB colors were previously swapped).
- **Duplicate cost frontiers removed:** the canonical frontier is RQ3's
  (`rq3_cost_frontier.png`, `plot_cost_frontier`). Removed: Phase 2's duplicate generation
  in `run_phase2.py`, `reports/figures/phase2_cost_frontier.png`, and algorithm-table
  figure `03_cost_frontier.png`. `plot_cost_frontier` now draws bootstrap error bars when
  `cost_low`/`cost_high` columns are present.
- **Error bars:** RQ2 transfer bars now carry Part 4 macro-F1 CIs; fairness recall bars
  carry within-group bootstrap CIs; metric/cost/outlier charts retain theirs.
- **Calibration & threshold views:** new generic `plot_calibration_curve` and
  `plot_threshold_curves` in `plots.py`, generated by `make uncertainty` as
  `p2_calibration_curves.png` / `p2_threshold_curves.png`; algorithm figures
  `10_fairness_calibration.png` and `11_fairness_thresholds.png` added from committed
  train-OOF fairness tables.
- **SHAP scales labelled:** importance panels state units per model
  (log-odds / probability / tree-margin) from the table `scale` column; local-driver
  charts accept a `scale` label from the runner.

## 6. Committed artifacts

New: `p3_encoding_cv.csv`, `p3_encoding_summary.csv`, `p3_encoding_deltas.csv`,
`p2_calibration_curves.png`, `p2_threshold_curves.png`,
`archify-algorithms/10_fairness_calibration.png`, `11_fairness_thresholds.png`.
Removed: `phase2_cost_frontier.png`, `archify-algorithms/03_cost_frontier.png`.
Regenerated with refined encoding: Phase 2 tables/figures, RQ1–RQ4 tables/reports/figures,
fairness + uncertainty + validity tables/figures, and all algorithm-table figures.

## 7. Limitations

- Historical documents (`gate_phase_2/3/4`, Phase 2 EDA §6, Part 3/Part 4 reports) cite
  legacy-encoding numbers; they are records of their time. Current values are the
  regenerated tables and §4 above. The Phase 4 gate's live-demo prediction (0.209)
  predates refined encoding and will differ when the demo is rerun.
- Encoding equivalence is empirical (training CV), not a proof that representations are
  identical for every estimator; LR regularization interacts with dropped complements.
- `International` exclusion assumes the audited complement rule
  (`Nacionality == 1`) continues to hold; the input schema still accepts the column.
- Fairness, calibration-tail, and SHAP caveats from Parts 3–4 are unchanged.
- This remains a research prototype, not a production decision system.

## 8. Verification

- `make encoding` exit 0 (training CV only; decision recorded in
  `experiments/runs/p3_encoding_v1-seed42/results.json`); regenerated runs
  `make phase2`, `make phase3`, `make fairness`, `make uncertainty`, `make validity`
  each exit 0 with locked-split hashes verified.
- Targeted tests: encoding (7), plotting cleanup (6), preprocessing/leakage/SHAP/API
  suites all pass; `plot_algorithm_tables.py` assertions pass against regenerated tables
  (LR macro-F1 0.893138, LR size 221, LR top |SHAP| 2.678700 log-odds,
  RQ2 0.802443/0.769890 unchanged).
- `make verify` exit 0: ruff check/format clean, mypy clean (37 files),
  structure/docs/secrets/repro/OpenCode checks pass, pytest **199 passed**
  (one unrelated Starlette deprecation warning). Two failures during development
  (mypy scale-token type; Phase 2 figure count 5→4 after deduplication) were fixed in
  code/tests, not by weakening checks.
