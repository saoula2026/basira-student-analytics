# Phase 2 — Methodology Core: Design Spec

- Date: 2026-12-12
- Status: proposed (owner decisions locked 2026-12-12; pending spec review)
- Inputs: `reports/gate_phase_1.md` §3–§4, D-002, D-004, D-009, `src/basira/data/loaders.py`
- Scope: Phase 2 only (ROADMAP: EDA/leakage review, preprocessing + splits, baselines
  LogReg → RF → XGBoost, metrics + stability + cost module).

## 1. Goal

Reproducible model comparison at an explicit prediction point: given student data available
**at the end of the 1st semester**, predict binary **Dropout (1) vs Graduate (0)** on UCI #697
(n=3,630 after excluding `Enrolled`, D-009), with leakage-safe pipelines, imbalance-aware
metrics with uncertainty, cost-aware ranking, and figures/tables that regenerate from one
command.

## 2. Locked decisions (owner, 2026-12-12)

1. **Prediction point: end of 1st semester.** Features available then are used; anything
   measured during the 2nd semester is excluded (see §3).
2. **All metrics reported** (not one primary): macro-F1, PR-AUC, ROC-AUC, balanced accuracy,
   per-class precision/recall/F1, recall at precision ≥ 0.50, confusion matrix, accuracy
   (context only). Model discussion leads with macro-F1 + PR-AUC. Figures use **Seaborn**.
3. **Cost matrix: relative FN:FP ratios** 1:1, 3:1, 5:1, 10:1 as sensitivity analysis;
   no invented currency values.
4. Fixed seed 42 (`src/basira/config.py`), test set touched once for the final comparison,
   preprocessing fitted on train only (project rules).

## 3. Prediction point and feature cutoff

- Include: the 24 non-curricular features (demographics, socioeconomic, application,
  macroeconomic) **plus** the 6 `Curricular units 1st sem` columns = **30 features**.
- Exclude: the 6 `Curricular units 2nd sem` columns (credited, enrolments, evaluations,
  approved, grade, without evaluations) — measured after the prediction point.
- New API in `src/basira/features/` (e.g. `prediction_point.py`): named feature groups
  `PRE_SEMESTER_FEATURES`, `FIRST_SEMESTER_FEATURES`, `SECOND_SEMESTER_FEATURES`,
  `PREDICTION_POINT_FEATURES` (30), `EXCLUDED_AFTER_CUTOFF` (6). Loader gains an opt-in
  cutoff parameter; default behavior of `load_uci697_dropout` stays unchanged for Phase 1
  compatibility unless tests are updated in the same change.
- Automated guard (tests/leakage): the Phase 2 entry point asserts no excluded column is
  present in model features; a synthetic 2nd-semester column injected post-cutoff must raise.

## 4. Tasks and deliverables

### T-201 EDA + leakage review
- `notebooks/01_eda.ipynb` (exploration only): distributions by target, missingness (0
  expected, re-verify), class balance, numeric-vs-target and categorical-vs-target views,
  correlation structure, the 12 timing-sensitive columns with cutoff rationale.
- Written leakage review (in the notebook + `reports/phase2_eda.md` summary): prediction
  point justification, remaining risks (e.g. 1st-semester grades are post-treatment relative
  to enrollment but pre-outcome; macroeconomic columns are cohort-level, not student-level).
- Counts view of the excluded `Enrolled` group (794) for disclosure; 3-class/sensitivity
  modeling is explicitly deferred to a later experiment (not Phase 2 scope).

### T-202 Preprocessing pipeline + splits
- `src/basira/pipelines/preprocessing.py`: sklearn `ColumnTransformer` —
  numeric: median imputation (+ scaling only where the estimator needs it, LogReg);
  categorical: most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
  Column typing comes from the pandera schema dtypes, not ad-hoc lists.
- `src/basira/data/splits.py` (or pipelines module): stratified 80/20 train/test split,
  seed 42, test locked; train/validation via stratified 5-fold CV inside train only.
- Leakage tests: scaler/imputer statistics equal train-only values; split sizes and class
  ratios deterministic; refit on train+test must change fitted statistics (guard proof).

### T-203 Baselines LogReg → RF → XGBoost (D-002 order)
- `src/basira/models/baselines.py`: factories returning estimator + preprocessing pipeline:
  LogisticRegression (max_iter=1000), RandomForest (n_estimators=300, seed 42),
  XGBoost (n_estimators=300, learning_rate=0.05, max_depth=4, seed 42). Exact values live
  in the experiment config (§6), not hidden in code.
- No hyperparameter tuning on test; any tuning uses train CV only and is recorded.
- Class weighting: default (None) for the headline run; `class_weight="balanced"` (LogReg/RF)
  recorded as a config variant only if the stability results justify its cost — decided in
  the implementation plan from T-201 findings, not silently.

### T-204 Metrics + stability + cost module
- `src/basira/evaluation/metrics.py`: `compute_metrics(y_true, y_score, threshold)` returning
  all metrics in §2 item 2; recall-at-precision≥0.50 uses a threshold chosen on train CV
  out-of-fold predictions, then applied once to test.
- Stability: 3×5 repeated stratified CV (seeds 42/43/44) on train → mean ± std per metric per
  model; bootstrap CI on test (2,000 resamples, seed 42) for macro-F1 and PR-AUC.
- `src/basira/evaluation/costs.py` + frontier: cost = FP + ratio·FN for ratios 1/3/5/10,
  normalized per 1,000 students; table + performance-vs-complexity frontier
  (complexity = train time and fitted size proxy recorded per run). No causal claims.
- `src/basira/reporting/plots.py`: Seaborn/matplotlib figures — EDA distributions,
  ROC + precision-recall curves, confusion-matrix heatmaps, metrics-with-CI bars,
  cost frontier. PNGs to `reports/figures/`, tables (CSV + Markdown) to `reports/tables/`.

## 5. Reproducibility contract

- One command regenerates the comparison: `scripts/run_phase2.py --config
  experiments/configs/phase2_baselines.yaml` writes results under
  `experiments/runs/<run_id>/` (not committed) plus committed tables/figures summaries in
  `reports/` as specified by the implementation plan.
- Every run records: config hash, seed, split indices hash, per-fold metrics, test metrics,
  timings. `make verify` must stay green throughout (structure/docs checks updated if new
  top-level artifacts are added — none planned beyond existing dirs).

## 6. Dependencies (require DECISIONS entry D-013 at implementation)

- Add `matplotlib` + `seaborn` to the `ml` extra (owner-requested plotting stack).
- Add `nbconvert` to the `dev` extra solely to execute `notebooks/01_eda.ipynb` locally
  and embed outputs; no Jupyter server dependency in CI.
- No other new dependencies; XGBoost/SHAP already in `ml` (SHAP itself is Phase 3 scope).

## 7. Testing

- Unit: metric known-value cases (perfect, constant, inverted scores), cost ratios,
  feature-group contents (exact column names, no 2nd-semester names).
- Leakage: cutoff guard (§3), train-only fitting (§4 T-202), test-set single-touch by
  construction (evaluation function takes pre-split arrays; no refit path).
- Integration: end-to-end synthetic-fixture run of `run_phase2` at small scale
  (fast, in `make verify`); real-data run is a documented manual step (raw CSV gitignored).

## 8. Non-goals / deferred

- No SHAP/explainability (Phase 3, RQ4–RQ5), no API/dashboard (Phase 4), no dataset merge
  or OULAD modeling (D-004; Phase 3 RQ2), no deep learning (D-002), no `Enrolled`
  sensitivity modeling (§4 T-201), no causal interpretation of any feature effect.

## 9. Risks

- Small n (3,630) → wide CIs; report them, avoid ranking noise as findings.
- 1st-semester features may dominate; that is the prediction point working as intended,
  and the application-time sensitivity is the documented alternative (§3), not a Phase 2 run.
- Seaborn/matplotlib add install weight to `ml`; kept out of core deps for that reason.
