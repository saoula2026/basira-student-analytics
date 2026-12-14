# Tasks

Tasks are the backlog the agent works from. Status values: `todo | doing | blocked | done | proposed`.
A task may be started only if its dependencies are done and it belongs to the current phase (or is
explicitly approved).

## Phase 0 — Bootstrap (done)

### T-001 Repository + Git Flow
- Phase: 0 — Branch: main/develop — Status: done
- Goal: Initialize git, housekeeping files, `main`/`develop`, remote.
- Acceptance: branches exist; brief committed; `.gitignore` covers data/secrets/models.

### T-002 Phase 0 implementation plan
- Phase: 0 — Branch: feature/p0-plan — Status: done
- Goal: Document the branch graph, tasks, acceptance criteria, and risks.
- Acceptance: `docs/superpowers/plans/2026-12-12-basira-phase0-bootstrap.md` exists.

### T-003 Scaffold + verification tooling
- Phase: 0 — Branch: feature/p0-scaffold — Status: done
- Goal: Structure, pyproject, Makefile, tests, CI, pre-commit, check scripts.
- Acceptance: `make setup && make verify` exits 0 (placeholder tests allowed).

### T-004 Documentation split + governance
- Phase: 0 — Branch: feature/p0-docs — Status: done
- Goal: Split the brief into `docs/`, write `AGENTS.md`, `PROJECT_MEMORY.md`, provider and
  credentials docs, D-006..D-008.
- Acceptance: `make check-docs` passes; required docs present.

### T-005 OpenCode configuration
- Phase: 0 — Branch: feature/p0-opencode — Status: done
- Goal: Project `opencode.json` (agents/permissions/instructions), machine-level provider
  template, llama-swap provider entry; validate against the official schema.
- Acceptance: `make check-config` passes; `opencode debug config` resolves; no secrets.
- Dependencies: T-003.

### T-006 Optional local inference (llama-swap)
- Phase: 0 — Branch: feature/p0-opencode — Status: done (model deferred)
- Goal: `config/llama-swap/config.yaml`, systemd user unit, `swap-up/swap-down`; optional model
  download requires explicit approval.
- Acceptance: llama-swap starts and lists models; if a local model is installed, auto-swap and
  tokens/s + peak RSS are measured. Otherwise the gate records "deferred".
- Dependencies: T-005.

### T-007 Memory seeding
- Phase: 0 — Branch: feature/p0-gate — Status: done
- Goal: Seed the memory MCP graph and finalize `PROJECT_MEMORY.md`.
- Acceptance: entities `Basira`, `llama-swap (local lab)`, `opencode-setup` with relations.

### T-008 Phase 0 gate report
- Phase: 0 — Branch: feature/p0-gate — Status: done (awaiting human approval)
- Goal: Fresh `make verify` evidence, schema validation evidence, risks, Phase 1 proposal.
- Acceptance: `reports/gate_phase_0.md` committed; human approval requested; no phase transition
  before approval.

### T-009 Release v0.1.0 and push
- Phase: 0 — Branch: release/0.1.0 — Status: done
- Goal: Merge to `main`, tag `v0.1.0`, back-merge `develop`, push to GitHub.
- Acceptance: `git ls-remote origin` shows `main`, `develop`, tag; CI workflow present.

## Phase 1 — Dataset strategy (done)

### T-101 Select primary dataset
- Phase: 1 — Status: done
- Goal: Choose UCI Dropout & Academic Success (or justified alternative); record license,
  provenance, and target definition in `DATASET_STRATEGY.md`.
- Acceptance: decision entry + loader smoke test.

### T-102 Data audit + schema validation
- Phase: 1 — Status: done
- Goal: Types, missingness, duplicates, class balance, leakage candidates; pandera schema.
- Acceptance: audit report + tests.

### T-103 Unified schema and loaders
- Phase: 1 — Status: done
- Goal: `src/basira/data/loaders.py`, `mapping.py`, `validation.py` with typed APIs and tests.
- Acceptance: leakage-safety tests pass; loaders reproduce a fixed sample hash.

### T-104 Secondary dataset shortlist + mapping draft
- Phase: 1 — Status: done
- Goal: Shortlist OULAD or compatible dataset; draft mapping (no merge yet).
- Acceptance: mapping table + red-flag review in `DATASET_STRATEGY.md`.

### T-105 Phase 1 gate report
- Phase: 1 — Status: done (approved 2026-12-12)
- Goal: Fresh `make verify` and clean-clone evidence, limitations, and a Phase 2 proposal.
- Acceptance: `reports/gate_phase_1.md` committed; owner approval requested before Phase 2.

## Phase 2 — Methodology core (done)

### T-201 EDA + leakage review
- Phase: 2 — Status: done
- Goal: EDA notebook at the end-of-1st-semester prediction point; written leakage review.
- Acceptance: executed `notebooks/01_eda.ipynb`; `reports/phase2_eda.md`; cutoff guard tests.
- Spec: `docs/superpowers/specs/2026-12-12-phase2-methodology-design.md` §4.
- Implemented: `src/basira/reporting/{plots,eda}.py`; executed notebook writes
  `reports/figures/eda_*.png` + `reports/tables/phase2_eda_summary.csv`; report
  `reports/phase2_eda.md`; tests in `tests/unit/test_reporting_eda.py`.
- Owner-review fix: `make notebook` selects the project kernel and checks the raw CSV; the
  notebook now embeds figures and computed findings; `tests/unit/test_notebook_artifacts.py`
  guards executed/error-free/inline-figure output.

### T-202 Preprocessing pipeline + splits
- Phase: 2 — Status: done
- Goal: Train-only ColumnTransformer preprocessing; stratified 80/20 split (seed 42, test locked).
- Acceptance: leakage tests prove train-only fitting; splits deterministic.
- Implemented: `src/basira/pipelines/{splitting,preprocessing}.py`; tests in
  `tests/unit/test_splitting.py` and `tests/leakage/test_preprocessing_train_only.py`.

### T-203 Baselines LogReg → RF → XGBoost
- Phase: 2 — Status: done
- Goal: Baseline ladder (D-002) driven by `experiments/configs/phase2_baselines.yaml`.
- Acceptance: each model fits via shared pipeline API; no tuning on test.
- Implemented: `src/basira/models/baselines.py`, `experiments/configs/phase2_baselines.yaml`;
  tests in `tests/unit/test_baselines.py`.

### T-204 Metrics + stability + cost module
- Phase: 2 — Status: done
- Goal: All imbalance-aware metrics, repeated-CV stability, bootstrap CIs, FN:FP ratios 1/3/5/10.
- Acceptance: `make phase2` regenerates summary tables + Seaborn figures in one command.
- Implemented: `evaluation/{metrics,costs}.py`, `scripts/run_phase2.py`, `make phase2`;
  real run `phase2_baselines_v1-seed42` (2,904/726 split, 30 features) recorded in
  `reports/tables/phase2_*.csv` + `reports/figures/phase2_*.png` and discussed in
  `reports/phase2_eda.md` §6.

### T-205 Phase 2 gate report
- Phase: 2 — Status: done (approved by owner end-to-end continuation 2026-12-12)
- Goal: Gate evidence, honest limitations, Phase 3 proposal.
- Acceptance: `reports/gate_phase_2.md` committed; owner approval requested before Phase 3.
- Evidence: `make verify` 76 passed / 1 skipped at `36b4627`; fresh clone at `e16cd38` exit 0
  (59 passed / 6 skipped, ml modules skip on `.[dev]`); real run `phase2_baselines_v1-seed42`.

## Phase 3 — Research value (done, gate pending)

### T-301 RQ1 outlier experiments
- Phase: 3 — Status: done
- Goal: Isolation Forest vs PCA+DBSCAN vs no removal, train-fold-only detectors.
- Acceptance: repeated-CV table/figure/report with honest conclusion.
- Implemented: `src/basira/anomaly/outliers.py`, `scripts/run_rq1_outliers.py`, `make rq1`;
  conclusion: all policies within fold noise (Δ macro-F1 ≤ 0.001) — no removal improvement.

### T-302 RQ2 cross-dataset evaluation + shift report
- Phase: 3 — Status: done
- Goal: OULAD audit/cutoff loader, 5-feature harmonized transfer, distribution shift (no merge, D-004/D-016).
- Acceptance: 2×2 transfer table/figures/report with sensitivity for OULAD `Fail`.
- Implemented: `src/basira/data/{oulad,cross_dataset}.py`, `scripts/run_rq2_cross_dataset.py`, `make rq2`;
  transfer macro-F1 0.802 (UCI→OULAD) / 0.770 (OULAD→UCI) vs within 0.824 / 0.815.

### T-303 RQ3 cost frontier + selection rule
- Phase: 3 — Status: done
- Goal: Model-size/fit-time frontier and a documented selection rule; balanced-variant check on train CV.
- Acceptance: frontier table/figure/report; selection rule unit-tested.
- Implemented: `src/basira/evaluation/selection.py`, `scripts/run_rq3_cost.py`, `make rq3`;
  rule selects Logistic Regression (cheapest within 1 std of best CV macro-F1).

### T-304 RQ4–RQ5 SHAP analysis
- Phase: 3 — Status: done
- Goal: Global/local SHAP importance with refit-seed stability and non-causal actionability reading.
- Acceptance: importance/stability tables, global/local figures, combined report.
- Implemented: `src/basira/explain/shap_analysis.py`, `scripts/run_rq4_shap.py`, `make rq4`;
  approved-units dominates; refit rankings stable (Spearman ≥ 0.991).

### T-305 Phase 3 gate report
- Phase: 3 — Status: done (approved by owner "continue plan" instruction, 2026-12-13)
- Goal: Gate evidence, honest limitations, Phase 4 proposal.
- Acceptance: `reports/gate_phase_3.md` committed; owner approval requested before Phase 4.
- Evidence: `make phase3` end-to-end rerun (resumed after a server restart; tables identical);
  `make verify` 111 passed / 1 skipped at `92860e1`; fresh clone at `e3953e4` exit 0
  (59 passed / 13 skipped on `.[dev]`).

## Phase 4 — Product (done, gate pending)

### T-401 FastAPI service
- Phase: 4 — Status: done
- Goal: Report-table endpoints + train-only predictor with Pydantic I/O and tests.
- Acceptance: `TestClient` tests pass locally; endpoints skip cleanly without the `api` extra.
- Implemented: `src/basira/api/{app,schemas,service}.py`, `tests/api/test_app.py` (11 tests),
  `make api`; readiness validates inputs without fitting; unreadable data → health not-ready
  and predict 503 (QA regression test).

### T-402 Fairness screen + SHAP local cases
- Phase: 4 — Status: done
- Goal: Train-OOF subgroup screen (no extra test touch); committed local-case drivers.
- Acceptance: fairness CSV/figure/report; `rq4_local_cases.csv` served by the API.
- Implemented: `src/basira/evaluation/fairness.py`, `scripts/run_phase4_fairness.py`, `make fairness`;
  flag: scholarship-holder dropout recall 0.454 vs 0.847 on train OOF.

### T-403 React dashboard
- Phase: 4 — Status: done
- Goal: Overview / Performance / SHAP Explorer / Predict pages over the API.
- Acceptance: `npm run build` (tsc + Vite) passes; dev server serves the app.
- Implemented: `dashboard/` (Vite 5 + React 18 + TS, hand-written CSS/SVG, no router/chart deps),
  `make dashboard`; per-endpoint loading/retry, ARIA tabs, responsive table cards, grouped
  predictor form, sticky result, fairness disclosure. Owner-review fix: 30/30 headless-browser
  checks at 1440 px and 390 px (median 20.9%, higher-risk 75.1%, no clipping/overflow, no
  console errors); `npm audit --omit=dev` 0.

### T-404 End-to-end demo check
- Phase: 4 — Status: done
- Goal: Live API + dashboard smoke with the median demo profile.
- Acceptance: `/health`, `/summary`, SHAP/fairness endpoints and `POST /predict` succeed; build passes.
- Evidence: median profile predicted p=0.209 (label graduate) against the live API.

### T-405 Phase 4 gate report
- Phase: 4 — Status: done (**APPROVED by owner 2026-12-14**; gate closure note records M3–M5 as outstanding non-blocking observations; Phase 5 not started)
- Goal: Gate evidence, honest limitations, Phase 5 proposal.
- Acceptance: `reports/gate_phase_4.md` committed; owner approval requested before Phase 5.
- Evidence: `make verify` 127 passed at code HEAD `76cc6f4`; fresh clone at `76cc6f4` exit 0
  (62 passed / 14 skipped on `.[dev]`); `make notebook` exit 0 with 3 inline figures; 30/30
  headless-browser checks (median p=0.209, higher-risk 75.1%, mobile card tables and chart fit,
  partial-failure retry, no console errors); independent QA audit 34/34 (locked-split hashes,
  train-only corruption probe, fairness recomputation, API-vs-table diff). Owner manual review
  returned CHANGES REQUESTED; notebook/dashboard defects fixed and recorded in gate §2.2.

## Owner remediation — P2.1 validity & sensitivity (done)

### T-406 Feature validity + D-009 target sensitivity
- Phase: 4 remediation — Status: done
- Goal: Audit zero first-semester grades vs non-participation, engineered participation ratios,
  macroeconomic cohort indicators, near-duplicate profiles, and curricular correlation clusters;
  execute the deferred D-009 three-class and `Enrolled`-as-non-dropout sensitivity analyses.
- Acceptance: `make validity` regenerates committed tables/figures from the local raw CSV; the
  locked Phase 2 split is verified by hash; feature variants use training CV only; sensitivity
  targets are scored once on their own holdouts; no primary target or threshold changes.
- Implemented: `src/basira/data/validity.py`, `src/basira/evaluation/sensitivity.py`,
  `scripts/run_p2_validity.py`, `experiments/configs/p2_validity.yaml`, `make validity`;
  `build_model` feature-list override; `multiclass_metrics`; three-class and enrolled-as-negative
  target mappings; two sensitivity figures.
- Evidence: `make validity` exit 0 on the real CSV (4,424 audit rows; locked 2,904/726 split;
  15 tables + 2 figures committed under `reports/`); report `reports/p2_validity_sensitivity.md`;
  `make verify` exit 0 with the Part 3 tests.
- Key results: zero grades split into non-participation/failure states (100% Dropout for
  enrolled-without-evaluations vs 41.7% Graduate for no-enrollment); ratios give a small
  Random-Forest CV gain only; macro indicators are 10 cohort-level combinations; no exact duplicate
  profiles and `International` is redundant with `Nacionality`; three-class `Enrolled` recall
  0.270–0.440; broader binary macro-F1 0.819–0.839 vs primary 0.891–0.894.

## Owner remediation — P2.2/P2.3 fairness & explainability rigor (done)

### T-407 Expanded uncertainty, fairness gap tests, SHAP rigor
- Phase: 4 remediation — Status: done
- Goal: Expand bootstrap CIs beyond test macro-F1/PR-AUC; statistically analyze the
  scholarship-holder recall gap and low-prevalence subgroups; remove outcome-based RQ5 case
  selection; normalize and stress-test SHAP importance.
- Acceptance: locked test split untouched by fairness/explainability steps; all new intervals
  state their resampling unit; `make fairness`, `make rq4`, `make rq2`, and `make uncertainty`
  regenerate committed tables; tests cover the new helpers; `make verify` passes.
- Implemented: `src/basira/evaluation/{metrics,fairness,protocol}.py`,
  `src/basira/explain/shap_analysis.py`, `src/basira/data/cross_dataset.py`,
  `src/basira/reporting/plots.py`, `scripts/run_phase4_fairness.py`, `scripts/run_rq4_shap.py`,
  `scripts/run_rq2_cross_dataset.py`, `scripts/run_p2_uncertainty.py`,
  `experiments/configs/{phase4_fairness,phase3_rq4,phase3_rq2,p2_uncertainty}.yaml`,
  `make fairness|rq4|rq2|uncertainty`; new unit tests for bootstrap/paired/cost helpers,
  subgroup CI/calibration/gap utilities, normalized/bootstrap SHAP, transfer CIs, and the
  hash-verified Phase 2 protocol.

## Owner remediation — P3.1/P3.3 encoding & plotting cleanup (done)

### T-408 Refined encoding and plotting cleanup
- Phase: 4 remediation — Status: done
- Goal: Non-redundant default preprocessing (`drop='if_binary'`, ordinal handling,
  redundant-feature removal, clean Part 3 handling) decided on training CV with the locked
  test split scored only in final regenerated runs; unified plotting (canonical colors,
  single cost frontier, error bars, calibration/threshold views, SHAP scale labels).
- Acceptance: `make encoding` records the pre-registered adoption decision; downstream
  tables regenerated consistently; `make verify` passes with new encoding/plotting tests.
- Implemented: `src/basira/pipelines/preprocessing.py` (`encoding` refined/legacy),
  feature constants in `src/basira/features/prediction_point.py`,
  `src/basira/models/baselines.py`, `src/basira/reporting/plots.py` (`MODEL_COLORS`,
  calibration/threshold curves), `scripts/{run_p3_encoding,run_p2_uncertainty,run_rq4_shap,run_phase2,plot_algorithm_tables}.py`,
  `experiments/configs/p3_encoding.yaml`, `make encoding`; report
  `reports/p3_encoding_plotting.md`.
- Evidence: refined adopted (LR CV delta ~0.0000, width 234 -> 220); ratios not adopted;
  `make verify` exit 0 (see PROJECT_MEMORY).

## Owner remediation — P3.2 hybrid research workspace (done)

### T-409 CLI dedupe and five-notebook workspace
- Phase: 4 remediation — Status: done
- Goal: Move repeated runner boilerplate (args, YAML, hashing, path/split plumbing, JSON
  and markdown helpers) into `src/basira/cli_common.py`; provide executed narrative
  notebooks 01-05 backed by library calls and YAML configs while keeping `make verify`
  fast and green.
- Acceptance: migrated runners produce identical outputs; `make notebooks` executes all
  five notebooks; artifact guard covers the full set; `make verify` passes.
- Implemented: `src/basira/cli_common.py`; migrations in `scripts/run_{phase2,rq1,rq2,rq3,rq4,p2_validity,p2_uncertainty,p3_encoding,phase4_fairness}.py`;
  `notebooks/0{2,3,4,5}_*.ipynb`; `make notebooks`; guard tests in
  `tests/unit/test_notebook_artifacts.py`; report `reports/p3_hybrid_workspace.md`.
- Evidence: `make uncertainty` rerun byte-identical after migration; all notebooks executed
  via `make notebooks`; `make verify` exit 0 (see PROJECT_MEMORY).

## Owner remediation — P4 docs, gates, git flow & hygiene (done)

### T-410 Documentation reconciliation and merge plan
- Phase: 4 remediation — Status: done
- Goal: Reconcile statuses/metrics/paths across memory, roadmap, architecture, gates,
  RQ4 report, and Makefile with superseded records marked; remove personal/lab identifiers
  from tracked files without breaking repo checks; document a non-destructive merge/PR
  plan onto `develop` preserving all commits.
- Acceptance: `make verify` passes incl. check-docs/check-secrets; `git grep` finds no
  hostname/absolute local paths in tracked files; plan executed only on owner instruction.
- Implemented: gate banners (`reports/gate_phase_{0,2,3,4}.md`), ROADMAP/TASKS/MEMORY/
  ARCHITECTURE/Makefile reconciliation, notebook print sanitization + re-execution,
  hostname cleanup; report `reports/p4_docs_gates_hygiene.md` (merge plan with verified
  counts: 60 commits ahead of `origin/develop` including Part 7).
- Evidence: `make verify` exit 0 (see PROJECT_MEMORY). No push/PR/merge performed.

## V2 — Research track (owner-approved 2026-12-14, D-025; strategy: `reports/v2_execution_strategy.md`)

V1 immutable from checkpoint tag `v2-checkpoint-preimpl-2026-12-14` (`e8cfb38`).
Primary V2 evaluation is train-only nested/cross-fitted OOF; the 726-row set is
classified potentially compromised/uncertain and is not used for V2 fitting,
selection, calibration, or primary claims.

### T-501 Stage A/B — Strategy, decisions, checkpoint (done)
- Phase: V2 — Status: done
- Goal: GitHub checkpoint + `reports/v2_execution_strategy.md` + D-025 + this section.
- Acceptance: branch/tag pushed and verified remotely; V1 artefacts untouched.

### T-502 Stage C — OOF persistence + cross-fitted calibration helpers (to do)
- Phase: V2 — Status: done
- Goal: Persist row-linked OOF predictions (`v2_oof_predictions.csv`); add cross-fitted
  Platt/threshold helpers to `fairness.py`; leakage tests prove held-out-fold invariance.
- Acceptance: persisted scores reproduce V1 fairness screen exactly; `run_phase4_fairness.py` unchanged; tests pass.

### T-503 Stage D — Scholarship Holder diagnosis + decision gate (to do)
- Phase: V2 — Status: done (gate: PROCEED to Stage E)
- Goal: Distributions, conditional SHAP, feature-block ablations, outlier profiles,
  ranking/calibration by subgroup; `reports/v2_fairness_diagnosis.md` with mandatory gate verdict.
- Acceptance: facts/evidence/hypotheses separated; proceeding justified or redirect recorded.

### T-504 Stage E — Equal-budget interventions and comparison (to do)
- Phase: V2 — Status: done (no intervention adopted; see v2_model_comparison.md verdict)
- Goal: Nested/cross-fitted calibration, class weighting, encoding variants, 6-candidate
  pre-registered tuning per model, paired CIs, latency/size/fit-time; `reports/v2_model_comparison.md`.
- Acceptance: subgroup thresholds diagnostic only; adoption judged under the cost rule.

### T-505 Stage F — OULAD transfer formalization (to do)
- Phase: V2 — Status: done
- Goal: Data dictionary, confidence-graded mapping, transfer calibration, subgroup transfer,
  diagnostic recalibration; `reports/v2_transfer.md`. No merge.
- Acceptance: every mapping graded; five-feature limitations stated.

### T-506 Stage G — Robustness evaluation (to do)
- Phase: V2 — Status: done
- Goal: Product-level omission/unknown handling vs model-level noise/unknown degradation curves;
  `reports/v2_robustness.md`.
- Acceptance: degradation tables committed; product/model claims separated.

### T-507 Stage H — Product contract and release readiness (to do)
- Phase: V2 — Status: done (additive contract; gate addendum appended)
- Goal: Additive API fields (`near_threshold`, `unsupported_features`), dashboard
  probability-vs-policy surfacing (EN/AR/RTL/dark preserved), gate addendum.
- Acceptance: contract tests RED→GREEN; complete-profile predictions unchanged; build passes.

### T-508 Final V2 gate report (to do)
- Phase: V2 — Status: done (`reports/v2_final_execution_report.md`)
- Goal: `reports/v2_final_execution_report.md` + V1-integrity re-verification vs checkpoint tag.
- Acceptance: stages, configs, results/uncertainty, tests, commits, limitations, recommendations.

## Phase 5 — Documentation & polish (owner-approved scope: ROADMAP Phase 5 + gate §6)

### T-601 README polish + 15-minute stranger test
- Phase: 5 — Status: done
- Goal: README with architecture, results, screenshots, limitations; timed fresh-clone
  stranger test (clone → verify → demo build) recorded in the Phase 5 final report.
- Acceptance: status/decision ranges current; results + screenshots + limitations present;
  guard test `tests/unit/test_phase5_docs.py` green.

### T-602 Dashboard screenshots + browser QA
- Phase: 5 — Status: done
- Goal: Live captures of all four tabs (EN), Arabic RTL, dark theme, mobile; interaction
  checks (tabs, language/theme toggles, Predict submit) via headless browser.
- Acceptance: PNGs committed under `reports/figures/phase5_screenshots/`; closes the
  M3 browser-QA part of the Phase 4 review (clean-clone aspect via T-601).

### T-603 Docs finalization (MODEL_SELECTION / ARCHITECTURE / DECISIONS)
- Phase: 5 — Status: done
- Goal: Finalize implemented selection rule + V2 outcomes; correct ARCHITECTURE tree/tech
  to shipped reality; decision index current through D-026.
- Acceptance: guard test green; no invented components/dependencies claimed.

### T-604 Fairness follow-up decision
- Phase: 5 — Status: done (D-026)
- Goal: Decide scope-or-defer for a dedicated subgroup study; align dashboard copy.
- Acceptance: D-026 recorded (diagnosed-and-tested via V2 D/E; no subgroup thresholds);
  dashboard disclosure verified present and accurate (no copy change required).

### T-605 Phase 5 gate + final report
- Phase: 5 — Status: done
- Goal: `reports/v2_phase5_final_report.md` + gate assessment (PASS / PASS WITH
  NON-CRITICAL ISSUES / BLOCKED); roadmap/tasks/memory synchronized.
- Acceptance: full `make verify` + dashboard build green at HEAD; V1 integrity intact;
  branch pushed; Phase 6 not started.
