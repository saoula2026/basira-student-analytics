# PROJECT MEMORY — Basira

_Last updated: 2026-12-14 by agent (V2 Stages A-H complete on `feature/p2-methodology-design`: train-only nested evaluation, no intervention adopted, additive product contract; final report `reports/v2_final_execution_report.md`. Phase 5 complete (PASS WITH NON-CRITICAL ISSUES; `reports/v2_phase5_final_report.md`). Phase 6 not started)._

## 1. Identity
- Name: Basira (بصيرة) — Cost-Aware, Explainable Student Analytics Framework
- Positioning: production-oriented research prototype (NOT production-ready)
- Owner: Youcef
- Stack: Python 3.12 (uv), pandas/scikit-learn/XGBoost/SHAP, FastAPI, React + TypeScript
- Repo: `basira-student-analytics` — `git@github.com:saoula2026/basira-student-analytics.git`

## 2. Philosophy (do not drift)
- Simple-first; escalate complexity only with justified, measured gain.
- Outlier handling and dataset merging are experiments, not defaults.
- Explain every prediction; no causal claims.
- Honest about small data and limitations.
- Model-agnostic: OpenCode is the only LLM gateway; no provider/model dependency in code.

## 3. Current state
- Phase: 5 (Documentation & polish) — **complete 2026-12-14**: README/MODEL_SELECTION/
  ARCHITECTURE/DECISIONS finalized (D-026 fairness decision), 8 live dashboard screenshots
  + browser QA (M3 browser part closed), timed stranger test ≈12.3 min, dev-clone test-guard
  regression found+fixed (`fde1eb9`). Gate: PASS WITH NON-CRITICAL ISSUES (M4/M5 + no GIF
  remain documented). Phase 6 not started — requires separate owner instruction.
- Done: UCI #697 selected (D-009), audit + strict pandera schema, unified loader/mapping/
  validation APIs with leakage-safety tests, OULAD mapping draft (no merge), consolidated QA
  report (`reports/qa/qa_report.json` + HTML), clean-clone `make verify` (exact HEAD 6034ff1
  re-verified: setup+verify exit 0, 43 passed / 1 skipped).
- Phase 2 design spec + implementation plan done (prediction point = end of 1st semester; all
  metrics; relative FN:FP ratios 1/3/5/10); Task 1 deps done (D-013); Task 2 prediction-point
  cutoff API + loader `apply_cutoff=True` (30 features) done with unit/leakage tests.
- Task 3 stratified splits + train-only preprocessing done (T-202) with leakage tests; `ml`
  extra installed (scikit-learn 1.10.0, xgboost 3.4.1, seaborn 0.13.2, shap 0.54.1).
- Task 4 numpy-only metrics (all §2 metrics, threshold selection, bootstrap CIs) + FN:FP cost
  table done with unit tests.
- Task 5 baseline factory (LogReg/RF/XGBoost) + `experiments/configs/phase2_baselines.yaml`
  done with guarded fit/predict tests.
- Task 6 Seaborn EDA reporting + executed notebook + `reports/phase2_eda.md` done (T-201);
  `ipykernel` added to `dev` for nbconvert execution (D-015).
- Task 7 orchestrator `run_phase2.py` + `make phase2` + synthetic integration test done;
  factory params now override built-in defaults.
- Task 8 real run `phase2_baselines_v1-seed42` done: 2,904/726 split, 30 features, macro-F1
  0.891–0.894 (CIs overlap), PR-AUC 0.943–0.951; tables/figures committed and discussed in
  `reports/phase2_eda.md` §6.
- Phase 2 implementation complete; gate report `reports/gate_phase_2.md` written and approved
  by the owner's end-to-end continuation instruction (2026-12-12).
- Phase 3 (RQ1–RQ5) implementation complete: RQ1 outlier removal shows no gain beyond fold noise;
  RQ2 OULAD cross-dataset transfer drops modestly with no merge (D-004/D-016); RQ3 selects Logistic
  Regression under the cheapest-within-1-std rule; RQ4/RQ5 SHAP is stable across refit seeds with
  first-semester approved units dominant and explicit non-causal caveats.
- Phase 3 gate report `reports/gate_phase_3.md` written and approved by the owner's
  "continue plan" instruction (2026-12-13). Reproduce all RQs with
  `uv pip install -e ".[dev,ml]" && make phase3` (raw UCI/OULAD CSVs required locally).
- V2 research track complete (2026-12-14, D-025): checkpoint tag `v2-checkpoint-preimpl-2026-12-14`;
  Stages A-H executed train-only nested/cross-fitted (726-row set classified potentially
  compromised/uncertain, never scored by V2). Diagnosis: holder gap is a ranking limitation
  (ROC-AUC 0.83 vs 0.94, all strategies); equal-budget comparison adopts nothing over baseline
  LR (only calibrated-RF Brier gain, rejected on cost 37.9MB vs 8.9KB). Transfer calibrated
  honestly (zero-shot macro-F1 0.802, ECE 0.108). Robustness measured; Stage H additive
  contract (`near_threshold`, `unsupported_features`) with bit-identical complete profiles.
  `make verify` 297 passed. Final: `reports/v2_final_execution_report.md`.
- Phase 4 (T-401–T-405) implementation complete: FastAPI over committed report tables +
  train-only LR predictor (`make api`), train-OOF fairness screen flagging a scholarship-holder
  recall gap (0.454 vs 0.847), React dashboard (Overview/Performance/SHAP/Predict,
  `make dashboard`), live demo verified (median profile p=0.209). See D-017.
- Phase 4 gate report `reports/gate_phase_4.md` — **APPROVED by owner 2026-12-14** (closure
  note appended; Phase 5 not started).
  Demo: `uv pip install -e ".[dev,ml,api]"`, local UCI CSV at `data/raw/uci_697/data.csv`,
  then `make api` + `make dashboard` in two terminals.
- Independent QA audit (2026-12-13): 34/34 deep checks — locked split hashes match Phase 2,
  corrupted-test train-only probe leaves p unchanged, fairness recomputation exact, API serves
  tables verbatim, error paths/CORS/503 pass, headless browser exercises all four tabs,
  `npm audit --omit=dev` 0. Fixed `/health` 500 + training side effect (`7ef3289`), Predict-page
  fairness disclosure and form/bar hardening (`25ba7d8`). `make verify` 124 passed at `25ba7d8`;
  fresh clone at `25ba7d8` setup+verify exit 0 (59 passed / 14 skipped).
- Owner manual review returned CHANGES REQUESTED (2026-12-13): plain notebook execution failed
  (`ModuleNotFoundError: basira` with the system kernel, only the undocumented `JUPYTER_PATH`
  command worked); dashboard had all-or-nothing loading, mobile table clipping/collapsed
  captions, a clipped cost chart, a 30-field wall, no ARIA tabs, stale results, and a saturated
  100% preset. Fixed at code HEAD `76cc6f4`: `make notebook` + inline EDA + guard test; dashboard
  `Promise.allSettled`/retry/skeletons, responsive cards, compact mobile SVG chart, grouped
  form, ARIA tablist, design tokens, higher-risk preset 75.1%. `make verify` **127 passed**;
  fresh clone at `76cc6f4` 62 passed / 14 skipped; `make notebook` exit 0 (3 inline figures);
  30/30 browser checks at 1440/390; `npm audit --omit=dev` 0. Gate §2.2 records the evidence;
  **still awaiting owner APPROVED / CHANGES REQUESTED — no Phase 5 started**.
- Owner remediation Parts 1–7: Part 1 (`3c192a6`) fixed RQ1 test contamination; Part 2
  (`010ee7d`) added train-CV tuning, calibration metrics, and threshold reconciliation; Part 3
  (P2.1) adds `make validity` + `reports/p2_validity_sensitivity.md` (zero-grade/participation
  validity, ratio and macro ablations, duplicate/redundancy checks, and the deferred 3-class and
  `Enrolled`-as-non-dropout sensitivity analyses). Part 4 (P2.2/P2.3, D-018) adds expanded
  bootstrap CIs, paired model-difference and cost intervals (`make uncertainty`), train-OOF
  fairness gap tests/calibration/threshold curves across all three models, and outcome-free RQ5
  cases with normalized SHAP shares plus bootstrap/CV-fold stability. Part 5 (P3.1/P3.3, D-019)
  makes the refined encoding the default (`drop="if_binary"`, ordinal `Application order`,
  redundant `International` excluded; width 234→220; adopted on training CV only, ratios not
  adopted) and unifies plotting (canonical `MODEL_COLORS`, single RQ3 cost frontier,
  calibration/threshold views, SHAP scale labels); Phase 2–4 tables regenerated accordingly
  (historical gate numbers superseded). Part 6 (P3.2, D-020) centralizes runner CLI
  boilerplate in `src/basira/cli_common.py` (all 9 runners migrated; uncertainty rerun
  byte-identical) and adds executed notebooks 02–05 beside `01_eda.ipynb`
  (`make notebooks`; guard covers all five; verify never executes notebooks).
  Part 7 (P4, D-021) reconciles docs/gates (status banners, superseded legacy-encoding
  records marked), sanitizes tracked lab/absolute-path identifiers, and documents a
  non-destructive merge-commit PR plan onto `develop` (60 commits incl. Part 7; no
  push/PR/merge performed).
  Primary target/model ladder unchanged; Phase 4 gate
  still awaiting owner approval — no Phase 5 (roadmap) started.

## 4. Locked decisions
- D-001: Project name = Basira
- D-002: Primary models = LogReg → RF → XGBoost; Autoencoder optional/last
- D-003: PCA before DBSCAN for anomaly detection; compare with Isolation Forest
- D-004: Merge datasets only as a separate experiment with documented mapping
- D-005: Claim "production-oriented research prototype"
- D-006: Model-Agnostic Hybrid Architecture — OpenCode exclusive LLM gateway; no provider
  dependency in application code; config is the source of truth; local inference optional
- D-007: Credentials via env/file references only; multi-key via distinct provider IDs;
  rotation without code changes; secret scanning enforced
- D-008: Quality-first routing — capable models for complex tasks, documented manual fallback,
  no automatic downgrade, no custom router
- D-009: Primary dataset UCI #697, binary Dropout-vs-Graduate target (Enrolled excluded)
- D-010..D-018: core deps, pandera schema, evidence QA reports, OpenCode 2.5.1 compat,
  notebook kernel, OULAD cross-eval protocol (no merge), Phase 4 demo architecture,
  fairness/explainability/uncertainty rigor — see `docs/DECISIONS.md`
- D-019: Refined default encoding (width 220; legacy opt-out), canonical plotting
- D-020: Shared `cli_common` runner helpers + five-notebook workspace

## 5. Open questions
- Resolved: primary dataset (UCI #697, D-009); secondary = OULAD cross-evaluation only;
  headline metric = macro-F1 with full imbalance-aware suite; costs = relative FN:FP
  ratios 1/3/5/10 (no institutional cost claim).
- Which paid provider keys will be connected (OpenRouter/DeepSeek/Gemini/OpenAI/Anthropic)?
  Machine-level OpenCode config only; never in this repo.
- Install the tiny local model for llama-swap now or defer? (currently deferred)
- Roadmap Phase 5 (docs polish/video) and Phase 6 (optional production) — not started;
  start only on owner instruction after the Phase 4 gate decision.

## 6. Known risks
- Small dataset → high variance; always report CIs.
- Data leakage via preprocessing before split.
- Merge may introduce domain shift or label leakage via source column.
- SHAP misread as causality.
- Lab hardware: 5.2 GB RAM, no GPU → local LLM inference is slow; OpenCode + MCPs may exhaust
  memory. Local inference is optional; measure before relying on it.
- Free cloud models change frequently → keep model IDs in config/docs only, never in code.

## 7. Conventions & commands
- `make setup | test | lint | format | typecheck | verify | verify-fast`
- `make check-docs | check-structure | check-secrets | check-repro | check-config`
- `make swap-up | swap-down | bench-local` (optional local inference)
- Seeds in `src/basira/config.py` (`SEED = 42`)
- Experiments: `experiments/configs/*.yaml` → `experiments/runs/` (runs not committed)
- Notebooks: `make notebook` (D-015; sets `JUPYTER_PATH` so nbconvert uses the project kernel,
  checks the raw CSV, and writes executed outputs in place); guard test
  `tests/unit/test_notebook_artifacts.py`.
- OpenCode: `/models` (session model), Tab (agents), `@review`/`@research`, `opencode -m`
- Infra: OpenCode 2.5.1 (v1 `provider`/`agent` config accepted; D-014), llama-swap v282 installed
  user-level, Python 3.12 via uv, git remote via SSH.

## 8. Session log (append newest at top)
- 2026-12-14 — Phase 5 executed end-to-end (T-601..T-605) after Phase 4 approval:
  docs finalized (README results/screenshots/limitations, MODEL_SELECTION implemented
  rule + V2 outcomes, ARCHITECTURE corrected to shipped reality, D-026 fairness
  decision), guard test `test_phase5_docs.py` (RED->GREEN), 8 Playwright live
  screenshots (EN tabs, Predict submit 20.0%, AR RTL, dark, mobile; 0 console errors),
  timed stranger test (local-path clone @ca61c7d: setup 163s + ml/api install 553s +
  build 8s ~= 12.3min < 15min criterion, caches warm disclosed). Independent QA caught
  dev-only clone verify failure (missing sklearn importorskip in V2 tests) — fixed
  test-only (`fde1eb9`); clone then 178 passed/32 skipped. Final:
  `reports/v2_phase5_final_report.md` — PASS WITH NON-CRITICAL ISSUES (M4/M5 remain,
  no GIF/video). Phase 6 not started; no merge performed.
- 2026-12-14 — Phase 4 APPROVED by owner after evidence-based review (reviewer
  recommendation: APPROVED; minor findings M1-M5). Documentation-only cleanup commit:
  M1 corrected (largest macro-F1 point gain = weighted RF +0.0029; no-adoption
  conclusion unchanged), M2 corrected (recalibration MCE worsened 0.318->0.340),
  M3-M5 recorded outstanding in gate closure note + final-report addendum (current-HEAD
  browser/clean-clone visual QA outstanding; selectable-but-unsupported dropdown codes
  vs locked-train support; equal budget = candidate effort, not wall-clock). No model/
  pipeline/config/data/V1 changes. Phase 5 NOT started; merge is a separate decision.
- 2026-12-14 — V2 full execution complete (Stages A-H + final gate, D-025, commits
  `d9c46d6..86462bb` + final): Phase 0 checkpoint pushed (tag + branch @ `e8cfb38`);
  strategy in `reports/v2_execution_strategy.md`. Stage C persisted row-linked OOF
  (exact V1 reproduction) + cross-fitted Platt/threshold leakage tests. Stage D
  diagnosed holder disparity (ranking loss; scholarship ablation gap -0.395->-0.326;
  holder dropouts never outlier-flagged) — gate PROCEED recorded. Stage E nested
  equal-budget comparison (13 strategies): no intervention adopted (all macro-F1
  paired CIs cross 0; calibrated-RF Brier gain rejected on cost). Stage F formalized
  OULAD transfer (dictionary, confidence grades, ECE 0.108 zero-shot). Stage G
  robustness curves + all-unknown-categorical silent-p~0 hazard found. Stage H
  additive contract (near_threshold/unsupported_features EN/AR notices; probabilities
  bit-identical). V1 integrity verified vs checkpoint tag (append-only diffs).
  `make verify` 297 passed; dashboard build clean; npm audit 0. Final report:
  `reports/v2_final_execution_report.md`. Phase 4 gate approval still pending — no Phase 5.
- 2026-12-14 — Dashboard remediation Part 4 (owner single-pass ultra execution, all pillars):
  backend contract hardened without touching weights/splits — omitted/null optional features
  (family quals/occupations + macro) filled with locked-train baselines computed in
  `Predictor._ensure_pipeline`, reported as `imputed_features/count`; core missing/null,
  unknown and post-cutoff keys are clean 422s; integral codes coerced; unseen codes safe via
  `handle_unknown="ignore"` (D-024). Frontend: 11 categorical fields are now verified UCI
  codebook `<select>` dropdowns (`codebook.ts` from the official UCI variables API,
  cross-checked vs the 4,424-row CSV; Gender 1=male/0=female); optional fields have
  "Not provided — use dataset baseline" toggles inside collapsible family/context groups;
  result panel shows server-confirmed imputed-count precision notice; standalone fairness
  box replaced by one-line advisory. Full Arabic for Overview/Performance/Explanations,
  components/charts, coded localized API errors, connection-partial plural grammar
  (1/2/3-10/11+), SHAP feature labels. Tests: `tests/api/test_predict_contract.py` (10,
  RED first) + `tests/unit/test_dashboard_part4_full.py`; earlier guards updated for
  relocation. Real-data round-trip verified (complete 0.6563; 3 omitted imputed 0.5536;
  unseen Course 0.9084). `make verify` 263 passed. Dashboard remediation Parts 1–4 complete;
  Phase 4 gate approval still pending — no Phase 5.
- 2026-12-14 — Dashboard remediation Part 3 (owner-approved, one part per turn): Arabic
  RTL + English and light/dark themes scoped to the dashboard root wrapper (`.dash-root`
  carries `lang`/`dir`/`data-theme`; `index.html` untouched). New `i18n.ts` dictionary +
  `preferences.tsx` (localStorage `basira-lang`/`basira-theme`, system-scheme initial
  theme); top-bar language/theme controls; Predict fully localised incl. Arabic feature
  labels/hints/options and bilingual validation messages (`features.ts` `lang` param);
  pill label localised from `ConnectionStatus.kind` with the layer consumed as-is
  (connection guard updated). Dark mode = scoped override block (tokens + tinted-surface
  overrides, light theme untouched); RTL via logical properties + targeted overrides
  (skip-link, threshold marker via `--cutoff-pos`, table row shadows) and RTL-aware tab
  arrow keys. Overview/Performance/Explanations + API error strings remain English until
  Part 4 (D-023). Guard `tests/unit/test_dashboard_part3_rtl_dark.py` (RED first; Part 2/
  connection guards updated for the i18n relocation). Part 4 NOT started.
- 2026-12-14 — Pre-Part-3 focused step (owner instruction, hard stop before Part 3):
  extracted Part 2's scattered App.tsx status logic into the explicit pure pipeline layer
  `dashboard/src/connection.ts` (`deriveConnectionStatus`, `ConnectionStatus/Kind`,
  `PredictorAvailability`, `UNREACHABLE_THRESHOLD`) with a header comment pinning its exact
  position (`api.ts` -> `data.ts/useDashboardData` -> `connection.ts` -> `App.tsx` ->
  `Predict.tsx`), what it does (hook outputs -> pill/retry/predictor state; no fetching,
  no `/health` call), and why it matters (unreachable vs unavailable cannot be conflated).
  App now only renders the derived object; behaviour preserved. Guard
  `tests/unit/test_dashboard_connection_layer.py` (RED first). Part 3 NOT started.
- 2026-12-14 — Dashboard remediation Part 2 (owner instruction: Step A verify Part 1 +
  API status, then Part 2 only): Step A confirmed Part 1 (`a041e21`+`ecf2c47`, guard tests
  + build green) and found the summary-failure state mislabelled as scorer-unavailable
  with raw setup paths, and `predict()` echoing backend `detail` (absolute paths) to users.
  Part 2: `api.ts` maps failures to plain messages (unreachable/503/422/other, detail never
  shown); App passes `unreachable`+retry to Predict and gains a top-bar Retry when endpoints
  fail (`role=status` pill); backend `PredictorUnavailable` messages drop the absolute path;
  plain copy across Predict (defaults, fairness, result/demo-cutoff labels, caveat), App
  tab/chips/footer, preset text, Overview fairness/predictor card, ErrorBox hint (D-022
  follow-up). Guard `tests/unit/test_dashboard_part2_cleanup.py` (RED first). Parts 3–4 NOT
  started.
- 2026-12-14 — Dashboard remediation Part 1 completion (stray-file step, owner re-issued
  Part 1): removed the untracked repo-root `Predict.tsx` stale copy (no `Predict.jsx`
  exists; verified nothing imports/builds it — only `App.tsx` → `./pages/Predict`,
  tsconfig `include` is dashboard `src`, Vite entry `/src/main.tsx`; `git ls-files`
  empty, and it differed from the current dashboard file after `a041e21`). Range/scale
  guidance + validation from `a041e21` re-audited against the re-issued Part 1 and kept
  (no pass-mark claim asserted: not documented for the 0–20 scale). Dashboard build +
  `make verify` 225 passed after removal. Parts 2–4 NOT started.
- 2026-12-14 — Dashboard remediation Part 1 of 4 (owner ultra-prompt, one part per turn):
  manual input stays primary; `features.ts` gains hard scale bounds (semester grade 0–20,
  previous/admission grades 0–200, non-negative integer counts/codes) + full-dataset
  observed-range warnings (`validateFeatureValue`/`rangeWarning`); Predict shows inline
  errors/warnings with `aria-describedby`/`aria-invalid`, submit-time role=alert validation
  and percentage-conversion messages (backend has no range checks — verified in
  `api/schemas.py`/`service.py`); Predict/App copy now uses general latest/completed-semester
  framing while API `name:` keys and Overview/Explanations result wording stay accurate
  (D-022). Guard `tests/unit/test_dashboard_predict_ranges.py` (RED first). `make verify` +
  dashboard build evidence in the Part 1 report. Parts 2–4 NOT started — awaiting owner
  confirmation. Pre-existing untracked root `Predict.tsx` (identical copy) left untouched.
- 2026-12-14 — Part 7 (P4) remediation, completing Parts 1–7: reconciled ROADMAP/TASKS
  gate statuses (Phases 2/3 approved, Phase 4 awaiting), added Part 7 supersession/status
  banners to gate reports 0/2/3/4, replaced the aspirational ARCHITECTURE source tree with
  actual modules, extended MEMORY decisions (D-009..D-020) and closed answered open
  questions, fixed the Makefile `train` placeholder. Hygiene: removed the lab hostname
  and absolute local-path notebook prints from tracked files (notebooks re-executed;
  tracked-file grep clean). Merge plan in `reports/p4_docs_gates_hygiene.md`: verified 60 commits
  ahead of `origin/develop` incl. Part 7 (brief said 15 — discrepancy flagged; plan
  preserves every commit via merge-commit PR, no squash/rebase/force). No push/PR/merge
  performed. D-021, T-410. `make verify` exit 0.
- 2026-12-14 — Part 6 (P3.2) remediation: added `src/basira/cli_common.py` (resolve_path,
  load_yaml_config, config_hash, build_standard_parser, resolve_standard_paths, write_json,
  markdown_table) and migrated all 9 experiment runners to thin wrappers; `make uncertainty`
  rerun after migration is byte-identical. Added executed notebooks `02_modeling`,
  `03_evaluation_and_uncertainty`, `04_robustness_and_transfer`,
  `05_explainability_and_fairness` beside `01_eda.ipynb` (library/YAML-backed, train-only
  fits, committed tables for evaluation content), `make notebooks` target, and a 5-notebook
  artifact guard (executed/error-free/inline figures; verify never executes notebooks).
  Report `reports/p3_hybrid_workspace.md`, D-020, T-409. `make verify` 218 passed.
- 2026-12-14 — Part 5 (P3.1/P3.3) remediation: refined encoding is now the default
  (`build_pipeline`/`build_model` `encoding="refined"`; `drop="if_binary"`, ordinal
  `Application order` → numeric, redundant `International` excluded from model features,
  zero grades preserved; `legacy` opt-out retained). Adopted under a pre-registered
  training-CV rule via `make encoding` (LR delta ~0.0000, worst −0.0002, width 234→220;
  ratios not adopted — RF-only, CI-crossing). Plotting: canonical `MODEL_COLORS`, RQ3 as
  the single cost frontier (Phase 2 + algorithm duplicates deleted), CI error bars on
  cost/RQ2/fairness charts, new calibration/threshold curves, SHAP scale labels.
  Phase 2/3/4 + validity tables regenerated (LR test macro-F1 0.8931; RQ3 still selects LR
  at 221 params; fairness gap persists). Report `reports/p3_encoding_plotting.md`, D-019,
  T-408. `make verify` 199 passed.
- 2026-12-14 — Part 4 (P2.2/P2.3) remediation: expanded bootstrap CIs to all test metrics,
  paired model differences, transfer and cost intervals (`src/basira/evaluation/protocol.py`
  hash-verifies the locked split; `scripts/run_p2_uncertainty.py` + `make uncertainty`);
  scholarship-holder gap tested across all three models on train OOF (recall −0.394/−0.425/
  −0.424, bootstrap CIs exclude zero; permutation p at the 0.0005 floor — its pooled-label null
  is violated by the 13.6% vs 48.8% prevalence difference, so CIs are primary), within-group
  calibration (holder tail MCE 0.24–0.62 despite acceptable ECE), shared-threshold curves, and
  low-prevalence table; RQ5 cases now selected from predicted scores only, SHAP reported as
  within-model shares with row-bootstrap and CV-fold stability (XGBoost CV ranking mean 0.84).
  Report `reports/p2_fairness_explainability.md`, D-018, T-407. `make verify` 186 passed.
- 2026-12-14 — Part 3 (P2.1) remediation: added `src/basira/data/validity.py` (zero-grade
  decomposition, participation-ratio summary, macro cohorts, duplicate/correlation/nearest-neighbor
  checks), `src/basira/evaluation/sensitivity.py` (training-CV feature variants and one-shot
  binary/multiclass sensitivity), three-class and `Enrolled`-as-non-dropout target mappings,
  `multiclass_metrics`, optional feature-list overrides in `build_model`, `scripts/run_p2_validity.py`,
  `experiments/configs/p2_validity.yaml`, and `make validity`. Real run: 4,424 audit rows, locked
  2,904/726 split (hashes verified), 15 tables + 2 figures committed; report
  `reports/p2_validity_sensitivity.md`, `DATASET_STRATEGY.md` §5.9, D-009 follow-up, T-406.
  Findings: zero grades are heterogeneous (100% Dropout for enrolled-without-evaluations vs 41.7%
  Graduate for no-enrollment); ratios give a small RF-only CV gain; macro indicators are 10
  cohort-level combinations (362–571 students); no exact duplicate profiles, `International` is
  redundant with `Nacionality`, curricular counters form a correlated block (|r| 0.710–0.786);
  three-class `Enrolled` recall 0.270–0.440; broader binary macro-F1 0.819–0.839 vs primary
  0.891–0.894. No primary target/pipeline change. `make verify` 159 passed.
- 2026-12-13 — Part 2 (P1.2 & P1.3) remediation: added regularization/hyperparameter tuning
  support (`normalize_model_params`, `expand_param_grid`, `tune_model_cv`) in
  `src/basira/models/baselines.py` evaluated strictly via training CV (keeping `X_test`/`y_test`
  locked); added numpy-only calibration metrics (`brier_score`, `log_loss`, `reliability_curve`)
  and `threshold_for_min_cost` in `src/basira/evaluation/metrics.py`; reconciled `0.500` vs
  train-OOF precision-floor and cost-optimal thresholds in `scripts/run_phase2.py` and
  `scripts/run_rq3_cost.py`; regenerated `phase2_*` + `rq3_*` tables (`phase2_calibration.csv`,
  `phase2_thresholds.csv`, `rq3_tuning_cv.csv`) and `reports/rq3_cost_frontier.md`.
- 2026-12-13 — Part 1 (P1.1) remediation: fixed RQ1 test-set contamination in
  `scripts/run_rq1_outliers.py` and `experiments/configs/phase3_rq1.yaml` so
  `evaluate_outlier_policies` runs strictly on the locked 2,904-row training split via
  `stratified_split` (leaving the 726-row test split untouched); added
  `tests/leakage/test_rq1_train_only.py`; regenerated `reports/tables/rq1_outliers.csv`,
  `reports/rq1_outliers.md`, `reports/figures/rq1_outlier_effect.png`, and
  `reports/figures/archify-algorithms/05_rq1_outliers.png` (and aligned the pinned assertion in
  `scripts/plot_algorithm_tables.py`). Baseline `none` rows now match `phase2_cv_stability.csv`.
- 2026-12-13 — Owner required full (unskipped) verification and real evidence, then requested
  Archify diagrams of project status + plots for every algorithm. Loaded `archify` (+ reused
  `systematic-debugging`, `ui-ux-pro-max`, `test-driven-development`,
  `verification-before-completion`). Generated 7 repository-backed Archify diagrams (architecture,
  phase-gate lifecycle, ML dataflow, predict sequence, baselines/evaluation workflow, RQ1/RQ2
  workflow, SHAP/fairness workflow), each passing
  validate/deliver/check/browser-check at showcase quality (Chromium via `ARCHIFY_CHROME` +
  `ARCHIFY_CHROME_NO_SANDBOX=1`); architecture carries one advisory extra-bend hint only.
  Generated 9 real-data plots from committed tables via `scripts/plot_algorithm_tables.py`
  (assertions pin cited values) into `reports/figures/archify-algorithms/`. Artifacts kept in
  gitignored `.archify/<type>-<slug>-20261213-145755/`; evidence recorded in gate §2.3.
  **Gate still awaiting owner APPROVED / CHANGES REQUESTED — no Phase 5 work started.**
- 2026-12-13 — Owner manual review returned CHANGES REQUESTED (notebook defects + dashboard
  bugs/bad UI/UX). Loaded `systematic-debugging`, `ui-ux-pro-max`, `test-driven-development`,
  and `verification-before-completion`. Proved the notebook failed because plain nbconvert used
  the system kernel; added `make notebook`, rewrote the executed EDA with 3 inline figures and
  a JSON guard test. Rebuilt the dashboard: independent endpoint loading with retry/skeletons,
  ARIA tabs, mobile card tables with fixed captions, compact mobile cost chart, grouped 6-section
  predictor form, sticky result, design tokens, 75.1% higher-risk preset. Evidence: `make verify`
  127 passed at `76cc6f4`; fresh clone 62 passed / 14 skipped; `make notebook` exit 0; build exit
  0; `npm audit --omit=dev` 0; 30/30 browser checks at 1440/390. Gate §2.2 updated; **awaiting
  owner APPROVED / CHANGES REQUESTED — no Phase 5 work started**.
- 2026-12-13 — Senior-QA audit of Phase 4 (owner request): 34/34 deep checks passed; all cited
  numbers re-derived (fairness exact, API tables verbatim, locked-split hashes, train-only
  corruption probe) and the dashboard exercised in headless Chromium (all four tabs, median
  20.9%, higher-risk 100%, no console errors). Fixed `/health` 500 + training side effect
  (`7ef3289`), Predict fairness disclosure + blank-input/NaN hardening (`25ba7d8`).
  `make verify` 124 passed, fresh clone at 25ba7d8 59/14, `make dashboard-build` clean.
  Gate report updated with §2.1; **awaiting owner APPROVED / CHANGES REQUESTED — no Phase 5 started**.
- 2026-12-13 — Phase 4 complete (T-401–T-405): FastAPI (`e53b5aa`) over committed tables +
  train-only predictor; fairness screen + SHAP local cases (`c16ae4c`) — scholarship-holder
  train-OOF recall 0.454 vs 0.847 flagged, no test touch; React dashboard (`06fa2cc`,
  Vite build clean) + live demo verified. Gate report `reports/gate_phase_4.md` written;
  **awaiting owner APPROVED / CHANGES REQUESTED — no Phase 5 started**.
  Fresh clone at HEAD 68b78ff: `make setup` + `make verify` exit 0, 59 passed / 14 skipped
  (dev-only; API/ml/SHAP modules skip cleanly).
- 2026-12-13 — Phase 3 complete (T-301–T-305): RQ1 no outlier-removal gain; RQ2 OULAD transfer
  modest drop, no merge; RQ3 Logistic Regression selected by cheapest-within-1-std rule; RQ4/RQ5
  SHAP stable (approved units dominant) with non-causal caveats. `make phase3` + gate report
  `reports/gate_phase_3.md` written; **awaiting owner APPROVED / CHANGES REQUESTED — no Phase 4 started**.
  Fresh clone at HEAD e3953e4: `make setup` + `make verify` exit 0, 59 passed / 13 skipped
  (ml/SHAP modules skip cleanly on `.[dev]`).
- 2026-12-12 — T-205 Phase 2 gate report written (`reports/gate_phase_2.md`): verify 76/1 at
  36b4627, fresh clone e16cd38 exit 0 (59/6 skipped), real run evidence and honest limitations;
  **awaiting owner APPROVED / CHANGES REQUESTED — no Phase 3 work started**.
- 2026-12-12 — Task 7+8: orchestrator `run_phase2.py` + `make phase2` + synthetic integration
  test; real run `phase2_baselines_v1-seed42` (2,904/726, 30 features, no cutoff leaks):
  macro-F1 0.891–0.894 with overlapping CIs, PR-AUC 0.943–0.951, costs monotone; tables,
  figures, and `reports/phase2_eda.md` §6 updated. Phase 2 gate report pending owner approval.
  Fresh clone at HEAD e16cd38: `make setup` + `make verify` exit 0, 59 passed / 6 skipped
  (ml-dependent modules skip cleanly on `.[dev]`).
- 2026-12-12 — Task 6: Seaborn EDA figures + summary table, executed `notebooks/01_eda.ipynb`
  on the real CSV (3,630×30, 0 missing, label counts match D-009), leakage review
  `reports/phase2_eda.md`; added `ipykernel` to dev (D-015); `make verify` 74 passed / 1 skipped.
- 2026-12-12 — Task 5: LogReg/RF/XGBoost baseline factory + Phase 2 experiment config; guarded
  fit/predict tests; `make verify` 67 passed / 1 skipped.
- 2026-12-12 — Task 4: numpy-only metrics (macro-F1, PR/ROC-AUC, balanced accuracy, per-class,
  recall@precision, bootstrap CIs) + FN:FP cost module; `make verify` 64 passed / 1 skipped.
- 2026-12-12 — Task 3: stratified split + repeated CV (seeds 42/43/44), train-only
  ColumnTransformer preprocessing; fixed loaders/prediction-point import cycle; `ml` extra
  installed via Aliyun mirror (PyPI was ~0.5 KB/s); `make verify` 56 passed / 1 skipped.
- 2026-12-12 — Recovered context after OpenCode 2.5.1 upgrade (old session
  `ses_d95e98cb7ffeXrOWIrZpRfnQvW` exported to `/tmp/opencode/basira-session-old.json`);
  D-014 config-check v2 compatibility; Task 2 cutoff API (30 features) + loader opt-in + tests;
  `make verify` 51 passed / 1 skipped.
- 2026-12-12 — Phase 1 gate APPROVED by owner; exact-HEAD 6034ff1 fresh clone verified
  (setup+verify exit 0, 43 passed / 1 skipped); /tmp usrquota block cleared by deleting old
  temp clones (root cause: quota exceeded, not disk space). Phase 2 design started.
- 2026-12-12 — T-105: Phase 1 gate report (clean clone at eebcfe8: 43 passed / 1 skipped;
  QA T-101..T-104 all PASS); awaiting owner approval before Phase 2.
- 2026-12-12 — T-104: OULAD shortlisted for cross-evaluation only; target/feature mapping draft
  and leakage red-flag review in DATASET_STRATEGY.md §5.8; raw data not downloaded.
- 2026-12-12 — T-103: mapping/validation modules; loader refactor; leakage-safety and
  deterministic sample-hash tests (43 passed); T-102 QA reports consolidated into one
  `reports/qa/qa_report.json` + HTML updated per QA.
- 2026-12-12 — T-102: UCI #697 audit (4,424x37; 0 missing/duplicates/constants; 12 timing-
  sensitive columns) + strict pandera schema + tests; QA report pipeline (JSON + HTML, PASS
  derived from captured exit codes, no manual override); D-011/D-012.
- 2026-12-12 — Phase 1 started: UCI #697 selected as primary (CC BY 4.0; D-009), binary
  Dropout-vs-Graduate target (n=3,630), OULAD shortlisted for cross-eval only; loader +
  tests added; pandas/numpy promoted to core deps (D-010).
- 2026-12-12 — T-007 gate: MCP graph seeded (`Basira`, `llama-swap (local lab)`, `opencode-setup` + relations); clean-clone `make setup && make verify` passed; `reports/gate_phase_0.md` written (PASS, awaiting human approval); v0.1.0 tagged and pushed (main/develop/all feature branches/release/tag on GitHub).
- 2026-12-12 — T-005/T-006 done: repo `opencode.json` + schema validation, global provider
  example (multi-account), live llama-swap provider added additively (backup kept), llama-swap
  config validated (`1 model(s)`), systemd user unit created and verified (not enabled), model
  install deferred. Next: memory seeding, gate report, release v0.1.0.
- 2026-12-12 — Phase 0 bootstrap: repo/Git Flow, scaffold + verify tooling, docs split,
  model-agnostic OpenCode configuration design, credentials/multi-key policy, memory seeding —
  next: gate report + release v0.1.0, then Phase 1.
- 2026-12-12 — Plan approved: Phase 0 full bootstrap with model-agnostic hybrid architecture.

## 9. Things the agent must not forget
- Ask when unclear. Do not exceed scope. No new deps without logging.
- Test set is locked. Fit preprocessing on train only.
- Never hardcode LLM providers/models/keys; credentials only via env/file references.
- Skills policy is mandatory; verify before claiming completion.
- Update this file before ending a session.
