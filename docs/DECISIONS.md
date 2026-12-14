# Decision Log

## D-000 Template
- Date:
- Status: proposed | accepted | superseded
- Context:
- Options considered:
- Decision:
- Consequences / trade-offs:
- Revisit when:

## D-001 Project name: Basira
- Date: 2026-12-12
- Status: accepted
- Context: Needed a strong, marketable, meaningful name.
- Options: Basira, Mizan, EduPulse, Nabih
- Decision: Basira (insight/foresight; fits early warning + explainability)
- Consequences: Package `basira`, repo `basira-student-analytics`
- Revisit when: trademark/domain conflict found

## D-002 Primary model ladder
- Date: 2026-12-12
- Status: accepted
- Context: Cost-aware comparison requires a simple baseline and justified escalation.
- Options: LogReg → RF → XGBoost; deep learning; Autoencoder first
- Decision: LogReg baseline → Random Forest → XGBoost; optional MLP/Autoencoder only if justified
- Consequences: Report a performance-vs-cost frontier; no deep learning by default
- Revisit when: RQ3 results show a justified gap

## D-003 Anomaly detection approach
- Date: 2026-12-12
- Status: accepted
- Context: High-dimensional distance concentration weakens clustering-based outliers.
- Options: Isolation Forest; PCA+DBSCAN; autoencoder
- Decision: Isolation Forest is the reference; compare PCA+DBSCAN; autoencoder optional/last
- Consequences: Report sensitivity of eps/min_samples; prefer flagging over removing at-risk rows
- Revisit when: RQ1 results demand a different method

## D-004 Dataset merging policy
- Date: 2026-12-12
- Status: accepted
- Context: Candidate datasets differ in population, target definition, and structure.
- Options: Merge by default; merge as experiment; cross-dataset evaluation only
- Decision: Merge only as a separate experiment with documented mapping, shift checks, and no
  source-leakage; else prefer cross-dataset evaluation
- Consequences: RQ2 may end with a negative or "cross-dataset only" result; that is acceptable
- Revisit when: dataset audit is complete

## D-005 Positioning statement
- Date: 2026-12-12
- Status: accepted
- Context: Small public datasets cannot support industrial-scale claims.
- Decision: Use "production-oriented research prototype"; never "production-ready"
- Consequences: Docs, README, pitch, and reports must follow this wording
- Revisit when: never for this prototype; a future SaaS requires a new decision

## D-006 Model-Agnostic Hybrid Architecture
- Date: 2026-12-12
- Status: accepted (locked)
- Context: The project needs many LLM providers without coupling application code; the lab is
  RAM-constrained with no GPU; provider APIs and free models change frequently.
- Options considered:
  1. Hardcode one provider SDK in the app (rejected: coupling, key handling, vendor lock-in).
  2. Custom model router service (rejected: unnecessary complexity; OpenCode already provides
     provider abstraction, auth, discovery, and agent-level model selection).
  3. Model-agnostic hybrid through OpenCode (selected).
- Decision: OpenCode is the exclusive LLM gateway and control plane. Providers/models are
  registered only in OpenCode config (machine-level providers/credentials; project agents and
  permissions). Application code contains no provider SDK, model name, endpoint, or key.
  Local inference via llama-swap is optional. Documentation catalogs providers, capabilities,
  costs, recommendations, and fallbacks but is not configuration.
- Consequences:
  - Provider/model changes never require application-code changes.
  - Quality-first routing is implemented with agent defaults + manual/session switching; no
    custom router is built.
  - OpenCode version constraints apply (v1.18.31 uses v1 `provider`/`agent` keys; v2
    `providers` is unsupported until upgrade).
  - Local inference must be measured on the lab and stays optional.
- Revisit when: OpenCode 2.x migration, or a product feature genuinely needs runtime LLM access
  (separate decision required; the app does not get provider SDKs by default).

## D-007 Credentials & multi-key policy
- Date: 2026-12-12
- Status: accepted (locked)
- Context: Multiple providers and potentially multiple accounts per provider must be supported
  without leaking keys or hardcoding credentials.
- Options considered:
  1. Commit keys or store them in config values (rejected: unsafe, violates policy).
  2. One credential per provider only (insufficient: no multi-account support).
  3. Environment variables or referenced files + distinct provider IDs per account (selected).
- Decision:
  - Secrets only via `{env:VAR}` or `{file:path}` references; `.env` is gitignored;
    `.env.example` contains placeholders only; file secrets live outside the repo with 0600.
  - OpenCode's auth store is keyed by provider ID; the safest supported multi-key approach is
    one provider ID per account (for example `openrouter-work`, `openrouter-personal`), each with
    its own env/file reference and native package.
  - Rotation/replacement never requires application-code changes: re-login via
    `opencode providers login`, or replace the env/file value and restart.
  - `scripts/check_no_secrets.py` scans tracked files in `make verify` and pre-commit.
- Consequences: More provider entries when multiple accounts are used, but no shared-secret
  ambiguity and no dependency on undocumented behavior.
- Revisit when: OpenCode adds first-class multi-account support under one provider ID.

## D-008 Quality-first routing & fallback
- Date: 2026-12-12
- Status: accepted (locked)
- Context: Cost savings must never silently reduce quality on complex tasks; OpenCode offers
  no automatic complexity-based routing.
- Options considered:
  1. Automatic custom router (rejected: not needed; violates the no-custom-router constraint).
  2. Single model for everything (rejected: misses quality/cost balance).
  3. Agent defaults + documented manual escalation/fallback (selected).
- Decision:
  - Agent defaults: Plan and Research use the strongest available reasoning model; Build uses a
    capable coding model; Review uses a different model family.
  - Escalation triggers: architecture, multi-file refactors, debugging, security, data-leakage
    review, or ambiguous requirements. Switch via `/models` or `opencode -m`; record the switch
    in the session.
  - Small or local models are allowed only for simple, well-specified tasks with verified
    output quality. Never auto-downgrade.
  - Fallback chains are documented in `docs/MODEL_PROVIDERS.md` and executed manually; a quality
    floor applies (local models are not a fallback for complex work).
- Consequences: Model IDs appear only in OpenCode config and dated documentation; they are
  expected to change and require no code changes.
- Revisit when: provider catalogs change or a stronger free-tier model becomes available.

## D-009 Primary dataset and target definition
- Date: 2026-12-12
- Status: accepted (Phase 1)
- Context: Phase 1 must select one dropout dataset with a verified license and a defensible
  target before any pipeline work.
- Options considered:
  1. UCI #697 Predict Students' Dropout and Academic Success (selected).
  2. OULAD (rejected as primary: relational VLE logs, different target semantics, much larger
     preprocessing surface; retained for cross-dataset evaluation).
  3. UCI #320 Student Performance (rejected: predicts grades, not dropout).
  4. Kaggle engagement/dropout sets (rejected: inconsistent provenance and licenses).
- Decision:
  - Primary dataset: UCI #697, DOI 10.24432/C5MC89, **CC BY 4.0**, 4,424 rows x 36 columns,
    no missing values (verified 2026-12-12).
  - Published target counts: Dropout 1,421; Enrolled 794; Graduate 2,209.
  - Primary binary target: **Dropout (1) vs Graduate (0), n=3,630**; `Enrolled` rows are
    excluded because their final outcome is ambiguous. Report the 3-class view and a
    sensitivity run counting `Enrolled` as non-dropout.
  - Secondary dataset: OULAD (CC BY 4.0) for cross-dataset evaluation only; **no merge**
    (D-004). Mapping draft is T-104.
  - Raw file checksum at selection time: SHA-256
    `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`.
- Consequences: Smaller n (3,630) than the full dataset; results must disclose the exclusion.
  No merged-dataset claims. The loader normalizes the published `;` separator, BOM, and a
  stray header tab.
- Follow-up (2026-12-14, P2.1): the deferred three-class view and `Enrolled`-as-non-dropout
  sensitivity run are documented in `reports/p2_validity_sensitivity.md`. Three-class `Enrolled`
  recall is 0.270–0.440, and the broader binary task is consistently weaker (macro-F1 0.819–0.839
  vs 0.891–0.894), supporting the exclusion. The primary target is unchanged.
- Revisit when: the data audit (T-102) finds label/leakage problems, or a newer licensed
  dataset with a cleaner early-warning target is approved.

## D-010 Core data dependencies: numpy + pandas
- Date: 2026-12-12
- Status: accepted (Phase 1)
- Context: Dataset loading and audit are core Phase 1 work; both packages were already declared
  under the optional `ml` extra but not installed by `make setup`, so loaders could not run in
  dev or CI.
- Options considered:
  1. Move `numpy` and `pandas` to core dependencies (selected).
  2. Install the whole `ml` extra (rejected: pulls xgboost/shap before modeling starts).
  3. Stdlib-only loader (rejected: not the project's data stack; would be rewritten in T-103).
- Decision: `numpy>=2.0` and `pandas>=2.2` are core dependencies; modeling-only packages stay
  in `ml`.
- Consequences: `make setup` and CI now install pandas/numpy; no new package family is
  introduced. ML libs remain opt-in via `.[ml]`.
- Revisit when: the project standardizes on a different DataFrame backend.

## D-011 Validation dependency: pandera
- Date: 2026-12-12
- Status: accepted (Phase 1, approved by owner)
- Context: T-102 requires schema validation for the raw dataset with typed, testable checks;
  manual assertions alone do not scale to later datasets.
- Options considered:
  1. `pandera` DataFrameSchema (selected).
  2. Hand-written validation functions (rejected: duplicated checks, weaker integration).
  3. Great Expectations (rejected: heavyweight for a small research prototype).
- Decision: add `pandera>=0.20` as a core dependency; schema lives in
  `src/basira/data/schema.py`; columns, dtypes, nullability, and target labels are checked
  strictly.
- Consequences: pandas validation is declarative and testable; pandera becomes part of the core
  install. Version 0.36.0 installed on the lab.
- Revisit when: pandera's pandas API changes or a second backend is needed.

## D-012 Evidence-backed QA reports (JSON + HTML)
- Date: 2026-12-12
- Status: accepted (Phase 1, owner requirement)
- Context: QA claims must not be false or unverifiable; markdown-only reports cannot be checked
  mechanically, and manual "PASS" labels can drift from reality.
- Decision:
  - Every task QA report is upserted into the consolidated `reports/qa/qa_report.json` and
    rendered to `reports/qa/qa_report.html` (owner update 2026-12-12: one file for all reports,
    updated after each finished QA run).
  - Status is derived from captured command exit codes (PASS only if every check passes/skips);
    no manual PASS override exists.
  - Command, exit code, and output are recorded verbatim (truncated output is labeled).
  - Manual source checks (licenses, URLs) are findings with sources, never substituted for
    command evidence; limitations and unverified items must be listed.
- Consequences: `make audit-data` and `scripts/qa_report.py` become the standard evidence path;
  reports are reproducible and auditable. Reports are committed, but not pushed without owner
  approval.
- Revisit when: CI needs signed/provenance-attested reports.

## D-013 Visualization and notebook-execution dependencies
- Date: 2026-12-12
- Status: accepted (Phase 2, owner requested Seaborn plotting)
- Context: Phase 2 requires publication-style figures (EDA, ROC/PR curves, confusion
  matrices, cost frontier) and an executed EDA notebook; `make setup` and CI install only
  the `dev` extra, so core installs must stay light.
- Options considered:
  1. `matplotlib` only in `ml` (rejected: owner explicitly requested Seaborn).
  2. `matplotlib` + `seaborn` in `ml`, `nbconvert` in `dev` (selected).
  3. Full JupyterLab stack (rejected: heavyweight; nbconvert suffices to execute notebooks).
- Decision: add `matplotlib>=3.9` and `seaborn>=0.13` to the `ml` extra and `nbconvert>=7`
  to the `dev` extra. Code/tests needing sklearn/xgboost/seaborn must guard with
  `importorskip` so `.[dev]`-only clones keep `make verify` green; metrics/costs stay
  numpy-only.
- Consequences: `ml` install grows; real Phase 2 runs require `uv pip install -e ".[dev,ml]"`;
  no change to core dependencies.
- Revisit when: plotting needs exceed seaborn/matplotlib, or CI starts running ml tests.

## D-014 OpenCode 2.5.1 runtime compatibility for config validation
- Date: 2026-12-12
- Status: accepted (owner approved 2026-12-12)
- Context: The lab runtime was upgraded from OpenCode 1.18.31 to 2.5.1. `opencode debug config`
  now returns a list of configuration documents with normalized `agents` keys instead of the v1
  dict with `agent`, so `scripts/check_opencode_config.py` crashed during `make verify`. The
  project `opencode.json` still uses v1 `agent`/`permission` keys and resolves correctly.
- Options considered:
  1. Patch the checker to accept both output shapes (selected).
  2. Downgrade to 1.18.31 (rejected: the owner updated intentionally; downgrading may restart
     the running server and interrupt the session).
  3. Migrate project config to v2 `agents`/`permissions` keys now (deferred: separate change,
     not required for Phase 2).
- Decision: `runtime_check` accepts a v1 dict or a v2 document list, merges agent definitions
  from all documents, and keeps the same required-agent assertions. The project config stays on
  v1 keys; the vendored schema is unchanged.
- Consequences: `make verify` works on both 1.18.x and 2.5.1; v2-only project keys remain
  deliberately unused until a config migration decision. Docs record the installed 2.5.1 runtime.
- Revisit when: migrating `opencode.json` to v2 keys, or the debug output changes again.

## D-015 Notebook execution kernel for EDA artifacts
- Date: 2026-12-12
- Status: accepted (Phase 2, owner approved 2026-12-12)
- Context: T-201 requires an **executed** `notebooks/01_eda.ipynb`, but `nbconvert` (D-013) can
  only execute notebooks through a Jupyter kernel; `ipykernel` was not installed and `make
  verify`/CI do not run notebooks either way.
- Options considered:
  1. Add `ipykernel>=6` to the `dev` extra (selected).
  2. Ship an unexecuted notebook and generate figures via a script (rejected: violates T-201
     acceptance and weakens the evidence trail).
  3. Add the full JupyterLab stack (rejected: heavier than needed for one committed notebook).
- Decision: `ipykernel>=6` is a `dev` dependency used only to execute `notebooks/01_eda.ipynb`
  locally; `make verify` stays notebook-free and `ml`/core extras are unchanged.
- Consequences: notebook outputs are reproducible on the lab; CI still needs no kernel unless
  notebook execution is added to CI later. Kernel install is ~50 MB, no server is started.
- Revisit when: CI executes notebooks, or nbconvert gains kernel-free execution.


## D-016 OULAD cross-dataset evaluation protocol
- Date: 2026-12-12
- Status: accepted (Phase 3, RQ2)
- Context: RQ2 requires a secondary dataset to test generalization, but merging datasets is
  forbidden by D-004. The official UCI #349 archive was effectively unusable on the lab link
  (~8 KB/s for 464 MB), so a mirror was needed without changing the data contract.
- Options considered:
  1. Zenodo record `23864972` (CC BY 4.0, five CSVs including `studentInfo`, `studentAssessment`,
     `assessments`, `courses`, `studentRegistration`; no `studentVle.csv`) — selected.
  2. Official UCI #349 archive — rejected for the lab because the download did not complete at
     usable speed; the DOI/citation remains the canonical source.
  3. Skip RQ2 — rejected: a negative or weak transfer result is informative and required.
- Decision:
  - Use the five Zenodo CSVs for **cross-dataset evaluation only**; no merge into UCI training.
  - Record MD5 checksums at download time (all matched the Zenodo record).
  - Prediction cutoff = 50% of `module_presentation_length`; aggregate only assessments whose
    due date and submission date are on or before the cutoff.
  - Exclude `date_unregistration`, `final_result`, IDs, module/presentation, and
    `date_registration` (late registrations can fall after the cutoff) from features.
  - Primary target: `Withdrawn` = 1, `Pass`/`Distinction` = 0, `Fail` excluded. Sensitivity:
    `Fail` = 0. Split 80/20 by `id_student`, seed 42.
  - Cross-dataset comparison uses only five harmonized features; preprocessing is fitted on the
    source training split.
- Consequences: RQ2 is a reduced-feature transfer study, not a full OULAD benchmark; the VLE
  clickstream is absent. Results are reported with an explicit distribution-shift table and no
  causal or deployment claims. Raw OULAD data stays gitignored under `data/external/`.
- Revisit when: a full OULAD archive (including `studentVle.csv`) becomes available at usable
  speed, or a different secondary dataset is approved.

## D-017 Phase 4 product demo: committed-table API, train-only predictor/fairness, dep-light dashboard
- Date: 2026-12-13
- Status: accepted (Phase 4)
- Context: Phase 4 needs a working FastAPI + React demo without breaking `.[dev]`-only
  clean-clone verification, without committing model binaries or raw data, and without
  touching the locked test split for any new fitting or evaluation.
- Options considered:
  1. Serve committed `reports/tables/*.csv`; lazily train the RQ3-selected Logistic Regression
     on the locked train split when the local UCI CSV exists (503 otherwise); fairness on
     train out-of-fold predictions; hand-pinned Vite/React/TS dashboard with CSS bars
     (selected).
  2. Ship a fitted model binary — rejected: binaries/data stay out of git by policy.
  3. Train the predictor on all rows or audit fairness on the locked test split — rejected:
     weakens the Phase 2 leakage/test-lock discipline for a demo.
  4. Add router/charting/UI dependencies — rejected: unnecessary surface for four tab pages.
- Decision:
  - API reads only committed CSVs plus env-configured local inputs
    (`BASIRA_REPORTS_DIR`, `BASIRA_DATA_PATH`); `POST /api/v1/predict` validates the exact
    30-feature prediction-point set (post-cutoff keys -> 422) and trains on train rows only.
  - Fairness screening uses 5-fold train OOF scores at threshold 0.5 with <30-row/single-class
    suppression; it must not be used for per-group threshold tuning.
  - Frontend: Vite 5 + React 18 + TypeScript, `package-lock.json` committed, `node_modules/`
    and `dashboard/dist/` gitignored; API base via `VITE_API_BASE_URL`.
  - `httpx>=0.27` added to the `dev` extra solely so FastAPI `TestClient` tests can run;
    API tests `importorskip("fastapi")` so dev-only clones still pass `make verify`.
  - QA follow-up (2026-12-13): `/health` validates the local CSV, cutoff schema, and `ml`
    availability without fitting; the first prediction fits lazily and preparation failures
    return 503. The Predict page discloses the scholarship recall gap alongside scores.
- Consequences: the demo needs the `.[ml,api]` extras, `npm install`, and the local UCI CSV
  for prediction; all read-only pages work from committed tables alone. The scholarship-holder
  recall gap found by the screen must be disclosed wherever scores are shown.
- Revisit when: a model-serving artifact policy exists, or Phase 6 production steps are approved.

## D-018 Fairness, explainability, and uncertainty rigor (P2.2/P2.3)
- Date: 2026-12-14
- Status: accepted (owner-requested Part 4 remediation)
- Context: The Phase 4 gate reported a scholarship-holder recall gap (0.454 vs 0.847) from a
  single train-OOF screen, RQ4 stability covered refit seeds only, and RQ5 local cases were
  selected with observed test labels. Reported intervals covered only test macro-F1 and PR-AUC.
- Options considered:
  1. Add the requested rigor in reusable modules and new tables while keeping the locked test
     split untouched for fairness and explainability (selected).
  2. Tune per-group thresholds to close the recall gap — rejected: it would fit on evaluation
     data, hide the underlying ranking/calibration problem, and violate the fairness policy.
  3. Select RQ5 cases by outcome (TP/FN/TN) and keep raw SHAP magnitudes across models —
     rejected: outcome-based selection is post-hoc story picking, and raw units are not
     comparable across linear and tree explainers.
  4. Replace the models or pipeline to chase subgroup parity — out of scope: Part 4 is a
     measurement/rigor pass, not a modeling change.
- Decision:
  - **Uncertainty**: extend bootstrap CIs to all reported test metrics, to paired model
    differences on the same rows, and to transfer/cost metrics. Every interval states its
    resampling unit and its fixed-fit limitation; no threshold or model choice is made on test.
  - **Fairness**: keep the screen on train out-of-fold predictions only, extend it to all three
    Phase 2 models, and add within-group bootstrap CIs, a bootstrap+permutation scholarship-gap
    test, shared-threshold curves, within-group calibration (ECE/MCE/Brier/log-loss), and a
    low-prevalence subgroup table with PR-AUC lift. Groups are never threshold-tuned separately.
  - **Explainability**: select RQ5 cases from predicted scores alone (highest risk, closest to
    0.5, lowest risk) and attach observed outcomes only after selection. Report within-model
    normalized importance shares alongside raw SHAP, plus row-bootstrap share intervals,
    row-bootstrap ranking stability, and CV-fold ranking stability. State SHAP units per model;
    XGBoost SHAP values plus the base score sum to the tree margin (verified additive on the real pipeline), not to a probability.
- Consequences: the fairness screen remains a disclosure/screening diagnostic, not a
  certification; the scholarship recall gap is confirmed across models and is not explained by
  calibration alone (holder ROC-AUC is also lower). RQ4 cross-model comparisons must use shares
  or ranks, never raw magnitudes. Committed tables gain CI/stability columns; API/dashboard
  consumers keep their existing columns.
- Revisit when: cohort/temporal uncertainty, nested CV, or a formal fairness audit with
  per-group decision costs is approved.

## D-019 Refined default encoding (P3.1) and canonical plotting (P3.3)
- Date: 2026-12-14
- Status: accepted (owner-requested Part 5 remediation)
- Context: Part 3 showed binary one-hot complement pairs, an ordinal
  `Application order` expanded to 8 columns, and `International` perfectly redundant with
  `Nacionality == 1`; plotting defined model colors inconsistently in three places and
  generated the same cost-frontier figure three times.
- Options considered:
  1. Refined encoding as opt-in only — rejected: leaves redundant columns as the de-facto
     pipeline and the cleanup undone.
  2. Refined encoding as default with a pre-registered training-CV adoption rule, legacy
     kept as an explicit opt-out, all downstream tables regenerated (selected).
  3. Refined encoding plus participation ratios in the default — rejected: Part 3 and the
     Part 5 CV show an RF-only, CI-crossing gain with no LR/XGBoost benefit.
- Decision:
  - Default encoding is refined: `drop="if_binary"`, `Application order` ordinal-numeric,
    `International` excluded from model features (30-feature input schema unchanged);
    transformed width 234 -> 220. Adopted under the pre-registered rule (LR CV macro-F1
    delta ~0.0000, worst model -0.0002; test rows never used for the decision).
  - Zero first-semester grades remain observed values; macro indicators and the curricular
    counter block are kept with their Part 3 caveats.
  - Plotting: one canonical `MODEL_COLORS` palette in `reporting/plots.py`; the RQ3 cost
    frontier is the single canonical cost-frontier figure (Phase 2 and algorithm-table
    duplicates removed); calibration/threshold views and SHAP scale labels are standard.
- Consequences: Phase 2-4 committed tables were regenerated under refined encoding;
  historical gate/EDA numbers are superseded (see `reports/p3_encoding_plotting.md`).
  The dashboard demo prediction changes when rerun. `encoding="legacy"` remains available
  for exact Phase 2 reproduction.
- Revisit when: a future dataset breaks the `International` complement rule, or a
  preregistered CV study shows ratios help the selected model.

## D-020 Shared runner CLI helpers and notebook workspace (P3.2)
- Date: 2026-12-14
- Status: accepted (owner-requested Part 6 remediation)
- Context: Nine runners duplicated argument parsing, YAML loading, config hashing, and
  run-directory resolution; the repo had a single EDA notebook while the research narrative
  lived only in runner-generated reports.
- Options considered:
  1. Leave scripts as-is and add notebooks that re-implement boilerplate — rejected:
     doubles the duplication being removed.
  2. Centralize mechanics in `src/basira/cli_common.py`, keep domain `run()` logic and
     renderers per script, and add notebooks 02-05 on library calls (selected).
  3. Execute notebooks inside `make verify` — rejected: would slow verification and couple
     it to the raw CSV/ml extras; artifact guards give the same protection cheaply.
- Decision:
  - `cli_common` owns path/config/hash/parser/std-paths/JSON/markdown-table mechanics;
    migrated runners must produce byte-identical outputs (verified for uncertainty).
  - Notebooks: keep `01_eda.ipynb` (existing convention/guard), add `02_modeling`,
    `03_evaluation_and_uncertainty`, `04_robustness_and_transfer`,
    `05_explainability_and_fairness`; `make notebooks` executes all five in place,
    `make verify` only checks committed artifacts.
  - Notebooks fit on locked training rows only (hash-verified); evaluation/robustness
    content comes from committed runner tables.
- Consequences: CLI changes now land in one tested module; notebook execution requires the
  local raw CSV + ml extra, browsing committed outputs does not.
- Revisit when: a runner needs arguments outside the standard family, or CI gains a
  notebook-execution job with data access.

## D-021 Documentation reconciliation and non-destructive merge policy (P4)
- Date: 2026-12-14
- Status: accepted (owner-requested Part 7 remediation)
- Context: Gate reports, roadmap, tasks, memory, and architecture had drifted (Phase 2/3
  approvals unrecorded in place, legacy-encoding numbers unmarked, aspirational source
  tree), and tracked files carried a lab hostname and absolute local paths.
- Options considered:
  1. Rewrite gate bodies with current numbers — rejected: destroys historical evidence.
  2. Add dated Part 7 banners marking resolved status and supersession, fix living docs,
     sanitize tracked identifiers, and document a merge-commit PR plan (selected).
- Decision:
  - Historical gate evidence stays intact beneath Part 7 banners; current values live in
    regenerated `reports/tables/` and `reports/p3_encoding_plotting.md`.
  - Merge onto `develop` only via non-force push + merge-commit PR (no squash/rebase/
    force-push/direct push), preserving every commit; counts verified by
    `git rev-list origin/develop..HEAD` (60 with Part 7).
  - Tracked files carry no hostnames or absolute local paths; gitignored run artifacts
    may contain local paths and are never committed.
- Consequences: readers must follow banners from gates to current tables; the PR carries
  the 18 unpushed local-`develop` commits unless `develop` is fast-forward-pushed first
  (owner choice documented in the Part 7 report).
- Revisit when: the merge completes, or the Phase 4 gate decision reopens documentation.

## D-022 Dashboard manual-input ranges and general semester framing (Part 1)
- Date: 2026-12-14
- Status: accepted (owner-requested dashboard remediation, Part 1 of 4)
- Context: The Predict form is the manual-entry mode, but grade fields only hinted at their
  scales and the backend (`PredictRequest.features: dict[str, Any]`) performs no range
  checks, so e.g. 100 on the 0-20 semester grade was silently extrapolated. The owner asked
  for range/scale hints per input and general/final-semester framing instead of
  first-semester wording.
- Options considered:
  1. Relabel the semester fields as "final semester" — rejected as a factual claim: the API
     keys are literally `Curricular units 1st sem (...)` and the model was trained on the
     end-of-1st-semester prediction point (D-009).
  2. General completed-semester framing in Predict/App copy, hard bounds only where a scale
     is documented (0-20 / 0-200 grades, non-negative whole-number counts/codes), and
     dataset-observed ranges as non-blocking warnings (selected).
  3. Add backend range validation — deferred: out of Part 1 (dashboard-scoped) scope; the
     frontend guard is documented as the only current check.
- Decision:
  - Predict form + `features.ts` + App eyebrow/footer use "latest/completed semester"
    wording; API `name:` keys are unchanged. Research-result copy on Overview/Explanations
    keeps its accurate prediction-point wording.
  - Hard validation blocks out-of-scale grades (with percentage-conversion messages),
    non-integer counts/codes, and `min`/`max` violations on submit and inline; values
    outside full-dataset observed ranges warn without blocking.
- Consequences: manual entry of a later semester's record uses the same numeric scales;
  sparse UCI codes are range-checked only as whole numbers, so an unobserved code inside
  the numeric range still passes. Parts 2-4 (UX cleanup, RTL/dark mode, translation) are
  separate commits on owner confirmation.
- Revisit when: backend range validation is approved, or Parts 2-4 change the form copy.
- Follow-up (2026-12-14, Part 2): the dashboard distinguishes API-unreachable (summary
  request failed; Predict pauses with a retry) from scorer-unavailable (server reachable,
  `prediction_ready` false). Frontend maps API failures to plain messages and never echoes
  backend `detail`; `PredictorUnavailable` messages no longer embed the absolute data path.

## D-023 Dashboard language/theme preferences scoped to the app root (Part 3)
- Date: 2026-12-14
- Status: accepted (owner-approved dashboard remediation, Part 3 of 4)
- Context: Part 3 adds Arabic RTL + dark mode strictly inside the dashboard. The
  connection-status layer (`connection.ts`, pre-Part-3 step) must be consumed as-is.
- Decision:
  - `lang`/`dir`/`data-theme` are applied to the App root wrapper (`.dash-root`) only;
    preferences persist in localStorage (`basira-lang`, `basira-theme`, initial theme from
    `prefers-color-scheme`). `index.html` and anything outside `dashboard/` are untouched.
  - Part 3 translates top-bar chrome + the full Predict surface (labels, hints, validation
    messages, result/fairness copy). Overview/Performance/Explanations copy and API error
    strings remain English until Part 4's semantic-glossary audit completes coverage.
  - The connection pill label is localised at render time from `ConnectionStatus.kind`;
    tone/predictor/unreachable fields are consumed unchanged from the layer.
  - Dark mode is a scoped override block (`.dash-root[data-theme="dark"]`) plus logical
    CSS properties (`text-align: start/end`, `border-inline-start`); light theme unchanged.
- Consequences: Arabic users see Predict fully localised while research pages stay English
  until Part 4; RTL arrow-key tab navigation follows the reversed visual order.
- Revisit when: Part 4 completes the translation layer, or browser-based visual QA is run.

## D-024 End-to-end predict contract: UCI dropdowns, optional omission, full Arabic (Part 4)
- Date: 2026-12-14
- Status: accepted (owner-approved dashboard remediation, Part 4 of 4)
- Context: The frontend sent raw UCI codes typed by hand, the API required the exact
  30-key set, and Overview/Performance/Explanations copy remained English. The owner
  required one end-to-end pass aligning frontend, API, and the model pipeline with real
  UCI #697 data only, plus complete semantic Arabic.
- Decision:
  - Backend (`service.py`/`schemas.py`, no weights/split/metric changes): optional
    features (`prediction_point.OPTIONAL_FEATURES`: family qualification/occupation +
    macro indicators) may be omitted or null and are filled with locked-train baselines
    computed in `Predictor._ensure_pipeline` from the same training split the pipeline
    fits on; the response reports `imputed_features`/`imputed_count`. Core missing/null,
    unknown, and post-cutoff keys are clean 422s with no paths; integral codes sent as
    floats/strings are coerced; unseen categories rely on the existing
    `OneHotEncoder(handle_unknown="ignore")`.
  - Frontend categorical fields are `<select>` dropdowns from `codebook.ts` (labels from
    the official UCI #697 codebook via the UCI variables API, codes cross-checked against
    the local 4,424-row CSV; Gender 1=male/0=female per codebook). Optional fields carry a
    "Not provided — use dataset baseline" toggle and live in collapsible groups; the
    result panel reports the server-confirmed imputed count with a precision notice.
  - The standalone Predict fairness box is replaced by a one-line advisory in the result
    panel pointing to Overview. All remaining pages/components (incl. API errors via
    coded `ApiClientError`) are localised; Arabic plural rules for the connection pill
    cover 1/2/3-10/11+.
- Consequences: complete-profile predictions are unchanged (verified identical defaults
  and round-trip probabilities); omitted-optional predictions use train baselines and say
  so; dropdown labels are longer but exact. Browser visual QA across en/ar x light/dark
  remains outstanding.
- Revisit when: browser QA is run, or the backend gains schema-level request models.

## D-025 V2 research track: train-only nested evaluation, immutable V1 (owner-approved 2026-12-14)
- Date: 2026-12-14
- Status: accepted (owner instruction: full V2 execution, Stages A–H)
- Context: V1 is complete (Phases 0–4, remediation Parts 1–7, dashboard Parts 1–4) at
  checkpoint `e8cfb38`, but five questions remain open: the Scholarship Holder recall
  disparity is measured yet undiagnosed; calibration/threshold procedures were never
  evaluated leak-free; the headline model comparison used unequal tuning effort; OOF
  predictions were never persisted; transfer (Stage F), robustness (Stage G), and
  product semantics (Stage H) are documented thinly or asserted. Additionally the
  726-row locked evaluation set was scored repeatedly across V1, so its integrity
  classification is *potentially compromised / uncertain* — it must not be presented
  as a pristine untouched final test set.
- Options considered:
  1. Continue scoring the 726 rows for V2 comparisons — rejected: repeated use has
     already exposed them; further selection on them would compound adaptive
     overfitting and misrepresent confirmatory evidence.
  2. Annotate V1 in place (edit V1 tables/reports) — rejected: destroys the audit
     trail; V1 remains immutable under the checkpoint tag.
  3. Separate V2 research track: V1 frozen; V2 evaluated by nested/cross-fitted OOF
     procedures inside the hash-verified locked training split; `v2_`-prefixed
     artefacts; staged gates with a mandatory Stage D→E evidence gate (selected).
- Decision:
  - V1 immutable from tag `v2-checkpoint-preimpl-2026-12-14` (`e8cfb38`); all V2 work
    on `feature/p2-methodology-design`, Conventional Commits, one stage per commit.
  - Primary V2 evaluation = outer-fold held-out scores inside the locked training
    split; calibrators, thresholds, tuners, and preprocessing are fitted without the
    scored fold (cross-fitted/nested by construction). The 726 rows are not used for
    V2 fitting, selection, calibration, or primary claims.
  - Stage order A/B strategy → C OOF persistence → D fairness diagnosis (mandatory
    gate) → E equal-budget interventions → F OULAD transfer formalization → G
    robustness → H product contract. Subgroup thresholds remain diagnostic only.
    Equal budget = equal candidate/evaluation effort per model (6 pre-registered
    tuning candidates each); time/latency/size are measured outcomes, not budgets.
  - Governance: `reports/v2_execution_strategy.md` is the binding roadmap; D-025
    addenda may record stage-gate verdicts without rewriting this decision.
- Consequences: V2 numbers are not directly comparable to V1 test-split numbers
  (different evaluation data) — comparisons to V1 are made against train-OOF
  references with uncertainty. Extra fits cost minutes on the lab hardware;
  sequential execution is required. Phase 5 remains gated on the Phase 4 decision.
- Revisit when: a fresh, pre-registered single-touch confirmatory protocol for the
  726 rows is approved, or the Stage D gate redirects Stage E scope.
- Stage D gate addendum (2026-12-14): PROCEED to Stage E as planned. Diagnosis shows
  holder ROC-AUC 0.830 vs 0.937 (ranking loss, all models), holder ECE low but MCE
  0.315, scholarship-ablation narrows the recall gap -0.395 -> -0.326 at macro-F1
  0.878 -> 0.872, and holder dropouts are never outlier-flagged. See
  `reports/v2_fairness_diagnosis.md`.

## D-026 Fairness follow-up: diagnosis-complete, no subgroup thresholds (Phase 5, T-604)
- Date: 2026-12-14
- Status: accepted (Phase 5 gate §6 item 4 decision; evidence in V2 Stages D/E)
- Context: The Phase 4 gate (§5/§6) required an owner decision on a dedicated
  fairness study for the Scholarship-holder recall gap (train OOF 0.454 vs 0.848).
  V2 Stage D diagnosed the gap and Stage E tested interventions leak-free; both
  completed before this decision was needed.
- Decision:
  - The dedicated follow-up is **closed as diagnosed-and-tested**: the gap is
    substantially a within-holder ranking limitation (holder ROC-AUC ≈0.83 vs
    ≈0.94 for every strategy), not explained by calibration or weighting.
  - **No intervention adopted** (weighting/tuning/calibration tested in Stage E;
    see `reports/v2_model_comparison.md`). Baseline LR retained.
  - **No per-group thresholds** are deployed or proposed. The gap remains
    disclosed in the product (Overview fairness table + Predict advisory) as a
    screening signal requiring human review, per D-017/D-018.
  - Reopening requires a formal fairness policy framework (decision costs,
    legal/ethics review, human-oversight/appeal route) and new evidence
    (e.g. richer features or new cohorts) — a separate approved decision.
- Consequences: dashboard copy needs no change (disclosure already present and
  accurate); the gap must not be described as resolved in any product claim;
  Phase 6 production steps, if ever approved, must include this policy work first.
- Revisit when: a formal fairness policy process is commissioned, or new
  cohort/feature evidence with a pre-registered protocol is approved.
