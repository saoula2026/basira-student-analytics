# Phase 4 Gate Report — Product Demo (API + Dashboard)

- Date: 2026-12-13
- Branch: local `feature/p2-methodology-design` at code HEAD `76cc6f4` (33 commits ahead of
  `develop`, not pushed; the gate-report/memory commit is docs-only on top)
- Status: **PASS — independently QA-verified and owner-review fixes applied; awaiting owner
  approval (APPROVED / CHANGES REQUESTED)**

> **Status update (Part 7 reconciliation, 2026-12-14):** still awaiting owner APPROVED / CHANGES REQUESTED. **Supersession:** committed tables were regenerated under the Part 5 refined encoding (D-019) and expanded by the Part 4 rigor pass (D-018) — fairness recall is now holder 0.454 vs non-holder 0.848 (train OOF), and the live-demo prediction cited below (0.209) predates refined encoding. Current values: `reports/p3_encoding_plotting.md` §4 and `reports/p2_fairness_explainability.md`.

- Scope: Phase 4 only (FastAPI service, fairness screen, React dashboard, demo check).
  No Phase 5 work started. Phase 3 was approved by the owner's "continue plan" instruction.
  The first gate draft was smoke-tested only; §2.1 records the later skeptical QA audit. The
  owner then returned **CHANGES REQUESTED** after a manual review of the notebook and dashboard;
  §2.2 records those defects, the fixes, and the re-verification evidence.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-401 FastAPI service | Report-table endpoints + train-only LR predictor (503 without local data or with unreadable data, 422 on bad feature sets incl. post-cutoff keys) | `src/basira/api/{app,schemas,service}.py`; `tests/api/test_app.py` (11 tests) |
| T-402 Fairness + local cases | Train-OOF subgroup screen (no extra test touch); committed SHAP local-case drivers | `src/basira/evaluation/fairness.py`; `scripts/run_phase4_fairness.py`; `reports/phase4_fairness.md`; `reports/tables/rq4_local_cases.csv` |
| T-403 React dashboard | Overview / Performance & costs / SHAP Explorer / Predict pages; accessible tab list, per-endpoint loading/retry, responsive table cards, grouped predictor form, SVG cost chart, non-causal copy | `dashboard/src/{App,api,data,format,features,components}.tsx`, `dashboard/src/pages/*`, `dashboard/src/styles.css`; `make dashboard` |
| T-404 Demo check | Live API + Vite dev server smoke; median-profile predict | §2 evidence below |
| T-405 Phase 4 gate | This report | — |

**Deferred (not Phase 4 scope):** authentication, persistence/database, model binaries in git,
per-request SHAP in the Predict page (committed RQ4 cases are shown instead), screenshot/GIF
capture (Phase 5), any threshold/model change from fairness results.

## 2. Verification evidence

| Check | Result |
|---|---|
| `make verify` (code HEAD `76cc6f4`) | **127 passed, 1 warning** (third-party Starlette httpx deprecation notice); lint, format, mypy, structure, docs, secrets, repro, OpenCode config all pass |
| Notebook (`make notebook`) | Exit 0 with the project kernel; 10 cells, all executed, no error/stderr output, 3 inline figures; `tests/unit/test_notebook_artifacts.py` asserts executed + error-free + inline-figure properties |
| API tests (`tests/api/test_app.py`) | 11 passed locally with the `api` extra: health/summary, table echoes, SHAP filter, fairness echo/empty, predict happy path, 422 on post-cutoff/missing/non-numeric/unexpected features, 503 without data, and 503 + not-ready on unreadable local data (new QA test) |
| Live API smoke | `GET /health` validates the local file + cutoff schema + ml availability without fitting (`prediction_ready: true`); `/api/v1/summary` → LR CV 0.879 / test 0.891; `/api/v1/shap/importance` and `/api/v1/fairness` serve committed rows |
| Live predict | Median train profile (30 features) → `dropout_probability 0.2086` (reported 0.209), label graduate at 0.5; first prediction fits lazily in ~0.17 s |
| Frontend | `make dashboard-build` exit 0 (`tsc --noEmit` strict clean + Vite build, JS 188.64 kB / gzip 59.92 kB, CSS 22.41 kB / gzip 5.17 kB); 30/30 scripted headless-browser checks at 1440 px and 390 px; all four tabs, no console/page errors or failed requests; median profile 20.9%, higher-risk preset 75.1%; blank-field validation works |
| Fresh clone at `76cc6f4` | `make setup && make verify` exit 0; **62 passed, 14 skipped** (dev-only install; API/ml/SHAP modules skip cleanly; notebook guard included) |
| Locked test discipline | Predictor and fairness fit/score **train rows only**; train/test hashes match the Phase 2 run and a corruption probe left the prediction unchanged; no new test-split fitting or evaluation in Phase 4 (D-017) |

Environment: Python 3.12, FastAPI 0.168.0, uvicorn 0.56.0, scikit-learn 1.10.0, SHAP 0.54.1;
Node v24.18.0 / npm 9.2.0, Vite 5.4.21, React 18.3.1.

### 2.1 Independent QA audit (post-draft)

The first draft was based on smoke checks. A separate skeptical audit then re-derived every
numeric claim from committed artefacts, probed failure paths, and loaded the dashboard in a
headless browser. **34/34 deep checks passed.** The audit found two substantive issues, fixed
before this report was finalised (commits `7ef3289`, `25ba7d8`), plus residual risks in §5.

| Audit | Evidence |
|---|---|
| Claim-by-claim numbers | `make verify` 124/124; API tests 11/11; build; all cited fairness, summary, and bundle numbers match committed files |
| Locked split | Train hash `44cc…43b1` and test hash `207c…68ec` match `experiments/runs/phase2_baselines_v1-seed42/results.json` |
| Train-only proof | Corrupted all 726 test-row feature values in a temporary CSV (targets and train rows untouched); median-profile p stayed `0.208592977235` |
| Fairness math | 5-fold train-OOF recomputation plus independently written metric code; all 10 rows × 5 metrics match `reports/tables/phase4_fairness.csv` to `0.00e+00`; overall macro-F1 `0.8769` |
| API vs tables | 12 endpoint/table comparisons cell-by-cell, including 90 SHAP rows, 18 local-case rows, and 10 fairness rows — all verbatim, no re-rounding |
| Error paths | missing / post-cutoff / non-numeric / unexpected / empty features → 422; unknown SHAP model → `[]`; no CSV → 503; malformed CSV → health 200 not-ready + predict 503 |
| CORS | preflight from `http://127.0.0.1:5173` allowed; `http://evil.example` not echoed |
| Dashboard runtime | headless Chromium: all four tabs populate with real data; no console errors; 20.9% median and 100% higher-risk predictions (pre-fix preset; §2.2 softens it to 75.1%); blank field rejected |
| Supply chain | `npm audit`: 2 dev-only findings (1 moderate, 1 high); `npm audit --omit=dev`: **0** |
| Fresh clone | at `25ba7d8`: setup + verify exit 0; 59 passed / 14 skipped (dev-only) |

**QA fixes applied:**

1. `/health` used to fit the LR pipeline on its first call (~1.6 s) and returned 500 for
   unreadable local data. It now validates the CSV, cutoff schema, and `ml` availability
   without fitting; preparation failures surface as 503, with a new regression test.
2. D-017 requires the scholarship recall gap to be disclosed wherever scores are shown; the
   Predict page now carries that disclosure. Blank numeric fields no longer silently become 0,
   and a missing/NaN bar value can no longer collapse every bar width.

**Residual findings (documented, not fixed in Phase 4):** the API has no request-body size limit
and `allow_headers=["*"]` (origins are restricted); the fairness runner can emit literal `NaN`
in `results.json` for fully suppressed groups (not triggered by current data); npm advisories
are dev-only. The notebook's project-kernel path and the dashboard resiliency/UI defects found
in owner review are fixed in §2.2.

### 2.2 Owner review round — CHANGES REQUESTED (post-audit)

The owner manually reviewed the notebook and dashboard and requested changes: the notebook had
reproducibility defects, and the dashboard had bugs and poor UI/UX. This round fixed those
findings only; no model, split, API contract, or dependency changed.

**Notebook defects and fixes**

- **Root cause:** plain `nbconvert --execute` selected the system Anaconda kernel, which cannot
  import `basira`, so execution failed with `ModuleNotFoundError: No module named 'basira'`.
  The long `JUPYTER_PATH=...` command in older notes worked but was easy to miss, and `README.md`
  had no notebook instructions.
- **Fix:** added `make notebook`, which selects the project kernel, checks the raw CSV first,
  and fails with an actionable message. The notebook was rewritten with 10 cells, computed EDA
  findings, a leakage review, and three inline figures instead of only printing paths.
- **Guard:** `tests/unit/test_notebook_artifacts.py` fails if the committed notebook is
  unexecuted, has error/stderr output, or lacks the three inline figures. `reports/phase2_eda.md`
  and `README.md` now point to `make notebook`.
- **Evidence:** `make notebook` exit 0 (645,560-byte notebook, 3 inline PNGs); guard passes in
  the full and dev-only clean-clone runs.

**Dashboard defects and fixes**

- **Data loading:** one failed endpoint used `Promise.all` and blanked every read page; initial
  loading rendered “Unavailable” and empty tables. Replaced with `Promise.allSettled`, skeleton
  states, per-section error boxes with retry, and a status pill (`API connected` / `n partially
  unavailable` / `API unreachable`).
- **Mobile tables:** wide tables clipped after a few columns, and re-audit found table captions
  collapsing into a narrow vertical strip. Mobile now renders labeled cards with a full-width
  caption block; the redundant first-column label is hidden. Desktop keeps scrollable tables.
- **Mobile cost chart:** the chart was clipped at 5:1 on a 390 px viewport. It now switches to a
  compact `360×250` viewBox with all four FN:FP ratios and no horizontal scrolling.
- **Predict form:** the 30-field wall is grouped into six sections with units, code hints, and
  Yes/No selects; the result panel is sticky on desktop and scrolls into view on mobile. Editing
  any field clears the stale score, and blank/non-numeric input shows a field-specific error.
- **Accessibility and polish:** ARIA tablist with arrow/Home/End keyboard support and roving
  `tabIndex`; visible focus rings; skip link; semantic panels; prettified labels (`pca_dbscan`,
  `uci_to_oulad_sensitivity`, case labels); design tokens with a local Inter stack; the
  higher-risk preset now yields 75.1% instead of a saturated 100%.
- **Evidence:** `make dashboard-build` exit 0 (JS 188.64 kB / gzip 59.92 kB); `npm audit
  --omit=dev` 0; **30/30** scripted headless-browser checks at 1440 px and 390 px (all tabs,
  ARIA tabs, mobile card tables, mobile chart fit, predictor preset/blank/edit, partial-failure
  retry, no console/page errors or failed requests); `make verify` **127 passed** at `76cc6f4`;
  fresh clone at `76cc6f4` setup + verify exit 0 (**62 passed / 14 skipped**).

### 2.3 Archify diagrams and algorithm plots (owner request, 2026-12-13)

At the owner's request, seven evidence-bound Archify diagrams were generated from the pinned
repository (`c2c54f87801033b106d322d410d85a246a83f6a1`, SSH origin recorded as `local-only`).
Every component carries `sources` line references into the code it claims; no node, edge, or
number was invented. Each diagram ran the full `finalize` pipeline (validate → deliver → strict
check → real-browser check) at `showcase` quality with Chromium
(`ARCHIFY_CHROME` + `ARCHIFY_CHROME_NO_SANDBOX=1` on this lab):

| Diagram | Type | Gates |
|---|---|---|
| `basira-system-architecture.html` | architecture | pass (advisory only: one dashed edge uses extra bends) |
| `phase-gates-lifecycle.html` | lifecycle | pass |
| `ml-pipeline-dataflow.html` | dataflow | pass |
| `predict-request-sequence.html` | sequence | pass |
| `baselines-evaluation-workflow.html` | workflow | pass |
| `rq1-rq2-workflow.html` + `shap-fairness-workflow.html` | workflow ×2 | pass |

Candidates, receipts, and HTML live under the gitignored `.archify/<type>-<slug>-20261213-145755/`
folders (viewer bundles stay local); regenerate any diagram with
`ARCHIFY_CHROME=<chromium> ARCHIFY_CHROME_NO_SANDBOX=1 node ~/.opencode/skills/archify/bin/archify.mjs finalize <type> <candidate.json> <output.html> --repo-root . --quality showcase`.

Separately, nine real-data plots were generated from the committed tables by
`scripts/plot_algorithm_tables.py` (assertions pin every cited value) into
`reports/figures/archify-algorithms/`: locked-test metrics with CIs, CV stability, FN:FP cost
frontier, RQ3 size/fit frontier, RQ1 outlier policies, RQ2 transfer, SHAP global importance
(LR top 12), SHAP rank stability, and the fairness recall screen. Automated gates passed;
perceptual review was limited to spot-checked plots and the browser-check evidence — no claim
of full visual review is made.

## 3. Key results

- **Demo works end-to-end locally:** dashboard → API → committed tables for all read pages
  (browser-verified, no console errors); Predict trains the RQ3-selected Logistic Regression
  on the locked train split (2,904 rows) and scores the median profile at p=0.2086.
- **Fairness screen flags a real gap (train OOF, threshold 0.5):** scholarship holders'
  dropout recall is **0.454 vs 0.847** for non-holders (prevalence 0.136 vs 0.488; precision
  0.778 vs 0.893). Gender-coded recall spread is 0.127, age-band spread 0.196 (under-21 lowest
  at 0.699). Overall train-OOF macro-F1 0.877, precision 0.886, recall 0.810. This is a
  screening signal requiring dedicated review — it was **not** used to tune anything.
- **No Phase 2/3 numbers changed:** the API serves the committed artefacts verbatim
  (LR test macro-F1 0.891, CV 0.879; RQ1 no-gain, RQ2 transfer, RQ4 SHAP stability unchanged).

## 4. Deviations and decisions

- **D-017** (accepted): committed-table API + lazy train-only predictor (503 without local
  UCI CSV / `ml` extra); fairness on train OOF only; dep-light dashboard (hand-pinned
  Vite 5/React 18/TS, CSS bars, no router/chart deps); `httpx` added to `dev` solely for
  FastAPI `TestClient` tests.
- **QA follow-up (same phase):** `/health` validates local inputs without fitting; the first
  prediction fits lazily and preparation failures return 503. The Predict page now discloses
  the scholarship recall gap next to scores, per D-017.
- **Predict page shows committed RQ4 local cases**, not per-request SHAP: honest scope for a
  demo and avoids a slow/fragile explanation path in the request handler.
- **Demo-profile defaults** are locked-train medians/modes embedded in `dashboard/src/features.ts`
  and labelled as editable illustrations, not real students.
- **CORS** is restricted to localhost dashboard origins (5173); no auth (research prototype).

## 5. Risks and open questions

- **Scholarship recall gap:** before any advisor-facing claim, the owner should decide whether
  a dedicated fairness study (with prevalence-aware metrics and human review) is required in
  Phase 5/6. The dashboard currently discloses the gap on the Overview and Predict pages.
- **Gender coding:** UCI `Gender` 0/1 semantics are undocumented in the dataset; the UI shows
  codes as stored and must not label them.
- **Clean-clone demo prerequisites:** full demo needs `.[ml,api]` extras, `npm install`, and the
  local (gitignored) UCI CSV for prediction. A dev-only clone passes `make verify` but cannot
  score profiles — documented in `README.md`, but a stranger test (Phase 5) should confirm it.
- **Frontend supply chain:** lockfile-pinned; `npm audit` reports 2 dev-only findings (1
  moderate, 1 high) and **0** with `--omit=dev`. Still worth a Phase 5 audit pass.
- **API hardening:** no request-body size limit and wildcard `allow_headers` (origins are
  restricted to the dashboard); fine for loopback use, revisit before any exposure.
- **Readiness semantics:** `/health` validates inputs, not trainability; a fit-time failure after
  a successful readiness check returns 503 on prediction (covered by the unreadable-data test).
- **No persistence/auth:** scores are computed in-memory; nothing is stored. Correct for a
  research prototype, insufficient for any deployment narrative.
- **Notebook reproducibility:** `make notebook` is now the documented path and a unit test guards
  executed, error-free, inline-figure outputs. A reader without `.[dev,ml]` or the raw CSV still
  cannot execute it, which is documented in `README.md`.
- **Branch not pushed/merged:** 34 commits ahead of `develop`; merge requires owner approval.

## 6. Proposed Phase 5 task list (requires approval)

1. **T-501 README polish:** architecture diagram refresh, results summary, limitations, and the
   15-minute stranger test (clone → verify → demo) with timing notes.
2. **T-502 Screenshots/GIF:** dashboard captures for Overview/Performance/SHAP/Predict.
3. **T-503 Docs finalization:** `MODEL_SELECTION.md`, `ARCHITECTURE.md`, decision index sanity pass.
4. **T-504 Fairness follow-up decision:** scope (or explicitly defer) a dedicated subgroup study
   for the scholarship-holder recall gap; update dashboard copy accordingly.
5. **T-505 Phase 5 gate report** and optional technical write-up / short demo video.

## 7. Gate decision

**Re-presented for approval after the owner's manual-review changes were applied (§2.2).**

- [x] Approved by owner — Phase 5 may start *(only on a separate owner instruction to start it; approval alone does not start Phase 5 — see closure note below)*
- [ ] Changes requested (list below)

No Phase 5 task may begin before approval. Demo reproduction:
`uv pip install -e ".[dev,ml,api]"`, place the UCI CSV at `data/raw/uci_697/data.csv`,
then `make api` and `make dashboard` in two terminals.

---

## Addendum — V2 research track (2026-12-14, D-025; additive, V1 body above unchanged)

The V2 execution (`reports/v2_execution_strategy.md`) was carried out on
`feature/p2-methodology-design` from checkpoint tag
`v2-checkpoint-preimpl-2026-12-14`. It does **not** change the gate decision
above (Phase 4 approval still pending; Phase 5 not started). V2 findings that
bear on this gate:

- **Evaluation integrity:** the 726-row set is classified *potentially
  compromised / uncertain* after repeated V1 scoring. All V2 comparisons use
  train-only nested/cross-fitted OOF evaluation; no V2 number in
  `reports/v2_*.md` is a test-split number.
- **Model:** no V2 intervention (class weighting, 6-candidate tuning per
  model, cross-fitted Platt calibration, encoding variants) earned adoption
  over baseline Logistic Regression under equal budget with paired CIs
  (`reports/v2_model_comparison.md`). The demo predictor is therefore unchanged.
- **Fairness:** the scholarship-holder recall gap persists under every
  strategy (Stage D diagnosis: within-holder ranking limitation, ROC-AUC
  ≈0.83 vs 0.94) and remains disclosed on Overview/Predict. It is not resolved
  by V2 and must not be described as resolved.
- **Product contract (Stage H):** `POST /api/v1/predict` additively returns
  `near_threshold` (probability within ±0.10 of the 0.5 demo policy cutoff)
  and `unsupported_features` (categorical codes unseen in locked training
  data). Complete-profile probabilities are bit-identical to the checkpoint
  (verified: 0.200381399713738 on the locked-train median profile). The
  dashboard surfaces both notices (EN/AR) plus an explicit
  probability-vs-policy note. Numeric out-of-range backend rejection remains
  a documented limitation (frontend range warnings only).
- **Transfer/robustness:** zero-shot UCI→OULAD macro-F1 0.802 with poor
  transfer calibration (ECE 0.108); diagnostic target recalibration barely
  helps. Robustness degrades gracefully to 10% noise; all-unseen-categorical
  inputs previously scored ≈0 silently — now surfaced via
  `unsupported_features`.


### Closure note — Phase 4 APPROVED by owner (2026-12-14); non-blocking observations M3–M5

The owner accepted the evidence-based review recommendation and **APPROVED**
Phase 4 on 2026-12-14. This approval is separate from any merge or release
decision; no merge into `develop`/`main` is made by it, and Phase 5 has
**not** been started.

Recorded transparently as **outstanding, non-blocking** (not resolved, not
claimed resolved):

- **M3 — Evidence layering at current HEAD:** gate §2 browser (30/30) and
  fresh-clone evidence anchor at `76cc6f4`. Current-HEAD (`83ebcff` at
  approval) assurance is layered — `make verify` 297 passed, dashboard
  build + guard suites, API round-trip — rather than one fresh
  clean-clone + browser visual-QA run at HEAD. Browser visual QA across
  en/ar × light/dark remains outstanding (per D-024).
- **M4 — Selectable-but-unsupported dropdown values:** some legitimate UCI
  codes present in the full 4,424-row data are absent from locked-train
  support (7 categorical fields, e.g. `Father's occupation` 101/152/195,
  `Nacionality` 21). If offered by the full-codebook dropdowns and selected,
  the API scores the profile while reporting those fields in
  `unsupported_features` (encoder ignores unseen codes). Messaging is
  accurate; the UI-offering vs train-support mismatch is recorded, not fixed here.
- **M5 — "Equal budget" definition:** Stage E equal budget means equal
  candidate/evaluation effort (6 pre-registered candidates per model), not
  equal wall-clock runtime (e.g. tuned RF ≈107 s vs tuned LR ≈9 s measured).
  Recorded so the term is not misread as equal compute.
