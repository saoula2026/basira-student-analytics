# Phase 4 Gate Report — Product Demo (API + Dashboard)

- Date: 2026-12-13
- Branch: local `feature/p2-methodology-design` at code HEAD `25ba7d8` (31 commits ahead of
  `develop`, not pushed; the final gate-report commit is docs-only)
- Status: **PASS — independently QA-verified; awaiting owner approval (APPROVED / CHANGES REQUESTED)**
- Scope: Phase 4 only (FastAPI service, fairness screen, React dashboard, demo check).
  No Phase 5 work started. Phase 3 was approved by the owner's "continue plan" instruction.
  The first gate draft was smoke-tested only; §2.1 records the later skeptical QA audit and
  the fixes it triggered (health readiness, Predict-page disclosure, form/bar hardening).

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-401 FastAPI service | Report-table endpoints + train-only LR predictor (503 without local data or with unreadable data, 422 on bad feature sets incl. post-cutoff keys) | `src/basira/api/{app,schemas,service}.py`; `tests/api/test_app.py` (11 tests) |
| T-402 Fairness + local cases | Train-OOF subgroup screen (no extra test touch); committed SHAP local-case drivers | `src/basira/evaluation/fairness.py`; `scripts/run_phase4_fairness.py`; `reports/phase4_fairness.md`; `reports/tables/rq4_local_cases.csv` |
| T-403 React dashboard | Overview / Performance & costs / SHAP Explorer / Predict pages; CSS bars; non-causal copy | `dashboard/src/{App,api,features,components}.tsx`; `make dashboard` |
| T-404 Demo check | Live API + Vite dev server smoke; median-profile predict | §2 evidence below |
| T-405 Phase 4 gate | This report | — |

**Deferred (not Phase 4 scope):** authentication, persistence/database, model binaries in git,
per-request SHAP in the Predict page (committed RQ4 cases are shown instead), screenshot/GIF
capture (Phase 5), any threshold/model change from fairness results.

## 2. Verification evidence

| Check | Result |
|---|---|
| `make verify` (code HEAD `25ba7d8`) | **124 passed, 1 warning** (third-party Starlette httpx deprecation notice); lint, format, mypy, structure, docs, secrets, repro, OpenCode config all pass |
| API tests (`tests/api/test_app.py`) | 11 passed locally with the `api` extra: health/summary, table echoes, SHAP filter, fairness echo/empty, predict happy path, 422 on post-cutoff/missing/non-numeric/unexpected features, 503 without data, and 503 + not-ready on unreadable local data (new QA test) |
| Live API smoke | `GET /health` validates the local file + cutoff schema + ml availability without fitting (`prediction_ready: true`); `/api/v1/summary` → LR CV 0.879 / test 0.891; `/api/v1/shap/importance` and `/api/v1/fairness` serve committed rows |
| Live predict | Median train profile (30 features) → `dropout_probability 0.2086` (reported 0.209), label graduate at 0.5; first prediction fits lazily in ~0.17 s |
| Frontend | `make dashboard-build` exit 0 (`tsc --noEmit` strict clean + Vite build, JS 160.67 kB / gzip 51.59 kB); headless Chromium exercised all four tabs with no console errors; Predict scored the median profile at 20.9% and the higher-risk preset at 100%; blank-field validation works |
| Fresh clone at `25ba7d8` | `make setup && make verify` exit 0; **59 passed, 14 skipped** (dev-only install; API/ml/SHAP modules skip cleanly) |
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
| Dashboard runtime | headless Chromium: all four tabs populate with real data; no console errors; 20.9% median and 100% higher-risk predictions; blank field rejected |
| Supply chain | `npm audit`: 2 dev-only findings (1 moderate, 1 high); `npm audit --omit=dev`: **0** |
| Fresh clone | at `25ba7d8`: setup + verify exit 0; 59 passed / 14 skipped (dev-only) |

**QA fixes applied:**

1. `/health` used to fit the LR pipeline on its first call (~1.6 s) and returned 500 for
   unreadable local data. It now validates the CSV, cutoff schema, and `ml` availability
   without fitting; preparation failures surface as 503, with a new regression test.
2. D-017 requires the scholarship recall gap to be disclosed wherever scores are shown; the
   Predict page now carries that disclosure. Blank numeric fields no longer silently become 0,
   and a missing/NaN bar value can no longer collapse every bar width.

**Residual findings (documented, not fixed in Phase 4):** the dashboard uses `Promise.all`, so
one failing read endpoint blanks all read pages; the API has no request-body size limit and
`allow_headers=["*"]` (origins are restricted); the fairness runner can emit literal `NaN` in
`results.json` for fully suppressed groups (not triggered by current data); npm advisories are
dev-only.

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
- **Dashboard resilience:** one failed read endpoint rejects the shared `Promise.all` and blanks
  all read pages; acceptable for a local demo, improve with `Promise.allSettled` in Phase 5.
- **API hardening:** no request-body size limit and wildcard `allow_headers` (origins are
  restricted to the dashboard); fine for loopback use, revisit before any exposure.
- **Readiness semantics:** `/health` validates inputs, not trainability; a fit-time failure after
  a successful readiness check returns 503 on prediction (covered by the unreadable-data test).
- **No persistence/auth:** scores are computed in-memory; nothing is stored. Correct for a
  research prototype, insufficient for any deployment narrative.
- **Branch not pushed/merged:** 31+ commits ahead of `develop`; merge requires owner approval.

## 6. Proposed Phase 5 task list (requires approval)

1. **T-501 README polish:** architecture diagram refresh, results summary, limitations, and the
   15-minute stranger test (clone → verify → demo) with timing notes.
2. **T-502 Screenshots/GIF:** dashboard captures for Overview/Performance/SHAP/Predict.
3. **T-503 Docs finalization:** `MODEL_SELECTION.md`, `ARCHITECTURE.md`, decision index sanity pass.
4. **T-504 Fairness follow-up decision:** scope (or explicitly defer) a dedicated subgroup study
   for the scholarship-holder recall gap; update dashboard copy accordingly.
5. **T-505 Phase 5 gate report** and optional technical write-up / short demo video.

## 7. Gate decision

- [ ] Approved by owner — Phase 5 may start
- [ ] Changes requested (list below)

No Phase 5 task may begin before approval. Demo reproduction:
`uv pip install -e ".[dev,ml,api]"`, place the UCI CSV at `data/raw/uci_697/data.csv`,
then `make api` and `make dashboard` in two terminals.
