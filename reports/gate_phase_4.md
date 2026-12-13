# Phase 4 Gate Report — Product Demo (API + Dashboard)

- Date: 2026-12-13
- Branch: local `feature/p2-methodology-design` (27 commits ahead of `develop` at `06fa2cc`, not pushed)
- Status: **PASS — awaiting owner approval (APPROVED / CHANGES REQUESTED)**
- Scope: Phase 4 only (FastAPI service, fairness screen, React dashboard, demo check).
  No Phase 5 work started. Phase 3 was approved by the owner's "continue plan" instruction.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-401 FastAPI service | Report-table endpoints + train-only LR predictor (503 without local data, 422 on bad feature sets incl. post-cutoff keys) | `src/basira/api/{app,schemas,service}.py`; `tests/api/test_app.py` (10 tests) |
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
| `make verify` (closeout tree at `06fa2cc`) | **123 passed, 1 warning** (third-party Starlette httpx deprecation notice); lint, format, mypy, structure, docs, secrets, repro, OpenCode config all pass |
| API tests (`tests/api/test_app.py`) | 10 passed locally with the `api` extra: health/summary, table echoes, SHAP filter, fairness echo/empty, predict happy path, 422 on post-cutoff/missing features, 503 without data |
| Live API smoke | `GET /health` → ok, `prediction_ready: true`; `/api/v1/summary` → LR CV 0.879 / test 0.891; `/api/v1/shap/importance` and `/api/v1/fairness` serve committed rows |
| Live predict | Median train profile (30 features) → `dropout_probability 0.209`, label graduate at 0.5 |
| Frontend | `npm install` exit 0 (~seconds, lockfile committed); `npm run build` exit 0 (`tsc --noEmit` strict clean + Vite build, JS 160 kB / gzip 51 kB); Vite dev server served the app on 127.0.0.1:5173 |
| Fresh clone | `make setup && make verify` at the closeout commit — exact hash/counts in `PROJECT_MEMORY.md` §8 (dev-only; API/ml tests skip cleanly) |
| Locked test discipline | Predictor and fairness fit/score **train rows only**; no new test-split fitting or evaluation in Phase 4 (D-017) |

Environment: Python 3.12, FastAPI 0.168.0, uvicorn 0.56.0, scikit-learn 1.10.0, SHAP 0.54.1;
Node v24.18.0 / npm 9.2.0, Vite 5.4.21, React 18.3.

## 3. Key results

- **Demo works end-to-end locally:** dashboard → API → committed tables for all read pages;
  Predict trains the RQ3-selected Logistic Regression on the locked train split (2,904 rows)
  and scores the median profile at p=0.209.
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
- **Predict page shows committed RQ4 local cases**, not per-request SHAP: honest scope for a
  demo and avoids a slow/fragile explanation path in the request handler.
- **Demo-profile defaults** are locked-train medians/modes embedded in `dashboard/src/features.ts`
  and labelled as editable illustrations, not real students.
- **CORS** is restricted to localhost dashboard origins (5173); no auth (research prototype).

## 5. Risks and open questions

- **Scholarship recall gap:** before any advisor-facing claim, the owner should decide whether
  a dedicated fairness study (with prevalence-aware metrics and human review) is required in
  Phase 5/6. The dashboard currently discloses the gap on the Overview page.
- **Gender coding:** UCI `Gender` 0/1 semantics are undocumented in the dataset; the UI shows
  codes as stored and must not label them.
- **Clean-clone demo prerequisites:** full demo needs `.[ml,api]` extras, `npm install`, and the
  local (gitignored) UCI CSV for prediction. A dev-only clone passes `make verify` but cannot
  score profiles — documented in `README.md`, but a stranger test (Phase 5) should confirm it.
- **Frontend supply chain:** npm dependencies are lockfile-pinned; `npm audit` reported
  2 vulnerabilities (1 moderate, 1 high) in transitive dev tooling at install time — not
  affect­ing the served bundle, but worth a Phase 5 audit pass.
- **No persistence/auth:** scores are computed in-memory; nothing is stored. Correct for a
  research prototype, insufficient for any deployment narrative.
- **Branch not pushed/merged:** 27+ commits ahead of `develop`; merge requires owner approval.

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
