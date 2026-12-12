# Phase 4 — Product Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` (inline, owner said
> "continue plan"). Steps use checkbox syntax for tracking.

**Goal:** Turn the Phase 3 research results into a local demo: a FastAPI service over the
committed report tables plus a train-only predictor, a train-OOF fairness screen, and a
React dashboard (Overview / Performance / SHAP Explorer / Predict) that builds and runs
locally without touching the locked test split for any new fitting.

**Architecture:** `src/basira/api/` serves JSON read from `reports/tables/*.csv` (committed,
so a clean clone works) and lazily trains the RQ3-selected Logistic Regression pipeline on
the locked train split when the raw UCI CSV is present locally. `dashboard/` is a Vite +
React + TypeScript SPA (tab navigation, CSS bar charts, no router/chart dependencies) that
calls the API at `VITE_API_BASE_URL` (default `http://127.0.0.1:8000`).

**Tech Stack:** Python 3.12, FastAPI/uvicorn/Pydantic (already declared in the `api` extra),
scikit-learn pipelines, SHAP 0.54; React 18 + TypeScript + Vite 5; pytest with
`importorskip("fastapi")` guards so `.[dev]`-only clones keep `make verify` green.

## Global Constraints

- No new Python dependencies (the `api` extra is pre-declared in `pyproject.toml`).
- No LLM/provider code; model IDs, endpoints, keys never in application code.
- Locked test split: **no new fitting or evaluation on test**. Predictor trains on train
  split only; fairness uses train out-of-fold predictions only; SHAP case tables are the
  already-committed RQ4 artefacts.
- Prediction point stays end-of-1st-semester (30 features); `2nd sem` columns rejected.
- UI/report copy is non-causal; sensitive-attribute explanations carry a fairness warning;
  never "production-ready" (research prototype).
- Runtime paths via env vars only: `BASIRA_REPORTS_DIR`, `BASIRA_DATA_PATH`,
  `VITE_API_BASE_URL`. No absolute lab paths in code.
- `make verify` green after every task; frontend verified with `npm run build`.

---

## File Structure

| Path | Responsibility |
|---|---|
| `src/basira/api/service.py` | CSV report reader + lazy train-only predictor (no FastAPI import) |
| `src/basira/api/schemas.py` | Pydantic request/response models for predict/health |
| `src/basira/api/app.py` | `create_app()` factory, routes, `app` instance for uvicorn |
| `src/basira/evaluation/fairness.py` | Subgroup metric table from OOF scores |
| `scripts/run_phase4_fairness.py` | Train-OOF fairness screen → CSV/figure/report |
| `experiments/configs/phase4_fairness.yaml` | Fairness experiment parameters |
| `scripts/run_rq4_shap.py` (modify) | Also write `local_cases.csv` alongside importance/stability |
| `dashboard/package.json`, `vite.config.ts`, `tsconfig*.json`, `index.html` | Vite React TS scaffold (hand-written, pinned) |
| `dashboard/src/api.ts` | Typed API client |
| `dashboard/src/features.ts` | Feature metadata + editable demo-profile defaults (data medians) |
| `dashboard/src/App.tsx`, `main.tsx`, `styles.css`, `components.tsx` | Tabs: Overview, Performance, SHAP Explorer, Predict; CSS bar charts |
| `tests/api/test_app.py` | TestClient tests over fixture report tables + synthetic predict data |
| `tests/unit/test_fairness.py` | Subgroup metric unit tests |
| `reports/phase4_fairness.md`, `reports/tables/phase4_fairness.csv`, `reports/figures/phase4_fairness.png` | Fairness deliverable |
| `reports/tables/rq4_local_cases.csv` | Committed SHAP local-case drivers for the dashboard/API |
| `reports/gate_phase_4.md` | Phase 4 gate report |

---

### Task 1 (T-401): FastAPI service over report tables + train-only predictor

**Files:**
- Create: `src/basira/api/service.py`, `src/basira/api/schemas.py`, `src/basira/api/app.py`,
  `tests/api/test_app.py`; delete/replace `tests/api/test_placeholder.py`.
- Modify: `Makefile` (`api` target runs uvicorn; guard message when `api` extra missing).

**Interfaces:**
- `ReportService(reports_dir: Path)` with `rows(name: str) -> list[dict[str, Any]]` (missing
  file → `[]`; NaN → `None`), `performance_models()`, `costs()`, `frontier()`, `outliers()`,
  `transfer()`, `shap_importance(model: str | None)`, `shap_stability()`, `local_cases()`,
  `fairness()`, `model_info() -> dict` (selected RQ3 baseline row + `prediction_ready`).
- `Predictor(data_path: Path)` with `ready() -> bool`, `predict(features: dict) -> float`
  (probability of dropout). Trains `build_model("logistic_regression")` on the locked train
  split only (seed 42 split of `load_uci697_dropout(..., apply_cutoff=True)`), cached.
  Raises `PredictorUnavailable` when the CSV or `ml` deps are absent; raises `ValueError`
  on missing/extra/post-cutoff feature keys.
- `create_app(reports_dir: Path | None = None, data_path: Path | None = None) -> FastAPI`;
  routes: `GET /health`, `GET /api/v1/summary`, `GET /api/v1/performance/models`,
  `GET /api/v1/performance/costs`, `GET /api/v1/performance/frontier`,
  `GET /api/v1/rq/outliers`, `GET /api/v1/rq/transfer`, `GET /api/v1/shap/importance`,
  `GET /api/v1/shap/stability`, `GET /api/v1/shap/cases`, `GET /api/v1/fairness`,
  `GET /api/v1/model/info`, `POST /api/v1/predict`.
- `POST /api/v1/predict` body: `{"features": {<30 UCI feature names>: value}}` →
  `{"dropout_probability": float, "predicted_label": 0|1, "threshold": 0.5, "model": "logistic_regression"}`;
  503 when predictor unavailable, 422 on feature-set mismatch.

**Steps:**
- [ ] Write failing tests in `tests/api/test_app.py` (fixture CSVs in `tmp_path`, synthetic
      UCI CSV for predict): health, summary selected model, table endpoints filter/echo,
      predict returns probability in [0,1] and rejects `2nd sem` key with 422, predict 503
      when data missing.
- [ ] Run tests → FAIL (no app module).
- [ ] Implement `service.py`, `schemas.py`, `app.py`; install `api` extra locally
      (`uv pip install -e ".[api]"`, Aliyun mirror if PyPI stalls).
- [ ] Tests PASS; `make api` smoke: start uvicorn on 127.0.0.1:8000, curl `/health` and one
      table endpoint, stop server.
- [ ] Commit `feat: FastAPI service over Phase 2-3 report tables with train-only predictor`.

### Task 2 (T-402): Fairness screen (train OOF) + committed SHAP local cases

**Files:**
- Create: `src/basira/evaluation/fairness.py`, `scripts/run_phase4_fairness.py`,
  `experiments/configs/phase4_fairness.yaml`, `tests/unit/test_fairness.py`.
- Modify: `src/basira/reporting/plots.py` (`plot_fairness` bars),
  `scripts/run_rq4_shap.py` (write `local_cases.csv`), `Makefile` (`rq4` copy, `fairness` target).

**Interfaces:**
- `subgroup_metrics(y_true, scores, groups: dict[str, pd.Series], *, min_rows: int = 30) -> pd.DataFrame`
  with columns `attribute, group, n, prevalence, accuracy, macro_f1, precision_pos, recall_pos`;
  groups smaller than `min_rows` or single-class are reported with `n` and NaN metrics excluded.
- Script: 5-fold OOF scores on locked **train** split (seed 42) for the LR pipeline; attributes
  `Gender`, `Scholarship holder`, `Debtor`, age band derived from `Age at enrollment`
  (<21, 21–30, >30). Writes `reports/tables/phase4_fairness.csv`,
  `reports/figures/phase4_fairness.png`, `reports/phase4_fairness.md` with explicit
  "screening only, no intervention/tuning" caveats.
- `local_cases.csv` long format: `case_label, category, test_position, feature, contribution, rank`.

**Steps:**
- [ ] Failing unit tests for `subgroup_metrics` (known small arrays; tiny-group exclusion).
- [ ] Implement fairness module + script + plot; run on real data; inspect gaps.
- [ ] Add `local_cases.csv` write to RQ4 script; rerun `make rq4`; commit regenerated CSV.
- [ ] `make verify` + commit `feat: train-OOF fairness screen and committed SHAP local cases`.

### Task 3 (T-403): React dashboard (Overview / Performance / SHAP / Predict)

**Files:**
- Create: `dashboard/package.json`, `dashboard/vite.config.ts`, `dashboard/tsconfig.json`,
  `dashboard/tsconfig.node.json`, `dashboard/index.html`, `dashboard/src/main.tsx`,
  `dashboard/src/App.tsx`, `dashboard/src/api.ts`, `dashboard/src/features.ts`,
  `dashboard/src/components.tsx`, `dashboard/src/styles.css`, `dashboard/src/vite-env.d.ts`.
- Modify: `Makefile` (`dashboard` = dev server on 127.0.0.1:5173; add `dashboard-build`).

**Interfaces:**
- `api.ts`: `getJson<T>(path)`, `getSummary()`, `getPerformance()`, `getCosts()`,
  `getFrontier()`, `getShapImportance(model)`, `getShapStability()`, `getCases()`,
  `getFairness()`, `getModelInfo()`, `predict(features)`; base from `import.meta.env.VITE_API_BASE_URL`.
- `features.ts`: `FEATURES: {name, kind: "numeric"|"categorical", default: number|string}[]`
  for the 30 prediction-point features (numeric defaults = UCI medians, categorical = modes),
  plus `demoProfile()` returning the defaults object.
- Pages consume Task 1/2 endpoints only; Predict posts to `/api/v1/predict` and renders
  probability + threshold note (503 shows the "install ml extra + provide data" guidance).

**Steps:**
- [ ] Scaffold files; `npm install` in `dashboard/` (mirror registry if npmjs stalls).
- [ ] Implement client + pages + CSS bars/tables; honest non-causal copy with caveats.
- [ ] `npm run build` passes; fix TS errors.
- [ ] Commit `feat: React dashboard for performance, SHAP, and prediction demo`.

### Task 4 (T-404): End-to-end demo check

**Steps:**
- [ ] Install extras: `uv pip install -e ".[dev,ml,api]"` (code already present for ml).
- [ ] Start API + dashboard dev server; curl `/health`, `/api/v1/summary`,
      `/api/v1/shap/importance?model=logistic_regression`, `POST /api/v1/predict` with the
      demo profile; fetch dashboard index HTML. Record exits.
- [ ] `npm run build` in `dashboard/`; `make verify` in repo.
- [ ] Commit any fixes as `fix: ...` / `feat: ...`.

### Task 5 (T-405): Phase 4 closeout + gate

**Files:** `docs/TASKS.md`, `docs/ROADMAP.md`, `PROJECT_MEMORY.md`, `docs/DECISIONS.md` (D-017),
`reports/gate_phase_4.md`, `README.md` (run instructions if absent/stale).

**Steps:**
- [ ] Record D-017 (API env config, train-only predictor/fairness, dashboard dep-light design).
- [ ] Update TASKS (T-401…T-405 done), ROADMAP Phase 4 boxes, PROJECT_MEMORY state + log.
- [ ] Fresh-clone `make setup && make verify` (dev-only; API tests skip without fastapi).
- [ ] Gate report: tasks, evidence, demo results, deviations, risks, Phase 5 proposal.
- [ ] Stop for owner APPROVED / CHANGES REQUESTED.

---

## Self-Review

- Spec coverage: gate §6 T-401→Task 1, T-402→Task 2, T-403→Task 3, T-404→Task 4, T-405→Task 5.
- No placeholders: endpoints, schemas, env vars, file paths, and test behaviours are exact.
- Type consistency: `Predictor`/`ReportService` defined in Task 1 are consumed unchanged by
  Tasks 3–4; fairness CSV columns defined in Task 2 match the `/api/v1/fairness` payload.
- Judgment calls (recorded in D-017): fairness on train OOF (no extra test touch); predictor
  trains on train split only and returns 503 without local data; dashboard uses CSS bars
  instead of a charting dependency; SHAP `local_cases.csv` exported from the existing RQ4 run.
