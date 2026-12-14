# Roadmap & Definition of Done

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 8), split during Phase 0 on 2026-12-12. Phase 0 was revised during bootstrap; see the updated criteria below.

## Phase 0 — Bootstrap (revised 2026-12-12)
- [x] Create repo, structure, `.gitignore`, `pyproject.toml`, Makefile, pre-commit, CI.
- [x] Split the brief into the docs listed in Part 0.
- [x] Initialize `PROJECT_MEMORY.md`, `DECISIONS.md` (D-001..D-008).
- [x] Write and validate OpenCode configuration (`docs/OPENCODE_SETUP.md`,
  `docs/MODEL_PROVIDERS.md`, `docs/CREDENTIALS.md`); OpenCode is the exclusive LLM gateway.
- [x] Add automated checks: structure, docs, secrets, reproducibility, OpenCode schema.
- [ ] Optional: verify llama-swap auto-swap with one local model (deferred; no download yet).
- **Done when:** a clean clone runs `make setup && make verify`; OpenCode config validates
  against the official schema and loads in the installed runtime; no secrets are tracked; the
  Phase 0 gate report is approved (`reports/gate_phase_0.md`).

## Phase 1 — Dataset strategy (week 1)
- [x] Select primary dataset, check license, document provenance (D-009).
- [x] Data audit + schema validation.
- [x] Shortlist secondary dataset and draft mapping (no merge yet).
- [x] Phase 1 gate approved (`reports/gate_phase_1.md`, 2026-12-12).
- **Done when:** `DATASET_STRATEGY.md` is complete, loaders are tested, and the gate is approved.

## Phase 2 — Methodology core (weeks 2–3)
- [x] EDA notebook; leakage review.
- [x] Preprocessing pipeline + splits.
- [x] Baseline LogReg → RF → XGBoost.
- [x] Metrics + stability + cost module.
- **Done when:** model comparison table reproducible with one command. — Met: `make phase2`
  regenerates `reports/tables/phase2_*.csv` + `reports/figures/phase2_*.png` from
  `experiments/configs/phase2_baselines.yaml`; gate report `reports/gate_phase_2.md` written and
  approved by the owner's end-to-end continuation instruction (2026-12-12).

## Phase 3 — Research value (weeks 3–4)
- [x] RQ1 outlier experiments.
- [x] RQ2 merge / cross-dataset experiment + shift report.
- [x] RQ3 simple vs complex + cost frontier.
- [x] RQ4–RQ5 SHAP analysis.
- **Done when:** each RQ has a result, a figure, a table, and an honest conclusion (including "no significant effect" when that's the truth). — Met for RQ1–RQ5:
  `make phase3` regenerates the RQ1–RQ4 tables/figures/reports; gate report
  `reports/gate_phase_3.md` written and **approved by the owner's "continue plan" instruction (2026-12-13)**.

## Phase 4 — Product (weeks 4–6)
- [x] FastAPI endpoints + tests.
- [x] React dashboard pages.
- [x] Integrate SHAP explorer and performance pages.
- **Done when:** end-to-end demo works locally from a clean clone. — Met: API + dashboard demo
  verified locally (live `/health`, `/summary`, SHAP/fairness endpoints, median-profile predict
  p=0.209, headless-browser all four tabs, `make dashboard-build`); `make verify` 127 passed at
  `76cc6f4`; fresh clone at `76cc6f4` 62 passed / 14 skipped; independent QA audit 34/34; owner
  review fixes (notebook + dashboard UI/UX, 30/30 browser checks) recorded in gate §2.2; gate
  report `reports/gate_phase_4.md` **APPROVED by owner 2026-12-14** (see gate closure note; Phase 5 not started — separate instruction required). Owner remediation Parts 1–6 (2026-12-14) are complete on
  `feature/p2-methodology-design`; Part 5 refined encoding supersedes legacy-encoding
  numbers in the gate reports (see `reports/p3_encoding_plotting.md`). Demo extras
  (`.[ml,api]`, npm install, local UCI CSV) are documented in `README.md`; a dev-only clean
  clone still passes `make verify` (API/ml tests skip).

## Phase 5 — Documentation & polish (week 6–7)
- [x] README with architecture diagram, results, screenshots, limitations.
- [x] `MODEL_SELECTION.md`, `ARCHITECTURE.md`, `DECISIONS.md` final.
- [x] Short demo video / GIF; optional technical write-up. — Screenshots delivered
  (`reports/figures/phase5_screenshots/`); GIF/video deferred as optional (see final report).
- **Done when:** a stranger can understand, run, and evaluate the project in 15 minutes.
  — Met: timed fresh-clone stranger test ≈12.3 min clone→demo-ready on this lab
  (see `reports/v2_phase5_final_report.md`); Phase 5 gate: PASS WITH NON-CRITICAL ISSUES.

## Phase 6 — Optional production steps
Docker, PostgreSQL, authentication, logging/monitoring, CI/CD, deployment. Not required for MVP.

## Global Definition of Done
- Code runs end-to-end from a clean environment.
- Model selection is justified by the cost-aware rule.
- Explainability is integrated and caveated.
- Dashboard and API match the documented spec.
- README, decisions, and memory are up to date.
- Limitations are stated honestly.

---
