# Basira Phase 0 Bootstrap — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use `executing-plans` (inline) or `subagent-driven-development` (fresh agent per task). Steps use checkbox (`- [ ]`) tracking. Source of truth remains `BASIRA_PROJECT_BRIEF.md` + `docs/`.

**Goal:** Bootstrap `basira-student-analytics` as a reproducible, leakage-safe, model-agnostic research project: repo structure, docs split, governance, OpenCode provider/model configuration (OpenCode as exclusive LLM gateway), optional local inference via llama-swap, automated verification, and Phase 0 gate report — pushed to `git@github.com:saoula2026/basira-student-analytics.git`.

**Architecture:** Model-Agnostic Hybrid. OpenCode is the only LLM control plane (Plan/Build/Review/Research). The `basira` Python package never imports a provider SDK or hardcodes a model. ML stack is scikit-learn/XGBoost/SHAP, untouched by LLM concerns. Local inference (llama-swap + llama.cpp) is optional; cloud/free models remain primary on this 5.2 GB-RAM, no-GPU lab.

**Tech Stack:** Python 3.12 (uv-managed), pandas, scikit-learn, XGBoost, SHAP, FastAPI, React + TypeScript (Vite), pytest/ruff/mypy, pre-commit, GitHub Actions, OpenCode v1.18.31 config schema (v1 `provider`/`agent` keys), llama-swap v282.

## Global Constraints

- Python >= 3.11 in `pyproject.toml`; CI and local dev use 3.12 via `uv`.
- ruff line length 100; Conventional Commits; branches per Git Flow in `docs/GIT_FLOW.md`.
- No secrets in the repo or config values — only `{env:VAR}` / `{file:path}` references.
- No data files, model binaries, `.env`, or keys tracked by git.
- Never claim "production-ready"; use "production-oriented research prototype".
- Test set locked; preprocessing fitted on train only (enforced from Phase 2 onward).
- `make verify` is the single gate; never weaken a check to pass.
- Phase transitions require a human-approved gate report.

## Branch & Dependency Graph (Git Flow)

```text
main ──> develop
          ├── feature/p0-plan        (no deps)                → plan doc
          ├── feature/p0-scaffold    (deps: plan)             → structure + tooling
          ├── feature/p0-docs        (deps: plan)             → docs split + governance
          ├── feature/p0-opencode    (deps: scaffold)         → OpenCode + llama-swap config
          ├── feature/p0-gate        (deps: scaffold, docs, opencode) → checks + gate report
          └── release/0.1.0          (deps: gate approved)    → tag v0.1.0 → main → back-merge
```

Dependency rules for parallel work (new chat / subagent per branch):

1. `feature/p0-scaffold` and its tooling must land before `feature/p0-opencode` (scripts dir, Makefile).
2. `feature/p0-docs` is content-independent of `p0-scaffold` but must merge after it to keep review small.
3. `feature/p0-gate` starts only after the first three merges into `develop`.
4. `release/0.1.0` branches from `develop` after human approval; merge commit to `main`, tag `v0.1.0`, back-merge to `develop`.

## File Structure (Phase 0 target)

```text
AGENTS.md  CLAUDE.md  opencode.json  PROJECT_MEMORY.md  README.md  LICENSE
pyproject.toml  Makefile  .pre-commit-config.yaml  .gitignore  .env.example
.github/workflows/ci.yml  .github/pull_request_template.md
config/
  opencode/global.example.json      # machine-level provider template (no secrets)
  llama-swap/config.yaml            # optional local inference (repo copy)
docs/
  ARCHITECTURE.md CREDENTIALS.md DATASET_STRATEGY.md DECISIONS.md GIT_FLOW.md
  MASTER_PROMPT.md METHODOLOGY.md MODEL_PROVIDERS.md MODEL_SELECTION.md
  OPENCODE_SETUP.md PITCH.md PLAN_MARGIN_NOTES.md PRODUCT_SPEC.md
  RESEARCH_QUESTIONS.md ROADMAP.md TASKS.md AGENT_PROTOCOL.md ETHICS.md
  superpowers/plans/2026-12-12-basira-phase0-bootstrap.md
src/basira/{__init__,config}.py + empty subpackages (data, features, anomaly, models,
  evaluation, explain, pipelines, api) with __init__.py
tests/{unit,integration,leakage,api}/ placeholder tests
scripts/check_structure.py check_docs.py check_repro.py check_no_secrets.py check_opencode_config.py
scripts/schema/opencode-config.schema.json + SCHEMA_SOURCE.md
experiments/configs/example.yaml  notebooks/  dashboard/  models/  reports/ (gitkeeps)
```

---

## Task 1: Repository bootstrap & Git Flow

**Files:** Create: `.gitignore`, `LICENSE`, `.env.example`, initial `README.md`.

- [ ] **Step 1:** `git init -b main`; commit housekeeping + brief.
- [ ] **Step 2:** `git checkout -b develop`.
- [ ] **Verify:** `git log --oneline -1`, `git branch` shows `main`, `develop`.

## Task 2: Plan document

**Files:** Create `docs/superpowers/plans/2026-12-12-basira-phase0-bootstrap.md`.

- [ ] **Step 1:** Write this plan (branch graph, tasks, acceptance criteria).
- [ ] **Verify:** File exists; every later task referenced; `git status` clean after commit.
- [ ] **Commit:** `docs: add Phase 0 implementation plan`.

## Task 3: Project scaffold & tooling

**Files:** Create `pyproject.toml`, `Makefile`, `.pre-commit-config.yaml`,
`.github/workflows/ci.yml`, `.github/pull_request_template.md`, tree placeholders,
`src/basira/__init__.py`, `src/basira/config.py`, `tests/unit/test_config.py`,
`tests/leakage/test_leakage_guard.py`, `experiments/configs/example.yaml`, `scripts/*`.

- [ ] **Step 1:** Create directory tree with `.gitkeep` for data/models/notebooks/reports/dashboard.
- [ ] **Step 2:** `pyproject.toml` — project metadata; extras `dev` (pytest, pytest-cov, ruff, mypy, pre-commit, jsonschema, pyyaml), `ml` (pandas, numpy, scikit-learn, xgboost, imbalanced-learn, shap), `api` (fastapi, uvicorn, pydantic).
- [ ] **Step 3:** `src/basira/config.py` — `SEED = 42`, `ROOT` paths, `get_paths()`; typed.
- [ ] **Step 4:** `Makefile` targets: `setup test lint format typecheck verify verify-fast check-* train api dashboard swap-up swap-down bench-local`.
- [ ] **Step 5:** Scripts:
  - `check_structure.py` — required paths exist; tracked forbidden files (`.env`, data, models, keys) absent.
  - `check_no_secrets.py` — regex scan of `git ls-files` for provider key patterns; allow `{env:...}`/`{file:...}`.
  - `check_docs.py` — required docs exist; DECISIONS contains D-006..D-008; AGENTS has skills + model-agnostic sections.
  - `check_repro.py` — imports `basira.config`, verifies `SEED == 42` and deterministic RNG.
  - `check_opencode_config.py` — schema-validates `opencode.json` and `config/opencode/global.example.json` against vendored schema; rejects v2-only `providers`/`agents` top-level keys; runtime-checks `opencode debug config` when binary exists.
- [ ] **Step 6:** Placeholder tests: config seed, leakage guard (fit-on-train invariant test placeholder), API health placeholder (`tests/api`).
- [ ] **Step 7:** CI (GitHub Actions): Python 3.12 + uv, `make verify` (runtime OpenCode check auto-skipped).
- [ ] **Step 8:** `make setup` (uv venv + `uv pip install -e ".[dev]"`), `make verify` (lint, format-check, mypy src, pytest).
- [ ] **Verify:** `make verify` exits 0. Commit `feat: bootstrap project structure and verification tooling`.

## Task 4: Documentation split & governance

**Files:** Brief Parts 1–16 → `README.md`, `docs/*`, `PROJECT_MEMORY.md`, `AGENTS.md`, `CLAUDE.md`, `docs/ETHICS.md`, `docs/TASKS.md`, revised `docs/OPENCODE_SETUP.md`, `docs/MODEL_PROVIDERS.md`, `docs/CREDENTIALS.md`, updated `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, `docs/DECISIONS.md`.

- [ ] **Step 1:** Split verbatim-mapped parts (1,2,4,5,6,7,8,10,11,12,13,14,15) with cross-links.
- [ ] **Step 2:** `AGENTS.md` = Brief Part 3 + always-on skills policy + LLM/provider policy + quality-first routing + Ask-first updates.
- [ ] **Step 3:** `PROJECT_MEMORY.md` = Brief Part 9 + revised current state, D-006..D-008, infra facts (OpenCode 1.18.31, llama-swap v282, 5.2 GB RAM/no GPU), open questions.
- [ ] **Step 4:** New `docs/MODEL_PROVIDERS.md` (inventory, capabilities/context/cost with models.dev snapshot date, agent recommendations, fallback/escalation, local optional, switching cheatsheet) and `docs/CREDENTIALS.md` (env/file secrets, multi-key via distinct provider IDs, rotation, leak prevention).
- [ ] **Step 5:** `docs/DECISIONS.md` — D-001..D-005 preserved; add D-006 Model-Agnostic Hybrid, D-007 Credentials/multi-key, D-008 Quality-first routing.
- [ ] **Step 6:** `docs/OPENCODE_SETUP.md` rewrite — installed 1.18.31 uses v1 `provider`/`agent` keys; v2 `providers` unsupported; schema validation result; examples.
- [ ] **Step 7:** `docs/TASKS.md` Phase 0 tasks T-001..T-010 with acceptance criteria; `docs/ROADMAP.md` Phase 0 DoD updated (schema validation, no secrets, provider docs, optional local).
- [ ] **Verify:** `make check-docs` exits 0.

## Task 5: OpenCode + optional local inference configuration

**Files:** Create `opencode.json`, `config/opencode/global.example.json`, `config/llama-swap/config.yaml`, `scripts/schema/*`; modify `~/.config/opencode/opencode.jsonc` (backup first) and create `~/.config/llama-swap/config.yaml` + `~/.config/systemd/user/llama-swap.service` (machine-level, not committed).

- [ ] **Step 1:** Repo `opencode.json`: agents plan/build/review/research, `model`, `small_model`, permissions, instructions. No secrets.
- [ ] **Step 2:** Global example: catalog providers documented via env refs; `llama-swap` custom provider; multi-account provider-ID pattern.
- [ ] **Step 3:** Add `llama-swap` provider to live global config (additive; existing MCP block preserved).
- [ ] **Step 4:** llama-swap config: macro with llama-server flags, one local model (deferred binary/model), `ttl`, `local` group `swap: true`, systemd user unit on `127.0.0.1:9292`.
- [ ] **Step 5:** Validate: vendored schema (dated) + jsonschema; `opencode debug config` parses without diagnostics; `opencode models` lists provider when applicable; `llama-swap --version`.
- [ ] **Verify:** `make check-config` exits 0; document runtime evidence.

## Task 6: Memory seeding

**Files:** `PROJECT_MEMORY.md` (already), `reports/session_phase0.md`; MCP memory graph.

- [ ] **Step 1:** Create MCP entities `Basira`, `llama-swap (local lab)`, `opencode-setup` with observations (architecture, decisions, infra, constraints).
- [ ] **Step 2:** Relations: Basira uses llama-swap; Basira governed by AGENTS.md; opencode-setup serves Basira.
- [ ] **Verify:** `memory_read_graph` shows entities/relations; PROJECT_MEMORY updated.

## Task 7: Gate & release

- [ ] **Step 1:** `make verify` full run.
- [ ] **Step 2:** Write `reports/gate_phase_0.md` (tasks, evidence, schema validation, provider status, risks, Phase 1 proposal).
- [ ] **Step 3:** `release/0.1.0` → merge commit to `main`, tag `v0.1.0`, back-merge `main` → `develop`.
- [ ] **Step 4:** Push `main`, `develop`, all `feature/*`, `release/0.1.0`, tag to `origin`.
- [ ] **Verify:** `git ls-remote origin` shows refs; CI workflow present; gate report committed.

## Risks & Mitigations

| Risk | Mitigation |
|---|---|
| OpenCode v1.18.31 rejects v2 config keys | Use v1 `provider`/`agent`; re-validate on upgrade |
| 5.2 GB RAM cannot run local model alongside OpenCode+MCP | Local optional; TTL unload; measure before use |
| Cloud free-model availability changes | Model IDs only in config/docs; swap via `/models`; no code dependency |
| Secret leakage | `check_no_secrets.py`, `.gitignore`, env/file refs, pre-commit |
| Merge conflicts across parallel branches | Sequential merge order; small scopes; rebase before merge |
| Agent overreach | AGENTS.md permissions; `make verify`; phase gates; small commits |
