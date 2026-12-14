# Phase 0 Gate Report — Bootstrap

- Date: 2026-12-12
- Phase: 0 (Bootstrap)
- Branch: `feature/p0-gate` → `develop`; release `v0.1.0`
- Status: **PASS — awaiting human approval to start Phase 1**

> **Status resolution (Part 7 reconciliation, 2026-12-14):** Phase 0 was approved implicitly by the Phase 1 approval (2026-12-12; see `gate_phase_1.md`). The record below is the historical gate-time evidence.

## 1. Scope delivered

| Task | Result |
|---|---|
| T-001 Repository bootstrap & Git Flow | Done |
| T-002 Phase 0 plan | Done |
| T-003 Scaffold & tooling | Done |
| T-004 Documentation split & governance | Done (adapted extracts; see deviations) |
| T-005 OpenCode configuration | Done |
| T-006 Optional local inference setup | Done (model deferred) |
| T-007 Memory seeding | Done |
| T-008 Gate report | This document |
| T-009 Release v0.1.0 + push | Done on release branch |

## 2. Acceptance criteria (ROADMAP Phase 0)

| Criterion | Evidence | Status |
|---|---|---|
| Repo structure, tooling, CI | `031a32b`, `.github/workflows/ci.yml`, `make verify` | PASS |
| Brief split into docs | `docs/*`, `AGENTS.md`, `PROJECT_MEMORY.md`; `make check-docs` | PASS (adapted) |
| Decisions D-001…D-008 | `docs/DECISIONS.md` | PASS |
| OpenCode config validates and loads | jsonschema Draft 2020-12, vendored schema 2026-12-12; `opencode debug config` exit 0 | PASS |
| No secrets tracked | `scripts/check_no_secrets.py`; 0 provider accounts | PASS |
| Clean clone runs `make setup && make verify` | `/tmp/basira-clean`: all checks passed, 6 passed / 1 skipped | PASS |
| Optional llama-swap local model verified | Binary + config + unit verified; **model deferred** | DEFERRED (optional) |
| Gate report approved | This report | PENDING HUMAN |

## 3. Technical evidence

- **Config files:** `opencode.json` (agents, permissions, instructions; no secrets) and
  `config/opencode/global.example.json` (llama-swap + multi-account OpenRouter IDs via
  `{env:...}` / `{file:...}` references). Both schema-valid.
- **Runtime:** agents `plan/build/review/research` resolve; default model
  `opencode/deepseek-v4.1-flash-free`; `small_model` `opencode/mimo-v2.6-flash-free`.
- **Models available:** 12 (`11` free OpenCode Zen + `llama-swap/qwen-coder-1.5b` placeholder).
- **llama-swap:** `v282`; config valid with 1 model, `startPort 9292`, `ttl 300`; systemd user
  unit syntax verified and **disabled** (no llama-server/model installed).
- **Machine config change:** additive provider entry with backup
  `~/.config/opencode/opencode.jsonc.bak-20261212`; MCP servers preserved.
- **Checks:** structure, docs, secrets, reproducibility (seed 42), OpenCode schema + runtime.
- **Tooling:** Python 3.12 via uv; ruff 0.17.7; mypy 2.4.1 (strict, clean); pytest 9.2.0.

## 4. Deviations & known gaps

1. **Docs are adapted extracts, not verbatim copies** of all brief sections. Content and
   cross-links are preserved; `BASIRA_PROJECT_BRIEF.md` remains authoritative. Risk: drift.
2. **Skipped test is intentional:** API test placeholder skips until Phase 4 (FastAPI service).
3. Vendored schemas are large (`78 KB` config, `417 KB` models) but enable offline validation.
4. **Local model deferred** per no-download-without-approval rule; T-006 marked
   "done (model deferred)" and ROADMAP keeps the optional item unchecked.
5. Machine-level provider entry is tested for config resolution only; llama-swap is not running
   (no backend), so no generation was performed.
6. No paid provider connected; quality-first policy documented but free models only on this lab.

## 5. Risks & mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Docs drift from brief | Inconsistent requirements | Docs update in the same PR as behavior; brief cited per doc |
| Free-model quality variance | Weaker plan/build/review output | Escalate via `/models` to connected paid family when needed (D-008); human review |
| 5.2 GB RAM, no GPU | No meaningful local inference | Local optional; cloud/free gateway primary; measure before enabling |
| OpenCode 2.x migration | Config key changes | Pinned 1.18.31 behavior; revalidate schema and docs before upgrade |
| No credentials connected | Limited model choice | Documented connect procedure; no code changes required |
| Gate acceptance ambiguity | Phase creep | This report; explicit human approval required before Phase 1 |

## 6. Phase 1 proposal (requires approval)

Per `docs/ROADMAP.md` and `docs/TASKS.md` (T-101…T-104):

1. **T-101 Dataset selection:** decide primary dataset(s) with license verification, document
   schema mapping and merge justification (D-004); no silent merges.
2. **T-102 Data audit + schema module:** `src/basira/data/` typed loaders, validation report,
   missingness/duplicates/class balance; notebook for EDA only.
3. **T-103 Leakage-safe split & preprocessing skeleton:** stratified split, locked test set,
   `ColumnTransformer` fitted on train only; leakage tests.
4. **T-104 RQ1 anomaly experiment scaffold:** Isolation Forest + PCA→DBSCAN comparison with
   config capture and seed; results logged with imbalance-aware metrics.

No Phase 1 implementation begins before explicit approval. The test set remains untouched.

## 7. Gate decision request

Approve Phase 0 closure and the Phase 1 scope above? If approved, next action is T-101
(dataset selection); if not, list required corrections.

Approval: ______________________  Date: __________
