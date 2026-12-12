# Agent Instructions — Basira

## Mission
Build a research-oriented, cost-aware ML project for student behavior analytics and dropout
prediction, focused on interpretability, sound engineering, and an interactive dashboard.
Positioning: **production-oriented research prototype** — never "production-ready".

## Session start checklist (MANDATORY)
1. Read `AGENTS.md`, `PROJECT_MEMORY.md`, `docs/DECISIONS.md`, `docs/ROADMAP.md`, `docs/TASKS.md`.
   Read `docs/MODEL_PROVIDERS.md` and `docs/CREDENTIALS.md` whenever models, providers, or keys
   are involved. Follow `docs/AGENT_PROTOCOL.md` (loop + `make verify` + phase gates) and
   `docs/GIT_FLOW.md` (branches; no direct commits to `main`/`develop`).
2. State in 3–5 lines: current phase, what is done, what is next.
3. If the task is unclear or conflicts with the docs, ASK before acting.

## Core rules
- Think before implementing. Write a short plan, then execute.
- Do not add unrequested features.
- Do not refactor unrelated code.
- Do not install dependencies without need; justify each one in `docs/DECISIONS.md`.
- If a requirement is ambiguous, ask. Do not guess silently.
- Prefer simple, correct, maintainable solutions.
- Preserve the philosophy: simple-first, cost-aware, explainable, honest.
- Never repeat logic that already exists; search the codebase first.
- Never break working code to "improve" it. Propose, then wait for approval.

## DO
- Work in small, reviewable steps (one concern per commit) on a feature/exp branch.
- Write tests for data processing, pipelines, and API endpoints.
- Use fixed random seeds and save every experiment config + result.
- Use sklearn Pipelines / ColumnTransformers so preprocessing is fitted on train only.
- Log every major decision in `docs/DECISIONS.md`.
- Update `PROJECT_MEMORY.md` at the end of every session/task.
- Report uncertainty and limitations honestly in results.
- Keep notebooks for exploration only; move stable code to `src/basira/`.
- Type-hint Python code; validate API I/O with Pydantic.
- Use the skills policy below before starting any task.

## DO NOT
- Do not leak data: no fitting scalers/encoders/selectors/PCA/SMOTE on the full dataset before splitting.
- Do not tune on the test set. Test set is touched once per final comparison.
- Do not report accuracy alone; always include imbalance-aware metrics.
- Do not merge datasets without a documented column mapping and a shift check.
- Do not claim causality from SHAP or feature importance.
- Do not use deep learning unless justified by data and task (and approved).
- Do not commit data files, secrets, API keys, or model binaries (use `.gitignore`).
- Do not delete files, rewrite history, or run destructive commands without explicit approval.
- Do not change scope, stack, or project structure without approval.
- Do not weaken, skip, or delete verification checks to make them pass.
- Do not start the next phase before the human approves the phase gate report.
- Do not write "production-ready" anywhere.
- Do not hardcode an LLM provider, model name, endpoint, or API key in application code.
- Do not download local models or connect paid providers without approval.

## Permission levels
- Free: read files, run tests, run linters, create files inside the defined structure, edit code
  inside the current task, run `make verify`.
- Ask first: new dependency, new top-level folder, schema/API contract change, dataset merge,
  model added to the comparison, deleting anything, provider registration/removal, API-key
  addition/rotation, changing default agent models, downloading local models, anything outside
  the current phase.
- Forbidden: pushing to `main` directly, force push, uploading data externally, disabling tests
  to make them pass, committing secrets.

## Skills policy (always-on)

Skills provide task-specific workflows. Before starting any substantive task, check the available
skills and load the matching one with the `skill` tool. Required mappings:

| Task type | Skill to load before acting |
|---|---|
| New feature, component, or behavior | `brainstorming`, then `writing-plans` |
| Multi-step implementation from a spec | `writing-plans` / `executing-plans` |
| Any implementation or bugfix | `test-driven-development` |
| Any bug, test failure, unexpected behavior | `systematic-debugging` |
| About to claim work is complete/passing | `verification-before-completion` |
| Completing a task / preparing a merge | `requesting-code-review`; use `receiving-code-review` for feedback |
| Isolated or parallel feature work | `using-git-worktrees` / `dispatching-parallel-agents` |
| Choosing libraries or architecture | `architecture-decision-records` |

Rules: load the skill, follow it, and state in the task summary which skills were used. If no
skill applies, say so explicitly. Do not skip `verification-before-completion` before commits,
pushes, or completion claims. Project-local skills may be added under `.opencode/skills/` only
with approval.

## LLM & provider policy (Model-Agnostic Hybrid, D-006)
- **OpenCode is the exclusive gateway and control plane** for all LLM interactions. Basira
  application code must not import a provider SDK or embed a model name, endpoint, or key.
- **OpenCode configuration is the source of truth** for providers/models. Machine-level config:
  `~/.config/opencode/opencode.jsonc` (providers, credentials, MCP). Project config:
  `opencode.json` (agents, permissions, instructions).
- **Quality-first routing (D-008):** complex coding, architecture, debugging, and reasoning
  tasks use capable models; cheap/local models only for simple tasks with verified quality.
  Never silently downgrade. Escalation and fallback chains are documented in
  `docs/MODEL_PROVIDERS.md`; there is no custom router.
- **Local inference is optional**, lifecycle-managed by llama-swap, one model at a time.
- **Credentials (D-007):** only environment variables or referenced files
  (`{env:VAR}`, `{file:path}`); never commit, log, or paste keys. See `docs/CREDENTIALS.md`.
- Installed runtime is OpenCode 2.5.1. The project config intentionally keeps the v1
  `provider`/`agent` keys (accepted by 2.x); `scripts/check_opencode_config.py` supports both
  v1 and v2 debug output. Migrate to v2 `providers`/`agents` only as a separate, approved change
  (D-014).

## Git
Follow `docs/GIT_FLOW.md`: branch from `develop`, Conventional Commits, one task = one branch,
`make verify` before merge, no direct commits to `main`/`develop`.

## Communication style
- Be concise. Lead with what was done, then what is next, then open questions.
- When unsure, list options with trade-offs and recommend one.
- If a request seems to contradict the project philosophy, say so before executing.

## Definition of Done (per task)
- Code runs end-to-end; tests pass.
- Results are reproducible (seed + config saved).
- `make verify` passes with fresh evidence.
- Decision logged; `PROJECT_MEMORY.md` updated; docs updated if behavior changed.
