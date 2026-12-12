# Git Flow

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 14), split during Phase 0 on 2026-12-12. Branch protection and hooks enforce this model.

## 14.1 Why this matters
The project starts as a **research prototype** and may later become a **SaaS**. The branch model must (a) keep `main` always stable, (b) isolate risky agent work, (c) separate research experiments from product code, and (d) allow a clean transition from prototype to SaaS without rewriting history.

## 14.2 Branch types

| Branch | Lifetime | Purpose | Who may push directly |
|---|---|---|---|
| `main` | permanent | Stable, tagged releases only. Always runnable. | Nobody (PR only) |
| `develop` | permanent | Integration branch for finished features. | Nobody (PR only) |
| `feature/<phase>-<name>` | short | One task/feature, branched from `develop`. | Agent / human |
| `exp/<rq>-<name>` | short | Research experiments (RQ1–RQ5). Merge only the code + summary, not raw outputs. | Agent / human |
| `release/<version>` | short | Stabilization before a tag (docs, version bump, final checks). | Human |
| `hotfix/<name>` | short | Urgent fix from `main`, merged to `main` AND `develop`. | Human |
| `docs/<name>` | short | Documentation-only changes. | Agent / human |

## 14.3 Prototype → SaaS transition ("primary user" branches)
- **Keep one codebase.** Do NOT create one long-lived branch per customer: it becomes unmaintainable (every fix must be merged N times).
- Handle customers/tenants through **configuration and data**, not branches: `config/tenants/<name>.yaml`, feature flags, environment variables.
- Use these extra long-lived branches only if they are really needed:
  - `staging` — auto-deploy target for pre-production testing (from `develop`).
  - `production` — optional pointer to the currently deployed release tag (from `main`).
- Version milestones with tags:
  - `v0.x` = research prototype (current stage)
  - `v1.0` = first stable demo / portfolio release
  - `v2.0` = first SaaS-oriented release (auth, DB, multi-tenant config, Docker, CI/CD, monitoring)
- When the SaaS stage starts: open a decision `D-0xx "Move to SaaS"`, create the milestone, and add the SaaS tasks to the roadmap. No branch rewrite is needed.
- If a real customer needs a private variation, prefer a **separate private repo/fork or plugin layer**, decided case by case in DECISIONS.md.

## 14.4 Workflow
```text
develop ──> feature/p2-preprocessing ──(PR + CI green + review)──> develop
develop ──> release/0.1.0 ──(final checks, changelog)──> main (tag v0.1.0) ──> back-merge to develop
main    ──> hotfix/fix-api-crash ──> main (tag) + develop
```

## 14.5 Rules (the agent must follow)
1. Never commit directly to `main` or `develop`. Never force-push. Never rewrite shared history.
2. One task = one branch = one PR. Branch from the latest `develop`.
3. Commit small and often, with Conventional Commits (`feat:`, `fix:`, `exp:`, `docs:`, `test:`, `refactor:`, `chore:`).
4. Before opening a PR: `make verify` must pass locally.
5. PR template must be filled: what / why / how verified / risks / decision log link.
6. Merge strategy: squash-merge features into `develop`; merge commit for `release/*` into `main`; tag on `main`.
7. `main` is only updated through a `release/*` or `hotfix/*` PR approved by the human.
8. Experiment results (`experiments/runs/`) are not committed; commit the config + a summary markdown in `reports/`.

## 14.6 Branch protection (set on GitHub — human task)
- `main`, `develop`: require PR, require CI status checks, disallow force-push and deletion, require linear history on `develop`.
- Optional: require 1 approval (you) on PRs into `main`.

## 14.7 Local hooks (tool-independent enforcement, works whichever model is used)
- `pre-commit`: ruff, formatting, secret scan, large-file check, block commits on `main`/`develop`.
- `pre-push`: run fast tests (`make verify-fast`), block push to protected branches.
- CI (`.github/workflows/ci.yml`): lint + type check + tests + leakage tests on every PR.

## 14.8 PR template (`.github/pull_request_template.md`)
```md
## What
## Why (link task id from docs/TASKS.md)
## How it was verified (paste `make verify` summary)
## Risks / limitations
## Decision log entry (if direction changed)
## Checklist
- [ ] Verified locally  - [ ] No data leakage  - [ ] No secrets/data committed
- [ ] Docs updated      - [ ] PROJECT_MEMORY.md updated
```

---
