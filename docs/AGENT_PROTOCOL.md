# Autonomous Execution Protocol

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 15), split during Phase 0 on 2026-12-12. Trust automated gates, not promises.

## 15.1 Principle
A free or cheap model will sometimes ignore text rules. So **trust automated gates, not promises.** The agent proceeds only when machine-checkable checks pass. Rules in AGENTS.md define behavior; `make verify`, hooks, and CI enforce it.

## 15.2 Source of truth files
- `docs/ROADMAP.md` — phases and gates (what, in what order).
- `docs/TASKS.md` — the backlog the agent works from.
- `docs/DECISIONS.md` — why things are the way they are.
- `PROJECT_MEMORY.md` — current state, updated every task.

## 15.3 Task format (`docs/TASKS.md`)
```md
### T-014 Build leakage-safe preprocessing pipeline
- Phase: 2          - Branch: feature/p2-preprocessing   - Status: todo | doing | blocked | done
- Depends on: T-012, T-013
- Goal: ColumnTransformer fitted on train only, saved with the model.
- Inputs: data/processed/train.parquet
- Outputs: src/basira/features/preprocessing.py, tests/unit/test_preprocessing.py
- Acceptance criteria (must be machine-checkable where possible):
  1. Test proves fit is called on train only (no val/test statistics used).
  2. Pipeline is serializable and reloads with identical output.
  3. `make verify` passes.
- Out of scope: feature selection, model training.
- Risks: unseen categories at inference.
```
The agent may **add** new tasks it discovers (status `proposed`), but may only start tasks approved or already in the current phase.

## 15.4 The loop (per task)
1. **SELECT** the next `todo` task in the current phase whose dependencies are done.
2. **PLAN** (in plan mode): write 5–10 lines: approach, files to touch, tests to write, risks. If it needs an "Ask first" item → stop and ask.
3. **BRANCH**: `git switch develop && git pull && git switch -c feature/<phase>-<name>`.
4. **TEST FIRST** (when applicable): write the failing test/acceptance check.
5. **IMPLEMENT**: smallest change that satisfies the acceptance criteria. No scope creep.
6. **VERIFY**: run `make verify` (see 15.5). Fix failures. Max 3 repair attempts, then stop and report.
7. **SELF-REVIEW** with the checklist (15.6). Read your own diff (`git diff develop`).
8. **COMMIT & PR**: Conventional commit, PR using template.
9. **RECORD**: update `docs/TASKS.md`, `PROJECT_MEMORY.md` (state + session log), `docs/DECISIONS.md` if needed.
10. **NEXT** task, or stop at the Phase Gate.

## 15.5 `make verify` (single command the agent must run)
```text
verify = lint + format-check + typecheck + unit tests + integration tests + data/leakage checks + reproducibility check
```
| Check | What it proves |
|---|---|
| `ruff check`, `ruff format --check` | Style and obvious bugs |
| `mypy src/` (lenient config) | Type sanity on core modules |
| `pytest tests/unit tests/integration` | Behavior |
| `pytest tests/leakage` | Preprocessing fitted on train only; no test rows in training; target not in features; `source_dataset` not leaking |
| `pytest tests/api` | Endpoints, schemas, error handling |
| `scripts/check_repro.py` | Same seed + config → same metrics (within tolerance) |
| `scripts/check_structure.py` | Files are in the allowed structure (Part 4); no data/models/secrets tracked by git |
| `scripts/check_docs.py` | PROJECT_MEMORY.md and TASKS.md were updated in this branch |

`make verify-fast` = lint + unit tests (used in pre-push).
The agent may **not** weaken, skip, or delete a check to make it pass. Changing a check requires approval and a DECISIONS entry.

## 15.6 Self-review checklist (agent answers each in the PR)
- [ ] Does the diff only touch what the task needs?
- [ ] Any new dependency? (logged and approved?)
- [ ] Any chance of data leakage? (fit on train only, split before transform)
- [ ] Is the test set untouched?
- [ ] Are seeds, configs, and results saved?
- [ ] Are claims in text/docs backed by a result in `reports/`?
- [ ] Would a new contributor understand this from the docs?

## 15.7 Validation vs verification
- **Verification** = "did we build it right?" → automated gates above.
- **Validation** = "did we build the right thing?" → phase gate review by the human against research questions and product spec.

## 15.8 Phase gates (the agent STOPS here)
At the end of every phase the agent produces `reports/gate_phase_<n>.md`:
1. Tasks completed (ids) and tasks deferred.
2. `make verify` output summary.
3. Key results (tables/figures) and what they mean for each affected RQ.
4. Deviations from the plan + decisions logged.
5. Risks and open questions.
6. Proposed next-phase task list.
Then it waits for human approval: **APPROVED / CHANGES REQUESTED**. No silent phase transitions.

## 15.9 Stop conditions (stop and report instead of continuing)
- 3 failed attempts on the same failing check.
- Requirement ambiguity affecting design, data semantics, or metrics.
- Needing a dependency, folder, schema, or contract change.
- Discovering leakage or a data-quality issue that invalidates earlier results.
- Results contradict a locked decision.
- Anything destructive (delete, rewrite history, overwrite data).

## 15.10 Anti-drift rules
- Re-read AGENTS.md and PROJECT_MEMORY.md at the start of each task (cheap, prevents drift on long sessions).
- Keep context small: finish a task, commit, and update memory before starting the next one. If the session gets long or confused, stop and let the human restart a fresh session; the files carry the state.
- Never "fix" an unrelated problem you notice: add it to TASKS.md as `proposed`.

## 15.11 Honest reporting rules
- Report negative results as clearly as positive ones.
- Never claim a metric you did not compute in this branch with a saved config.
- Flag uncertainty: "verified by tests" vs "assumed".

---
