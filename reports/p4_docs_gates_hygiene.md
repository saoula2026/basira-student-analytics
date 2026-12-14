# P4 — Docs, gates, git flow & open-source hygiene (Part 7)

_Owner-requested remediation Part 7 (final). Date: 2026-12-14._

This part reconciles the documentation set so statuses, metrics, and paths tell one
consistent story, marks superseded records explicitly instead of silently editing them,
removes personal/lab identifiers from tracked files, and records a safe non-destructive
merge/PR plan onto `develop`. No code or result changed.

## 1. Reconciliation performed

| File | Fix |
|---|---|
| `docs/ROADMAP.md` | Phase 3 gate marked approved (owner "continue plan", 2026-12-13); Phase 4 note added: Parts 1–6 complete, Part 5 encoding supersession pointer |
| `docs/TASKS.md` | T-305 status aligned to approved; T-410 added |
| `reports/gate_phase_0.md` | Banner: Phase 0 approved implicitly via Phase 1 approval |
| `reports/gate_phase_2.md` | Banner: APPROVED 2026-12-12 (continuation instruction); legacy-encoding metrics superseded by Part 5 regenerated tables |
| `reports/gate_phase_3.md` | Banner: APPROVED 2026-12-13 ("continue plan"); RQ3 size 235→221, outcome-free RQ5 cases (Part 4), refined encoding (Part 5) |
| `reports/gate_phase_4.md` | Banner: still awaiting owner APPROVED/CHANGES REQUESTED; supersession (holder recall 0.454 vs 0.848 train-OOF, demo 0.209 predates refined encoding) |
| `docs/ARCHITECTURE.md` | Source tree replaced with the actual module layout (the old tree listed files that never existed, e.g. `features/preprocessing.py`, `models/ensembles.py`) |
| `PROJECT_MEMORY.md` | Decisions list extended D-009…D-020; answered open questions closed (dataset/metric/cost); remaining questions scoped |
| `Makefile` | Stale `train` placeholder echo replaced with pointer to `make phase2` |
| `reports/rq4_shap.md` | Verified consistent with regenerated tables (runner-generated in Part 5: LR top 2.6787 log-odds, outcome-free cases) — no manual edit, so reruns stay byte-stable |

Gate bodies were **not** rewritten: banners mark what superseded them and where current
values live (`reports/p3_encoding_plotting.md` §4, committed `reports/tables/`).

## 2. Hygiene

- Lab hostname removed from tracked docs (memory, tasks, session record, Phase 0 plan).
- Notebook setup cells printed absolute `/home/ays/...` paths; they now print the repo
  directory name only. All five notebooks re-executed via `make notebooks`; artifact guard passes.
- Verified with `git grep`: no lab hostname or absolute local home path remains in tracked files.
  Absolute paths still exist inside gitignored `experiments/runs/*/results.json`
  (never committed — the only tracked file under `experiments/runs/` is `.gitkeep`).
- Kept intentionally: owner name in `LICENSE`/identity (attribution), dataset CC BY 4.0
  citations, and generic "lab" hardware context. `LICENSE` (MIT), README, and doc
  requirements (`check_docs`, `check_secrets`) are unaffected and green.

## 3. Merge/PR plan onto `develop` (non-destructive)

**Verified commit counts** (read-only inspection, 2026-12-14): `origin/develop..HEAD` = 59
commits at Part 6 HEAD (`05c2bdd`), **60 including this Part 7 commit**; local `develop`
(`6034ff1`, itself 18 ahead of `origin/develop`) → HEAD = 41, **42 including Part 7**.
The brief referenced "15 local ancestor commits" — no verified base reproduces 15
(closest: `06fa2cc..HEAD` + Part 7). The plan below preserves **every** commit regardless
of count, so the discrepancy is immaterial to safety.

```bash
# 0. Preflight (read-only)
git fetch origin
git status --porcelain                 # must be clean
git rev-list --count origin/develop..HEAD   # expect 60 with Part 7
make verify                            # fresh evidence, exit 0

# 1. Push the feature branch (non-force only)
git push -u origin feature/p2-methodology-design

# 2. Open PR:  base=develop  <-  head=feature/p2-methodology-design
#    Merge method: CREATE MERGE COMMIT.
#    Forbidden: squash merge, rebase merge, force-push, history rewrite,
#               direct pushes to main/develop.

# 3. Review gates before merging
#    - CI green; check-docs/check-secrets pass
#    - Spot-check ancestry after merge (each must be an ancestor of origin/develop):
#      git merge-base --is-ancestor 7908ee5 origin/develop   # Part 4
#      git merge-base --is-ancestor dd11aba origin/develop   # Part 5
#      git merge-base --is-ancestor 05c2bdd origin/develop   # Part 6

# 4. Post-merge verification (fresh clone of develop)
#    make setup && make verify   (record output in the PR thread)

# 5. Cleanup ONLY after owner approval and merge:
#    delete the remote feature branch (UI or git push origin --delete <branch>)
#    Release/tag: separate owner decision; never tag from the feature branch.
```

Note for reviewers: because local `develop` is 18 commits ahead of `origin/develop`,
the PR carries those Phase 1-era commits too (they are ancestors of HEAD via `6034ff1`).
If a smaller PR is preferred, fast-forward-pushing local `develop` first
(`git push origin develop`, non-force, it is a strict descendant) reduces the PR to the
Part 2–7 remediation commits — owner choice, either path preserves all history.

**This plan was not executed in Part 7** (no push, no PR, no merge performed).

## 4. Limitations

- Gate bodies retain historical numbers by design; banners + Part 5 report are the
  authoritative pointers to current values.
- The Phase 4 gate remains awaiting owner APPROVED/CHANGES REQUESTED; roadmap Phase 5/6
  remain unstarted pending that decision.
- Research prototype only — not production-ready.

## 5. Verification

- `make verify` exit 0: ruff/format/mypy clean, structure/docs/secrets/repro/config
  checks pass, pytest **218 passed** (one unrelated Starlette deprecation warning).
- Targeted hygiene checks: `check_docs` PASS, `check_no_secrets` PASS,
  `git grep` for the lab hostname and absolute local home paths over tracked files:
  no matches; `git fsck --no-dangling` exit 0; notebook guard passes after
  re-executing all five notebooks with sanitized setup prints.
- No push, PR, merge, rebase, or history rewrite was performed in Part 7.
