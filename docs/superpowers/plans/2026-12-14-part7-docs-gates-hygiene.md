# Part 7 (P4) Docs, Gates, Git Flow & Open-Source Hygiene — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Owner instruction (2026-12-14) is the approved design; execute inline.

**Goal:** One consistent documentation story (statuses, metrics, paths) with superseded records clearly marked, personal/lab identifiers removed from tracked files, and a non-destructive merge/PR plan onto `develop`.

**Architecture:** Banners on gate reports (status resolution + refined-encoding supersession), targeted corrections in ROADMAP/TASKS/MEMORY/ARCHITECTURE/Makefile, sanitized notebook setup prints re-executed via `make notebooks`, hostname cleanup in tracked docs. Merge plan lives in the Part 7 report with verified commit counts; no push/merge is performed.
**Tech Stack:** Markdown, git plumbing (read-only inspection), nbconvert for notebook re-execution.

## Global Constraints
- Never rewrite history, force-push, or push to `main`/`develop`. Preserve every commit (merge-commit PR, no squash).
- Keep `make verify` green incl. `check_docs`/`check_secrets`; historical gate evidence stays intact beneath banners (no silent edits to recorded numbers).

---
### Task 1: Reconcile statuses and metrics
- [ ] ROADMAP/TASKS: Phase 2/3 gates approved (continuation instructions), Phase 4 awaiting.
- [ ] Gate banners on `gate_phase_{0,2,3,4}.md`: resolved status + Part 5 refined-encoding supersession pointer.
- [ ] ARCHITECTURE: replace aspirational src tree with actual modules.
- [ ] PROJECT_MEMORY: decisions list D-009..D-020, close answered open questions.
- [ ] Makefile: replace stale `train` placeholder echo.
- [ ] Verify `reports/rq4_shap.md` consistency (runner-generated in Part 5; no manual edit).

### Task 2: Hygiene + notebooks
- [ ] Replace `lab-ays` hostname and absolute `/home/ays/...` notebook prints in tracked files.
- [ ] Re-run `make notebooks`; guard must pass; check no stray artifact diffs.

### Task 3: Merge/PR plan + Part 7 report
- [ ] Verified counts (`origin/develop..HEAD` etc.) and discrepancy note vs the stated 15.
- [ ] Non-destructive PR plan (push branch, merge-commit PR to `develop`, post-merge verify, owner-gated tag/cleanup).
- [ ] Report `reports/p4_docs_gates_hygiene.md`; D-021; T-410; memory session log.

### Task 4: Verify and commit
- [ ] Fresh `make verify` + targeted checks (`check_docs`, `check_secrets`, notebook guard, `git fsck` read-only).
- [ ] Commit Part 7 only; Mandatory End-of-Part Report marking completion of all 7 Parts.
