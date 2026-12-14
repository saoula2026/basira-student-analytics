# Part 6 (P3.2) Hybrid Research Workspace — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Owner instruction (2026-12-14) is the approved design; execute inline.

**Goal:** Deduplicate runner CLI boilerplate into `src/basira/cli_common.py` and provide a five-notebook research workspace (`01_eda` existing + `02_modeling`, `03_evaluation_and_uncertainty`, `04_robustness_and_transfer`, `05_explainability_and_fairness`) backed by library calls and YAML configs, without slowing `make verify`.

**Architecture:** `cli_common` provides `resolve_path`, `load_yaml_config`, `config_hash`, `build_standard_parser`, `resolve_standard_paths` (dataclass), `write_json`, `markdown_table`. The nine `scripts/run_*.py` keep thin `_parse_args` wrappers and their domain `run()` logic. Notebooks import `basira` library + YAML configs, fit on the locked training split only (hash-verified via `protocol`), and otherwise display committed tables; execution is via `make notebooks` (nbconvert, project kernel), never during `make verify`.
**Tech Stack:** Python 3.12, argparse/YAML, nbconvert/ipykernel (dev), pytest artifact guard.

## Global Constraints
- Locked split discipline unchanged: notebooks/scripts decide nothing on test rows.
- `make verify` must stay fast/green: notebooks are executed only by `make notebooks`; verify only checks committed artifacts (executed, error-free, inline figures).
- No new dependencies; no model/target/threshold changes; regenerated tables must remain identical.

---
### Task 1: cli_common (TDD)
**Files:** Create `src/basira/cli_common.py`; Test `tests/unit/test_cli_common.py`.
- [ ] Failing tests for path resolution, YAML loading errors, hash stability, parser defaults/overrides, `resolve_standard_paths` (defaults, overrides, required-key errors), `write_json`, `markdown_table`.
- [ ] Implement; GREEN.

### Task 2: Migrate runners
**Files:** Modify `scripts/run_{phase2,rq1,rq2,rq3,rq4,p2_validity,p2_uncertainty,p3_encoding,phase4_fairness}.py`.
- [ ] Replace local helper definitions and main() path blocks with cli_common; switch results.json writes to `write_json` where the pattern matches.
- [ ] Smoke: `--help` per script; rerun `make uncertainty` and diff tables (must be identical); targeted pytest.

### Task 3: Notebooks 02–05 + guard (TDD via artifact test)
**Files:** Create `notebooks/0{2,3,4,5}_*.ipynb`; Modify `tests/unit/test_notebook_artifacts.py`, `Makefile`.
- [ ] Extend guard first: every `notebooks/0*.ipynb` executed/error-free with >=1 inline figure; 01 keeps exactly 3.
- [ ] Author notebooks (library calls + YAML configs, train-only fitting, committed tables for evaluation/robustness).
- [ ] Add `make notebooks` (loop nbconvert with project kernel); execute all five; confirm guard passes.

### Task 4: Docs, verify, commit
- [ ] Report `reports/p3_hybrid_workspace.md`; D-020; T-409; `PROJECT_MEMORY.md`; README/docs notebook list if referenced.
- [ ] Fresh `make verify`; inspect diff; commit Part 6 only; Mandatory End-of-Part Report; STOP before Part 7.
