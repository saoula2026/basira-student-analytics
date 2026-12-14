# Part 5 (P3.1 & P3.3) Encoding & Plotting Cleanup — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Owner instruction (2026-12-14) is the approved design; execute inline.

**Goal:** Refined, non-redundant feature encoding as the default pipeline (locked test untouched for decisions) and a cleaned plotting layer with one canonical cost frontier, unified model colors, error bars, calibration/threshold views, and labelled SHAP scales.

**Architecture:** `build_pipeline`/`build_model` gain `encoding="refined"|"legacy"` (default refined). Refined = `OneHotEncoder(drop="if_binary")`, ordinal features (`Application order`) moved to the numeric branch, redundant features (`International`, exact complement of `Nacionality==1` per Part 3) excluded from model features. Zero grades stay observed values (median imputer only touches NaN).
**Tech Stack:** Python 3.12, scikit-learn ColumnTransformer, matplotlib/seaborn, pytest.

## Global Constraints
- Locked Phase 2 split (2,904/726, hashes verified) unchanged; encoding/ratio decisions use training CV only; test scored once per final regenerated run.
- No new dependencies. No causal claims. Never "production-ready".
- Preserve `encoding="legacy"` opt-out so Phase 2 numbers remain reproducible on request.

---
### Task 1: Refined encoding (TDD)
**Files:** Modify `src/basira/features/prediction_point.py`, `src/basira/pipelines/preprocessing.py`, `src/basira/models/baselines.py`; Test `tests/unit/test_encoding_refined.py`.
- [ ] Write failing tests: binary complement dropped only in refined; ordinal single numeric column; `International` absent from transformed names but accepted in input; zero grade preserved with `scale_numeric=False`; unknown encoding raises; explicit `ordinal_features=()` disables the move.
- [ ] Run tests, confirm RED.
- [ ] Implement `BINARY_FEATURES`/`ORDINAL_FEATURES`/`REDUNDANT_FEATURES` constants and encoding logic; update legacy expectation in `test_preprocessing.py` (`cat__kind_a` -> dropped under refined default).
- [ ] Run targeted + leakage preprocessing tests, GREEN.

### Task 2: Training-CV encoding comparison
**Files:** Create `scripts/run_p3_encoding.py`, `experiments/configs/p3_encoding.yaml`; Makefile `encoding` target.
- [ ] Variants on locked training rows only (repeated 3x5 CV, seeds 42/43/44): `legacy`, `refined`, `refined_plus_ratios` (pass/eval rates, NaN at zero enrollment). Pre-registered rule: refined adopted if LR macro-F1 delta >= -0.002 and no model delta < -0.005; ratios enter the default only if paired CIs exclude 0 for LR and XGBoost (expected: not adopted, model-specific RF gain only).
- [ ] Run `make encoding`; record decision in report.

### Task 3: Plotting cleanup (TDD)
**Files:** Modify `src/basira/reporting/plots.py`, `scripts/plot_algorithm_tables.py`, `scripts/run_phase2.py`, `scripts/run_p2_uncertainty.py`; Test `tests/unit/test_plotting_cleanup.py`.
- [ ] Canonical `MODEL_COLORS` in plots.py used by ROC/PR, cost frontier, sensitivity, SHAP importance, cost CI; algorithm script imports it.
- [ ] `plot_cost_frontier` gains optional CI error bars; phase2 duplicate generation and `reports/figures/phase2_cost_frontier.png` removed; algorithm-tables duplicate 03 removed (`03_cost_frontier.png` deleted).
- [ ] New `plot_calibration_curve` + `plot_threshold_curves`; wired into uncertainty runner (`p2_calibration_curves.png`, `p2_threshold_curves.png`).
- [ ] SHAP scale labels: importance xlabel/title per panel from `scale` column; `plot_shap_local(..., scale=...)`.
- [ ] Algorithm tables: RQ2 error bars from Part 4 CIs; new calibration + threshold sections with pinned assertions.

### Task 4: Regenerate, docs, verify, commit
- [ ] Fix RQ4 `_feature_groups` for dropped redundant feature; run `make phase2 phase3 fairness uncertainty validity encoding` + `plot_algorithm_tables.py`; update pinned assertions from regenerated tables only.
- [ ] Report `reports/p3_encoding_plotting.md`; D-019; T-408; `PROJECT_MEMORY.md`.
- [ ] Fresh `make verify`; inspect diff; commit Part 5 only; Mandatory End-of-Part Report; STOP before Part 6.
