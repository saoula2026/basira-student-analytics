# Phase 3 — Research Value Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` (inline, owner requested
> end-to-end continuation). Steps use checkbox syntax for tracking.

**Goal:** Produce one honest result, figure, table, and conclusion per RQ1–RQ5 on top of the
locked Phase 2 pipeline, without weakening leakage guards or inventing causal claims.

**Architecture:** Each RQ is an independent experiment module in `src/basira/` driven by a
committed YAML config and a `scripts/run_rq*.py` entry point that writes run artifacts under
`experiments/runs/` plus committed summaries to `reports/`. RQ2 adds an OULAD loader with a
strict pre-cutoff, student-group split, and harmonized 5-feature cross-dataset evaluation (no
merge, D-004). RQ4–RQ5 use model-agnostic SHAP explanations on the locked Phase 2 split.

**Tech Stack:** Python 3.12, scikit-learn 1.10, XGBoost 3.4, SHAP 0.54, pandas 3.1,
matplotlib/seaborn; pytest with `importorskip` guards so `.[dev]`-only clones stay green.

## Global Constraints

- Test split is touched once per experiment; all fitting/thresholding on train only.
- Fixed seed 42; repeated CV seeds 42/43/44 where stability is reported.
- No dataset merge (D-004); OULAD is cross-evaluation only.
- OULAD: split by `id_student`, cutoff = 50% of `module_presentation_length`, exclude
  `date_unregistration` and any post-cutoff assessment/VLE data.
- `Enrolled` (UCI) and `Fail` (OULAD primary) are excluded; sensitivity runs disclosed.
- Every report states limitations; no causal language; never "production-ready".
- New deps: none (shap already in `ml`).
- `make verify` green after every task; ml tests guarded with `pytest.importorskip`.

---

## File Structure

| Path | Responsibility |
|---|---|
| `src/basira/anomaly/outliers.py` | IF + PCA/DBSCAN detectors, train-only removal, stability table |
| `scripts/run_rq1_outliers.py` | RQ1 CLI → table/figure/markdown |
| `src/basira/data/oulad.py` | OULAD audit, cutoff loader, target mapping, group split |
| `src/basira/data/cross_dataset.py` | 5-feature harmonization, transfer eval, shift table |
| `scripts/run_rq2_cross_dataset.py` | RQ2 CLI → transfer table, shift figure, markdown |
| `src/basira/evaluation/selection.py` | model size proxy + cost-aware selection rule |
| `scripts/run_rq3_cost.py` | RQ3 CLI → frontier table/figure + class-weight variant check |
| `src/basira/explain/shap_analysis.py` | SHAP aggregation, rank stability, local drivers |
| `scripts/run_rq4_shap.py` | RQ4/RQ5 CLI → global/local figures, tables, markdown |
| `experiments/configs/phase3_{rq1,rq2,rq4}.yaml` | Experiment parameters |
| `tests/unit/test_outliers.py`, `test_oulad.py`, `test_cross_dataset.py`, `test_selection.py`, `test_shap_analysis.py` | Unit tests |
| `tests/leakage/test_oulad_cutoff.py` | Post-cutoff/group-leakage guards |
| `reports/rq{1,2,3,4}_*.md`, `reports/tables/rq*.csv`, `reports/figures/rq*.png` | Committed results |
| `reports/gate_phase_3.md` | Phase 3 gate report |

---

### Task 1 (T-301): RQ1 outlier experiments

**Files:**
- Create: `src/basira/anomaly/outliers.py`, `scripts/run_rq1_outliers.py`,
  `experiments/configs/phase3_rq1.yaml`, `tests/unit/test_outliers.py`

**Interfaces:**
- `detect_isolation_forest(features: pd.DataFrame, *, seed: int = 42, contamination: float = 0.05) -> np.ndarray` (bool mask, True = outlier)
- `detect_pca_dbscan(features: pd.DataFrame, *, seed: int = 42, variance: float = 0.90, min_samples: int = 5, eps_quantile: float = 0.95) -> np.ndarray`
- `evaluate_outlier_policies(features, target, *, model_names=("logistic_regression","random_forest"), seeds=(42,43,44), detectors=("none","isolation_forest","pca_dbscan"), contamination=0.05) -> pd.DataFrame` with columns `model, detector, macro_f1_mean, macro_f1_std, pr_auc_mean, pr_auc_std, removed_fraction, n_folds`
- Test behavior: masks deterministic and same length; removal applies to train rows only (test metric unchanged when mask differs); table schema; removed fraction ≤ contamination + tolerance for IF.

**Steps:**
- [ ] Write failing tests for determinism, mask dtype/shape, train-only removal, table schema.
- [ ] Implement detectors on standardized numeric features (fit on train fold only).
- [ ] Implement repeated-CV evaluation: per fold, fit detector on train fold, drop flagged rows, fit pipeline, score untouched validation fold.
- [ ] Script writes `experiments/runs/rq1_outliers-seed42/{results.csv,results.json}`, `reports/tables/rq1_outliers.csv`, `reports/figures/rq1_outlier_effect.png`, `reports/rq1_outliers.md`.
- [ ] `make verify` + commit `feat: RQ1 outlier-removal experiments`.

### Task 2 (T-302): RQ2 OULAD cross-dataset evaluation + shift report

**Files:**
- Create: `src/basira/data/oulad.py`, `src/basira/data/cross_dataset.py`,
  `scripts/run_rq2_cross_dataset.py`, `experiments/configs/phase3_rq2.yaml`,
  `tests/unit/test_oulad.py`, `tests/unit/test_cross_dataset.py`,
  `tests/leakage/test_oulad_cutoff.py`; modify `src/basira/pipelines/preprocessing.py`
  (accept explicit feature lists, defaults unchanged); `docs/DECISIONS.md` (D-016).

**Interfaces:**
- `audit_oulad(data_dir: Path) -> dict[str, Any]` (counts, missingness, target counts, checksums).
- `load_oulad(data_dir: Path, *, cutoff_fraction: float = 0.5, target: str = "primary") -> tuple[pd.DataFrame, pd.Series, pd.Series]` returning `(features, target, student_groups)`; features exclude `id_student`, `code_module`, `code_presentation`, `date_unregistration`, `final_result`; assessments aggregated only where `date_submitted <= cutoff` and assessment due `date <= cutoff`.
- `group_train_test_split(features, target, groups, *, test_size=0.2, seed=42) -> SplitData`.
- `harmonize_uci(features) -> pd.DataFrame` and `harmonize_oulad(features) -> pd.DataFrame` with columns `age, early_score, early_pass_rate, study_load_z, support_need`.
- `cross_dataset_table(...) -> pd.DataFrame` (train dataset × test dataset rows with macro-F1/PR-AUC/ROC-AUC); `distribution_shift_table(ci, oulad) -> pd.DataFrame` (standardized mean diffs, missingness).
- Leakage tests: no `2nd sem`/post-cutoff/`date_unregistration` columns; no student appears in both OULAD train and test; cutoff aggregation drops late submissions.

**Steps:**
- [ ] Write failing unit/leakage tests with tiny synthetic OULAD CSVs in `tmp_path`.
- [ ] Implement audit + loader + group split; verify real OULAD counts (32,593 rows, 28,785 students, 22 presentations; Withdrawn 10,156).
- [ ] Implement harmonization + within/cross-dataset LogReg benchmark (train-only preprocessing).
- [ ] Script writes run artifacts, `reports/tables/rq2_*.csv`, `reports/figures/rq2_*.png`, `reports/rq2_cross_dataset.md`.
- [ ] Record D-016 (Zenodo mirror, MD5s, CC BY 4.0, cutoff 50%).
- [ ] `make verify` + commit `feat: RQ2 OULAD cross-dataset evaluation and shift report`.

### Task 3 (T-303): RQ3 cost frontier + selection rule

**Files:**
- Create: `src/basira/evaluation/selection.py`, `scripts/run_rq3_cost.py`,
  `tests/unit/test_selection.py`; modify `scripts/run_phase2.py` (record `model_size`).

**Interfaces:**
- `model_size(pipeline) -> int` (sum of tree nodes; coefficient count for linear models).
- `select_model(summary: pd.DataFrame, *, metric: str = "cv_macro_f1_mean", tolerance_std: float = 1.0, cost_column: str = "fit_seconds") -> dict` → `{"model", "reason", "eligible"}`: among models within `tolerance_std × std` of the best metric, pick the lowest cost; ties → first in ladder order.
- Test behavior: rule picks cheaper eligible model, rejects ineligible, handles ties deterministically.
- Script reads `experiments/runs/phase2_baselines_v1-seed42/results.json` + `cv_stability.csv`, evaluates a `class_weight="balanced"` variant on train CV (LogReg/RF), writes `reports/tables/rq3_cost_frontier.csv`, `reports/figures/rq3_cost_frontier.png`, `reports/rq3_cost_frontier.md`.

**Steps:**
- [ ] Failing tests for `model_size` and selection-rule cases.
- [ ] Implement + extend Phase 2 run metadata (no rerun required: size computed from fitted config/models in the RQ3 script).
- [ ] Run variant check on train only; report whether class weighting changes the cost ranking.
- [ ] `make verify` + commit `feat: RQ3 cost frontier and selection rule`.

### Task 4 (T-304): RQ4–RQ5 SHAP analysis

**Files:**
- Create: `src/basira/explain/__init__.py`, `src/basira/explain/shap_analysis.py`,
  `scripts/run_rq4_shap.py`, `experiments/configs/phase3_rq4.yaml`,
  `tests/unit/test_shap_analysis.py`

**Interfaces:**
- `aggregate_importance(values: np.ndarray, transformed_names: list[str], groups: dict[str, list[str]]) -> pd.DataFrame` → `feature, mean_abs_shap`, sums one-hot columns per original feature.
- `rank_stability(rankings: list[pd.Series]) -> float` (mean pairwise Spearman).
- `local_drivers(values_row, transformed_names, groups, top_k=5) -> list[tuple[str, float]]`.
- `explain_model(pipeline, features, *, model_name, background=None) -> tuple[np.ndarray, list[str]]` (TreeExplainer for RF/XGB, LinearExplainer for LogReg; no SHAP on test targets).
- Script: refit the three Phase 2 models on the locked train split, compute SHAP on test features (explanations only, not evaluation), aggregate by original feature, stability across seeds 42/43/44 via refits, local case studies (true positive high risk, false negative, true negative).
- Outputs: `reports/tables/rq4_shap_importance.csv`, `rq4_shap_stability.csv`, `reports/figures/rq4_shap_global.png`, `rq4_shap_local.png`, `reports/rq4_shap.md` (RQ4 + RQ5 with non-causal caveats and actionability discussion).
- Test behavior: one-hot aggregation equals manual sum; identical rankings → 1.0; local top-k excludes zero contributions; values finite.

**Steps:**
- [ ] Failing tests for aggregation, stability, local drivers.
- [ ] Implement explainers + script; run on real data; verify runtime < 10 min on the lab.
- [ ] Write RQ4/RQ5 report with caveats and subgroup honesty note.
- [ ] `make verify` + commit `feat: RQ4-RQ5 SHAP analysis and insights`.

### Task 5 (T-305): Phase 3 closeout

**Files:** `Makefile` (`rq1..rq4`, `phase3`), `docs/TASKS.md`, `docs/ROADMAP.md`,
`PROJECT_MEMORY.md`, `docs/DATASET_STRATEGY.md` §5.8 status, `reports/gate_phase_3.md`.

**Steps:**
- [ ] `make phase3` runs all four RQ scripts end to end.
- [ ] Reports inventory complete; each RQ has result + figure + table + honest conclusion.
- [ ] `make verify` + fresh-clone check at the final commit.
- [ ] Gate report with tasks, evidence, RQ answers, deviations, risks, Phase 4 proposal.
- [ ] Stop for owner APPROVED / CHANGES REQUESTED.

---

## Self-Review

- Spec coverage: RQ1→Task 1; RQ2→Task 2; RQ3→Task 3 (+Phase 2 results); RQ4/RQ5→Task 4;
  gate→Task 5. Each Task has tests and a committed report.
- No placeholders: interfaces are exact; scripts' output paths fixed.
- Type consistency: `SplitData` reused; `group_train_test_split` returns the same dataclass;
  feature-list defaults keep Phase 2 behavior unchanged.
- Known judgment calls: gender excluded from harmonized transfer (undocumented UCI coding);
  OULAD `Fail` excluded primary with sensitivity; outlier detectors fit per train fold only.
