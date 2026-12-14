# Phase 2 Gate Report — Methodology Core

- Date: 2026-12-12
- Branch: local `feature/p2-methodology-design` (17 commits ahead of `develop`, not pushed)
- Status: **PASS — awaiting owner approval (APPROVED / CHANGES REQUESTED)**

> **Status resolution (Part 7 reconciliation, 2026-12-14):** APPROVED by the owner's end-to-end continuation instruction (2026-12-12); Phase 3 proceeded on that basis. **Supersession:** metrics below cite the legacy encoding; committed tables were regenerated under the Part 5 refined encoding (D-019) — current values in `reports/tables/phase2_*.csv`, summarised in `reports/p3_encoding_plotting.md` §4.

- Scope: Phase 2 only (EDA/leakage review, preprocessing + splits, baseline ladder, metrics +
  stability + costs, real-data comparison). No Phase 3 work started.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-201 EDA + leakage review | Executed notebook at the end-of-1st-semester point; figures + 30-row summary; written leakage review | `notebooks/01_eda.ipynb`; `reports/phase2_eda.md`; `reports/figures/eda_*.png`; `reports/tables/phase2_eda_summary.csv` |
| T-202 Preprocessing + splits | Stratified 80/20 split (seed 42, locked test); train-only `ColumnTransformer`; repeated 3×5 CV | `src/basira/pipelines/{splitting,preprocessing}.py`; `tests/unit/test_splitting.py`; `tests/leakage/test_preprocessing_train_only.py` |
| T-203 Baselines | LogReg → RF → XGBoost factory driven by YAML; params override defaults | `src/basira/models/baselines.py`; `experiments/configs/phase2_baselines.yaml`; `tests/unit/test_baselines.py` |
| T-204 Metrics + stability + cost | All §2 metrics, OOF threshold policy, 3×5 CV stability, 2,000-resample bootstrap CIs, FN:FP 1/3/5/10 | `src/basira/evaluation/{metrics,costs}.py`; `scripts/run_phase2.py`; `make phase2`; `reports/tables/phase2_*.csv` |
| T-205 Phase 2 gate report | This report | — |

**Deferred (not Phase 2 scope):** 3-class / `Enrolled`-as-negative sensitivity runs; SHAP
(Phase 3); OULAD/cross-dataset work (Phase 3, D-004); class-weighted variants unless justified;
API/dashboard (Phase 4).

## 2. Verification evidence

| Check | Result |
|---|---|
| `make verify` at HEAD `36b4627` | 76 passed, 1 skipped (FastAPI placeholder); lint, format, mypy, structure, docs, secrets, repro, OpenCode config all pass |
| Fresh clone at `e16cd38`: `make setup && make verify` | exit 0; **59 passed, 6 skipped** — ml/plotting modules skip cleanly on the `.[dev]`-only install (D-013) |
| Notebook execution (real CSV) | 3,630 × 30 features, 0 missing; label counts 2,209 Graduate / 1,421 Dropout / 794 Enrolled; no `2nd sem` columns |
| Real run `phase2_baselines_v1-seed42` | exit 0; split 2,904 / 726; 30 features; config hash `875927526b60`; split hashes `44cc829e` / `207c7ddd`; cutoff guard passed |
| Output sanity | CIs bracket point estimates; costs monotone in FN:FP ratio; 5 non-empty figures; one `results.json` per run |
| Raw data | UCI #697 CSV (SHA-256 in D-009), gitignored; not needed by `make verify` |

Environment: Python 3.12, scikit-learn 1.10.0, XGBoost 3.4.1, pandas 3.1.2, numpy 2.5.5,
seaborn 0.13.2. Run artifacts live under `experiments/runs/` (gitignored); committed summaries
are in `reports/`.

## 3. Key results and RQ implications

Test-split results at threshold 0.5, with 95% bootstrap CIs (details:
`reports/phase2_eda.md` §6, `reports/tables/phase2_model_summary.csv`):

| Model | CV macro-F1 | Test macro-F1 | PR-AUC | ROC-AUC | Positive recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.879 ± 0.016 | 0.892 [0.868, 0.914] | 0.945 | 0.951 | 0.866 |
| Random Forest | 0.871 ± 0.017 | 0.894 [0.871, 0.917] | 0.943 | 0.949 | 0.859 |
| XGBoost | 0.879 ± 0.015 | 0.891 [0.867, 0.914] | 0.951 | 0.955 | 0.852 |

Cost per 1,000 students (FP weight 1): at 1:1 RF is lowest (100.6); at 3:1/5:1/10:1 Logistic
Regression is lowest (208.0 / 312.7 / 574.4), because it keeps more dropouts in the flagged
group.

- **RQ3 (simple vs complex + cost):** complexity does not buy macro-F1 — CIs overlap and CV
  differences are within one fold std. XGBoost leads ranking metrics; Logistic Regression leads
  the FN-heavy cost view. The cost-aware rule therefore depends on the FN:FP assumption, which
  is exactly why the ratios are reported instead of one invented cost.
- **RQ1 (outliers):** not evaluated yet; Phase 2 only added median/most-frequent imputation.
  No outlier-removal claim is made.
- **RQ2 (merge / cross-dataset):** untouched in Phase 2; no OULAD data downloaded, no merge.
- **RQ4–RQ5 (explainability):** not started; no feature-effect or causal claims are made.

## 4. Deviations and decisions

- **D-014** (accepted): `scripts/check_opencode_config.py` now accepts both OpenCode v1 dict and
  v2.5.1 document-list debug output; project config stays on v1 keys.
- **D-015** (accepted, owner-approved this session): `ipykernel>=6` added to `dev` so nbconvert
  can execute the committed EDA notebook; `make verify` remains notebook-free.
- **Factory bug fixed:** `build_model` raised `TypeError` when config params overrode built-in
  defaults (e.g. `n_estimators`); fixed with a regression unit test
  (`fix: let config params override model factory defaults`).
- **Naming:** preprocessing/split code lives in `src/basira/pipelines/` (spec allowed
  `data/splits.py` or a pipelines module); no other interface deviations.
- **Notebook kernel:** registered inside `.venv` (gitignored); execution requires
  `JUPYTER_PATH="$PWD/.venv/share/jupyter"` (documented in `PROJECT_MEMORY.md` §7).
- **XGBoost version:** `pyproject.toml` allows `>=2.1`; the lab resolved 3.4.1. Exact results
  are tied to this environment and recorded above.

## 5. Risks and open questions

- **Single holdout (726 rows):** overlapping CIs mean the three models cannot be ranked on
  macro-F1 from this split alone; CV stability is the more stable signal but still ±0.015.
- **Early-outcome features:** first-semester grades/approvals drive much of the performance.
  This is legitimate early warning at the chosen prediction point, not causal evidence, and not
  a production-readiness claim.
- **Threshold policy:** OOF thresholds (0.050–0.110) target precision ≥ 0.50 and yield ≈ 0.98
  recall; the 0.5-threshold view is balanced at ≈ 0.87 precision/recall. Which operating point
  the dashboard narrative should use is still open.
- **Primary metric:** macro-F1 + PR-AUC lead the discussion, but the project has not locked a
  single primary metric or a formal model-selection rule (e.g. "cheapest model within 1 std of
  best macro-F1").
- **Cohort-level macro features** (unemployment, inflation, GDP) cannot support individual-level
  claims; `Enrolled` rows remain excluded (D-009).
- **Branch not pushed/merged:** 16 commits ahead of `develop`; merge requires owner approval per
  `docs/GIT_FLOW.md`. Gate evidence covers this local branch only.
- **Run reproducibility:** raw CSV is gitignored; reproducing numbers requires the audited file
  (checksum in D-009) at `data/raw/uci_697/data.csv`.

## 6. Proposed Phase 3 task list (requires approval)

1. **T-301 RQ1 outlier experiments:** Isolation Forest reference vs PCA+DBSCAN; flag vs remove
   sensitivity on train only; report effect on macro-F1/PR-AUC and stability (D-003).
2. **T-302 RQ2 cross-dataset evaluation:** download/audit OULAD, execute the mapping draft,
   run cross-dataset evaluation and a shift report; **no merge** (D-004).
3. **T-303 Cost frontier extension:** record model size/train time, add the class-weighted
   variant only if train-CV stability justifies it; formalize the model-selection rule.
4. **T-304 RQ4–RQ5 SHAP analysis:** global and local explanations with explicit non-causal
   caveats; connect figures to the cost-aware narrative.
5. **T-305 Phase 3 gate report** with the same evidence standard.

## 7. Gate decision

- [ ] Approved by owner — Phase 3 may start
- [ ] Changes requested (list below)

No Phase 3 task may begin before approval. Phase 2 results are reproducible with
`uv pip install -e ".[dev,ml]" && make phase2`.
