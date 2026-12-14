# Phase 3 Gate Report — Research Value (RQ1–RQ5)

- Date: 2026-12-13
- Branch: local `feature/p2-methodology-design` (22 commits ahead of `develop` at `92860e1`, not pushed)
- Status: **PASS — awaiting owner approval (APPROVED / CHANGES REQUESTED)**

> **Status resolution (Part 7 reconciliation, 2026-12-14):** APPROVED by the owner's "continue plan" instruction (2026-12-13); Phase 4 proceeded on that basis. **Supersession:** RQ3 Logistic Regression size is now 221 parameters (was 235) and RQ5 cases are outcome-free (Part 4, D-018), all under the Part 5 refined encoding (D-019); current values in `reports/tables/rq*_*.csv` / `p2_*.csv`.

- Scope: Phase 3 only (RQ1 outliers, RQ2 cross-dataset, RQ3 cost/selection, RQ4–RQ5 SHAP).
  No Phase 4 work started. Phase 2 was approved by the owner's end-to-end continuation
  instruction on 2026-12-12.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-301 RQ1 outliers | IF and PCA+DBSCAN removal tested train-fold-only; no gain beyond fold noise | `src/basira/anomaly/outliers.py`; `scripts/run_rq1_outliers.py`; `reports/rq1_outliers.md`; `reports/tables/rq1_outliers.csv` |
| T-302 RQ2 cross-dataset | OULAD audited (32,593 rows / 28,785 students / 22 presentations); 50% cutoff loader; 5-feature transfer + shift; no merge | `src/basira/data/{oulad,cross_dataset}.py`; `scripts/run_rq2_cross_dataset.py`; `reports/rq2_cross_dataset.md`; D-016 |
| T-303 RQ3 cost/selection | Model-size + fit-time frontier; cheapest-within-1-std rule selects Logistic Regression; balanced variants show no clear change | `src/basira/evaluation/selection.py`; `scripts/run_rq3_cost.py`; `reports/rq3_cost_frontier.md`; `reports/tables/rq3_cost_frontier.csv` |
| T-304 RQ4–RQ5 SHAP | Global/local SHAP aggregated to original features; refit-seed stability; non-causal actionability reading | `src/basira/explain/shap_analysis.py`; `scripts/run_rq4_shap.py`; `reports/rq4_shap.md`; `reports/tables/rq4_shap_{importance,stability}.csv` |
| T-305 Phase 3 gate | This report; `make phase3` one-command rerun | `Makefile` (`rq1`–`rq4`, `phase3`) |

**Deferred (not Phase 3 scope):** dataset merging (rejected by design, D-004); OULAD VLE
clickstream features (absent from the Zenodo mirror); subgroup fairness audit; API/dashboard
(Phase 4); threshold re-tuning on any test split.

## 2. Verification evidence

| Check | Result |
|---|---|
| `make phase3` (RQ1→RQ4) | RQ1/RQ2 completed, then a server restart interrupted RQ3; resumed with `make rq3 && make rq4`, both exit 0. Tables identical on rerun (only report dates and balanced-variant wall-clock fit seconds changed). |
| `make verify` at `92860e1` | **111 passed, 1 skipped** (FastAPI placeholder); lint, format, mypy, structure, docs, secrets, repro, OpenCode config all pass |
| Leakage guards | OULAD cutoff/group-split tests, train-only preprocessing tests, prediction-point cutoff tests all pass within the 111 |
| Fresh clone at `e3953e4` | `make setup && make verify` exit 0; **59 passed, 13 skipped** (dev-only install; ml/SHAP modules skip cleanly) |
| Raw data | UCI #697 and OULAD CSVs are gitignored local inputs (checksums in D-009/D-016); not needed by `make verify`, required by `make phase3` |

Environment: Python 3.12, scikit-learn 1.10.0, XGBoost 3.4.1, SHAP 0.54.1, pandas 3.1.2,
numpy 2.5.5, seaborn 0.13.2. Run artifacts live under `experiments/runs/` (gitignored);
committed summaries are in `reports/`.

## 3. Key results per RQ

- **RQ1 — outlier removal does not help.** Repeated-CV macro-F1 changes vs no removal are
  ≤ +0.001 for every model/policy (IF removes 5.0%, PCA+DBSCAN 2.2% of training rows), well
  inside fold std ≈ 0.009–0.013. Honest conclusion: **no significant effect**; keep flagging,
  do not remove by default (D-003).
- **RQ2 — transfer is modest, merging unnecessary.** Same-five-feature macro-F1: within UCI
  0.824, within OULAD 0.815; UCI→OULAD 0.802 (−0.022), OULAD→UCI 0.770 (−0.045). Shift is
  largest for study load (+0.52 SD) and age (+0.50 SD). Counting OULAD `Fail` as non-dropout
  lowers within-OULAD macro-F1 by 0.036. Cross-dataset evaluation only; **no merge** (D-004).
- **RQ3 — simple model is sufficient.** CV macro-F1 range across LR/RF/XGB is 0.008, below the
  best fold std (0.016); all three are eligible under the 1-std rule. Cheapest eligible by fit
  time is **Logistic Regression** (0.115 s, size 235) vs XGBoost (0.569 s, 7,252) and RF
  (1.001 s, 312,630 nodes). Balanced class weights change train-CV macro-F1 by ≤ 0.002 (no clear
  change). Misclassification-cost winner still depends on FN:FP (RF at 1:1, LR at ≥3:1).
- **RQ4 — approved first-semester units dominate explanations.** Top feature for LR and RF is
  `Curricular units 1st sem (approved)`; XGBoost ranks `Tuition fees up to date` first.
  Refit-seed ranking stability: LR 1.000, RF 0.993, XGB 1.000 (mean pairwise Spearman);
  cross-model agreement 0.765.
- **RQ5 — SHAP is useful for triage prompts, not interventions.** Local cases (extreme TP/FN/TN
  from the RQ3-selected LR model) show which recorded factors drove each score. Actionable use
  is human verification/review prioritization; drivers are associational, not causal levers,
  and a low score must never be read as "needs no support".

## 4. Deviations and decisions

- **D-016** (accepted): OULAD via Zenodo record `23864972` (CC BY 4.0, five CSVs, MD5-verified)
  because the UCI #349 archive was ~8 KB/s on the lab link; 50% cutoff, `Fail` excluded primary
  with sensitivity, split by `id_student`, no VLE features, no merge.
- **Selection rule formalized** (`evaluation/selection.py`): cheapest model within 1.0 std of the
  best repeated-CV macro-F1. This is a documented heuristic, not a significance claim.
- **SHAP background:** Logistic Regression uses a fixed 100-row train background (SHAP's masker
  cap); earlier 500-row config was corrected to 100 for an exact protocol/log match.
- **Phase 2 metadata:** `scripts/run_phase2.py` now records `model_size`; existing locked-test
  Phase 2 numbers were not recomputed or re-touched.
- **Naming:** code lives in the pre-existing `basira/anomaly` and `basira/explain` packages;
  cross-dataset code in `basira/data`. No new top-level structure, no new dependencies
  (SHAP was already in the `ml` extra).
- **Interrupt honesty:** the `make phase3` rerun was interrupted by a server restart during RQ3
  and resumed at RQ3; identical tables on rerun are the reproducibility evidence.

## 5. Risks and open questions

- **No statistical ranking:** RQ1/RQ3 differences are within fold noise; the project must not
  present LR/RF/XGB ordering as proven superiority in either direction.
- **Harmonization loss:** RQ2 uses only five comparable features (UCI 30-feature LR macro-F1
  0.891 vs 5-feature 0.824), so transfer gaps mix feature loss with true domain shift.
- **Early-outcome dominance:** first-semester approved units/grades drive both predictions and
  SHAP rankings. Legitimate at the chosen prediction point, but dashboard copy must avoid
  causal or intervention language.
- **Fairness not yet audited:** Gender appears in RF importance (rank 5). Phase 4 must include
  subgroup performance checks before any advisor-facing use.
- **Operating point still open:** balanced 0.5-threshold reporting vs OOF precision-floor
  thresholds (≈0.98 recall) remains a policy choice for the dashboard narrative.
- **Branch not pushed/merged:** work is local on `feature/p2-methodology-design`; merge to
  `develop` requires owner approval per `docs/GIT_FLOW.md`.
- **Reproduction inputs:** `make phase3` needs the local UCI + OULAD CSVs; a fresh clone without
  them can run `make verify` but not regenerate RQ tables.

## 6. Proposed Phase 4 task list (requires approval)

1. **T-401 FastAPI service:** prediction + explanation endpoints with Pydantic I/O and tests;
   serve the RQ3-selected Logistic Regression pipeline; SHAP details for the selected model only.
2. **T-402 Subgroup/fairness checks:** performance and calibration slices (gender, scholarship,
   age bands) with honest reporting; block "actionable" dashboard claims that fail review.
3. **T-403 React dashboard:** comparison, cost-frontier, SHAP explorer, and local-case pages
   driven by the committed report tables (no retraining in the browser/API layer).
4. **T-404 End-to-end demo check:** clean-clone local run (`make setup`, API, dashboard build)
   with screenshots/GIF for Phase 5.
5. **T-405 Phase 4 gate report** with the same evidence standard.

## 7. Gate decision

- [ ] Approved by owner — Phase 4 may start
- [ ] Changes requested (list below)

No Phase 4 task may begin before approval. Phase 3 results are reproducible with
`uv pip install -e ".[dev,ml]" && make phase3` given the local raw CSVs.
