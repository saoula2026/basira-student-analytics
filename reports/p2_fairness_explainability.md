# P2.2/P2.3 — Fairness, explainability, and uncertainty rigor

> **Supersession note (Part 5, 2026-12-14):** tables were regenerated under the refined default encoding (D-019); numbers below cite the legacy encoding. Current values: see `reports/p3_encoding_plotting.md` and the committed `reports/tables/`.

_Owner-requested remediation Part 4. Date: 2026-12-14._

This report closes the Part 4 gaps: bootstrap CIs beyond test macro-F1/PR-AUC, a statistical
read of the scholarship-holder recall gap and low-prevalence subgroups, and removal of the
RQ4/RQ5 caveats (outcome-based case selection, incomparable SHAP scales, refit-only stability).
It is a measurement/rigor pass. **No model, target, threshold, or pipeline was changed**, and
the locked Phase 2 test split was not used for any fairness, threshold, or explainability
decision. No causal claims are made.

## 1. Protocol and reproducibility

- Locked split (hash-verified at the start of every runner): 2,904 train / 726 test rows;
  train hash `44cc829e…43b1`, test hash `207c7ddd…68ec`.
- Seed 42; bootstrap resamples 2,000 (SHAP row bootstrap 200); FN:FP ratios 1, 3, 5, 10.
- Commands (each exits 0 on the real local data):
  `make fairness`, `make rq4`, `make rq2`, `make uncertainty`.
- Test predictions come from refitting each Phase 2 baseline once on the locked training split
  with its recorded parameters. Fairness uses 5-fold **train out-of-fold** predictions only.

New shared helper: `src/basira/evaluation/protocol.py` reconstructs the Phase 2 split, checks
the recorded feature order, and verifies both split hashes; the fairness, RQ4, and uncertainty
runners all refuse to run on a drifted split.

## 2. Test-set uncertainty

### 2.1 Per-model metric intervals

Source: `reports/tables/p2_test_metrics_ci.csv` (33 rows = 3 models × 11 metrics).

| Model | Macro-F1 | PR-AUC | ROC-AUC | Dropout recall | Brier | Log-loss |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.891 [0.868, 0.914] | 0.945 [0.927, 0.962] | 0.951 [0.934, 0.967] | 0.866 [0.828, 0.904] | 0.079 | 0.267 |
| Random Forest | 0.894 [0.871, 0.917] | 0.943 [0.924, 0.960] | 0.949 [0.930, 0.966] | 0.859 [0.820, 0.898] | 0.086 | 0.307 |
| XGBoost | 0.891 [0.867, 0.914] | 0.951 [0.932, 0.966] | 0.955 [0.938, 0.971] | 0.852 [0.811, 0.893] | 0.073 | 0.249 |

Intervals are 95% percentile bootstraps over test rows at the fixed fitted models. They do not
cover refit, tuning, or prediction-point uncertainty.

### 2.2 Paired model differences

Source: `reports/tables/p2_paired_differences.csv`; same test rows resampled jointly, so pairing
is preserved. Positive values favor the first model.

| A vs B | Metric | Difference [95% CI] | P(A > B) |
|---|---|---:|---:|
| LogReg vs RF | Macro-F1 | −0.002 [−0.021, 0.016] | 0.385 |
| LogReg vs RF | PR-AUC | +0.002 [−0.009, 0.013] | 0.665 |
| LogReg vs XGB | Macro-F1 | +0.001 [−0.016, 0.017] | 0.508 |
| LogReg vs XGB | PR-AUC | −0.005 [−0.014, 0.003] | 0.122 |
| RF vs XGB | Macro-F1 | +0.003 [−0.013, 0.019] | 0.644 |
| RF vs XGB | PR-AUC | −0.008 [−0.016, 0.001] | 0.042 |

**Reading (Observation):** every macro-F1 and recall interval crosses zero; the three baselines
are statistically indistinguishable on discrimination at n=726. The only near-signal is XGBoost's
PR-AUC advantage over Random Forest (95% CI upper bound 0.001, P=0.958), which is not strong
enough to change the RQ3 cheapest-within-1-std selection of Logistic Regression. No test-based
selection was performed.

### 2.3 Cost intervals

Source: `reports/tables/p2_cost_ci.csv`; cost per 1,000 students. `fixed 0.5` uses every model at
0.5; `train-OOF` selects the threshold on training out-of-fold scores for each FN:FP ratio, then
applies it once to test.

| Model | Ratio | Cost at 0.5 [95% CI] | Train-OOF threshold | Cost at train-OOF [95% CI] |
|---|---:|---|---:|---|
| LogReg | 1:1 | 103.3 [82.6, 125.3] | 0.492 | 104.7 [82.6, 128.1] |
| LogReg | 5:1 | 312.7 [231.4, 395.3] | 0.214 | 285.1 [223.1, 352.6] |
| LogReg | 10:1 | 574.4 [417.4, 731.4] | 0.110 | 376.0 [293.4, 471.1] |
| RF | 1:1 | 100.6 [78.5, 122.6] | 0.467 | 107.4 [85.4, 129.5] |
| RF | 5:1 | 320.9 [239.7, 398.1] | 0.223 | 283.7 [231.4, 337.5] |
| RF | 10:1 | 596.4 [433.9, 750.7] | 0.170 | 417.4 [333.3, 512.4] |
| XGB | 1:1 | 103.3 [81.3, 125.3] | 0.469 | 101.9 [79.9, 124.0] |
| XGB | 5:1 | 334.7 [250.7, 417.4] | 0.176 | 238.3 [187.3, 294.8] |
| XGB | 10:1 | 624.0 [455.9, 782.4] | 0.069 | 407.7 [345.7, 480.8] |

**Reading (Observation):** at 1:1 the operating point barely matters, but under the 10:1
FN penalty the train-OOF thresholds cut expected test cost by roughly a third (LogReg 574→376,
RF 596→417, XGB 624→408). This supports the Part 2 threshold reconciliation on real test rows;
the intervals remain wide because n=726.

## 3. Scholarship-holder recall gap

### 3.1 Gap test across models

Source: `reports/tables/p2_fairness_gap_tests.csv`. Difference = holder (group 1) minus
non-holder (group 0) on train OOF predictions at threshold 0.5; group-wise bootstrap CI plus a
permutation p-value (2,000 permutations, minimum attainable p≈0.0005). Prevalence is 13.6% for
holders and 48.8% for non-holders.

| Model | Recall difference | 95% CI | perm p | Precision difference | 95% CI | perm p |
|---|---|---:|---:|---|---:|---:|
| Logistic Regression | −0.394 | [−0.490, −0.294] | 0.0005 | −0.115 | [−0.222, −0.014] | 0.0005 |
| Random Forest | −0.425 | [−0.524, −0.328] | 0.0005 | −0.074 | [−0.183, 0.027] | 0.0005 |
| XGBoost | −0.424 | [−0.521, −0.325] | 0.0005 | −0.195 | [−0.306, −0.084] | 0.0005 |

**Verified fact:** the recall gap is not model-specific; all three models miss roughly 40
percentage points more dropout among scholarship holders at a shared 0.5 threshold. The
permutation test rejects exchangeability of the groups, but it does **not** identify a cause.

**Important distinction (Observation):** every permutation p-value sits at the 0.0005
resolution floor, including the Random Forest precision gap whose within-group bootstrap CI
includes zero. The permutation test shuffles group labels across the pooled rows, so its null
is equal group prevalence as well as equal score behaviour; the observed 13.6% vs 48.8%
prevalence difference alone violates that null. It therefore answers "are the groups
exchangeable?", not "is the gap large holding prevalence fixed?". The bootstrap CI is the
primary uncertainty statement for the gap; the permutation p is a broader exchangeability
check and should not be read as a prevalence-adjusted significance test.

### 3.2 Is it prevalence, ranking, or calibration?

Source: `reports/tables/p2_fairness_metrics_ci.csv` (within-group bootstrap CIs).

| Model | Group | Prevalence | Recall | ROC-AUC | PR-AUC | PR-AUC lift over prevalence | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| LogReg | Non-holder | 0.488 | 0.847 [0.825, 0.870] | 0.937 | 0.947 | +0.459 | 0.092 |
| LogReg | Holder | 0.136 | 0.454 [0.356, 0.545] | 0.827 | 0.645 | +0.509 | 0.076 |
| RF | Non-holder | 0.488 | 0.823 [0.799, 0.846] | 0.934 | 0.942 | +0.455 | 0.102 |
| RF | Holder | 0.136 | 0.398 [0.303, 0.495] | 0.806 | 0.614 | +0.479 | 0.082 |
| XGB | Non-holder | 0.488 | 0.841 [0.818, 0.863] | 0.941 | 0.951 | +0.463 | 0.089 |
| XGB | Holder | 0.136 | 0.417 [0.315, 0.505] | 0.829 | 0.620 | +0.484 | 0.080 |

**Observation:** three effects are entangled, and the data separate them only partially.

1. **Prevalence:** holders have a 13.6% dropout rate, so a well-ranked but imperfect model
   necessarily produces fewer true positives and lower absolute PR-AUC. Holder PR-AUC *lift*
   over prevalence is actually slightly higher than non-holder lift (+0.48 to +0.51 vs +0.46),
   so absolute PR-AUC alone overstates the ranking deficit.
2. **Ranking:** holder ROC-AUC is nonetheless 0.11 lower (0.81–0.83 vs 0.93–0.94). The model
   separates holder outcomes worse, not just at a prevalence-shifted operating point.
3. **Calibration:** average within-group calibration is *not* uniformly worse for holders.
   LogReg ECE is 0.026 (holder) vs 0.020 (non-holder); RF is 0.047 vs 0.066; XGB is 0.034 vs
   0.018. Expected calibration error at the group level does not explain a 40-point recall gap.
   The tail is a different story: holder MCE is 0.353 (LogReg), 0.243 (RF), and 0.620 (XGB)
   vs 0.060, 0.130, and 0.078 for non-holders, because high-score bins are sparse at 13.6%
   prevalence. Holder probabilities should therefore not be treated as well calibrated in the
   tail, even where the average ECE looks acceptable.

### 3.3 Shared-threshold curves

Source: `reports/tables/p2_fairness_thresholds.csv` and
`reports/figures/p2_fairness_thresholds.png`. Every group uses the same threshold; this is a
descriptive curve, **not** a per-group tuning procedure.

| Model | Threshold | Holder recall | Holder flag rate | Non-holder recall | Non-holder flag rate |
|---|---:|---:|---:|---:|---:|
| LogReg | 0.2 | 0.620 | 17.6% | 0.935 | 59.8% |
| LogReg | 0.3 | 0.565 | 12.8% | 0.907 | 53.4% |
| LogReg | 0.5 | 0.454 | 7.9% | 0.847 | 46.3% |
| RF | 0.2 | 0.657 | 23.1% | 0.956 | 69.6% |
| XGB | 0.2 | 0.583 | 16.0% | 0.923 | 57.9% |

**Observation:** lowering the shared threshold to 0.2 raises holder recall by 17 points
(LogReg), 26 points (RF), and 17 points (XGB), but a 30–34 point recall gap remains, and flag
rates rise for everyone. A per-group threshold would close the recall number by construction
while hiding the ranking deficit; that is why it is rejected policy (D-018), not a fix.

### 3.4 Low-prevalence subgroups

Source: `reports/tables/p2_low_prevalence_subgroups.csv` (prevalence < 0.30; suppressed groups
retained with NaN). Only two reported subgroups qualify: scholarship holders (13.6%) and
students under 21 (25.9%). Neither is suppressed, and both show the same direction:

| Model | Subgroup | n | Prevalence | Recall [95% CI] | PR-AUC [95% CI] |
|---|---|---:|---:|---|---|
| LogReg | Under 21 | 1,658 | 0.259 | 0.699 [0.655, 0.742] | 0.850 [0.823, 0.877] |
| LogReg | Scholarship holder | 795 | 0.136 | 0.454 [0.356, 0.545] | 0.645 [0.552, 0.722] |
| RF | Under 21 | 1,658 | 0.259 | 0.650 [0.604, 0.694] | 0.833 [0.801, 0.862] |
| RF | Scholarship holder | 795 | 0.136 | 0.398 [0.303, 0.495] | 0.614 [0.520, 0.695] |

**Observation:** both low-prevalence slices lose recall relative to the 0.810 overall LogReg
train-OOF recall: under-21 students 0.699 and scholarship holders 0.454. The holder slice is
the more severe deficit; the under-21 slice is broader (1,658 rows) and also below the overall
PR-AUC. This is a screening flag for human review, not a per-student prediction claim, and the
two slices overlap by an unmeasured amount (no intersection analysis is claimed here).

## 4. RQ4/RQ5 — explainability rigor

### 4.1 SHAP units and comparability

Source: `reports/tables/rq4_shap_importance.csv` (new `scale` and
`mean_abs_shap_share` columns).

| Model | SHAP scale | Additive check | Top feature | Top share |
|---|---|---|---:|---:|
| Logistic Regression | log-odds | sum + base = `decision_function` | Curricular units 1st sem (approved) | 31.1% |
| Random Forest | probability | sum + base = `predict_proba` | Curricular units 1st sem (approved) | 24.7% |
| XGBoost | tree margin | sum + base = booster margin | Tuition fees up to date | 23.9% |

**Verified fact:** on the transformed 234-column matrix, all three explainers are additive:
LogReg sum + base equals `decision_function`, RF equals `predict_proba`, and XGBoost equals the
booster margin. XGBoost's additive target is the margin, not a probability: the SHAP values sum
to the margin only after the negative base score is added, so this is not a probability
decomposition. Raw magnitudes are not comparable across families; shares are dimensionless and
are the only cross-model quantity used in the report. Cross-model ranking agreement is 0.754
(mean pairwise Spearman), so "the" explanation is model-dependent.

### 4.2 Stability — three views

Sources: `rq4_shap_stability.csv`, `p2_shap_bootstrap_stability.csv`,
`p2_shap_cv_stability.csv`, `p2_shap_cv_importance.csv`.

| Model | Refit seeds (min pair) | Row bootstrap 95% CI | CV-fold ranking (min pair) | CV top-10 Jaccard |
|---|---:|---|---:|---:|
| Logistic Regression | 1.000 | [0.996, 1.000] | 0.917 (0.859) | 0.646 |
| Random Forest | 0.991 | [0.996, 1.000] | 0.979 (0.970) | 1.000 |
| XGBoost | 1.000 | [0.996, 1.000] | 0.840 (0.791) | 0.608 |

**Observation:** refit-seed stability alone (0.99–1.00) overstated how stable the ranking is.
Refitting across training folds moves XGBoost's ranking materially (mean 0.84; one feature's
share swings from 1.4% to 13.7%), and LogReg's top-10 set overlaps only 65% between fold pairs.
Random Forest is the most fold-stable. RQ4 conclusions are therefore stated as "stable to refit
seed and row resampling, moderately stable to refitting across folds, and model-dependent", not
as a fixed feature ladder.

### 4.3 Outcome-free local cases

Source: `reports/tables/rq4_local_cases.csv`. Selection uses predicted scores only; observed
outcomes were attached after selection.

| Category | Test row | Predicted p | Observed y | Top driver (signed SHAP) |
|---|---:|---:|---:|---|
| Highest predicted risk | 582 | 1.000 | 1 (dropout) | Approved units +5.72 (log-odds) |
| Closest to 0.5 | 182 | 0.499 | 0 (graduate) | Approved units +1.29 |
| Lowest predicted risk | 595 | 0.001 | 0 (graduate) | Approved units −7.59 |

**Observation:** score-only selection removes the previous true-positive/false-negative/
true-negative framing, which implicitly chose rows by outcome. The three cases now illustrate
high, borderline, and low scores; the observed outcomes are disclosed but were not used to
choose them. The borderline case is the most useful reminder that 0.499 is not a verdict.

## 5. RQ2 — transfer intervals

Source: `reports/tables/rq2_transfer.csv`; 95% bootstrap intervals over target test rows at the
fixed source-trained LogReg.

| Scenario | Macro-F1 [95% CI] | PR-AUC [95% CI] |
|---|---|---|
| UCI → UCI | 0.824 [0.795, 0.853] | 0.880 [0.849, 0.908] |
| OULAD → OULAD | 0.815 [0.805, 0.826] | 0.877 [0.867, 0.887] |
| UCI → OULAD | 0.802 [0.791, 0.813] | 0.810 [0.796, 0.824] |
| OULAD → UCI | 0.770 [0.739, 0.801] | 0.842 [0.804, 0.876] |
| UCI → OULAD (Fail as negative) | 0.765 [0.753, 0.776] | 0.662 [0.639, 0.684] |
| OULAD → OULAD (Fail as negative) | 0.779 [0.767, 0.791] | 0.731 [0.711, 0.750] |

**Observation:** point estimates are unchanged from Phase 3 (the refit is deterministic). The
UCI→OULAD macro-F1 interval overlaps the within-UCI interval; the OULAD→UCI interval sits just
below the within-OULAD interval. The transfer story remains "modest drop, no merge", now with
explicit sampling uncertainty and a visible PR-AUC sensitivity to the `Fail` definition.

## 6. Committed artifacts

New tables: `p2_test_metrics_ci.csv`, `p2_paired_differences.csv`, `p2_cost_ci.csv`,
`p2_fairness_metrics_ci.csv`, `p2_fairness_gap_tests.csv`, `p2_fairness_thresholds.csv`,
`p2_fairness_calibration.csv`, `p2_fairness_calibration_bins.csv`,
`p2_low_prevalence_subgroups.csv`, `p2_shap_bootstrap_ci.csv`,
`p2_shap_bootstrap_stability.csv`, `p2_shap_cv_stability.csv`, `p2_shap_cv_importance.csv`.

Updated tables: `rq4_shap_importance.csv` (+share, scale), `rq4_local_cases.csv`
(outcome-free cases, observed outcome column), `rq2_transfer.csv` (+CI columns).
New figures: `p2_paired_differences.png`, `p2_cost_ci.png`, `p2_fairness_gap_ci.png`,
`p2_fairness_thresholds.png`, `p2_fairness_calibration.png`.
Reports regenerated: `rq4_shap.md`, `rq2_cross_dataset.md`, `phase4_fairness.md`.

## 7. Limitations

- Every interval conditions on the fitted models and the locked split. Nested CV, repeated
  splitting, or cohort/temporal resampling would widen intervals; none is claimed here.
- Fairness is measured on train out-of-fold predictions, not test, and is a screening diagnostic.
  It is not a certification and cannot establish discrimination or causal harm.
- The scholarship gap is entangled with prevalence, underlying risk, and model ranking. The
  permutation test rejects exchangeability but does not identify which mechanism dominates; its
  pooled-label null is violated by the 13.6% vs 48.8% prevalence difference, so the bootstrap
  intervals are the primary gap uncertainty statements.
- SHAP explains model output, not the dropout process. Correlated first-semester variables share
  credit; XGBoost's SHAP sum is additive to the tree margin after the base score, not to a
  probability; CV-fold ranking varies.
- Cost ratios are assumptions, not measured institutional costs. Cost CIs omit refit uncertainty.
- n=726 test rows keeps most model comparisons inconclusive; that is an honest result, not a
  failure to find a winner.
- This remains a research prototype, not a production decision system.

## 8. Verification

- `make fairness`, `make rq4`, `make rq2`, and `make uncertainty` each exit 0 on the real local
  data; every runner verifies the locked Phase 2 split hashes before fitting anything.
- Targeted Part 4 tests: 27 passed
  (`test_metrics_rigor`, `test_fairness_rigor`, `test_shap_rigor`, `test_cross_dataset_ci`,
  `test_protocol`).
- `make verify` exit 0: ruff check/format clean, mypy clean (37 source files),
  structure/docs/secrets/repro/OpenCode-config checks pass, pytest **186 passed**
  (one unrelated Starlette `TestClient` deprecation warning).
- Pinned regression values re-checked after regeneration: LR top mean |SHAP|
  2.6962504276792894, RF minimum refit Spearman 0.9906562847608454, RQ2 transfer macro-F1
  0.802443 / 0.769890, fairness holder/non-holder recall 0.453704 / 0.847425;
  `scripts/plot_algorithm_tables.py` assertions pass.
- SHAP additivity verified on the real pipeline (transformed 234-column matrix): LogReg
  sum+base vs `decision_function` max diff ~1.8e-15; Random Forest vs `predict_proba` ~2.5e-11;
  XGBoost vs booster margin exact to printed precision.
