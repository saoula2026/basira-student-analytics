# P2.1 — Scientific validity and target sensitivity

> **Supersession note (Part 5, 2026-12-14):** tables were regenerated under the refined default encoding (D-019); numbers below cite the legacy encoding. Current values: see `reports/p3_encoding_plotting.md` and the committed `reports/tables/`.

_Date: 2026-12-14 · Scope: owner remediation Part 3 (P2.1) · Status: complete_

This report closes the deferred D-009 sensitivity analyses and the feature-validity questions raised
in the Phase 4 review: zero first-semester grades, engineered participation ratios, macroeconomic
cohort indicators, near-duplicate profiles, and curricular correlation clusters.

**No primary result changed.** The primary task remains binary `Dropout` vs `Graduate` at the
end-of-1st-semester prediction point, with the locked Phase 2 split and the RQ3-selected Logistic
Regression. These analyses are descriptive/sensitivity evidence for Part 5; they do not replace the
primary model, thresholds, or test-set evaluation.

## 1. Protocol and discipline

- **Prediction point:** end of the 1st semester; the same 30 approved features
  (`PREDICTION_POINT_FEATURES`). Post-cutoff columns are rejected by the loader guard.
- **Locked primary split:** verified during the run — 2,904 train / 726 test, train hash
  `44cc829e…3143b1`, test hash `207c7ddd…5368ec`. The run fails if either hash differs.
- **Feature variants:** repeated stratified 3×5-fold CV (seeds 42/43/44) **on the training rows
  only**. The 726 test rows are never used for variant comparison or selection.
- **Target sensitivity:** the three-class view and the `Enrolled`-as-non-dropout view each get
  their own stratified 80/20 split (seed 42). Each model is fitted on that split's training rows
  and scored **once** on its held-out rows. No tuning uses sensitivity-test labels.
- All findings are descriptive. No causal claims are made from correlations, SHAP, or cohort
  differences.

Reproduce with `uv pip install -e ".[dev,ml]"` and the local raw CSV, then `make validity`.

## 2. First-semester grades: zero is not missing

All 4,424 rows were audited at the prediction point. A recorded grade of `0` occurs in
**718 rows (16.2%)**, and every one of those rows has `approved == 0`. The zero is a real
participation/failure state, not an absent value. Splitting it by the other curricular counters
gives materially different outcome mixes:

| Category | n | Share of rows | Dropout | Enrolled | Graduate |
|---|---:|---:|---:|---:|---:|
| `positive_grade` | 3,706 | 83.8% | 23.0% | 19.5% | 57.5% |
| `zero_no_enrollment` | 180 | 4.1% | 42.8% | 15.6% | 41.7% |
| `zero_enrolled_no_evaluations` | 169 | 3.8% | 100.0% | 0.0% | 0.0% |
| `zero_assessed_no_approvals` | 369 | 8.3% | 87.8% | 11.7% | 0.5% |
| `zero_assessed_with_approvals` | 0 | 0.0% | — | — | — |

**Observation.** The zero-grade group is heterogeneous. Students with no curricular enrollment
(`zero_no_enrollment`) still graduate 41.7% of the time, while students who were enrolled and
assessed but approved nothing (`zero_assessed_no_approvals`) are 87.8% Dropout. Treating all
zeros as a single "failure" signal, or median-imputing them, would erase this distinction.

**Implication for Part 5:** keep zero grades as observed values and represent participation state
explicitly; do not impute zero grades as if they were missing. The defensive
`zero_assessed_with_approvals` branch is empty in this dataset and remains only as a guard.

Artifact: `reports/tables/p2_zero_grade_breakdown.csv`,
`reports/figures/p2_zero_grade_breakdown.png`.

## 3. Engineered participation ratios

Two ratios were evaluated on all audit rows (zero enrollment → undefined):

- `pass_rate = approved / enrolled`
- `eval_rate = evaluations / enrolled`

| Ratio | Defined | Missing (zero enrollment) | Mean | Median | Range | Pearson vs grade | Spearman vs grade | Dropout mean | Graduate mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pass_rate` | 4,244 | 180 | 0.727 | 0.857 | 0.00–1.00 | 0.840 | 0.614 | 0.406 | 0.935 |
| `eval_rate` | 4,244 | 180 | 1.345 | 1.233 | 0.00–3.50 | 0.207 | −0.147 | 1.345 | 1.255 |

`pass_rate` is strongly associated with the recorded grade and separates outcomes; `eval_rate` is
weak and non-monotone in rank terms (the Enrolled group has the highest mean, 1.597). Neither is a
drop-in replacement for the raw counters.

### 3.1 Training-CV feature variants

Four variants were compared with repeated 3×5 CV on the locked training rows. Deltas are paired
per fold against `base` (95% CI over 15 folds); positive macro-F1/PR-AUC deltas favor the variant.

| Variant | Model | Δ macro-F1 [95% CI] | Δ PR-AUC [95% CI] |
|---|---|---|---|
| `base_plus_ratios` (NaN when enrolled=0) | Logistic Regression | +0.0008 [−0.0017, +0.0032] | +0.0004 [−0.0003, +0.0011] |
| | Random Forest | **+0.0087 [+0.0044, +0.0130]** | **+0.0084 [+0.0058, +0.0110]** |
| | XGBoost | +0.0011 [−0.0023, +0.0046] | +0.0017 [+0.0001, +0.0033] |
| `base_plus_ratios_zero_fill` (0 when enrolled=0) | Logistic Regression | +0.0013 [−0.0002, +0.0027] | −0.0002 [−0.0008, +0.0004] |
| | Random Forest | **+0.0074 [+0.0039, +0.0110]** | **+0.0075 [+0.0054, +0.0096]** |
| | XGBoost | **+0.0034 [+0.0005, +0.0062]** | +0.0015 [−0.0002, +0.0031] |
| `base_without_macro` | Logistic Regression | −0.0007 [−0.0029, +0.0016] | −0.0012 [−0.0021, −0.0002] |
| | Random Forest | **−0.0035 [−0.0060, −0.0009]** | −0.0023 [−0.0039, −0.0006] |
| | XGBoost | −0.0028 [−0.0057, +0.0002] | −0.0010 [−0.0021, +0.0000] |

**Observation.** The ratios give a small, consistent Random Forest gain (macro-F1 ≈ +0.007 to
+0.009, PR-AUC ≈ +0.008) and a much smaller/inconclusive gain for Logistic Regression and XGBoost.
The zero-fill and NaN encodings point in the same direction; zero-fill has a slightly larger XGBoost
point estimate, but the two encodings were not compared head-to-head. Removing the three macro
indicators costs a small amount of PR-AUC and, for Random Forest, macro-F1.

**Decision impact:** do not change the default 30-feature pipeline in this Part. Part 5 may test
`pass_rate`/`eval_rate` (and the zero-enrollment encoding) inside the primary pipeline on the same
locked split; the observed gain is small and model-specific, not a reason to switch models.

Artifacts: `reports/tables/p2_participation_ratios.csv`,
`reports/tables/p2_feature_variants_cv.csv`, `p2_feature_variant_summary.csv`,
`p2_feature_variant_deltas.csv`.

## 4. Macroeconomic indicators are cohort-level context

The three macro columns take only **10 unique combinations** across 4,424 students:

| Indicator | Unique values | Range |
|---|---:|---|
| Unemployment rate | 10 | 7.6–16.2 |
| Inflation rate | 9 | −0.8–3.7 |
| GDP | 10 | −4.06–3.51 |

Each combination covers **362–571 students** and 14–17 courses, with dropout shares from 24.0% to
38.4%. Values are shared identically by hundreds of students, so they encode cohort/enrolment
period context, not individual circumstances. Any model using them can only learn cohort-level
offsets.

**Observation.** Removing all three costs little (see table above), but keeping them does not hurt
and preserves the published feature set. **Do not** interpret their importance or SHAP values as
individual economic effects; they are not identified at the student level and are confounded with
course and time.

Artifacts: `reports/tables/p2_macro_indicators.csv`, `p2_macro_cohorts.csv`.

## 5. Duplicates, near-duplicates, and redundancy

| Check | Result |
|---|---|
| Exact duplicate rows, 30 prediction-point features (all 4,424) | 0 |
| Exact duplicate rows, all 36 raw columns (all 4,424) | 0 |
| Exact duplicate rows, 30 features (training rows) | 0 |
| Pairs sharing all 12 continuous/count features (training) | 1 |
| Pairs with standardized distance < 0.01 on all 30 coded features (training) | 0 |
| Nearest-neighbor distance, all 30 coded features (training) | min 0.2976, median 0.5744, p99 2.9198 |
| `Nacionality` vs `International` mismatches (all rows) | 0 |

**Observation.** There are no exact duplicate profiles. One training pair shares all 12
continuous/count features (both are Dropout) and differs only in previous qualification, parents'
qualifications/occupations, and displaced status — a curricular near-duplicate, not a duplicated
record. On all 30 coded features, the closest pair is still 0.298 standardized units apart.

Two redundancy findings matter for Part 5:

1. `International` is an exact complement of `Nacionality == 1` in every row (0 mismatches). Keeping
   both adds a perfectly redundant binary column.
2. The first-semester curricular counters form a correlated block at |Pearson| ≥ 0.7:
   credited–enrolled 0.786, enrolled–approved 0.775, approved–grade 0.710 (Spearman
   enrolled–approved 0.725). The four-column connected component is
   `credited → enrolled → approved → grade`. These are structural curriculum relationships, not
   duplicate columns; dropping them would remove distinct information.

**Decision impact:** no columns are dropped in this Part. Part 5 should drop or explicitly collapse
`International` and re-check the curricular block under the primary pipeline. Correlation is
unadjusted and does not establish causation or redundancy of predictive content.

Artifacts: `reports/tables/p2_redundancy_summary.csv`, `p2_correlation_pairs.csv`,
`p2_correlation_clusters.csv`.

## 6. D-009 target-definition sensitivity

The primary reference is the committed Phase 2 test table (not refitted here). The sensitivity
targets were fitted and scored on their own stratified splits.

| Target definition | Model | Macro-F1 | PR-AUC | Positive-class recall |
|---|---|---:|---:|---:|
| Primary binary (`Dropout` vs `Graduate`, n=3,630) | Logistic Regression | 0.8915 | 0.9452 | 0.8662 |
| | Random Forest | 0.8940 | 0.9430 | 0.8592 |
| | XGBoost | 0.8909 | 0.9505 | 0.8521 |
| `Enrolled` as non-dropout (all 4,424 rows) | Logistic Regression | 0.8390 | 0.8728 | 0.7042 |
| | Random Forest | 0.8194 | 0.8603 | 0.6655 |
| | XGBoost | 0.8304 | 0.8777 | 0.7007 |
| Three-class (`Graduate`/`Enrolled`/`Dropout`, n=4,424) | Logistic Regression | 0.6781 | — | — |
| | Random Forest | 0.6498 | — | — |
| | XGBoost | 0.7067 | — | — |

### 6.1 Three-class view

| Model | Accuracy | Balanced accuracy | Macro-F1 | Enrolled recall | Dropout recall | Graduate recall |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7537 | 0.6717 | 0.6781 | 0.3459 | 0.7958 | 0.8733 |
| Random Forest | 0.7435 | 0.6421 | 0.6498 | 0.2704 | 0.7394 | 0.9163 |
| XGBoost | 0.7684 | 0.6953 | 0.7067 | 0.4403 | 0.7430 | 0.9027 |

**Observation.** `Enrolled` is the hard class: recall ranges from 0.270 to 0.440 even though
precision is acceptable (0.53–0.57). The three-class task therefore pays a large macro-F1 penalty
for a class whose final status is ambiguous at the prediction point. This supports the D-009
decision to exclude `Enrolled` from the primary binary target rather than forcing it into one side.

### 6.2 `Enrolled` as non-dropout

Treating all 4,424 rows as `Dropout=1` vs `{Graduate, Enrolled}=0` yields a harder binary task
(positive prevalence 32.1% vs 39.1% in the primary frame): macro-F1 0.819–0.839 and PR-AUC
0.860–0.878, versus 0.891–0.894 and 0.943–0.951 for the primary definition. Positive-class recall
is 0.665–0.704.

**Observation.** The primary result is not an artifact of excluding `Enrolled`: the broader
definition still produces a usable classifier, but it is consistently weaker. Part of the drop is
the changed population and label semantics, not a controlled estimate of the cost of inclusion.
The primary binary comparison remains the headline; the broader definition is reported here as the
required sensitivity check.

Artifacts: `reports/tables/p2_sensitivity_binary.csv`, `p2_sensitivity_3class.csv`,
`p2_sensitivity_3class_per_class.csv`, `p2_sensitivity_3class_confusion.csv`,
`p2_sensitivity_target_summary.csv`, `reports/figures/p2_sensitivity_targets.png`.

## 7. Limitations

- One fixed 80/20 split per task (seed 42); CV folds are not independent samples, and the 95% CIs
  are fold-level, not population CIs.
- The three target definitions use different row populations and independent splits. Differences
  between them are definitional, not a controlled ablation of the `Enrolled` label alone.
- Each sensitivity-test row is scored by three models; that is model comparison, not repeated
  tuning. No test label influenced features, hyperparameters, or thresholds.
- Macro indicators are confounded with course and enrolment period; cohort differences are
  descriptive only.
- Correlations are unadjusted and can reflect deterministic curriculum rules.
- Zero-grade categories are defined from observed counters; they are not causal states.
- Raw data remains local and gitignored; committed tables are the reproducible evidence.

## 8. Bottom line

1. Zero first-semester grades are heterogeneous participation states; never impute them blindly.
2. `pass_rate` is informative but largely overlaps the grade; adding ratios gives a small,
   model-specific Random Forest gain, not a reason to change the model ladder.
3. Macro indicators are cohort-level context, not individual risk factors; their removal is
   cheap, and their interpretation must stay cohort-caveated.
4. No exact duplicate profiles exist; `International` is perfectly redundant with `Nacionality`,
   and the curricular counters form a correlated but non-duplicate block.
5. The primary binary target remains defensible: the three-class `Enrolled` class is poorly
   separable, and the broader `Enrolled`-as-non-dropout task is consistently weaker.
