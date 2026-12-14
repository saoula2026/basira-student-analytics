# Phase 2 — EDA and leakage review (T-201)

- Date: 2026-12-12
- Source: executed `notebooks/01_eda.ipynb` against `data/raw/uci_697/data.csv`
  (UCI #697, CC BY 4.0, D-009). All numbers below come from that execution.
- Outputs: `reports/figures/eda_*.png`, `reports/tables/phase2_eda_summary.csv`.

## 1. Prediction point

Models are compared at the **end of the 1st semester**: 24 pre-semester features
(demographics, socioeconomic, application, macroeconomic) plus the 6
`Curricular units 1st sem` columns = **30 features**. The 6
`Curricular units 2nd sem` columns are measured after the prediction point and are excluded by
`load_uci697_dropout(..., apply_cutoff=True)`; `assert_prediction_point_cutoff` and the
tests in `tests/leakage/` enforce this, so leakage cannot be reintroduced by a silent column
addition.

## 2. Rows, classes, and disclosure

Executed output: raw label counts `Graduate 2209, Dropout 1421, Enrolled 794`; modeling frame
`(3630, 30)` with `0` missing values and target counts `{Graduate: 2209, Dropout: 1421}`.

- The 794 `Enrolled` rows are **excluded** because their final outcome is ambiguous (D-009).
- The class split is usable but not balanced (61% Graduate / 39% Dropout), so accuracy alone is
  not reported in Phase 2; macro-F1, PR-AUC, balanced accuracy, per-class metrics, and the
  FN:FP cost table lead the comparison.
- The 3-class view and the `Enrolled`-as-negative sensitivity run are reported in
  `reports/p2_validity_sensitivity.md` (P2.1, 2026-12-14); they supplement, and do not replace, the
  primary binary result.

## 3. Key descriptive findings

Numeric features, largest mean gap between Dropout and Graduate (descriptive only, no
confounding adjustment):

| Feature | Dropout mean | Graduate mean | Absolute gap |
|---|---|---|---|
| Curricular units 1st sem (grade) | 7.26 | 12.64 | 5.39 |
| Age at enrollment | 26.07 | 21.78 | 4.29 |
| Admission grade | 124.96 | 128.79 | 3.83 |
| Curricular units 1st sem (approved) | 2.55 | 6.23 | 3.68 |
| Previous qualification (grade) | 131.11 | 134.08 | 2.97 |

Categorical features with the widest dropout-rate spread across groups (groups with at least
10 rows; min/max are group extremes, unadjusted):

| Feature | Groups | Min rate | Max rate | Gap |
|---|---|---|---|---|
| Mother's occupation | 29 | 0.000 | 0.867 | 0.867 |
| Previous qualification | 17 | 0.214 | 1.000 | 0.786 |
| Course | 17 | 0.177 | 0.868 | 0.691 |
| Tuition fees up to date | 2 | 0.307 | 0.940 | 0.634 |
| Mother's qualification | 29 | 0.235 | 0.756 | 0.521 |

Binary indicators are the most interpretable: students with tuition fees up to date show a
0.307 vs 0.940 dropout rate depending on the value, debtors 0.755 vs 0.345, scholarship
holders 0.484 vs 0.138, and gender 0.561 vs 0.302. These are associations in this sample, not
causal effects, and small high-variance groups can exaggerate extremes (e.g. occupation
categories). The full 30-feature table is `reports/tables/phase2_eda_summary.csv`.

## 4. Leakage review

- **Cutoff:** second-semester curricular columns never enter the feature matrix; the loader
  drops them and the guard raises if one reappears.
- **Residual risk — first-semester outcomes:** grades/approvals are early *outcomes*, not
  purely pre-treatment covariates. They are legitimate for early warning at this prediction
  point, but any feature-effect discussion must not be read causally.
- **Residual risk — cohort-level macro columns:** unemployment, inflation, and GDP describe the
  cohort's economic context, not individual students; they cannot support individual-level
  causal statements.
- **Fit boundary:** imputation and scaling statistics are fitted on the training split only
  (`tests/leakage/test_preprocessing_train_only.py`), and the test split is evaluated once in
  the final Phase 2 comparison.
- **Target timing:** the target (Dropout vs Graduate) is only known after the program ends, so
  the task is genuinely prospective at the prediction point.

## 5. Figures and tables

| Artifact | Content |
|---|---|
| `reports/figures/eda_target_distribution.png` | Class balance with counts and shares |
| `reports/figures/eda_numeric_by_target.png` | 12 numeric feature distributions by target |
| `reports/figures/eda_categorical_dropout.png` | Dropout rate for the 7 key categorical features (n annotated) |
| `reports/tables/phase2_eda_summary.csv` | 30 rows: kind, missingness, means by target, dropout-rate range |

## 6. Phase 2 baseline results

Run `phase2_baselines_v1-seed42` (config hash `875927526b60`, split hashes
`44cc829e`/`207c7ddd`): 2,904 train / 726 test rows, 30 features, cutoff guard passed.
Headline metrics are on the single locked test split at threshold 0.5; brackets are 95%
bootstrap CIs (2,000 resamples, seed 42); CV is 3×5 stratified folds on train only.

| Model | CV macro-F1 | Test macro-F1 | Test PR-AUC | Test ROC-AUC | Positive recall | Fit (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.879 ± 0.016 | 0.892 [0.868, 0.914] | 0.945 [0.927, 0.962] | 0.951 | 0.866 | 0.11 |
| Random Forest | 0.871 ± 0.017 | 0.894 [0.871, 0.917] | 0.943 [0.924, 0.960] | 0.949 | 0.859 | 1.00 |
| XGBoost | 0.879 ± 0.015 | 0.891 [0.867, 0.914] | 0.951 [0.933, 0.966] | 0.955 | 0.852 | 0.57 |

Cost per 1,000 students at threshold 0.5 (FP weight 1):

| Model | 1:1 | 3:1 | 5:1 | 10:1 |
|---|---|---|---|---|
| Logistic Regression | 103.3 | 208.0 | 312.7 | 574.4 |
| Random Forest | 100.6 | 210.7 | 320.9 | 596.4 |
| XGBoost | 103.3 | 219.0 | 334.7 | 624.0 |

Honest reading:

- Macro-F1 confidence intervals **overlap** across all three models; the test split cannot
  separate them. CV means are equally close (0.871–0.879) with fold std ≈ 0.015.
- XGBoost ranks best by PR-AUC/ROC-AUC but has the lowest positive recall; Random Forest is
  marginally best on macro-F1; Logistic Regression is the cheapest FN-heavy option because it
  keeps more dropouts in the flagged group.
- The OOF thresholds chosen for recall at precision ≥ 0.50 are low (0.050/0.110/0.050) because
  of class imbalance and probability calibration. At those thresholds test recall is ≈ 0.98–
  0.99 with precision near the 0.50 floor; at the fixed 0.5 threshold precision/recall are
  balanced at ≈ 0.87. Both views are reported; neither is the "true" operating point.
- Performance is high partly because first-semester grades/approvals are included. That is a
  legitimate early-warning signal at this prediction point, **not** evidence of a causal
  effect, and not a claim of production readiness.
- Model choice is not finalized here: Phase 2 demonstrates a reproducible cost-aware
  comparison, and the decision rule (macro-F1 + PR-AUC with cost sensitivity) is recorded for
  the gate review.

Reproduce with `uv pip install -e ".[dev,ml]" && make phase2` (run artifacts under
`experiments/runs/phase2_baselines_v1-seed42/`, committed summaries in `reports/`).

## 7. Reproduction

```bash
make notebook
```

`make notebook` makes nbconvert use the project `.venv` kernel instead of a system kernel
(D-015) and fails clearly if the raw CSV is missing. Raw data is gitignored, so re-execution
requires the CSV at `data/raw/uci_697/data.csv` (checksum in D-009). The committed notebook is
executed, error-free, and contains three inline figures; `tests/unit/test_notebook_artifacts.py`
guards those properties.
