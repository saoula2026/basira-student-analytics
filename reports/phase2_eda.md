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
- The 3-class view and the `Enrolled`-as-negative sensitivity run are deferred, not silently
  dropped.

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

## 6. Reproduction

```bash
JUPYTER_PATH="$PWD/.venv/share/jupyter" .venv/bin/python -m jupyter nbconvert \
  --to notebook --execute notebooks/01_eda.ipynb \
  --output 01_eda.ipynb --output-dir notebooks
```

The `JUPYTER_PATH` prefix makes nbconvert use the project `.venv` kernel instead of a system
kernel (D-015). Raw data is gitignored, so re-execution requires the CSV at
`data/raw/uci_697/data.csv` (checksum in D-009).
