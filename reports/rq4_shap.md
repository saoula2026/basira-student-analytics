# RQ4/RQ5 — SHAP importance, stability, and local insights

- Date: 2026-12-14
- Prediction point: end of 1st semester
- Data: UCI #697, 3,630 rows, 30 features, seed 42
- Phase 2 run: phase2_baselines_v1 (config hash `875927526b60`)
- Protocol: refit on the locked training split for seeds [42, 43, 44]; SHAP computed on locked test features for explanation only.
  Local cases use the RQ3-selected logistic_regression model and are selected from predicted scores alone (no observed labels).

## RQ4 — Global importance (seed 42, top 10 per model)

SHAP units differ by explainer: Logistic Regression uses log-odds, Random Forest
uses predicted probability, and XGBoost uses the tree margin (log-odds scale; SHAP
values plus the base score sum to the margin, not to a probability).
Raw magnitudes are therefore not comparable across model families. The *share*
column divides within-model mean |SHAP| by its total, which is dimensionless and
comparable; rankings are unaffected by the unit change.

### Logistic Regression — SHAP units: `log_odds`

| Rank | Feature | Mean absolute SHAP | Share of total |
|---:|---|---:|---:|
| 1 | Curricular units 1st sem (approved) | 2.6787 | 31.6% |
| 2 | Curricular units 1st sem (enrolled) | 0.7915 | 9.3% |
| 3 | Tuition fees up to date | 0.5631 | 6.6% |
| 4 | Course | 0.4760 | 5.6% |
| 5 | Curricular units 1st sem (credited) | 0.4084 | 4.8% |
| 6 | Curricular units 1st sem (grade) | 0.3263 | 3.8% |
| 7 | Scholarship holder | 0.3214 | 3.8% |
| 8 | Unemployment rate | 0.2840 | 3.3% |
| 9 | Curricular units 1st sem (evaluations) | 0.2818 | 3.3% |
| 10 | Application mode | 0.2588 | 3.0% |

### Random Forest — SHAP units: `probability`

| Rank | Feature | Mean absolute SHAP | Share of total |
|---:|---|---:|---:|
| 1 | Curricular units 1st sem (approved) | 0.1223 | 24.4% |
| 2 | Curricular units 1st sem (grade) | 0.0708 | 14.1% |
| 3 | Tuition fees up to date | 0.0488 | 9.7% |
| 4 | Scholarship holder | 0.0329 | 6.6% |
| 5 | Age at enrollment | 0.0266 | 5.3% |
| 6 | Gender | 0.0231 | 4.6% |
| 7 | Course | 0.0230 | 4.6% |
| 8 | Debtor | 0.0227 | 4.5% |
| 9 | Application mode | 0.0206 | 4.1% |
| 10 | Curricular units 1st sem (evaluations) | 0.0204 | 4.1% |

### XGBoost — SHAP units: `margin`

| Rank | Feature | Mean absolute SHAP | Share of total |
|---:|---|---:|---:|
| 1 | Curricular units 1st sem (approved) | 1.3507 | 19.0% |
| 2 | Course | 0.8259 | 11.6% |
| 3 | Scholarship holder | 0.7007 | 9.9% |
| 4 | Application mode | 0.4567 | 6.4% |
| 5 | Debtor | 0.4321 | 6.1% |
| 6 | Gender | 0.3459 | 4.9% |
| 7 | Curricular units 1st sem (evaluations) | 0.2939 | 4.1% |
| 8 | Mother's qualification | 0.2688 | 3.8% |
| 9 | Previous qualification (grade) | 0.2648 | 3.7% |
| 10 | Mother's occupation | 0.2411 | 3.4% |

![Global SHAP importance](figures/rq4_shap_global.png)

## RQ4 — Ranking stability

### Refit seeds (locked training split)

| Model | Mean pairwise Spearman | Minimum pair | Pairs |
|---|---|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 3 |
| Random Forest | 0.995 | 0.994 | 3 |
| XGBoost | 1.000 | 1.000 | 3 |

Cross-model agreement at seed 42 (mean pairwise Spearman across model rankings): 0.713. Logistic Regression rankings are expected to be identical across seeds because the deterministic lbfgs solver and fixed background do not vary.

### Row bootstrap (fixed fit, resampled explanation rows)

| Model | Bootstrap resamples | Mean Spearman vs full ranking | 95% interval | Worst resample |
|---|---:|---:|---|---:|
| Logistic Regression | 200 | 0.998 | [0.995, 1.000] | 0.994 |
| Random Forest | 200 | 0.998 | [0.995, 1.000] | 0.994 |
| XGBoost | 200 | 1.000 | [0.999, 1.000] | 0.999 |

These intervals describe which explanation rows were sampled; they hold the fitted
model and its SHAP values fixed, so they do not measure refit uncertainty.

### Training-CV folds (refit per fold, explain validation slice)

| Model | Folds | Mean pairwise Spearman | Worst pair | Mean top-10 Jaccard |
|---|---:|---:|---:|---:|
| Logistic Regression | 5 | 0.911 | 0.866 | 0.646 |
| Random Forest | 5 | 0.987 | 0.980 | 1.000 |
| XGBoost | 5 | 0.801 | 0.717 | 0.523 |

Mean share across CV folds (top five per model, same dimensionless scale):

| Model | Feature | Mean share | Fold SD | Fold range |
|---|---|---:|---:|---:|
| Logistic Regression | Curricular units 1st sem (approved) | 30.3% | 2.0% | 27.7%–33.8% |
| Logistic Regression | Curricular units 1st sem (enrolled) | 9.3% | 1.3% | 7.2%–10.8% |
| Logistic Regression | Tuition fees up to date | 6.4% | 0.4% | 6.1%–7.1% |
| Logistic Regression | Course | 5.6% | 0.3% | 5.0%–5.9% |
| Logistic Regression | Curricular units 1st sem (credited) | 4.8% | 0.8% | 3.9%–6.0% |
| Random Forest | Curricular units 1st sem (approved) | 24.8% | 0.5% | 24.2%–25.5% |
| Random Forest | Curricular units 1st sem (grade) | 13.5% | 0.7% | 12.4%–14.3% |
| Random Forest | Tuition fees up to date | 9.2% | 0.3% | 8.9%–9.6% |
| Random Forest | Scholarship holder | 6.4% | 0.4% | 5.9%–7.1% |
| Random Forest | Age at enrollment | 5.9% | 0.3% | 5.2%–6.3% |
| XGBoost | Curricular units 1st sem (approved) | 17.7% | 2.3% | 14.3%–20.7% |
| XGBoost | Course | 10.9% | 2.3% | 7.3%–14.1% |
| XGBoost | Mother's qualification | 9.5% | 2.0% | 6.2%–12.1% |
| XGBoost | Scholarship holder | 9.0% | 2.1% | 5.8%–12.3% |
| XGBoost | Debtor | 5.1% | 0.9% | 3.9%–5.8% |

## RQ4 — Bootstrap share intervals (seed 42 fit, top five per model)

| Model | Feature | Mean |SHAP| share | 95% bootstrap interval |
|---|---|---:|---|
| Logistic Regression | Curricular units 1st sem (approved) | 31.6% | [30.5%, 32.7%] |
| Logistic Regression | Curricular units 1st sem (enrolled) | 9.3% | [8.6%, 10.0%] |
| Logistic Regression | Tuition fees up to date | 6.6% | [6.1%, 7.3%] |
| Logistic Regression | Course | 5.6% | [5.3%, 6.0%] |
| Logistic Regression | Curricular units 1st sem (credited) | 4.8% | [4.5%, 5.2%] |
| Random Forest | Curricular units 1st sem (approved) | 24.4% | [23.8%, 25.0%] |
| Random Forest | Curricular units 1st sem (grade) | 14.1% | [13.6%, 14.7%] |
| Random Forest | Tuition fees up to date | 9.7% | [9.1%, 10.6%] |
| Random Forest | Scholarship holder | 6.6% | [6.3%, 6.8%] |
| Random Forest | Age at enrollment | 5.3% | [5.1%, 5.4%] |
| XGBoost | Curricular units 1st sem (approved) | 19.0% | [18.4%, 19.7%] |
| XGBoost | Course | 11.6% | [11.2%, 12.0%] |
| XGBoost | Scholarship holder | 9.9% | [9.7%, 10.1%] |
| XGBoost | Application mode | 6.4% | [6.3%, 6.5%] |
| XGBoost | Debtor | 6.1% | [6.0%, 6.2%] |

## RQ5 — Local case explanations (outcome-free selection)

Cases are selected from predicted probabilities only: highest risk, closest to the
0.5 decision threshold, and lowest risk. Observed outcomes were attached *after*
selection and are shown for disclosure; they did not choose the rows. Positive
contributions push the selected model's dropout score upward; negative contributions
push it downward. Contributions are in the model's own SHAP units, not probabilities.

### Logistic Regression — Highest predicted dropout risk (test row 582, p=1.000, observed y=1)

- Selection: predicted_score_only; predicted p=1.000; observed y=1

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | +5.6858 |
| 2 | Tuition fees up to date | +2.2713 |
| 3 | Course | +1.3207 |
| 4 | Mother's occupation | +1.0905 |
| 5 | Father's occupation | -1.0316 |
| 6 | Curricular units 1st sem (grade) | +0.9889 |

### Logistic Regression — Prediction closest to the 0.5 threshold (test row 56, p=0.500, observed y=1)

- Selection: predicted_score_only; predicted p=0.500; observed y=1

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | +2.3801 |
| 2 | Curricular units 1st sem (enrolled) | -0.7366 |
| 3 | Curricular units 1st sem (without evaluations) | -0.4572 |
| 4 | Gender | +0.3568 |
| 5 | Father's occupation | +0.3525 |
| 6 | Unemployment rate | -0.3046 |

### Logistic Regression — Lowest predicted dropout risk (test row 595, p=0.001, observed y=0)

- Selection: predicted_score_only; predicted p=0.001; observed y=0

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | -7.5371 |
| 2 | Curricular units 1st sem (enrolled) | +2.9462 |
| 3 | Course | -1.5388 |
| 4 | Curricular units 1st sem (credited) | +1.3448 |
| 5 | Scholarship holder | -0.4952 |
| 6 | Curricular units 1st sem (evaluations) | +0.3896 |

![Local SHAP drivers](figures/rq4_shap_local.png)

## Reading — what is actionable, and what is not

- SHAP can support advisor triage by explaining why the selected model scored a
  student higher or lower and by surfacing records that warrant human review.
- The most useful near-term actions are verification prompts: confirm enrolment,
  approved units, grades, and data quality before any outreach decision.
- A low score is not evidence that a student needs no support; the local cases
  include a borderline and a lowest-risk record precisely to make that visible.
- Do not read a driver as an intervention effect. For example, associated first-
  semester outcomes identify risk patterns; they do not prove that changing one
  recorded value would prevent dropout.
- Sensitive or proxy attributes require fairness review before any operational use;
  explanations must not justify differential treatment.

## Limitations

- SHAP explains the fitted model output, not the causal dropout process.
  Correlated first-semester variables can share or shift credit across models.
- Raw importance magnitudes are not comparable across model families (log-odds vs
  probability vs margin). Only within-model rankings and normalized shares should
  be compared across models; the shares say nothing about causal importance.
- The XGBoost SHAP values are additive to the tree margin once the base score is
  added (verified on the transformed matrix); this is not a probability
  decomposition. Random Forest SHAP is additive to predicted probability.
- Row-bootstrap intervals hold the fitted model fixed. CV-fold stability refits
  within the locked training split only. Neither is stability across cohorts,
  institutions, or future terms; RQ2 transfer was only modest.
- Local cases are illustrative anecdotes selected by score extremes, not a
  representative sample, and observed outcomes are disclosed post hoc.
- No subgroup fairness audit is performed in this script; see
  `phase4_fairness.md` and `p2_fairness_explainability.md` for the train-OOF screen.
- This is a research prototype analysis, not an operational decision system.
