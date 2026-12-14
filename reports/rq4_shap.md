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
| 1 | Curricular units 1st sem (approved) | 2.6963 | 31.1% |
| 2 | Curricular units 1st sem (enrolled) | 0.7930 | 9.1% |
| 3 | Tuition fees up to date | 0.5818 | 6.7% |
| 4 | Course | 0.4835 | 5.6% |
| 5 | Curricular units 1st sem (credited) | 0.4109 | 4.7% |
| 6 | Curricular units 1st sem (grade) | 0.3290 | 3.8% |
| 7 | Scholarship holder | 0.3258 | 3.8% |
| 8 | Unemployment rate | 0.2859 | 3.3% |
| 9 | Curricular units 1st sem (evaluations) | 0.2844 | 3.3% |
| 10 | Displaced | 0.2652 | 3.1% |

### Random Forest — SHAP units: `probability`

| Rank | Feature | Mean absolute SHAP | Share of total |
|---:|---|---:|---:|
| 1 | Curricular units 1st sem (approved) | 0.1307 | 24.7% |
| 2 | Tuition fees up to date | 0.0678 | 12.8% |
| 3 | Curricular units 1st sem (grade) | 0.0632 | 11.9% |
| 4 | Scholarship holder | 0.0451 | 8.5% |
| 5 | Gender | 0.0321 | 6.1% |
| 6 | Debtor | 0.0251 | 4.7% |
| 7 | Age at enrollment | 0.0248 | 4.7% |
| 8 | Course | 0.0198 | 3.7% |
| 9 | Application mode | 0.0187 | 3.5% |
| 10 | Curricular units 1st sem (evaluations) | 0.0173 | 3.3% |

### XGBoost — SHAP units: `margin`

| Rank | Feature | Mean absolute SHAP | Share of total |
|---:|---|---:|---:|
| 1 | Tuition fees up to date | 1.6971 | 23.9% |
| 2 | Curricular units 1st sem (approved) | 1.2369 | 17.4% |
| 3 | Application mode | 0.5567 | 7.9% |
| 4 | Course | 0.5495 | 7.8% |
| 5 | Curricular units 1st sem (evaluations) | 0.3030 | 4.3% |
| 6 | Curricular units 1st sem (enrolled) | 0.2904 | 4.1% |
| 7 | Mother's occupation | 0.2545 | 3.6% |
| 8 | Previous qualification (grade) | 0.2362 | 3.3% |
| 9 | Curricular units 1st sem (grade) | 0.2235 | 3.2% |
| 10 | Father's occupation | 0.2132 | 3.0% |

![Global SHAP importance](figures/rq4_shap_global.png)

## RQ4 — Ranking stability

### Refit seeds (locked training split)

| Model | Mean pairwise Spearman | Minimum pair | Pairs |
|---|---|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 3 |
| Random Forest | 0.993 | 0.991 | 3 |
| XGBoost | 1.000 | 1.000 | 3 |

Cross-model agreement at seed 42 (mean pairwise Spearman across model rankings): 0.754. Logistic Regression rankings are expected to be identical across seeds because the deterministic lbfgs solver and fixed background do not vary.

### Row bootstrap (fixed fit, resampled explanation rows)

| Model | Bootstrap resamples | Mean Spearman vs full ranking | 95% interval | Worst resample |
|---|---:|---:|---|---:|
| Logistic Regression | 200 | 0.998 | [0.996, 1.000] | 0.995 |
| Random Forest | 200 | 0.998 | [0.996, 1.000] | 0.995 |
| XGBoost | 200 | 0.999 | [0.996, 1.000] | 0.996 |

These intervals describe which explanation rows were sampled; they hold the fitted
model and its SHAP values fixed, so they do not measure refit uncertainty.

### Training-CV folds (refit per fold, explain validation slice)

| Model | Folds | Mean pairwise Spearman | Worst pair | Mean top-10 Jaccard |
|---|---:|---:|---:|---:|
| Logistic Regression | 5 | 0.917 | 0.859 | 0.646 |
| Random Forest | 5 | 0.979 | 0.970 | 1.000 |
| XGBoost | 5 | 0.840 | 0.791 | 0.608 |

Mean share across CV folds (top five per model, same dimensionless scale):

| Model | Feature | Mean share | Fold SD | Fold range |
|---|---|---:|---:|---:|
| Logistic Regression | Curricular units 1st sem (approved) | 29.8% | 2.0% | 27.3%–33.2% |
| Logistic Regression | Curricular units 1st sem (enrolled) | 9.1% | 1.3% | 7.0%–10.4% |
| Logistic Regression | Tuition fees up to date | 6.6% | 0.4% | 6.3%–7.3% |
| Logistic Regression | Course | 5.5% | 0.4% | 4.9%–6.0% |
| Logistic Regression | Curricular units 1st sem (credited) | 4.7% | 0.8% | 3.8%–5.9% |
| Random Forest | Curricular units 1st sem (approved) | 22.4% | 1.5% | 19.7%–24.1% |
| Random Forest | Tuition fees up to date | 12.7% | 0.6% | 11.8%–13.7% |
| Random Forest | Curricular units 1st sem (grade) | 12.2% | 0.9% | 11.3%–13.6% |
| Random Forest | Scholarship holder | 9.1% | 0.5% | 8.5%–9.8% |
| Random Forest | Gender | 5.7% | 0.5% | 4.9%–6.3% |
| XGBoost | Tuition fees up to date | 22.4% | 4.0% | 17.4%–27.5% |
| XGBoost | Curricular units 1st sem (approved) | 16.3% | 2.1% | 14.0%–20.0% |
| XGBoost | Course | 8.8% | 1.8% | 6.1%–10.8% |
| XGBoost | Mother's qualification | 7.0% | 2.9% | 3.8%–11.9% |
| XGBoost | Application mode | 5.0% | 4.6% | 1.4%–13.7% |

## RQ4 — Bootstrap share intervals (seed 42 fit, top five per model)

| Model | Feature | Mean |SHAP| share | 95% bootstrap interval |
|---|---|---:|---|
| Logistic Regression | Curricular units 1st sem (approved) | 31.1% | [30.0%, 32.2%] |
| Logistic Regression | Curricular units 1st sem (enrolled) | 9.1% | [8.5%, 9.8%] |
| Logistic Regression | Tuition fees up to date | 6.7% | [6.2%, 7.3%] |
| Logistic Regression | Course | 5.6% | [5.2%, 5.9%] |
| Logistic Regression | Curricular units 1st sem (credited) | 4.7% | [4.4%, 5.1%] |
| Random Forest | Curricular units 1st sem (approved) | 24.7% | [24.0%, 25.4%] |
| Random Forest | Tuition fees up to date | 12.8% | [12.0%, 13.9%] |
| Random Forest | Curricular units 1st sem (grade) | 11.9% | [11.5%, 12.5%] |
| Random Forest | Scholarship holder | 8.5% | [8.2%, 8.8%] |
| Random Forest | Gender | 6.1% | [5.8%, 6.3%] |
| XGBoost | Tuition fees up to date | 23.9% | [23.5%, 24.3%] |
| XGBoost | Curricular units 1st sem (approved) | 17.4% | [16.9%, 18.2%] |
| XGBoost | Application mode | 7.9% | [7.7%, 7.9%] |
| XGBoost | Course | 7.8% | [7.5%, 8.1%] |
| XGBoost | Curricular units 1st sem (evaluations) | 4.3% | [4.1%, 4.4%] |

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
| 1 | Curricular units 1st sem (approved) | +5.7231 |
| 2 | Tuition fees up to date | +2.3467 |
| 3 | Course | +1.3065 |
| 4 | Mother's occupation | +1.0903 |
| 5 | Father's occupation | -1.0598 |
| 6 | Curricular units 1st sem (grade) | +0.9970 |

### Logistic Regression — Prediction closest to the 0.5 threshold (test row 182, p=0.499, observed y=0)

- Selection: predicted_score_only; predicted p=0.499; observed y=0

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | +1.2866 |
| 2 | Father's occupation | +0.7741 |
| 3 | Curricular units 1st sem (enrolled) | -0.7380 |
| 4 | Unemployment rate | -0.5320 |
| 5 | Gender | +0.3571 |
| 6 | Application mode | +0.3342 |

### Logistic Regression — Lowest predicted dropout risk (test row 595, p=0.001, observed y=0)

- Selection: predicted_score_only; predicted p=0.001; observed y=0

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | -7.5864 |
| 2 | Curricular units 1st sem (enrolled) | +2.9520 |
| 3 | Course | -1.5789 |
| 4 | Curricular units 1st sem (credited) | +1.3528 |
| 5 | Scholarship holder | -0.5019 |
| 6 | Curricular units 1st sem (evaluations) | +0.3932 |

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
