# RQ4/RQ5 — SHAP importance, stability, and local insights

- Date: 2026-12-13
- Prediction point: end of 1st semester
- Data: UCI #697, 3,630 rows, 30 features, seed 42
- Phase 2 run: phase2_baselines_v1 (config hash `875927526b60`)
- Protocol: refit on the locked training split for seeds [42, 43, 44]; SHAP computed on locked test features for explanation only.
  Local cases use the RQ3-selected logistic_regression model and the disclosed criteria in the text.

## RQ4 — Global importance (seed 42, top 10 per model)

### Logistic Regression

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | 2.6963 |
| 2 | Curricular units 1st sem (enrolled) | 0.7930 |
| 3 | Tuition fees up to date | 0.5818 |
| 4 | Course | 0.4835 |
| 5 | Curricular units 1st sem (credited) | 0.4109 |
| 6 | Curricular units 1st sem (grade) | 0.3290 |
| 7 | Scholarship holder | 0.3258 |
| 8 | Unemployment rate | 0.2859 |
| 9 | Curricular units 1st sem (evaluations) | 0.2844 |
| 10 | Displaced | 0.2652 |

### Random Forest

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | 0.1307 |
| 2 | Tuition fees up to date | 0.0678 |
| 3 | Curricular units 1st sem (grade) | 0.0632 |
| 4 | Scholarship holder | 0.0451 |
| 5 | Gender | 0.0321 |
| 6 | Debtor | 0.0251 |
| 7 | Age at enrollment | 0.0248 |
| 8 | Course | 0.0198 |
| 9 | Application mode | 0.0187 |
| 10 | Curricular units 1st sem (evaluations) | 0.0173 |

### XGBoost

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | Tuition fees up to date | 1.6971 |
| 2 | Curricular units 1st sem (approved) | 1.2369 |
| 3 | Application mode | 0.5567 |
| 4 | Course | 0.5495 |
| 5 | Curricular units 1st sem (evaluations) | 0.3030 |
| 6 | Curricular units 1st sem (enrolled) | 0.2904 |
| 7 | Mother's occupation | 0.2545 |
| 8 | Previous qualification (grade) | 0.2362 |
| 9 | Curricular units 1st sem (grade) | 0.2235 |
| 10 | Father's occupation | 0.2132 |

![Global SHAP importance](figures/rq4_shap_global.png)

## RQ4 — Ranking stability across refit seeds

| Model | Mean pairwise Spearman | Minimum pair | Pairs |
|---|---|---:|---:|
| Logistic Regression | 1.000 | 1.000 | 3 |
| Random Forest | 0.993 | 0.991 | 3 |
| XGBoost | 1.000 | 1.000 | 3 |

Cross-model agreement at seed 42 (mean pairwise Spearman across model rankings): 0.754. Logistic Regression rankings are expected to be identical across seeds because the deterministic lbfgs solver and fixed background do not vary.

## RQ5 — Local case explanations

Positive contributions push the selected model's dropout score upward; negative contributions push it downward. Cases were selected from the locked test split by fixed criteria: highest-probability true positive, lowest-probability false negative, and lowest-probability true negative for the local model.

### Logistic Regression — True positive — high-risk dropout correctly flagged (test row 582, p=1.000, y=1)

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | +5.7231 |
| 2 | Tuition fees up to date | +2.3467 |
| 3 | Course | +1.3065 |
| 4 | Mother's occupation | +1.0903 |
| 5 | Father's occupation | -1.0598 |
| 6 | Curricular units 1st sem (grade) | +0.9970 |

### Logistic Regression — False negative — dropout missed by the model (test row 540, p=0.007, y=1)

| Rank | Feature | Signed SHAP contribution |
|---:|---|---:|
| 1 | Curricular units 1st sem (approved) | -0.9317 |
| 2 | Course | -0.8046 |
| 3 | Scholarship holder | -0.5019 |
| 4 | Unemployment rate | +0.4571 |
| 5 | Tuition fees up to date | -0.2900 |
| 6 | Displaced | -0.2830 |

### Logistic Regression — True negative — graduate correctly low risk (test row 595, p=0.001, y=0)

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
- A false-negative case is a warning against automation bias: a low model score is
  not evidence that a student needs no support.
- Do not read a driver as an intervention effect. For example, associated first-
  semester outcomes identify risk patterns; they do not prove that changing one
  recorded value would prevent dropout.
- Sensitive or proxy attributes require fairness review before any operational use;
  explanations must not justify differential treatment.

## Limitations

- SHAP explains the fitted model output, not the causal dropout process.
  Correlated first-semester variables can share or shift credit across models.
- Importance magnitudes are not directly comparable across model families because
  Logistic Regression explains log-odds while tree explainers use their native outputs.
- Stability here means refit-seed stability on one locked split. It is not stability
  across cohorts, institutions, or future terms; RQ2 transfer was only modest.
- Local cases are illustrative anecdotes selected by extremes, not a representative sample.
- No subgroup fairness audit is performed in this script. Deployment would require one,
  plus calibration, monitoring, human review, and appeal routes.
- This is a research prototype analysis, not an operational decision system.
