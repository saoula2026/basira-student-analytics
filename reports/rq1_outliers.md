# RQ1 — Outlier removal experiment

- Date: 2026-12-14
- Prediction point: end of 1st semester
- Data: UCI #697, 2,904 training rows (locked test split of 726 rows excluded; 3,630 total binary rows), 30 features, seed 42
- Protocol: 5-fold stratified CV repeated with seeds [42, 43, 44] on the training split only; detectors fitted inside each training fold; validation folds unfiltered.

## Results

| Model | Policy | Removed (train) | Macro-F1 (mean ± std) | PR-AUC (mean ± std) | Folds |
|---|---|---|---|---|---|
| Logistic Regression | No removal | 0.0% | 0.879 ± 0.016 | 0.929 ± 0.014 | 15 |
| Logistic Regression | Isolation Forest | 5.0% | 0.880 ± 0.014 | 0.928 ± 0.014 | 15 |
| Logistic Regression | PCA + DBSCAN | 2.3% | 0.880 ± 0.016 | 0.927 ± 0.015 | 15 |
| Random Forest | No removal | 0.0% | 0.873 ± 0.014 | 0.922 ± 0.013 | 15 |
| Random Forest | Isolation Forest | 5.0% | 0.869 ± 0.015 | 0.921 ± 0.013 | 15 |
| Random Forest | PCA + DBSCAN | 2.3% | 0.870 ± 0.016 | 0.921 ± 0.013 | 15 |
| XGBoost | No removal | 0.0% | 0.879 ± 0.016 | 0.929 ± 0.014 | 15 |
| XGBoost | Isolation Forest | 5.0% | 0.877 ± 0.013 | 0.928 ± 0.014 | 15 |
| XGBoost | PCA + DBSCAN | 2.3% | 0.878 ± 0.013 | 0.928 ± 0.013 | 15 |

![Outlier effect](figures/rq1_outlier_effect.png)

## Reading

- **Logistic Regression:** no removal policy beats the reference beyond fold noise (best alternative: Isolation Forest, Δ macro-F1 +0.000 vs fold std 0.016).
- **Random Forest:** no removal policy beats the reference beyond fold noise (best alternative: PCA + DBSCAN, Δ macro-F1 -0.003 vs fold std 0.014).
- **XGBoost:** no removal policy beats the reference beyond fold noise (best alternative: PCA + DBSCAN, Δ macro-F1 -0.001 vs fold std 0.016).

## Limitations

- Removal is an experiment, not a default. D-003 keeps flagging as the reference
  behavior because outliers may be the at-risk students the system exists to find.
- Fold standard deviation is not a confidence interval and no significance test is
  claimed; overlapping spreads mean small differences are not interpretable.
- Detectors use the 12 numeric features only; categorical structure is ignored.
- The locked test split is not used here. These are training-CV results.
- No causal claim is made about outlier handling or dropout.
