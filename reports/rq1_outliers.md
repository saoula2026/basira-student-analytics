# RQ1 — Outlier removal experiment

- Date: 2026-12-12
- Prediction point: end of 1st semester
- Data: UCI #697, 3,630 rows, 30 features, seed 42
- Protocol: 5-fold stratified CV repeated with seeds [42, 43, 44]; detectors fitted inside each training fold; validation folds unfiltered.

## Results

| Model | Policy | Removed (train) | Macro-F1 (mean ± std) | PR-AUC (mean ± std) | Folds |
|---|---|---|---|---|---|
| Logistic Regression | No removal | 0.0% | 0.881 ± 0.013 | 0.932 ± 0.011 | 15 |
| Logistic Regression | Isolation Forest | 5.0% | 0.882 ± 0.012 | 0.931 ± 0.013 | 15 |
| Logistic Regression | PCA + DBSCAN | 2.2% | 0.882 ± 0.012 | 0.930 ± 0.013 | 15 |
| Random Forest | No removal | 0.0% | 0.876 ± 0.011 | 0.926 ± 0.009 | 15 |
| Random Forest | Isolation Forest | 5.0% | 0.877 ± 0.009 | 0.925 ± 0.010 | 15 |
| Random Forest | PCA + DBSCAN | 2.2% | 0.876 ± 0.009 | 0.926 ± 0.009 | 15 |
| XGBoost | No removal | 0.0% | 0.883 ± 0.009 | 0.933 ± 0.009 | 15 |
| XGBoost | Isolation Forest | 5.0% | 0.882 ± 0.009 | 0.933 ± 0.007 | 15 |
| XGBoost | PCA + DBSCAN | 2.2% | 0.884 ± 0.010 | 0.933 ± 0.009 | 15 |

![Outlier effect](figures/rq1_outlier_effect.png)

## Reading

- **Logistic Regression:** no removal policy beats the reference beyond fold noise (best alternative: PCA + DBSCAN, Δ macro-F1 +0.001 vs fold std 0.013).
- **Random Forest:** no removal policy beats the reference beyond fold noise (best alternative: Isolation Forest, Δ macro-F1 +0.001 vs fold std 0.011).
- **XGBoost:** no removal policy beats the reference beyond fold noise (best alternative: PCA + DBSCAN, Δ macro-F1 +0.000 vs fold std 0.009).

## Limitations

- Removal is an experiment, not a default. D-003 keeps flagging as the reference
  behavior because outliers may be the at-risk students the system exists to find.
- Fold standard deviation is not a confidence interval and no significance test is
  claimed; overlapping spreads mean small differences are not interpretable.
- Detectors use the 12 numeric features only; categorical structure is ignored.
- The locked test split is not used here. These are training-CV results.
- No causal claim is made about outlier handling or dropout.
