# RQ3 — Simple vs complex models: cost frontier and selection rule

- Date: 2026-12-13
- Prediction point: end of 1st semester
- Data: UCI #697, 3,630 rows, 30 features, seed 42
- Phase 2 run: phase2_baselines_v1 (config hash `875927526b60`)
- Selection rule: cheapest model within 1.0 std of the best repeated-CV macro-F1, cost = final-fit seconds from Phase 2.
- Model size is refitted on the locked training split only; balanced variants use training CV only. Test metrics/costs below are the Phase 2 locked-test values.

## Baseline frontier

| Model | CV macro-F1 | CV PR-AUC | Fit (s) | Size | Test macro-F1 | Test PR-AUC | Cost 1:1 | Cost 3:1 | Cost 5:1 | Cost 10:1 | Eligible | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.879 ± 0.016 | 0.929 ± 0.014 | 0.079 | 235 | 0.891 | 0.945 | 103.306 | 207.989 | 312.672 | 574.380 | yes | yes |
| Random Forest | 0.871 ± 0.016 | 0.922 ± 0.014 | 0.945 | 312,630 | 0.894 | 0.943 | 100.551 | 210.744 | 320.937 | 596.419 | yes | no |
| XGBoost | 0.879 ± 0.015 | 0.929 ± 0.014 | 0.301 | 7,252 | 0.891 | 0.951 | 103.306 | 219.008 | 334.711 | 623.967 | yes | no |

![Cost frontier](figures/rq3_cost_frontier.png)

## Class-weight check (training CV only)

| Model | CV macro-F1 | Δ vs baseline | CV PR-AUC | Δ vs baseline | Fit (s) | Size | Folds |
|---|---|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.877 | -0.002 | 0.929 | -0.001 | 0.096 | 235 | 15 |
| Random Forest (balanced) | 0.870 | -0.001 | 0.922 | -0.001 | 0.949 | 321,546 | 15 |

## Hyperparameter & regularization tuning (training CV only)

| Model | Best params (train CV) | CV macro-F1 | Δ vs baseline | CV PR-AUC | CV Brier | CV Log-loss | Fit (s) | Size | Folds |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (tuned) | `{"C": 0.2, "penalty": "l1"}` | 0.879 | -0.000 | 0.928 | 0.086 | 0.293 | 0.087 | 235 | 15 |
| Random Forest (tuned) | `{"max_depth": null, "min_samples_leaf": 1}` | 0.871 | +0.000 | 0.922 | 0.096 | 0.329 | 0.946 | 312,630 | 15 |
| XGBoost (tuned) | `{"max_depth": 2, "reg_lambda": 1.0}` | 0.881 | +0.002 | 0.930 | 0.086 | 0.293 | 0.128 | 2,050 | 15 |

## Calibration & operating-point reconciliation (Phase 2)

| Model | Test Brier | Test Log-loss | Test ECE | OOF floor thresh | Recall@OOF | Macro-F1@OOF | Cost@0.5 (10:1) | OOF cost thresh (10:1) | Cost@OOF (10:1) |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.079 | 0.267 | 0.040 | 0.050 | 0.986 | 0.582 | 574.4 | 0.110 | 376.0 |
| Random Forest | 0.086 | 0.307 | 0.084 | 0.110 | 0.982 | 0.591 | 596.4 | 0.170 | 417.4 |
| XGBoost | 0.073 | 0.249 | 0.037 | 0.050 | 0.986 | 0.585 | 624.0 | 0.069 | 407.7 |

## Reading

- Selection: selected logistic_regression because it is the cheapest eligible model (fit_seconds=0.079) within 1.0 std of the best cv_macro_f1_mean (0.879).
- Complexity buys no clear CV macro-F1 gain here: the three-model range is 0.008, below the best model's fold std (0.016); all baseline models are within the 1-std eligibility band.
- Misclassification-cost ranking depends on the FN:FP assumption; cheapest per 1,000 at fixed threshold 0.5 is 1:1 Random Forest (100.6); 3:1 Logistic Regression (208.0); 5:1 Logistic Regression (312.7); 10:1 Logistic Regression (574.4).
- **Logistic Regression balanced:** no clear training-CV change (Δ macro-F1 -0.002 vs baseline fold std 0.016); it does not change the fit-time ranking.
- **Random Forest balanced:** no clear training-CV change (Δ macro-F1 -0.001 vs baseline fold std 0.016); it does not change the fit-time ranking.
- **Logistic Regression tuned (`{"C": 0.2, "penalty": "l1"}`):** no clear training-CV change (Δ macro-F1 -0.000 vs baseline fold std 0.016); default complexity remains sufficient.
- **Random Forest tuned (`{"max_depth": null, "min_samples_leaf": 1}`):** no clear training-CV change (Δ macro-F1 +0.000 vs baseline fold std 0.016); default complexity remains sufficient.
- **XGBoost tuned (`{"max_depth": 2, "reg_lambda": 1.0}`):** no clear training-CV change (Δ macro-F1 +0.002 vs baseline fold std 0.015); default complexity remains sufficient.

## Limitations

- Fit seconds are lab-hardware timings for one final fit, not a production latency
  estimate. Model size counts coefficients/tree nodes, not serialized bytes.
- The selection rule is a documented heuristic. It does not prove statistical
  superiority and it does not optimize a monetary cost matrix.
- FN:FP costs are relative units per 1,000 students. Both fixed 0.500 and train-OOF
  operating points (precision-floor and cost-optimal) are reported without tuning
  thresholds on the locked test split.
- Balanced and tuned variants were evaluated on training CV only (locked test split
  untouched). No causal interpretation is attached to model choice.
