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
| Logistic Regression | 0.879 ± 0.016 | 0.929 ± 0.014 | 0.115 | 235 | 0.891 | 0.945 | 103.306 | 207.989 | 312.672 | 574.380 | yes | yes |
| Random Forest | 0.871 ± 0.016 | 0.922 ± 0.014 | 1.001 | 312,630 | 0.894 | 0.943 | 100.551 | 210.744 | 320.937 | 596.419 | yes | no |
| XGBoost | 0.879 ± 0.015 | 0.929 ± 0.014 | 0.569 | 7,252 | 0.891 | 0.951 | 103.306 | 219.008 | 334.711 | 623.967 | yes | no |

![Cost frontier](figures/rq3_cost_frontier.png)

## Class-weight check (training CV only)

| Model | CV macro-F1 | Δ vs baseline | CV PR-AUC | Δ vs baseline | Fit (s) | Size | Folds |
|---|---|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.877 | -0.002 | 0.929 | -0.001 | 0.094 | 235 | 15 |
| Random Forest (balanced) | 0.870 | -0.001 | 0.922 | -0.001 | 0.941 | 321,546 | 15 |

## Reading

- Selection: selected logistic_regression because it is the cheapest eligible model (fit_seconds=0.115) within 1.0 std of the best cv_macro_f1_mean (0.879).
- Complexity buys no clear CV macro-F1 gain here: the three-model range is 0.008, below the best model's fold std (0.016); all baseline models are within the 1-std eligibility band.
- Misclassification-cost ranking depends on the FN:FP assumption; cheapest per 1,000 at fixed threshold 0.5 is 1:1 Random Forest (100.6); 3:1 Logistic Regression (208.0); 5:1 Logistic Regression (312.7); 10:1 Logistic Regression (574.4).
- **Logistic Regression balanced:** no clear training-CV change (Δ macro-F1 -0.002 vs baseline fold std 0.016); it does not change the fit-time ranking.
- **Random Forest balanced:** no clear training-CV change (Δ macro-F1 -0.001 vs baseline fold std 0.016); it does not change the fit-time ranking.

## Limitations

- Fit seconds are lab-hardware timings for one final fit, not a production latency
  estimate. Model size counts coefficients/tree nodes, not serialized bytes.
- The selection rule is a documented heuristic. It does not prove statistical
  superiority and it does not optimize a monetary cost matrix.
- FN:FP costs are relative units per 1,000 students at threshold 0.5. A real
  deployment would need elicited costs, calibration, monitoring, and governance.
- Balanced variants were not evaluated on the locked test split; no test claim is
  made for them. No causal interpretation is attached to model choice.
