# V2 Stage E — Equal-budget interventions and model comparison (train nested OOF)

- Date: 2026-12-14
- Evaluation: outer 5-fold cross-fitting inside the locked training split; inner tuning/calibration fitted without the scored fold. Test split untouched.
- Equal budget = 6 pre-registered candidates per model in inner 3-fold tuning; time/latency/size are measured outcomes (see costs table).
- Threshold 0.5 shared; subgroup thresholds are diagnostic only (not tuned, not proposed).

| Strategy | Macro-F1 | PR-AUC | Brier | Holder recall | Non-holder recall | Gap | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline_logistic_regression | 0.878 | 0.927 | 0.087 | 0.454 | 0.848 | -0.395 | 0.021 |
| weighted_logistic_regression | 0.874 | 0.926 | 0.091 | 0.481 | 0.880 | -0.399 | 0.042 |
| tuned_logistic_regression | 0.877 | 0.925 | 0.090 | 0.463 | 0.858 | -0.395 | 0.032 |
| calibrated_logistic_regression | 0.878 | 0.926 | 0.088 | 0.435 | 0.848 | -0.413 | 0.025 |
| baseline_random_forest | 0.870 | 0.922 | 0.098 | 0.407 | 0.816 | -0.409 | 0.071 |
| weighted_random_forest | 0.873 | 0.920 | 0.100 | 0.472 | 0.846 | -0.374 | 0.083 |
| tuned_random_forest | 0.869 | 0.922 | 0.098 | 0.398 | 0.814 | -0.416 | 0.072 |
| calibrated_random_forest | 0.869 | 0.922 | 0.092 | 0.417 | 0.838 | -0.421 | 0.025 |
| baseline_xgboost | 0.876 | 0.928 | 0.087 | 0.426 | 0.843 | -0.417 | 0.019 |
| weighted_xgboost | 0.878 | 0.929 | 0.089 | 0.463 | 0.870 | -0.407 | 0.030 |
| tuned_xgboost | 0.877 | 0.929 | 0.086 | 0.444 | 0.843 | -0.398 | 0.018 |
| calibrated_xgboost | 0.878 | 0.929 | 0.086 | 0.444 | 0.848 | -0.404 | 0.015 |
| tuned_legacy_logistic_regression | 0.877 | 0.926 | 0.088 | 0.463 | 0.854 | -0.391 | 0.026 |

## Paired differences vs same-model baseline (bootstrap, same rows)

| Strategy vs baseline | Metric | Diff | 95% CI | P(diff>0) |
|---|---|---:|---|---:|
| weighted_logistic_regression | macro_f1 | -0.004 | [-0.011, +0.002] | 0.12 |
| weighted_logistic_regression | pr_auc | -0.001 | [-0.001, -0.000] | 0.01 |
| weighted_logistic_regression | brier_score | +0.004 | [+0.002, +0.005] | 1.00 |
| tuned_logistic_regression | macro_f1 | -0.001 | [-0.006, +0.003] | 0.29 |
| tuned_logistic_regression | pr_auc | -0.002 | [-0.004, +0.000] | 0.06 |
| tuned_logistic_regression | brier_score | +0.003 | [+0.001, +0.004] | 1.00 |
| calibrated_logistic_regression | macro_f1 | +0.000 | [-0.004, +0.005] | 0.54 |
| calibrated_logistic_regression | pr_auc | -0.001 | [-0.002, +0.001] | 0.25 |
| calibrated_logistic_regression | brier_score | +0.001 | [-0.000, +0.002] | 0.89 |
| weighted_random_forest | macro_f1 | +0.003 | [-0.004, +0.009] | 0.80 |
| weighted_random_forest | pr_auc | -0.002 | [-0.004, -0.000] | 0.02 |
| weighted_random_forest | brier_score | +0.002 | [+0.001, +0.004] | 1.00 |
| tuned_random_forest | macro_f1 | -0.001 | [-0.004, +0.002] | 0.34 |
| tuned_random_forest | pr_auc | +0.000 | [-0.001, +0.001] | 0.51 |
| tuned_random_forest | brier_score | +0.000 | [-0.000, +0.001] | 0.91 |
| calibrated_random_forest | macro_f1 | -0.001 | [-0.007, +0.004] | 0.36 |
| calibrated_random_forest | pr_auc | +0.000 | [-0.001, +0.001] | 0.52 |
| calibrated_random_forest | brier_score | -0.006 | [-0.008, -0.004] | 0.00 |
| weighted_xgboost | macro_f1 | +0.002 | [-0.004, +0.009] | 0.78 |
| weighted_xgboost | pr_auc | +0.001 | [-0.001, +0.002] | 0.84 |
| weighted_xgboost | brier_score | +0.002 | [+0.000, +0.003] | 0.99 |
| tuned_xgboost | macro_f1 | +0.002 | [-0.003, +0.007] | 0.73 |
| tuned_xgboost | pr_auc | +0.001 | [-0.001, +0.003] | 0.83 |
| tuned_xgboost | brier_score | -0.001 | [-0.002, +0.000] | 0.07 |
| calibrated_xgboost | macro_f1 | +0.003 | [-0.003, +0.008] | 0.83 |
| calibrated_xgboost | pr_auc | +0.001 | [-0.001, +0.003] | 0.84 |
| calibrated_xgboost | brier_score | -0.001 | [-0.002, +0.000] | 0.07 |
| tuned_legacy_logistic_regression | macro_f1 | -0.001 | [-0.005, +0.003] | 0.30 |
| tuned_legacy_logistic_regression | pr_auc | -0.001 | [-0.003, +0.001] | 0.20 |
| tuned_legacy_logistic_regression | brier_score | +0.001 | [+0.000, +0.002] | 0.98 |

## Costs (measured on this machine; full-train refit)

| Strategy | Fits | Fit s (total) | Full fit s | Bytes | Median ms/row |
|---|---:|---:|---:|---:|---:|
| baseline_logistic_regression | 5 | 0.4 | 0.10 | 8,852 | 0.022 |
| weighted_logistic_regression | 5 | 0.4 | 0.10 | 8,862 | 0.024 |
| tuned_logistic_regression | 95 | 8.8 | 0.10 | 8,852 | 0.024 |
| calibrated_logistic_regression | 120 | 9.3 | 0.10 | 8,852 | 0.024 |
| baseline_random_forest | 5 | 4.3 | 0.95 | 37,789,178 | 0.307 |
| weighted_random_forest | 5 | 4.5 | 0.99 | 38,920,805 | 0.310 |
| tuned_random_forest | 95 | 107.4 | 1.56 | 62,875,250 | 0.486 |
| calibrated_random_forest | 120 | 107.8 | 1.55 | 62,875,250 | 0.478 |
| baseline_xgboost | 5 | 1.8 | 0.40 | 461,411 | 0.021 |
| weighted_xgboost | 5 | 2.0 | 0.35 | 457,749 | 0.021 |
| tuned_xgboost | 95 | 35.1 | 0.33 | 354,550 | 0.021 |
| calibrated_xgboost | 120 | 34.7 | 0.31 | 354,550 | 0.020 |
| tuned_legacy_logistic_regression | 95 | 9.5 | 0.11 | 9,013 | 0.024 |

## Verdict (Stage E)

**No intervention earns adoption over the V1 reference (baseline Logistic
Regression, refined encoding).** Every strategy's paired macro-F1 difference vs
its same-model baseline has a 95% CI crossing zero (largest point gain:
weighted Random Forest +0.0029, CI [−0.0039, +0.0094]; calibrated XGBoost is
next at +0.0028). Specifically:

- **Class weighting does not help.** Weighted LR loses macro-F1 (−0.0040) and
  significantly worsens Brier (+0.0036, CI excludes 0); weighted RF/XGBoost
  gains are CI-crossing on macro-F1 and also worsen Brier. Holder recall rises
  slightly (e.g. LR 0.454 → 0.481) but the gap does not close (−0.399).
- **Tuning (6 candidates/model, inner-CV) does not help.** Inner selection
  picks the factory default for LR (C=1.0) and near-defaults elsewhere; tuned
  macro-F1 diffs are −0.0012 (LR), −0.0005 (RF), +0.0018 (XGBoost), all
  CI-crossing, at 19× the fits (95 vs 5).
- **Cross-fitted Platt calibration helps only Random Forest probabilities.**
  Calibrated RF Brier improves −0.0061 (CI [−0.0077, −0.0044]) and ECE
  0.071 → 0.025 — the one CI-excluding-zero gain in the study — but macro-F1
  is unchanged (−0.0009, CI-crossing), the holder gap slightly widens
  (−0.421), and RF costs 37.9 MB serialized / 0.31 ms/row vs LR's 8.9 KB /
  0.022 ms/row. Under the RQ3 cost rule this does not justify switching the
  selected model. Calibrated LR/XGBoost Brier diffs are CI-crossing (≈0).
- **Encoding:** tuned legacy LR vs refined baseline diff −0.0014 (CI
  [−0.0055, +0.0030]) — no evidence against the refined default (consistent
  with Part 5).
- **Subgroup gap persists under every strategy** (holder−non-holder recall
  −0.37…−0.42, CIs ≈ [−0.51, −0.27]); no intervention credibly narrows it.
  This corroborates Stage D: the gap is substantially a within-holder ranking
  limitation (holder ROC-AUC ≈ 0.83 for every strategy), not a calibration or
  weighting artefact these interventions can fix.

**Decision:** retain baseline Logistic Regression (refined encoding, threshold
0.5 as demo policy) as the V2 reference model. Record calibration (except the
RF-probability note above), weighting, and tuning as tested-and-not-adopted.
The added complexity does not produce meaningful value on this data — a
substantive negative result, reported as-is.

## Reading

- A strategy is credited only when its paired CI on held-out folds supports the gain and the added fits/latency/size are justified under the RQ3 cost rule.
- Calibration claims use Brier/log-loss/ECE on held-out folds (cross-fitted Platt), overall and within groups (Stage D holder MCE was the tail risk).
- Subgroup behaviour is judged on the recall gap + holder ranking, not only overall macro-F1. Negative or inconclusive rows are results, not failures.
- The legacy-encoding tuned LR row re-checks Part 5 under the V2 protocol; refined remains default unless this says otherwise with CI support.

## Limitations

- Nested OOF on 2,904 rows: CIs are wide, especially holder subgroup intervals.
- Latency/size are single-machine measurements, not deployment guarantees.
- No test-split (726-row) numbers are reported: that set is potentially compromised/uncertain (D-025) and untouched by V2.
