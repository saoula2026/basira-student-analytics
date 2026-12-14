# V2 Stage D — Scholarship Holder disparity diagnosis (train OOF)

- Date: 2026-12-14
- Data: locked UCI training split only (hash-verified); test split untouched.
- Primary model: `logistic_regression` (RQ3-selected); OOF scores from Stage C persisted table.
- SHAP units: log-odds for Logistic Regression; shares are within-model only. Attribution is never causal evidence.

## Observed facts

- Holder dropout recall (OOF): 0.454 vs non-holder 0.848 (gap -0.395).
- Among true dropouts, median OOF score is 0.376 for holders vs 0.972 for non-holders; share scoring ≥0.5 is 0.454 vs 0.848.
- Prevalence differs (holders 0.136 vs non-holders 0.488), so thresholded recall gaps partly reflect base-rate differences — but ranking metrics below are prevalence-independent.
- Dropping `Scholarship holder` changes overall macro-F1 0.878 → 0.872 and the recall gap -0.395 → -0.326.
- Dropping the financial block changes macro-F1 → 0.851 and the gap → -0.320.

## Statistical evidence

- Within-group ROC-AUC (logistic_regression): holders 0.830 vs non-holders 0.937; PR-AUC 0.646 vs 0.947 (prevalences above).
- Within-group calibration: holder ECE 0.023 / MCE 0.315 vs non-holder ECE 0.021 / MCE 0.069; Brier 0.075 vs 0.092.
- Conditional SHAP shares (CV-fold explanations) and ablation tables are committed with this report; see `v2_fairness_*` tables. Shares are compared only within this model.
- Outlier-detector flag rates by scholarship × outcome and OOF recall on flagged vs unflagged rows are in the committed profile tables (descriptive profiling only; detectors were fitted on the same train rows they profile).

## Plausible explanations (hypotheses, not findings)

- If holder ROC-AUC is materially lower, part of the gap is ranking loss: the same features separate holders' outcomes less cleanly, at any threshold.
- If distributions show holder dropouts concentrated below 0.5 with similar rank order, calibration/threshold placement contributes additionally — testable in Stage E via cross-fitted calibration, without touching subgroup thresholds.
- Financial-block ablation movement (if any) would show the *model's* reliance on that block differs by group; it would not show the block *causes* dropout.

Stage D interpretation addendum (from the committed tables above):

- **Ranking loss is real and model-general.** Holder ROC-AUC is 0.830 (LR) / 0.794 (RF) /
  0.831 (XGBoost) vs 0.936–0.939 for non-holders. No threshold or calibrator can recover
  ranking information the scores do not contain; Stage E therefore tests whether weighting/
  tuning changes *ranking within holders*, not only the 0.5 operating point.
- **Distribution shift compounds it.** True holder dropouts have median OOF score 0.376
  (45% ≥ 0.5) vs 0.972 (85% ≥ 0.5) for non-holders, while holder ECE is low (0.023) but the
  worst reliability bin is far off (MCE 0.315 vs 0.069). Calibration help, if any, is a
  tail phenomenon — cross-fitted Platt in Stage E measures exactly that, overall and by group.
- **The scholarship feature itself carries part of the operating-point gap.** Dropping it
  narrows the recall gap (−0.395 → −0.326) and raises holder recall (0.454 → 0.509) at a
  small overall cost (macro-F1 0.878 → 0.872; holder precision 0.790 → 0.625). Dropping the
  whole financial block costs more overall (0.851) for a similar gap. This is evidence about
  *model reliance*, not about scholarships causing dropout, and it motivates testing
  class-weighting/tuning rather than feature deletion (deleting a group-defining feature to
  chase parity is a policy decision this project does not take unilaterally).
- **Conditional SHAP is dominated by the same curricular features in every subset**
  (approved units ≈ 29–33% share; enrolled next), with `Scholarship holder` itself at
  ≈7–8% in holder rows. Attribution patterns are broadly similar across groups — consistent
  with a ranking/calibration story rather than a wholly different feature logic per group.
- **Outlier flags never touch holder dropouts** (0/108 flagged by either detector, vs
  3.6–5.5% of non-holder dropouts). Any removal policy would therefore act asymmetrically
  by group; Stage D does not recommend removal (cf. RQ1's null result).

## Unsupported hypotheses

- "The scholarship itself causes missed dropouts" — no causal identification exists here.
- "A per-group threshold would fix fairness" — threshold curves are diagnostics; deploying group thresholds needs a separate approved policy framework (D-018/D-025).
- Any single-feature SHAP story — correlated curricular variables share/shift credit.

## Remaining uncertainties

- Holder positives in train are few (≈110), so subgroup CIs are wide; fold-level conditional SHAP subsets are smaller still.
- Findings are specific to this cohort/institution and the fitted LR pipeline; transfer to OULAD is Stage F's question, not assumed here.
- In-sample detector profiling can overstate flag separability; profile is not removal evidence (cf. RQ1).

## Stage D → E decision gate

**Verdict: PROCEED to Stage E as planned.** The diagnosis separates ranking, calibration/distribution, and feature-block components with leak-free OOF evidence; each Stage E intervention (cross-fitted calibration, class weighting, equal-budget tuning, encoding variants) maps to one component and is evaluated on held-out folds. No leakage risk, destructive change, or unresolved dependency blocks continuation. Subgroup thresholds remain diagnostic only.

![Score distributions](figures/v2_fairness_score_distributions.png)

![Conditional SHAP](figures/v2_fairness_conditional_shap.png)
