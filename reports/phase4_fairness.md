# Phase 4 — Fairness screening (train out-of-fold)

- Date: 2026-12-14
- Prediction point: end of 1st semester
- Model: RQ3-selected `logistic_regression` pipeline, 5-fold out-of-fold scores on the
  locked training split only (2,904 rows, seed 42).
- Threshold: 0.5; groups with < 30 rows or a
  single observed class are counted but their metrics are suppressed (—).
- Part 4 follow-up: expanded CIs, across-model gap tests, threshold curves, and
  within-group calibration are in
  [`p2_fairness_explainability.md`](p2_fairness_explainability.md).

## Subgroup metrics (train OOF)

| Attribute | Group | n | Prevalence | Accuracy | Macro-F1 | Precision (dropout) | Recall (dropout) |
|---|---|---:|---:|---:|---:|---:|---:|
| overall | all | 2,904 | 0.392 | 0.885 | 0.877 | 0.886 | 0.810 |
| Gender | 0 | 1,943 | 0.304 | 0.892 | 0.866 | 0.877 | 0.749 |
| Gender | 1 | 961 | 0.569 | 0.870 | 0.868 | 0.894 | 0.876 |
| Scholarship holder | 0 | 2,109 | 0.488 | 0.876 | 0.875 | 0.893 | 0.847 |
| Scholarship holder | 1 | 795 | 0.136 | 0.908 | 0.761 | 0.778 | 0.454 |
| Debtor | 0 | 2,575 | 0.344 | 0.885 | 0.869 | 0.876 | 0.776 |
| Debtor | 1 | 329 | 0.760 | 0.881 | 0.834 | 0.914 | 0.932 |
| Age band | 21-30 | 752 | 0.535 | 0.872 | 0.872 | 0.894 | 0.863 |
| Age band | <21 | 1,658 | 0.259 | 0.887 | 0.844 | 0.838 | 0.699 |
| Age band | >30 | 494 | 0.619 | 0.895 | 0.890 | 0.932 | 0.895 |

![Fairness screening](figures/phase4_fairness.png)

## Reading

- **Gender:** recall spread across reported groups is 0.127 and precision spread is 0.017 (train OOF, threshold 0.5).
- **Scholarship holder:** recall spread across reported groups is 0.394 and precision spread is 0.115 (train OOF, threshold 0.5).
- **Debtor:** recall spread across reported groups is 0.156 and precision spread is 0.037 (train OOF, threshold 0.5).
- **Age band:** recall spread across reported groups is 0.196 and precision spread is 0.094 (train OOF, threshold 0.5).

## Limitations

- This is a screening diagnostic on training out-of-fold predictions. It is not a
  fairness certification and it must not be used to tune thresholds per group.
- UCI `Gender` coding (0/1) is reported as stored; no semantic label is assumed.
- Suppressed groups are too small or single-class in train to score responsibly;
  absence of a metric is not evidence of equal treatment.
- Equal overall metrics can still hide unequal error costs. Any advisor-facing use
  needs a dedicated fairness review, human oversight, and an appeal route.
- No causal interpretation attaches to subgroup differences.
