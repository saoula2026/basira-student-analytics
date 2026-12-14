# RQ2 — Cross-dataset evaluation (UCI #697 ↔ OULAD)

- Date: 2026-12-14
- Prediction point: end of the first semester (OULAD cutoff = 50% of module length)
- OULAD audit: 32,593 rows, 28,785 students, 22 presentations; target counts {'Pass': 12361, 'Withdrawn': 10156, 'Fail': 7052, 'Distinction': 3024}.
- Protocol: five harmonized features; LogReg with median imputation + scaling fitted on
  the source train split; accuracy metrics on held-out target test rows at threshold 0.5.
  Macro-F1 intervals are 95% percentile bootstraps over target test rows at the fixed
  fitted model; they exclude source-training and cross-dataset uncertainty.
  No dataset merge (D-004); the OULAD primary target excludes `Fail`.

## Transfer matrix

| Scenario | Train | Test | Target mode | n train | n test | Macro-F1 [95% CI] | PR-AUC | ROC-AUC | Positive recall |
|---|---|---|---|---|---|---|---|---|---|---|
| uci_to_uci | UCI | UCI | primary | 2,904 | 726 | 0.824 [0.795, 0.853] | 0.880 | 0.891 | 0.739 |
| oulad_to_oulad | OULAD | OULAD | primary | 20,412 | 5,129 | 0.815 [0.805, 0.826] | 0.877 | 0.869 | 0.654 |
| uci_to_oulad | UCI | OULAD | primary | 2,904 | 5,129 | 0.802 [0.791, 0.813] | 0.810 | 0.767 | 0.618 |
| oulad_to_uci | OULAD | UCI | primary | 20,412 | 726 | 0.770 [0.739, 0.801] | 0.842 | 0.872 | 0.606 |
| oulad_to_oulad_sensitivity | OULAD | OULAD | fail_as_negative | 26,055 | 6,538 | 0.779 [0.767, 0.791] | 0.731 | 0.822 | 0.598 |
| uci_to_oulad_sensitivity | UCI | OULAD | fail_as_negative | 2,904 | 6,538 | 0.765 [0.753, 0.776] | 0.662 | 0.755 | 0.633 |

![Transfer heatmap](figures/rq2_transfer_heatmap.png)

## Distribution shift (UCI train → OULAD test)

| Feature | UCI mean | OULAD mean | Standardized difference | UCI missing | OULAD missing |
|---|---|---|---|---|---|
| age | 24.549 | 29.192 | +0.498 | 0.0% | 0.0% |
| early_score | 53.011 | 59.438 | +0.215 | 0.0% | 0.0% |
| early_pass_rate | 0.707 | 0.751 | +0.113 | 0.0% | 0.0% |
| study_load | 0.529 | 0.677 | +0.519 | 0.0% | 0.0% |
| support_need | 0.011 | 0.094 | +0.380 | 0.0% | 0.0% |

![Distribution shift](figures/rq2_distribution_shift.png)

## Reading

- Within-dataset macro-F1 is 0.824 for UCI and 0.815 for OULAD using the same five features.
- UCI → OULAD transfer changes macro-F1 by -0.022 and PR-AUC by -0.070: a modest drop.
- OULAD → UCI transfer changes macro-F1 by -0.045 and PR-AUC by -0.036: a modest drop.
- Counting OULAD `Fail` as non-dropout changes within-OULAD macro-F1 by -0.036; the ranking of models is not re-tuned for this sensitivity run.
- The 95% bootstrap interval for UCI → OULAD macro-F1 overlaps the within-UCI interval; the OULAD → UCI interval sits just below the within-OULAD interval. Both drops are directionally consistent but small relative to sampling error.
- Context: the Phase 2 30-feature UCI LogReg scored 0.891 macro-F1. The 5-feature harmonized UCI model scores 0.824, so part of the gap is feature loss from harmonization, not transfer alone.

## Limitations

- Harmonization keeps only five features. Age is a band midpoint, and `support_need`
  proxies differ by dataset (UCI educational special needs vs OULAD disability).
- Study load uses fixed scales (UCI first-semester credits / 12; OULAD credits / 120),
  not a fitted normalization; this is a documented approximation.
- OULAD features come from demographics and early assessments only. The Zenodo mirror
  used here does not include the VLE clickstream (`studentVle.csv`), so this is not the
  full published OULAD feature space.
- OULAD students are split by `id_student`, so no student appears in both partitions;
  the split is not stratified and class balance differs slightly.
- No hyperparameter tuning, calibration, or cost-matrix optimization is applied here.
  This is a generalization check, not a model-selection decision.
- PR-AUC is prevalence-sensitive: the `fail_as_negative` run changes the positive
  rate, so macro-F1 is the safer comparison across target modes.
- Differences between contexts (institution, assessment regime, demographics) mean a
  cross-dataset score is not a deployment estimate and supports no causal claim.
