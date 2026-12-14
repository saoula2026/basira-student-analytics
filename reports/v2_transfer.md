# V2 Stage F — OULAD external transfer formalization

- Date: 2026-12-14
- Protocol: cross-dataset evaluation only (D-004/D-016); **no merge**. Cutoff = 50% of module-presentation length; primary target excludes `Fail`.
- UCI side: locked training split only (726-row set never scored).
- OULAD side: student-disjoint group split (seed 42).

## Sample selection (reproducible)

- studentInfo rows: 32,593 (28,785 students); primary-target rows kept: 25,541; train/test: 20,412 / 5,129.
- Target counts in source: `{'Pass': 12361, 'Withdrawn': 10156, 'Fail': 7052, 'Distinction': 3024}`. SHA-256 checksums per source file are recorded in the run `results.json`.

## Transfer results (5 harmonized features, LR)

| Direction | Macro-F1 | PR-AUC | ROC-AUC | Recall |
|---|---:|---:|---:|---:|
| uci_train_to_oulad_test (zero-shot) | 0.802 | 0.810 | 0.767 | 0.618 |
| oulad_train_to_oulad_test (within) | 0.815 | 0.877 | 0.869 | 0.654 |
| oulad_train_to_uci_train (reverse, UCI train rows) | 0.768 | 0.833 | 0.860 | 0.577 |

Zero-shot UCI→OULAD macro-F1 0.802 (95% CI [0.791, 0.813]) vs within-OULAD 0.815: a transfer drop, as in RQ2, now with calibration detail.
Transfer calibration (zero-shot, OULAD test): Brier 0.147, ECE 0.108, MCE 0.318.
Diagnostic recalibration (Platt fitted on **OULAD-train** scores, applied to the student-disjoint OULAD test — adaptation, not zero-shot): Brier 0.144, ECE 0.105, but **MCE worsened from 0.318 (zero-shot) to 0.340**. Any gain uses target-train labels and must be described as such; this remains a target-adapted diagnostic, distinct from the zero-shot result above.

Interpretation addendum (from the committed tables):

- **Ranking transfers better than probabilities.** Zero-shot macro-F1 (0.802) is close to
  within-OULAD (0.815), but ROC-AUC drops more (0.767 vs 0.869) and calibration is poor
  (ECE 0.108, MCE 0.318). Thresholded decisions at 0.5 therefore transfer worse than the
  ranking suggests; probabilities from the UCI model must not be read as OULAD-calibrated.
- **Diagnostic recalibration barely helps overall** (Brier 0.147 → 0.144, ECE 0.108 → 0.105
  on the student-disjoint test, but **MCE worsens 0.318 → 0.340**). A monotone Platt map fitted on OULAD-train scores cannot repair
  a shift that is not a simple monotone miscalibration — an honest negative for cheap
  target adaptation with this feature set.
- **Reverse direction** (OULAD-train → UCI locked-train rows, external to that model):
  macro-F1 0.768, ROC-AUC 0.860 — asymmetric transfer, consistent with different
  populations/feature meanings rather than a single \"dataset difficulty\" effect.
- **Shift concentrates where confidence is lowest:** `study_load` SMD +0.52 and
  `support_need` prevalence 1.1% (UCI) vs 9.4% (OULAD), SMD +0.38. The two low-confidence
  mappings are also the two most shifted — transfer error and mapping doubt coincide.
- **Subgroup transfer is broadly uniform among adequately-sized slices** (disability/gender/
  age<=55 ROC-AUC 0.75–0.78), except the 55<= age slice (n=31, ROC-AUC 0.57) which is too
  small to interpret. No subgroup parity claim is made.

## Mapping confidence (per harmonized feature)

| Feature | Confidence | Limitation |
|---|---|---|
| age | medium | Band midpoints are invented constants; within-band age distributions differ between datasets, so equal mapped values need not mean equal ages. |
| early_score | medium | UCI grade is an end-of-semester course grade; OULAD early_score averages whatever assessments fell pre-cutoff. Assessment mix and weighting differ. |
| early_pass_rate | medium | Denominators differ (enrolled units vs submitted assessments) and the pass thresholds (UCI approved units vs OULAD score ≥40) are not equivalent. |
| study_load | low | Credit systems are incomparable; the divisors encode an assumed 12-credits-per-semester vs 120-per-year scaling that neither dataset validates. |
| support_need | low | Different constructs (special educational needs vs registered disability) with different prevalences; treat as a rough support proxy, not the same variable. |

## Limitations

- Five harmonized features only; the full OULAD VLE clickstream (`studentVle.csv`) is absent from the Zenodo source used (D-016).
- `study_load` and `support_need` mappings are low-confidence constructs; transfer performance partly measures mapping adequacy, not only model transfer.
- Subgroup transfer rows are suppressed where target-test slices are small; absence of a subgroup metric is not evidence of subgroup parity.
- Reverse-direction scores use UCI locked-train rows (external to the OULAD-trained model) — deliberately avoiding the potentially compromised 726-row set (D-025).
