# V2 Stage G — Robustness: omission, unknown categories, noise

- Date: 2026-12-14
- Model level: cross-fitted `logistic_regression` on the locked training split (held-out folds perturbed; scales from training folds).
- Product level: real API `Predictor` on a locked-train median profile (handling behaviour, not accuracy). The two levels are reported separately.

## Model-level degradation (held-out folds, vs clean OOF)

| Scenario | Macro-F1 | Δ Macro-F1 | PR-AUC | Δ PR-AUC | Recall | Brier |
|---|---:|---:|---:|---:|---:|---:|
| noise_5pct | 0.878 | +0.000 | 0.927 | +0.000 | 0.811 | 0.087 |
| noise_10pct | 0.875 | -0.003 | 0.925 | -0.002 | 0.799 | 0.089 |
| noise_20pct | 0.858 | -0.020 | 0.915 | -0.012 | 0.786 | 0.097 |
| unknown_course | 0.870 | -0.008 | 0.917 | -0.010 | 0.814 | 0.095 |
| unknown_marital_status | 0.876 | -0.002 | 0.926 | -0.000 | 0.791 | 0.087 |

## Product-level handling (median profile through the API Predictor)

| Scenario | Status | Probability | Δ vs complete | Imputed |
|---|---|---:|---:|---:|
| complete | scored | 0.200 | +0.000 | 0 |
| omit_optional:Mother's qualification | scored | 0.200 | +0.000 | 1 |
| omit_optional:Father's qualification | scored | 0.200 | +0.000 | 1 |
| omit_optional:Mother's occupation | scored | 0.200 | +0.000 | 1 |
| omit_optional:Father's occupation | scored | 0.200 | +0.000 | 1 |
| omit_optional:Unemployment rate | scored | 0.200 | +0.000 | 1 |
| omit_optional:Inflation rate | scored | 0.200 | +0.000 | 1 |
| omit_optional:GDP | scored | 0.200 | +0.000 | 1 |
| omit_all_optional | scored | 0.200 | +0.000 | 7 |
| null_optional:Mother's qualification | scored | 0.200 | +0.000 | 1 |
| omit_core:Age at enrollment | rejected | — | — | — |
| unknown:Course=9999 | scored | 0.234 | +0.033 | 0 |
| unknown:all_categorical=9999 | scored | 0.000 | -0.200 | 0 |
| post_cutoff_key | rejected | — | — | — |

Interpretation addendum (from the committed tables):

- **Noise tolerance is graceful up to 10%** of training-fold std (Δmacro-F1 −0.003),
  then degrades (−0.020 at 20%). Ranking (PR-AUC) degrades more slowly than the
  0.5-threshold metrics, as expected.
- **Unknown categories cost little when isolated** (Course unknown: Δmacro-F1 −0.008;
  Marital status: −0.002 model-level) — the ignore-unknown encoder degrades to
  "no information from this feature" rather than crashing.
- **Product hazard found:** setting *every* categorical feature to an unseen code is
  scored silently at p ≈ 0 (1.3e-21 on the median profile) — an intercept-only artefact
  of the all-zero one-hot vector, presented to a user as a confident "graduate" score.
  This is precisely what Stage H's `unsupported_features` contract field must surface.
- **Omission shift is 0.000 on this profile by construction**, because the median
  profile's values *are* the train baselines the server imputes. This row therefore
  verifies the imputation mechanics (counts, no rejection), not the information cost of
  omission for atypical profiles — that cost is profile-dependent and is not claimed here.

## Reading

- Model-level rows measure predictive degradation on held-out students; product-level rows measure contract behaviour on one profile. Neither substitutes for the other.
- Omission of optional features is *handled* (train-baseline imputation, reported as imputed) — the probability shift is the information cost of that handling.
- Core omission and post-cutoff keys must be rejected; unknown categories are scored by the ignore-unknown encoder (visibility in the API response is Stage H).
- Noise degradation is a stress curve, not a claim that real input errors are Gaussian at these levels.

## Limitations

- Single median profile for product rows; handling of individual profiles varies.
- Perturbations are synthetic and feature-independent; correlated real-world errors may differ.
- Cross-fitted LR only; RF/XGBoost robustness may differ (not measured here).
