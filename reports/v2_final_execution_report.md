# Basira V2 — Final Execution Report

- Date: 2026-12-14
- Branch: `feature/p2-methodology-design` (all V2 commits here; nothing pushed to `main`/`develop`)
- Checkpoint: tag `v2-checkpoint-preimpl-2026-12-14` at `e8cfb38` (pushed and verified before any V2 change)
- Strategy: `reports/v2_execution_strategy.md` (D-025)
- Positioning unchanged: production-oriented research prototype (D-005)

## Executive summary

V2 executed Stages A–H end-to-end under train-only nested/cross-fitted
evaluation (the 726-row set is classified potentially compromised/uncertain
and was never scored by V2). **Headline scientific result: no tested
intervention — class weighting, small pre-registered tuning, cross-fitted
Platt calibration (except RF probability quality), or encoding change —
earns adoption over baseline Logistic Regression under equal budget.**
The scholarship-holder recall gap persists under every strategy and is
substantially a within-holder ranking limitation. These are substantive
negative results, not execution failures: each was produced by leak-free
protocols with uncertainty quantification.

## Stages completed

| Stage | Commit | Deliverables | Outcome |
|---|---|---|---|
| 0 Checkpoint | tag `v2-checkpoint-preimpl-2026-12-14` | branch + tag pushed; remote verified == `e8cfb38` | done |
| A/B Strategy | `d9c46d6` | `v2_execution_strategy.md`, D-025, T-501…T-508 | done |
| C OOF persistence | `6f7e93a` | `v2_oof_predictions.csv` (8,712 rows), cross-fitted Platt/threshold helpers in `fairness.py`, `tests/leakage/test_calibration_isolation.py` | done; reproduces V1 fairness exactly; V1 runner untouched |
| D Diagnosis | `7270775` | `fairness_diagnostics.py`, `v2_fairness_diagnosis.md`, 6 tables, 2 figures | done; **gate: PROCEED** (recorded in D-025 addendum) |
| E Interventions | `0904e7c` | `comparison.py`, `v2_model_comparison.md`, metrics/costs/paired/gap/OOF-by-strategy tables | done; **no intervention adopted** |
| F Transfer | `eb6a9c3` | `transfer_protocol.py`, `v2_transfer.md`, dictionary/mapping/calibration/subgroup/shift tables | done |
| G Robustness | `e639b6c` | `robustness.py`, `v2_robustness.md`, model/product tables | done |
| H Product contract | `86462bb` | additive API fields, dashboard notices EN/AR, gate addendum | done; complete-profile probability bit-identical |
| T-508 Final gate | this commit | this report; memory/tasks sync | done |

Stages not completed: **none.** Phase 5 (roadmap docs/video) was not started
— it remains gated on the pending Phase 4 owner approval, which V2 does not
alter (see addendum in `reports/gate_phase_4.md`).

## Important implementation changes

- `src/basira/evaluation/fairness.py`: appended Stage C helpers only
  (`build_oof_frame`, `cross_fitted_platt_scores`, `cross_fitted_thresholds`);
  sklearn imported lazily so the module stays dev-clone-safe. One import line expanded.
- New modules: `fairness_diagnostics.py` (Stage D), `comparison.py` (Stage E
  Platt/latency/size/summary), `data/transfer_protocol.py` (Stage F
  dictionary + confidence grades), `evaluation/robustness.py` (Stage G).
- New runners (all `cli_common`-based, train-only): `run_v2_oof_persistence.py`,
  `run_v2_fairness_diagnostics.py`, `run_v2_model_comparison.py`,
  `run_v2_transfer.py`, `run_v2_robustness.py`; Makefile targets
  `v2-oof|v2-diagnosis|v2-models|v2-transfer|v2-robustness`.
- `reporting/plots.py`: appended `plot_score_distributions`,
  `plot_conditional_shap` (canonical colors preserved).
- API/dashboard (Stage H, additive only): `PredictResponse.near_threshold`
  (±0.10 band) and `unsupported_features` (unseen categorical codes vs locked
  train); `Predictor.predict_with_contract` (existing `predict_detailed`
  signature preserved); Predict page surfaces near-threshold and
  unsupported-input notices plus a probability-vs-policy note (EN/AR).
- Docs: D-025 + Stage D gate addendum, TASKS T-501…T-508, gate Phase 4
  addendum (V1 body unchanged), `PROJECT_MEMORY.md` updated.

## Experiment configurations

All under `experiments/configs/v2_*.yaml` (seed 42 family; hashes in run
`results.json`): `v2_oof_persistence` (5-fold OOF, 3 models),
`v2_fairness_diagnostics` (LR; 3 ablation variants; 5-fold conditional SHAP),
`v2_model_comparison` (outer 5-fold; inner 3-fold; 6 candidates/model;
1000 paired / 500 gap resamples; latency probe 500 rows ×10),
`v2_transfer` (50% cutoff; group split 80/20 seed 42; 1000 bootstrap),
`v2_robustness` (noise 5/10/20% of train-fold std; product scenarios via Predictor).

## Results and uncertainty (V1 reference = baseline LR, refined, train OOF)

- **Predictive performance:** no strategy's paired macro-F1 CI excludes 0
  (best point: calibrated XGBoost +0.0028 [−0.0025, +0.0083]). Baseline LR
  macro-F1 (nested OOF) 0.878; all 13 strategies within ±0.004.
- **Subgroup behaviour:** holder−non-holder recall gap −0.37…−0.42 under
  every strategy (CIs ≈ [−0.51, −0.27]); holder ROC-AUC ≈ 0.83 vs
  non-holder ≈ 0.94 throughout. Diagnosis: ranking limitation, not fixable
  by calibration/weighting/tuning on this data.
- **Calibration:** one CI-supported gain — calibrated RF Brier −0.0061
  [−0.0077, −0.0044], ECE 0.071→0.025 — with unchanged macro-F1, slightly
  wider gap, and 37.9 MB / 0.31 ms-per-row cost vs LR 8.9 KB / 0.022 ms.
  Not adopted under the RQ3 cost rule. Weighted LR significantly *worsens*
  Brier (+0.0036, CI excludes 0).
- **Costs:** LR 8,852 bytes, full fit 0.10 s; XGBoost 461 KB, 0.40 s;
  RF 37.9 MB, 0.95 s (baseline full-train refits, this machine). Tuned
  strategies cost 95 fits vs 5 with no gain.
- **Generalization (transfer):** zero-shot UCI→OULAD macro-F1 0.802
  [0.791, 0.813] vs within-OULAD 0.815; transfer calibration poor
  (ECE 0.108, MCE 0.318); diagnostic target recalibration gains almost
  nothing (Brier 0.147→0.144). Reverse OULAD→UCI-train macro-F1 0.768.
  Low-confidence mappings (`study_load`, `support_need`) are also the most
  shifted (SMD +0.52 / +0.38).
- **Robustness:** Δmacro-F1 −0.003 at 10% noise, −0.020 at 20%; isolated
  unknown categories ≤ −0.008. Product hazard found and fixed in contract:
  all-categorical-unknown previously scored p≈0 silently; now reported via
  `unsupported_features`.
- **Product reliability:** Stage H contract verified by API tests
  (synthetic) and real-data round-trip (median profile probability
  0.200381399713738, identical to pre-Stage-H; unseen Course surfaced).

## Test results

- `make verify` (lint, format-check, typecheck, structure, docs, secrets,
  repro, config, full test suite): **297 passed, exit 0** at the final gate.
- New tests: `test_calibration_isolation` (8, leakage invariance),
  `test_fairness_diagnostics` (8), `test_v2_comparison` (5),
  `test_transfer_protocol` (4), `test_robustness` (4),
  `test_v2_contract` (5, API) — all written RED-first per TDD.
- Dashboard: `npm run build` clean; `npm audit --omit=dev` 0 vulnerabilities;
  dashboard guard suites pass (EN/AR, RTL, themes untouched).

## V1 integrity verification

`git diff v2-checkpoint-preimpl-2026-12-14..HEAD`: **no** V1 table, figure,
config, or runner modified. Existing-file changes are append-only/additive
(`fairness.py` +121/−1 import line, `plots.py` +49/−0, API additive fields,
dashboard additive notices, docs appends, Makefile new targets). V1
reproduction checks embedded in runners: Stage C asserts LR OOF metrics
equal the committed V1 fairness screen (passed at run time).

## Git references

Checkpoint tag `v2-checkpoint-preimpl-2026-12-14` (`e8cfb38`, annotated,
pushed). Stage commits: `d9c46d6` (A/B), `6f7e93a` (C), `7270775` (D),
`0904e7c` (E), `eb6a9c3` (F), `e639b6c` (G), `86462bb` (H), plus this final
commit. Branch pushed to `origin/feature/p2-methodology-design` (no force,
no `main`/`develop` writes). Merge remains an owner decision (see
`reports/p4_docs_gates_hygiene.md` merge plan).

## Remaining limitations

- The 726-row set remains potentially compromised/uncertain; V2 provides no
  confirmatory test-split evidence by design. A fresh pre-registered
  single-touch protocol would be needed for such a claim.
- Holder subgroup n=795 (108 positives) bounds all subgroup precision;
  gap CIs stay wide. No causal mechanism for the disparity is established.
- Transfer uses 5 harmonized features with two low-confidence mappings;
  OULAD subgroup slices (e.g. age 55+, n=31) are uninterpretable.
- Robustness perturbations are synthetic/feature-independent; product-level
  omission cost on atypical profiles was not measured (median-profile
  artefact documented in Stage G report).
- Backend numeric range rejection still does not exist (frontend warnings
  only); latency/size are single-machine measurements.
- Phase 4 gate approval still pending with the owner; Phase 5 not started.

## Evidence-based recommendations

1. **Keep baseline LR (refined encoding)** as the selected model; record
   weighting/tuning/calibration as tested-not-adopted (RF-calibration note
   retained for any future probability-quality-focused study).
2. **Treat the holder gap as a ranking/data problem**, not a threshold or
   calibration tweak: any follow-up needs new evidence (richer features,
   cohort design, or a formal fairness policy process) — not subgroup
   thresholds by default.
3. **Use Stage C persisted OOF + cross-fitted helpers** for all future
   fairness/calibration work; never fit-and-score on the same rows.
4. **For any external claim**, cite transfer calibration honestly
   (ranking transfers; probabilities do not) and grade mapping confidence.
5. **Decide the Phase 4 gate**, then either start Phase 5 or commission a
   fresh confirmatory protocol before touching the 726 rows again.


---

## Post-review closure addendum (2026-12-14) — Phase 4 APPROVED; documentation corrections M1–M5

An evidence-based review of this report and `reports/v2_*.md` was accepted by
the owner, who **APPROVED Phase 4** on 2026-12-14. This addendum is appended
without rewriting the historical results above. Documentation-only corrections
in the same commit as this addendum:

- **M1 corrected** in `reports/v2_model_comparison.md`: the largest macro-F1
  point gain vs same-model baseline is weighted Random Forest (+0.0029,
  CI [-0.0039, +0.0094]), not calibrated XGBoost (+0.0028). The conclusion is
  unchanged: every paired macro-F1 CI crosses zero, so no intervention was
  adopted. (The "best point" line in Results above is superseded by this note.)
- **M2 corrected** in `reports/v2_transfer.md`: diagnostic recalibration
  ** worsened MCE from 0.318 to 0.340** while Brier/ECE barely moved. The
  zero-shot vs target-adapted distinction is preserved and was already explicit.
- **M3 recorded outstanding (not resolved):** at current HEAD, browser
  visual QA (en/ar × light/dark) and a fresh clean-clone browser pass remain
  outstanding; gate assurance is layered (verify at HEAD + build/guards +
  historical browser evidence at `76cc6f4`). No claim is made that this is resolved.
- **M4 recorded outstanding (not resolved):** some full-data UCI codes are
  absent from locked-train support in 7 categorical fields; if selectable in
  dropdowns they are scored-but-flagged via `unsupported_features`. Accurate
  messaging; mismatch recorded, not fixed here.
- **M5 recorded (definition clarified):** Stage E "equal budget" =
  equal candidate/evaluation effort (6 candidates/model), **not** equal
  wall-clock runtime. Not resolved away — the definition stands as recorded in D-025.

Phase 4 approval is separate from merge/release decisions. **Phase 5 has not
been started** and requires a separate owner instruction. No model behavior,
pipeline, configuration, dataset, or V1 artifact was changed by this cleanup.
