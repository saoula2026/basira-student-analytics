# Basira V2 — Execution Strategy and Research Roadmap

- Date: 2026-12-14
- Status: approved execution plan (owner instruction, 2026-12-14)
- Pre-implementation checkpoint: tag `v2-checkpoint-preimpl-2026-12-14` at
  `e8cfb38` on `feature/p2-methodology-design` (pushed to GitHub before any
  V2 code change; verified remote HEAD == local HEAD, tree clean)
- Positioning (D-005, unchanged): **production-oriented research prototype** —
  never "production-ready"

This document is the official V2 research and engineering roadmap. It is not a
task checklist: it states why V2 exists, what evidence V1 already established,
what remains unresolved, and what evidence would be required before any claim
that V2 improves on V1.

---

## 1. Research Context

### 1.1 Research objective

Basira asks whether student dropout risk can be estimated early (end of the
first semester), cheaply, and explainably enough to support *human* triage —
and whether any additional modelling complexity earns its cost. The project
is a cost-aware comparison of LogReg → Random Forest → XGBoost (D-002) with
imbalance-aware metrics, subgroup screening, SHAP attribution, and a
cross-dataset transfer check, packaged as a research prototype with a live
API/dashboard demo (Phase 4).

### 1.2 State of V1

V1 (Phases 0–4 plus owner remediation Parts 1–7 and dashboard Parts 1–4) is
complete and verified on `feature/p2-methodology-design` at `e8cfb38`:

- Dataset strategy locked: UCI #697 primary (D-009), OULAD cross-evaluation
  only (D-004/D-016, no merge), strict pandera schema, leakage-safe loaders.
- Methodology core: end-of-1st-semester prediction point (30 features),
  stratified 80/20 split (seed 42), train-only preprocessing, refined default
  encoding since Part 5 (D-019; width 234 → 220), baseline comparison,
  cost ratios FN:FP = 1/3/5/10 (relative costs only; no institutional cost
  claim is made anywhere).
- Research questions answered with honest negatives: RQ1 outlier removal
  shows no gain beyond fold noise; RQ2 transfer drops modestly; RQ3 selects
  Logistic Regression under the cheapest-within-1-std rule; RQ4/RQ5 SHAP is
  stable across refit seeds/bootstrap/CV folds with first-semester approved
  units dominant and explicit non-causal caveats.
- Rigor passes (Parts 2–4): train-CV tuning support, calibration metrics,
  expanded/paired bootstrap CIs, train-OOF fairness gap tests, outcome-free
  RQ5 case selection, normalized SHAP shares.
- Product demo: FastAPI over committed tables + train-only LR predictor
  (`make api`), React dashboard (`make dashboard`) with EN/AR, RTL, light/
  dark themes, UCI-dropdown Predict form with optional-field omission
  (train-baseline imputation reported server-side).

Verification evidence at the checkpoint: `make verify` green (263 passed at
Part 4 dashboard completion); headless-browser QA and independent QA audit
recorded in `reports/gate_phase_4.md`. The Phase 4 gate report itself remains
**awaiting owner approval**; V2 does not start Phase 5 and does not change
that gating fact.

### 1.3 What was corrected in V1 (and must not regress)

- RQ1 test contamination fixed: outlier policies evaluated on the locked
  training split only.
- Leakage discipline: scalers/encoders/imputers fitted on train only via
  sklearn Pipelines; prediction-point cutoff enforced (no 2nd-semester
  columns); split hashes verified by `evaluation/protocol.py` before any
  downstream analysis.
- Fairness screen moved to train out-of-fold (OOF) predictions; no test-set
  fairness fitting; groups never threshold-tuned separately.
- SHAP cases selected from predicted scores only (outcome attached after);
  raw SHAP magnitudes never compared across model families (shares/ranks
  only, per-model scale labels).
- Predict contract hardened end-to-end (D-024): optional omission with
  train baselines + `imputed_features`, unknown/post-cutoff/core-missing
  inputs are clean 422s, unseen categories ignored by the one-hot encoder.

### 1.4 What remains scientifically unresolved

1. **The Scholarship Holder recall disparity is measured but not diagnosed.**
   Train-OOF dropout recall is 0.454 for scholarship holders vs 0.847 for
   non-holders (LR; similar −0.39…−0.43 gaps for RF/XGBoost, bootstrap CIs
   exclude zero). Prevalence also differs sharply (13.6% vs 48.8%), holder
   ROC-AUC is lower, and within-holder calibration has a heavy tail
   (MCE 0.24–0.62). We do not yet know how much is ranking loss, how much is
   calibration/threshold placement, whether the scholarship/financial
   feature block itself drives the behaviour, or whether removed-outlier
   profiles differ by group. No causal story is licensed by the V1 evidence.
2. **Calibration and threshold policy have never been evaluated leak-free.**
   V1 reports calibration metrics and OOF-derived thresholds descriptively,
   but no experiment has shown that a *cross-fitted* calibrator or a
   threshold selected on other folds improves held-out folds. Fitting a
   calibrator on OOF scores and scoring it on the same rows would be leakage.
3. **Model comparison used unequal tuning effort.** V1 baselines ran with
   factory defaults (tuning support exists but the headline comparison was
   not an equal-compute-budget, nested comparison). Whether RF/XGBoost beat
   LR under *equal* evaluation/compute budget — with latency, serialized
   size, and fit time on equal footing — is untested.
4. **OOF predictions were never persisted.** Fairness/SHAP reuse recomputes
   OOF scores each run; there is no versioned, row-linked OOF artefact to
   audit fold-by-fold or to reuse for calibration experiments.
5. **External transfer is documented thinly.** RQ2 gives point metrics and a
   shift table, but there is no formal OULAD data dictionary, per-feature
   mapping-confidence assessment, transfer-calibration analysis, or subgroup
   transfer analysis. The five harmonized features embed scaling assumptions
   (age-band midpoints, credits-per-period divisors, grade rescaling) that
   have never been graded for what could go wrong.
6. **Robustness is asserted, not measured.** Omission handling exists at the
   API layer (D-024) and the encoder ignores unseen categories, but there is
   no measured degradation curve for missing features, unknown categories,
   or numeric noise — product handling and model robustness were never
   separated experimentally.
7. **Product semantics are implicit.** The Predict response blends a
   probability estimate and a 0.5 decision label without formally separating
   *probability estimation* from *decision policy*, without surfacing
   near-threshold uncertainty to the user, and while silently ignoring
   unseen categories. What the UI claims must be narrowed to what is
   actually implemented and tested.

### 1.5 Why V2 is necessary

V1 established a defensible simple baseline and several honest negatives.
V2 exists to answer, with leak-free evidence, the questions V1 explicitly
left open: *diagnose* the one confirmed subgroup harm signal before touching
models; test whether calibration, class weighting, small pre-registered
tuning, or encoding variants improve held-out-fold behaviour under equal
budget — including subgroup behaviour and calibration, not only macro-F1;
formalize external transfer instead of re-asserting it; measure robustness
instead of assuming it; and make the product contract say exactly what the
system does. If the evidence says the extra complexity does not pay, V2's
correct output is a documented negative result, not a forced upgrade.

---

## 2. Scientific Principles (preserved from V1, binding for V2)

- **Simple-first modelling.** Logistic Regression remains the reference; a
  more complex model or intervention is adopted only with demonstrated,
  uncertainty-quantified gain on held-out folds.
- **Cost-aware selection.** Performance is reported against fit time,
  prediction latency, and serialized size; the RQ3 rule (cheapest within
  1 std of best CV macro-F1) remains the adoption logic unless V2 evidence
  overturns it under the equal-budget protocol.
- **Explainability without causal overclaiming.** SHAP is model attribution
  in per-model units. It is never evidence that intervening on a feature
  would change dropout risk. Conditional SHAP (Stage D) inherits this limit.
- **Generalization over dataset memorization.** Primary V2 evidence comes
  from held-out folds of the locked *training* split and from OULAD
  transfer — not from re-scoring data the models were fitted on, and not
  from repeated reporting on the locked evaluation split (see §3).
- **Transparent limitations and negative results.** Inconclusive and
  unfavourable findings are reported as findings. No metric is reported
  without its resampling unit and fixed-fit limitation.
- **Probability ≠ decision policy.** A calibrated probability estimates
  risk; a threshold (and any FN:FP cost ratio) is a separate policy choice
  by a decision-maker. V2 evaluates them separately and never tunes
  subgroup thresholds for deployment (diagnostic curves only).
- **No subgroup deletion.** Difficult subgroups (e.g. scholarship holders)
  are diagnosed, never removed to improve aggregate metrics.
- **Reproducibility.** Fixed seeds (42 family), hashed configs, run
  directories under `experiments/runs/`, committed `v2_`-prefixed tables.
  LLM policy unchanged (D-006): no provider/model/key in application code;
  no LLM-generated explanations in the product.

---

## 3. Current Methodological Position

| Item | V2 position (evidence-based) |
|---|---|
| Primary dataset | UCI #697 (CC BY 4.0), 4,424 rows; binary target Dropout (1) vs Graduate (0), Enrolled excluded (D-009). Three-class and Enrolled-as-negative sensitivities already documented (Part 3); primary target unchanged. |
| Prediction point | End of 1st semester; 30 features; all 2nd-semester columns excluded by `assert_prediction_point_cutoff`. |
| Secondary dataset | OULAD (CC BY 4.0) for **cross-dataset evaluation only** (D-004/D-016). Never merged with UCI. Cutoff = 50% of module-presentation length; `Fail` excluded in primary mapping. |
| Locked 726-row evaluation set | **Classification: potentially compromised / uncertain.** It was scored repeatedly across V1 phases, sensitivity analyses, and dashboard/verification work. It is therefore **not** described as a pristine untouched final test set, and V2 will not use it for fitting, calibration, threshold selection, model selection, or primary claims. V2 runners consume the locked *training* split (hash-verified via `evaluation/protocol.py`) and evaluate with nested/cross-fitted OOF procedures inside it. Any future confirmatory use of the 726 rows would need a fresh, pre-registered, single-touch protocol. |
| Train-only safeguards in place | Pipelines fit preprocessing on train folds only; split-hash verification; cutoff assertion; RQ1 train-only evaluation; train-OOF fairness screen; outcome-free SHAP case selection; API predictor fits on train split only (seed 42) and imputes omitted optionals from train baselines. |
| Scholarship Holder disparity | Confirmed on train OOF across all three models: recall gap ≈ −0.39…−0.43 (holders lower), bootstrap CIs exclude zero; permutation p-value is reported but its pooled-label null is violated by the prevalence difference (13.6% vs 48.8%), so CIs are primary. Holder ROC-AUC also lower; calibration tail poor. Cause unknown — Stage D diagnoses. |
| Current selected model | Logistic Regression (RQ3 cheapest-within-1-std). Test macro-F1 ≈ 0.893 under refined encoding (historical V1 tables; superseded-number banners apply). |
| Limitations of current evidence | Small n (3,630 primary rows; 2,904 train) → wide CIs; single institution/system and cohort range; no temporal/cohort validation; OULAD transfer uses only 5 harmonized features with ungraded mapping assumptions; cost ratios are relative (1/3/5/10), not measured institutional costs; fairness evidence is a screen, not a certification. |

---

## 4. Full V2 Execution Roadmap

Stages run in dependency order. A stage starts only when its prerequisites
and acceptance criteria are met; the Stage D→E decision gate (§4.8) is
mandatory and evidence-based.

### 4.1 Stage A/B — Audit consolidation, decisions, execution plan (this stage)

- Objective: freeze the methodological position (§3), record decisions, and
  give every later stage a pre-registered protocol to execute against.
- Deliverables: this strategy document; D-025 in `docs/DECISIONS.md`; V2
  tasks T-501… in `docs/TASKS.md`; Git checkpoint tag (Phase 0, done).
- Acceptance: documents committed on `feature/p2-methodology-design`; V1
  artefacts untouched (`git diff` shows no V1 table/config changes).

### 4.2 Stage C — OOF persistence and reusable fairness evaluation

- Objective: persist reproducible, row-linked OOF predictions for all three
  baseline models so fairness/calibration work reuses one auditable artefact
  instead of recomputing scores per script.
- Scope: `fairness.py` additions (OOF frame builder; cross-fitted Platt
  calibration; cross-fitted threshold evaluation helpers), new runner
  `scripts/run_v2_oof_persistence.py` (V1 fairness runner left byte-stable),
  config `experiments/configs/v2_oof_persistence.yaml`, leakage tests
  `tests/leakage/test_calibration_isolation.py`, committed tables
  `reports/tables/v2_oof_predictions.csv` (+ run-dir copy under
  `experiments/runs/`).
- Protocol: `StratifiedKFold(5, shuffle, seed 42)` on the locked training
  split, Phase 2 recorded params — byte-identical scores to the V1 fairness
  screen. Row identity = locked-train position (hash-verified split), with
  explicit fold assignment per row.
- Safeguard: persisting OOF scores does **not** authorize fitting a
  calibrator/threshold on them and evaluating on the same rows. Calibration
  and threshold helpers are cross-fitted by construction (fold *k*'s
  calibrator/threshold is fitted without fold *k*), and leakage tests prove
  invariance to held-out-fold label changes.
- Acceptance: tests pass; persisted scores reproduce V1 fairness overall
  metrics exactly; `run_phase4_fairness.py` unchanged.

### 4.3 Stage D — Scholarship Holder disparity diagnosis

- Objective: determine *where* the disparity lives (ranking vs calibration
  vs threshold placement vs feature-block behaviour vs outlier-flagged
  rows) before proposing interventions.
- Scope: `src/basira/evaluation/fairness_diagnostics.py`,
  `scripts/run_v2_fairness_diagnostics.py`,
  `experiments/configs/v2_fairness_diagnostics.yaml`, plots in
  `reporting/plots.py`, `reports/v2_fairness_diagnosis.md`,
  `tests/unit/test_fairness_diagnostics.py`, `v2_` tables/figures.
- Investigations: (1) score distributions by outcome × scholarship;
  (2) conditional SHAP within subgroups (CV-fold explanations of validation
  rows, LR primary; shares, never causal); (3) scholarship/financial
  feature-block ablations scored by OOF (drop scholarship; drop financial
  block) including subgroup recall/precision; (4) removed-outlier profiles
  (Isolation Forest, PCA+DBSCAN flag rates by outcome × scholarship, and
  OOF recall on flagged vs unflagged rows); (5) within-group ranking
  (ROC/PR-AUC) and calibration; (6) sample-size/uncertainty accounting.
- Report contract: separates observed facts, statistical evidence,
  plausible explanations, unsupported hypotheses, and remaining
  uncertainties. No single-cause claim.
- Acceptance: report written from real artefacts; tests pass; decision gate
  (§4.8) recorded with an explicit proceed/redirect verdict.

### 4.4 Stage E — Interventions and equal-budget model comparison

- Objective: test whether cross-fitted calibration, class weighting,
  encoding variants, or small pre-registered tuning grids improve
  held-out-fold performance, subgroup behaviour, calibration, or cost —
  under equal evaluation effort per model.
- Scope: `scripts/run_v2_model_comparison.py`,
  `experiments/configs/v2_model_comparison.yaml`,
  `reports/v2_model_comparison.md`, `v2_` tables/figures.
- Design: outer 5-fold cross-fitting on the locked training split. Every
  strategy's scores for an outer fold come from a model (and calibrator, if
  any) fitted without that fold. Inner tuning uses 3-fold training-CV only,
  with **6 pre-registered candidates per model** (equal candidate count =
  equal evaluation effort; wall-clock/fit-count/latency/size are then
  *measured outcomes*, reported against the budget). Strategies per model:
  baseline (Phase 2 params), class-weighted, tuned, tuned + cross-fitted
  Platt calibration (calibrator fitted on inner-OOF scores of the
  outer-training rows only). Encoding axis: refined vs legacy for the tuned
  LR strategy (the Part 5 question, re-checked under the V2 protocol).
  XGBoost weighting via `scale_pos_weight` from outer-training rows only.
- Metrics: overall macro-F1/PR-AUC/ROC-AUC/Brier/log-loss at shared
  threshold 0.5 with paired bootstrap CIs vs the same model's baseline;
  scholarship-holder/non-holder recall gap with bootstrap CI; within-group
  calibration (ECE/MCE); fit seconds, fits count, median predict latency
  (repeated, fixed probe set), serialized size (pickle bytes, full-train
  refit). Subgroup thresholds: diagnostic curves only — never promoted to
  product policy (separate approved policy framework would be required).
- Acceptance: report states per intervention whether it worked, the
  uncertainty, and whether the gain justifies the added complexity under
  the RQ3-style rule; negative results reported as-is.

### 4.5 Stage F — OULAD external transfer formalization

- Objective: turn RQ2's point result into an auditable transfer protocol.
- Scope: `scripts/run_v2_transfer.py`,
  `experiments/configs/v2_transfer.yaml`, `reports/v2_transfer.md`,
  `v2_transfer_*` tables.
- Content: OULAD data dictionary (source file, field, type, cutoff rule);
  per-feature mapping table to the 5 harmonized features with confidence
  grading (high/medium/low + failure mode); reproducible sample-selection
  flow with checksums (reuse `audit_oulad`); zero-shot UCI→OULAD transfer
  metrics with CIs; transfer calibration (ECE/Brier/log-loss on target);
  *diagnostic* target-recalibration (Platt fitted on OULAD-train scores,
  evaluated on student-disjoint OULAD-test — explicitly labelled adaptation,
  not zero-shot); subgroup transfer where fields support it (e.g. disability,
  gender) with suppression rules on target-test rows; reverse-direction
  check OULAD-train → UCI locked-train rows (external to that model; the
  compromised 726 rows are not used).
- Acceptance: no merge; every harmonized mapping carries a confidence grade
  and a stated limitation; five-feature setup limitations stated verbatim.

### 4.6 Stage G — Robustness evaluation

- Objective: measure degradation under incomplete/perturbed inputs,
  separating product-level handling from model-level robustness.
- Scope: `scripts/run_v2_robustness.py`,
  `experiments/configs/v2_robustness.yaml`, `reports/v2_robustness.md`,
  `v2_robustness_*` tables.
- Product level (via the real `Predictor`): omission of each optional
  feature and of all optionals (imputed-baseline behaviour + probability
  shift), core-feature omission (must be a clean rejection), unseen
  categorical codes (must score, and be *reported* after Stage H), combined
  omission+unknown.
- Model level (cross-fitted LR on locked training split so perturbed rows
  are held-out folds): Gaussian noise at 5/10/20% of train-fold std on
  numeric features; unknown-category rate sweep by corrupting one
  categorical feature to an unseen code. Report Δmacro-F1/ΔPR-AUC/Δrecall
  vs clean OOF with the resampling unit stated.
- Acceptance: degradation curves committed; product vs model claims never
  conflated; no robustness claim beyond what was measured.

### 4.7 Stage H — Product contract and release readiness

- Objective: make the API/dashboard say exactly what the system does.
- Scope (additive only): `PredictResponse` gains `near_threshold` (shared
  0.5 threshold is a demo decision policy, not part of the probability) and
  `unsupported_features` (unseen categorical codes the encoder ignores);
  dashboard Predict result surfaces probability-vs-policy separation,
  near-threshold uncertainty, and unsupported-input notices (EN/AR, RTL and
  dark mode preserved); Overview/Explanations limitation copy aligned;
  `reports/gate_phase_4.md` V2 addendum; memory/tasks sync. No
  LLM-generated explanations (D-006). No capability claimed unless
  implemented and tested (API contract tests first, RED→GREEN).
- Acceptance: `make verify` + `npm run build` pass; complete-profile
  predictions numerically unchanged vs checkpoint (verified round-trip);
  unsupported ≠ silently-ignored anymore at the contract level, while
  numeric out-of-range behaviour remains a documented limitation (frontend
  range warnings exist; backend does not range-reject — stated, not fixed
  silently).

### 4.8 Decision gates

- **Stage D→E gate (mandatory).** After diagnosis, record one verdict:
  (a) *proceed as planned* — disparity components are addressable by the
  Stage E intervention set; (b) *proceed with redirected emphasis* —
  evidence points to a subset (e.g. calibration-only) and Stage E scope is
  narrowed with reasons; or (c) *stop and report* — a serious methodological
  problem/leakage risk/unresolved dependency blocks safe continuation.
  The gate is evidence-based: it is not a licence to restart planning
  indefinitely, and "proceed" is the default when the diagnosis is merely
  inconclusive (inconclusive diagnoses are exactly what Stage E tests).
- **Final V2 gate.** `reports/v2_final_execution_report.md`: stages
  completed/not completed, configs, results with uncertainty, tests, commit
  references, remaining limitations, evidence-based recommendations. V1
  integrity re-verified (no V1 table/config/figure diffs vs checkpoint tag
  except explicitly-documented additive docs).

### 4.9 Stage ledger

| Stage | Depends on | Primary deliverable | Acceptance evidence |
|---|---|---|---|
| A/B Strategy | checkpoint tag | this document, D-025, T-501+ | committed; V1 diff empty |
| C OOF persistence | A/B | `v2_oof_predictions.csv`, leakage tests | exact V1 reproduction; invariance tests |
| D Diagnosis | C | `v2_fairness_diagnosis.md` | gate verdict recorded |
| E Interventions | D gate | `v2_model_comparison.md` | nested/cross-fitted results + costs |
| F Transfer | C (scores discipline) | `v2_transfer.md` | dictionary + confidence grades |
| G Robustness | C, H-partial (predictor) | `v2_robustness.md` | degradation tables |
| H Product contract | C–G findings | API/dashboard changes, gate addendum | contract tests + build; unchanged complete-profile scores |

---

## 5. Research Risks and Safeguards

| Risk | Safeguard in V2 |
|---|---|
| Test-set exposure / evaluation integrity (726 rows already repeatedly scored) | Classification *potentially compromised/uncertain*; V2 primary evaluation is train-only nested/cross-fitted OOF; V2 runners never fit/select/calibrate on test rows; any future confirmatory touch needs a new pre-registered protocol. |
| Data leakage (preprocessing, detectors, imputers) | Pipelines/CV folds fit everything inside training folds; split-hash verification; cutoff assertion; leakage tests per stage; Stage G noise scales from training folds only. |
| Calibration / threshold leakage | Calibrators and thresholds are cross-fitted: fold *k* is scored by objects fitted without fold *k*. `test_calibration_isolation.py` proves held-out-label invariance. Tuning grids are pre-registered in YAML before runs. |
| Subgroup sample-size limits (holders ≈ 394 train rows; prevalence 13.6%) | Suppression rules retained; CIs always reported; gap tests use bootstrap CIs as primary (permutation null violated by prevalence differences — stated); no per-group threshold deployment. |
| SHAP misinterpretation | Attribution-only language; per-model units and shares; conditional SHAP is descriptive; ablation and ranking evidence required before any mechanism claim. |
| Computational limits (5.2 GB RAM, no GPU) | Sequential runs; small grids (6 candidates/model); n_jobs bounded by sklearn defaults per fit but jobs never run concurrently across stages; latency/size measured, not assumed; artifacts reused (persisted OOF). Validity is never traded for speed — scope is cut only via the Stage D gate with reasons recorded. |
| External mapping limits (5-feature harmonization) | Confidence-graded mapping table; scaling assumptions named; transfer calibration reported; no merge; reverse check avoids the compromised split. |
| Product misuse / unsupported inputs | Contract-level unsupported-feature reporting (Stage H); near-threshold uncertainty surfaced; prediction-point and non-causal language in UI; OOD beyond tested handling remains a stated limitation. |
| Overfitting the narrative ("V2 must help") | Pre-registered strategies; negative/inconclusive results are first-class outputs; adoption requires uncertainty-aware gain under the cost rule (§6). |

---

## 6. Expected Final Outcomes — What "V2 improves on V1" would require

Improvement claims are separated by dimension; evidence in one dimension
never substitutes for another. All comparisons are against the V1 reference
(same locked training split, refined encoding, Phase 2 params unless the
strategy varies them):

- **Better predictive performance:** outer-OOF macro-F1/PR-AUC gain whose
  paired bootstrap CI excludes zero *and* is practically material (not just
  statistically detectable), consistent across folds.
- **Better subgroup behaviour:** scholarship-holder recall gap narrows on
  held-out folds with CI-supported change, without degrading overall
  ranking quality or the non-holder group. (A threshold trick that only
  re-labels the same scores does not count as subgroup improvement.)
- **Better calibration:** Brier/log-loss/ECE/MCE improve on held-out folds
  under cross-fitted calibration, overall and within groups.
- **Better generalization:** transfer (Stage F) metrics hold up under the
  formalized protocol, including calibration on the target domain.
- **Lower computational cost:** latency/size/fit-time measured on equal
  footing justifies the selected model under the RQ3 rule.
- **Better product reliability:** robustness curves (Stage G) plus the
  Stage H contract (uncertainty + unsupported-input surfacing) with tests.

V2 may improve some dimensions, none, or trade one against another. The
final report must say which, with numbers and uncertainty — "no improvement
found" is a successful scientific outcome if the evidence is sound.

---

## 7. Execution and Versioning Policy

- **V1 is immutable.** No V1 tables, figures, configs, or run artefacts are
  modified. V1 reproducibility is checked against the checkpoint tag at the
  final gate.
- **V2 outputs are separate.** Experiments live in
  `experiments/runs/v2_*`; committed tables use the `v2_` prefix; reports
  are `reports/v2_*.md`. Runs remain gitignored; tables/figures/reports are
  committed.
- **Branch & commits.** All V2 work on `feature/p2-methodology-design`
  (pushed with upstream at Phase 0). Conventional Commits, one stage per
  commit (docs-only commits separated from code commits where practical).
  No direct commits to `main`/`develop`; no force push; no history rewrite.
- **Reproducibility.** Seeds recorded in every config (`seed: 42` family);
  config hashes stored in run `results.json`; `make verify` green at every
  stage commit; stage runners registered in the Makefile
  (`v2-oof`, `v2-diagnosis`, `v2-models`, `v2-transfer`, `v2-robustness`).
- **Testing.** TDD per AGENTS.md skills policy (`executing-plans`,
  `test-driven-development`, `verification-before-completion`): failing
  test first for every new behaviour, leakage tests for every fitting
  procedure.
- **Documentation.** `docs/DECISIONS.md` (D-025 + stage addenda),
  `docs/TASKS.md` (T-501…), and `PROJECT_MEMORY.md` updated as stages land.
  Phase 5 (roadmap docs polish/video) remains **not started** pending the
  Phase 4 gate decision; V2 is a research track on the feature branch, not
  a phase transition.
