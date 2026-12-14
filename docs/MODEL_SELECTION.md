# Cost-Aware Model Selection (ML)

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 6), split during Phase 0 on 2026-12-12. This document is about ML model escalation (LogReg -> RF -> XGBoost). It is NOT the LLM provider policy; see `docs/MODEL_PROVIDERS.md`.

## 6.2 Cost-aware escalation rule
Define a simple, documented rule in `docs/MODEL_SELECTION.md`:

- Start with baseline B.
- Candidate model M replaces the current choice only if **all** are true:
  1. Gain in primary metric (e.g., macro-F1 or recall at fixed precision) ≥ threshold Δ (e.g., +2 points), **and** the gain exceeds the cross-validation standard deviation.
  2. Training/inference cost increase is acceptable (measure seconds and memory).
  3. Interpretability loss is acceptable or compensated by explanation tools.
- Report a **performance vs cost frontier** (table + chart): metric, train time, inference latency, model size, interpretability level (high/medium/low).
- Optional: an explicit cost matrix (cost of missing an at-risk student vs cost of a false alert) to compute expected cost. State assumptions clearly since real costs are institution-specific.

## 6.3 Metrics
- Macro-F1, balanced accuracy, PR-AUC, ROC-AUC.
- Recall of the at-risk class at a fixed precision (decision-oriented).
- Calibration (Brier score, calibration curve): important for risk scores.
- Stability: mean ± std across seeds/folds; confidence intervals via bootstrap.
- Fairness check (light): performance by subgroup where attributes exist; report, do not hide.


## Finalized rule (as implemented)

> Finalized in Phase 5. The brief-era rule above (§6.2–6.3) is retained as the
> origin of the implemented procedure; this section records what was actually run.

- **Selection rule (RQ3, implemented in `src/basira/evaluation/selection.py`):**
  among baseline candidates, select the **cheapest within 1 std** (cheapest model within 1 std of the best
  training-CV macro-F1** (cost = fit time / serialized size / latency / interpretability).
  Result: **Logistic Regression** selected; RF and XGBoost gains were within noise.
- **Metrics actually reported:** macro-F1, balanced accuracy, PR-AUC, ROC-AUC,
  per-class precision/recall/F1, Brier score, log-loss, reliability ECE/MCE,
  bootstrap CIs (evaluation-sample, fixed-fit), paired differences, and FN:FP
  relative-cost ratios 1/3/5/10 (no institutional cost claim).
- **Measured costs (full-train refits, V2 Stage E):** LR ≈ 8.9 KB, 0.10 s fit,
  0.022 ms/row; XGBoost ≈ 461 KB, 0.40 s, 0.021 ms/row; Random Forest ≈ 37.9 MB,
  0.95 s, 0.307 ms/row. Single-machine measurements.
- **V2 equal-budget re-check (D-025):** outer cross-fitted comparison of baseline /
  class-weighted / tuned (6 pre-registered candidates per model) / cross-fitted
  Platt-calibrated strategies found **no intervention** with a paired macro-F1 CI
  excluding zero; weighting significantly worsened Brier for LR. **Not adopted:**
  class weighting, tuning, and calibration changes (sole exception noted for the
  record: calibrated RF probabilities improved Brier, rejected on cost — see
  `reports/v2_model_comparison.md`). Baseline LR (refined encoding, D-019) remains
  the selected model. "Equal budget" here means equal candidate/evaluation
  effort, not equal wall-clock runtime.
- **Fairness screen role:** subgroup metrics are a disclosure/screening diagnostic
  (train OOF), never a selection or threshold-tuning input (see D-026).
