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
