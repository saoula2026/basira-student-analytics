# Research Questions

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 2), split during Phase 0 on 2026-12-12. Every RQ must have a fixed seed, documented split, metric, figure, and honest conclusion.

| ID | Question | Experiment | Output |
|---|---|---|---|
| RQ1 | Does outlier removal improve performance and stability? | With vs without outlier handling (IsolationForest, PCA+DBSCAN) | Metrics table + stability across seeds |
| RQ2 | Does merging educational datasets improve generalization? | Primary only vs primary+secondary vs cross-dataset test | Metrics + distribution shift report |
| RQ3 | Is a simple model sufficient vs complex models? | LogReg → RandomForest → XGBoost (→ optional MLP) | Performance-vs-cost frontier |
| RQ4 | Which features drive dropout risk? | Permutation importance + SHAP | Ranked features + stability |
| RQ5 | Can SHAP give actionable insights for decision-makers? | Case studies + qualitative evaluation | Insight report, with caveats |

Rules for every RQ: fixed seeds, documented splits, same metrics, results saved to `reports/`.

---
