# Methodology

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 6), split during Phase 0 on 2026-12-12. Sections 6.2-6.3 (cost-aware selection and metrics) live in `docs/MODEL_SELECTION.md`.

## 6.1 Pipeline stages
1. **Data audit:** types, missing values, duplicates, class balance, leakage candidates.
2. **EDA:** distributions, correlations, target relationships. Notebook only.
3. **Split:** stratified train/validation/test (or nested CV for small data). Fix the seed. Test is locked.
4. **Preprocessing:** ColumnTransformer (imputation, scaling, encoding), fitted on train only.
5. **Outlier experiment (RQ1):**
   - Isolation Forest (primary method).
   - PCA → DBSCAN (to address high-dimensional distance weakness).
   - Autoencoder (optional, last).
   - Compare: no handling / flag only / remove. Evaluate on validation, report stability.
6. **Models:**
   - Baseline: Logistic Regression (regularized).
   - Mid: Random Forest.
   - Strong: XGBoost / Gradient Boosting.
   - Optional: small MLP (only if justified).
7. **Imbalance handling:** class weights first; SMOTE only inside CV folds if tested.
8. **Evaluation:** see 6.3.
9. **Cost-aware selection:** see 6.2.
10. **Explainability:** see 6.4.
11. **Export:** best model + preprocessing in a single versioned artifact.

## 6.4 Explainability
- Global: permutation importance + SHAP summary.
- Local: SHAP for individual students (waterfall/force plot).
- Stability: are top features consistent across seeds/folds?
- Caveat (must appear in the dashboard): *feature contributions describe the model, not causes. They are hypotheses for intervention, not proof.*

## 6.5 Reproducibility
- Global seed in `config.py`; every experiment saves: config, git commit hash, package versions, metrics, figures.
- `make train` reproduces the final model from raw data.

---
