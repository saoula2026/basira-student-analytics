# Plan Margin Notes (corrections & caveats)

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 11), split during Phase 0 on 2026-12-12. Keep these notes; they protect the project's credibility.

These are annotations on the original plan: where it is right, and where it needs care. Keep them, because they protect the project's credibility.

1. **DBSCAN in high dimensions.** Correct: distance concentration weakens it. PCA helps, but note: (a) PCA needs numeric, scaled data; with categorical features you must encode first, and one-hot encoding itself inflates dimensions; (b) `eps` and `min_samples` are sensitive, so pick with a k-distance plot and report sensitivity; (c) PCA keeps variance, not necessarily anomaly signal. That is why Isolation Forest stays as the reference method.
2. **Autoencoder.** Optional. On a small tabular dataset it will often not beat PCA/Isolation Forest. Report the result honestly either way. A negative result is still a research result.
3. **Merging datasets is the riskiest idea in the plan.** The candidate datasets differ in population (secondary school vs university vs online learning), target (grades vs dropout), and structure (OULAD is relational activity logs). A merge may be impossible beyond a few columns. Fallback: cross-dataset evaluation, or merging only OULAD-style behavioral features with a compatible target. Decide after the audit, not before.
4. **"Small dataset = strength."** Only true if you deliver rigorous evaluation: repeated CV, confidence intervals, no leakage. Otherwise it reads as an excuse. The wording in 1.5 works only if the methodology backs it.
5. **Outlier removal.** In dropout prediction, "outliers" are often the at-risk students themselves. Removing them may raise metrics on the cleaned data while hurting real usefulness. Evaluate on an un-cleaned validation set too, and prefer *flagging* over *removing*.
6. **SHAP ≠ causality.** "Actionable insight" must be phrased as "hypothesis for intervention". The dashboard shows this caveat.
7. **Cost-aware needs a definition.** Without a stated rule and measurements (6.2), the phrase is marketing. The rule and the frontier chart are what make it real.
8. **Sensitive attributes.** Gender, nationality, age, scholarship status, etc. can create fairness problems. Include a subgroup performance check and an ethics note.
9. **Production claims.** Keep "production-oriented research prototype". Add Docker/auth/CI only after the research core is solid.
10. **Agent governance.** Rules in AGENTS.md help, but they don't enforce themselves: review diffs, work in branches, run tests in CI, and keep tasks small. An agent that "doesn't break things" is mostly a function of small scopes and good tests.
11. **Scope warning.** Five research questions + merge experiments + full dashboard is a lot for 6–7 weeks. If time is short, cut order: Autoencoder → merge experiment → extra dashboard pages. Never cut: leakage-safe pipeline, baseline comparison, SHAP, honest limitations.

---
