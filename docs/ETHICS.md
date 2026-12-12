# Ethics, Privacy & Intended Use

## Scope
Basira is a research prototype built on public datasets. It is decision support, never an
automated decision-maker about real students. No automated high-stakes actions (admission,
expulsion, grading, sanctions) may be derived from its output.

## Data
- Use public datasets only for the prototype; document provenance and licenses
  (`docs/DATASET_STRATEGY.md`).
- Never upload raw institutional data externally. If real data is used later, it requires a
  separate approval, a data-protection review, and an anonymization plan.
- Minimum data principle: do not add identifiers, demographics, or sensitive attributes that the
  research question does not require.

## Sensitive attributes
- Gender, nationality, age, scholarship status, and similar attributes can create fairness
  problems. Do not silently drop or silently use them: document the choice in `DECISIONS.md`.
- Report subgroup performance (where data supports it) and state limitations. Do not hide
  disparities.

## Interpretability & causality
- SHAP and feature importance describe model behavior, not causes. Dashboard copy and reports
  must state: "feature contributions are hypotheses for intervention, not proof".
- Show uncertainty and limitations visibly; avoid alarmist risk language.

## Human-in-the-loop
- Risk scores support human review by advisors or staff. The product must present reasons,
  confidence, and a request for human judgment.
- Provide a way to correct or contest a score in any future real deployment.

## Small-data honesty
- Public educational datasets are small and non-representative. Results are not evidence of
  institution-level performance. Report confidence intervals, stability, and negative results.

## Credentials & LLM usage
- All LLM usage goes through OpenCode (D-006). Never paste secrets, private student data, or
  `.env` contents into prompts or sessions. See `docs/CREDENTIALS.md`.
