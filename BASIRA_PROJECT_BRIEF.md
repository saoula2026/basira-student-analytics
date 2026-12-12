# BASIRA — Master Project Brief

> **Basira (بصيرة)** — *Cost-Aware, Explainable Student Analytics Framework*
> Tagline: **"See risk early. Explain every decision. Spend only the complexity you need."**

This single file is the bootstrap document. At the start of the project, split it into the files listed in **Part 0**. Until then, the agent must read this whole file before doing anything.

---

## Part 0 — How to use this file

| Part | Becomes file | Purpose |
|---|---|---|
| 1 | `README.md` (intro section) | Identity, vision, positioning |
| 2 | `docs/RESEARCH_QUESTIONS.md` | Scientific framing |
| 3 | `AGENTS.md` | Agent rules (do / don't) |
| 4 | `docs/ARCHITECTURE.md` | Repo structure + architecture |
| 5 | `docs/DATASET_STRATEGY.md` | Datasets + merge protocol |
| 6 | `docs/METHODOLOGY.md` + `docs/MODEL_SELECTION.md` | ML pipeline + cost-aware logic |
| 7 | `docs/PRODUCT_SPEC.md` | API + dashboard |
| 8 | `docs/ROADMAP.md` | Phases + definition of done |
| 9 | `PROJECT_MEMORY.md` | Living memory for agent and human |
| 10 | `docs/DECISIONS.md` | Decision log (ADR style) |
| 11 | `docs/PLAN_MARGIN_NOTES.md` | Margin notes: corrections and caveats on the original plan |
| 12 | `docs/PITCH.md` | Wording for CV / GitHub / companies |
| 13 | `docs/MASTER_PROMPT.md` | The single prompt given once to the agent |
| 14 | `docs/GIT_FLOW.md` | Branching model, prototype → SaaS, hooks, PR template |
| 15 | `docs/AGENT_PROTOCOL.md` | Autonomous loop, verification gates, phase gates |
| 16 | `docs/OPENCODE_SETUP.md` | opencode.json + model strategy |

---

# Part 1 — Identity & Vision

## 1.1 Name
- **Project name:** Basira
- **Repo name:** `basira-student-analytics`
- **Python package:** `basira`
- **Meaning:** "insight / foresight". It matches the product: early-warning + understanding *why*.
- **Alternatives considered:** Mizan (balance between cost and complexity), EduPulse, Nabih.

## 1.2 One-line description
An interpretable, cost-aware machine learning framework that detects student dropout risk early and explains every decision, with low deployment complexity.

## 1.3 Problem
Educational institutions need early-warning systems, but most ML solutions are either too complex to deploy and justify, or too opaque to trust. Datasets are also small and heterogeneous.

## 1.4 Core philosophy
1. **Simple-first.** Start with a baseline. Escalate only if the gain is meaningful.
2. **Cost-aware.** Every extra model must justify its cost: training time, inference time, maintenance, interpretability loss.
3. **Explainable.** Every prediction can be explained to a non-technical decision-maker.
4. **Honest.** We claim "production-oriented research prototype", never "production-ready". We state dataset limits openly.
5. **Spec-first.** Think slow, move fast. Specs and decisions are written before code.

## 1.5 Honest positioning statement (use in README)
> The datasets available are limited in size, so this project does not claim industrial-scale performance. It demonstrates a robust, interpretable, and cost-aware ML methodology that can be transferred to an institution's own data.

## 1.6 What makes Basira different
- A **model-selection methodology**, not just a model.
- Outlier handling treated as an **experiment**, not a default step.
- **Dataset merging** studied as research (domain shift, generalization).
- **SHAP** used to produce decision-oriented insights (with causal caveats).
- **FastAPI + React** decision-support dashboard.

---

# Part 2 — Research Questions

| ID | Question | Experiment | Output |
|---|---|---|---|
| RQ1 | Does outlier removal improve performance and stability? | With vs without outlier handling (IsolationForest, PCA+DBSCAN) | Metrics table + stability across seeds |
| RQ2 | Does merging educational datasets improve generalization? | Primary only vs primary+secondary vs cross-dataset test | Metrics + distribution shift report |
| RQ3 | Is a simple model sufficient vs complex models? | LogReg → RandomForest → XGBoost (→ optional MLP) | Performance-vs-cost frontier |
| RQ4 | Which features drive dropout risk? | Permutation importance + SHAP | Ranked features + stability |
| RQ5 | Can SHAP give actionable insights for decision-makers? | Case studies + qualitative evaluation | Insight report, with caveats |

Rules for every RQ: fixed seeds, documented splits, same metrics, results saved to `reports/`.

---

# Part 3 — AGENTS.md (agent governance)

> Copy this part to `AGENTS.md` in the repo root. The agent must read it at the start of every session.

```md
# Agent Instructions — Basira

## Mission
Build a research-oriented, cost-aware ML project for student behavior analytics and dropout prediction, focused on interpretability, sound engineering, and an interactive dashboard.

## Session start checklist (MANDATORY)
1. Read AGENTS.md, PROJECT_MEMORY.md, docs/DECISIONS.md, docs/ROADMAP.md, docs/TASKS.md.
   Follow docs/AGENT_PROTOCOL.md (loop + `make verify` + phase gates) and docs/GIT_FLOW.md (branches, no direct commits to main/develop).
2. State in 3-5 lines: current phase, what is done, what is next.
3. If the task is unclear or conflicts with the docs, ASK before acting.

## Core rules
- Think before implementing. Write a short plan, then execute.
- Do not add unrequested features.
- Do not refactor unrelated code.
- Do not install dependencies without need; justify each one in docs/DECISIONS.md.
- If a requirement is ambiguous, ask. Do not guess silently.
- Prefer simple, correct, maintainable solutions.
- Preserve the philosophy: simple-first, cost-aware, explainable.
- Never repeat logic that already exists; search the codebase first.
- Never break working code to "improve" it. Propose, then wait for approval.

## DO
- Work in small, reviewable steps (one concern per commit).
- Write tests for data processing, pipelines, and API endpoints.
- Use fixed random seeds and save every experiment config + result.
- Use sklearn Pipelines / ColumnTransformers so preprocessing is fitted on train only.
- Log every major decision in docs/DECISIONS.md.
- Update PROJECT_MEMORY.md at the end of every session.
- Report uncertainty and limitations honestly in results.
- Keep notebooks for exploration only; move stable code to src/basira/.
- Type-hint Python code; validate API I/O with Pydantic.

## DO NOT
- Do not leak data: no fitting scalers/encoders/selectors/PCA/SMOTE on the full dataset before splitting.
- Do not tune on the test set. Test set is touched once per final comparison.
- Do not report accuracy alone; always include imbalance-aware metrics.
- Do not merge datasets without a documented column mapping and a shift check.
- Do not claim causality from SHAP or feature importance.
- Do not use deep learning unless justified by data and task (and approved).
- Do not commit data files, secrets, API keys, or model binaries (use .gitignore / DVC-optional).
- Do not delete files, rewrite history, or run destructive commands without explicit approval.
- Do not change scope, stack, or project structure without approval.
- Do not weaken, skip, or delete verification checks to make them pass.
- Do not start the next phase before the human approves the phase gate report.
- Do not write "production-ready" anywhere. Use "production-oriented research prototype".

## Permission levels
- Free: read files, run tests, run linters, create files inside the defined structure, edit code inside the current task.
- Ask first: new dependency, new top-level folder, schema/API contract change, dataset merge, model added to the comparison, deleting anything, anything outside the current phase.
- Forbidden: pushing to main directly, force push, uploading data externally, disabling tests to make them pass.

## Skills / tools policy
- Allowed tools: file system, shell, web search (for docs/datasets), plotting, test runners, API testing.
- Install an extra skill/package ONLY if needed for the current task, and log why in DECISIONS.md.

## Communication style
- Be concise. Lead with what was done, then what is next, then open questions.
- When unsure, list options with trade-offs and recommend one.
- If a request seems to contradict the project philosophy, say so before executing.

## Definition of Done (per task)
- Code runs end-to-end; tests pass.
- Results are reproducible (seed + config saved).
- Decision logged; PROJECT_MEMORY.md updated.
- README/docs updated if behavior changed.
```

---

# Part 4 — Repository structure & architecture

## 4.1 Repo tree

```text
basira-student-analytics/
├── AGENTS.md
├── CLAUDE.md                   # optional, one line pointing to AGENTS.md
├── opencode.json
├── PROJECT_MEMORY.md
├── README.md
├── LICENSE
├── pyproject.toml              # or requirements/ split: base, dev, api
├── Makefile                    # make setup | test | lint | train | api | dashboard
├── .gitignore
├── .env.example
├── .pre-commit-config.yaml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET_STRATEGY.md
│   ├── METHODOLOGY.md
│   ├── MODEL_SELECTION.md
│   ├── RESEARCH_QUESTIONS.md
│   ├── PRODUCT_SPEC.md
│   ├── ROADMAP.md
│   ├── DECISIONS.md
│   ├── PLAN_MARGIN_NOTES.md
│   ├── PITCH.md
│   ├── MASTER_PROMPT.md
│   ├── GIT_FLOW.md
│   ├── AGENT_PROTOCOL.md
│   ├── OPENCODE_SETUP.md
│   └── TASKS.md
├── data/
│   ├── raw/                    # never edited, never committed
│   ├── interim/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_outliers.ipynb
│   ├── 03_dataset_merge.ipynb
│   └── 04_explainability.ipynb
├── src/basira/
│   ├── __init__.py
│   ├── config.py               # paths, seeds, constants
│   ├── data/
│   │   ├── loaders.py
│   │   ├── mapping.py          # unified schema + column mapping
│   │   ├── validation.py       # schema checks (pandera / pydantic)
│   │   └── splits.py           # stratified / grouped splits
│   ├── features/
│   │   ├── preprocessing.py    # ColumnTransformer
│   │   └── selection.py
│   ├── anomaly/
│   │   ├── isolation_forest.py
│   │   ├── pca_dbscan.py
│   │   └── autoencoder.py      # optional, experiment only
│   ├── models/
│   │   ├── baselines.py        # LogReg
│   │   ├── ensembles.py        # RF, XGBoost
│   │   └── registry.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── cost.py             # cost-aware scoring
│   │   ├── shift.py            # distribution shift tests
│   │   └── stability.py        # multi-seed / CV stability
│   ├── explain/
│   │   ├── shap_explainer.py
│   │   └── importance.py
│   ├── pipelines/
│   │   ├── train.py
│   │   └── experiment.py
│   └── api/
│       ├── main.py             # FastAPI app
│       ├── schemas.py
│       ├── routes/
│       │   ├── predict.py
│       │   ├── explain.py
│       │   └── models.py
│       └── deps.py
├── dashboard/                  # React (Vite + TypeScript)
│   ├── src/
│   │   ├── pages/              # Overview, Risk, SHAP Explorer, Model Performance, Experiments
│   │   ├── components/
│   │   ├── api/
│   │   └── hooks/
│   └── package.json
├── experiments/
│   ├── configs/                # YAML per experiment
│   └── runs/                   # outputs (gitignored except summaries)
├── reports/
│   ├── figures/
│   └── tables/
├── models/                     # artifacts (gitignored)
├── scripts/                    # verify helpers: check_repro.py, check_structure.py, check_docs.py
├── tests/
│   ├── leakage/
│   ├── unit/
│   ├── integration/
│   └── api/
└── .github/
    ├── workflows/ci.yml        # lint + type check + tests on every PR
    └── pull_request_template.md
```

## 4.2 Architecture overview

```text
Raw datasets → Validation → Unified schema → Preprocessing Pipeline
      → [Outlier experiment] → Model comparison (simple → complex)
      → Cost-aware selection → Explainability (SHAP)
      → Saved model artifact → FastAPI → React dashboard
```

## 4.3 Technology choices

| Layer | Choice | Reason |
|---|---|---|
| ML | scikit-learn, XGBoost, SHAP, imbalanced-learn | Standard, explainable |
| Data | pandas, pandera | Validation of schemas |
| Tracking | YAML configs + CSV/JSON results (MLflow optional later) | Simplicity |
| API | FastAPI + Pydantic | Matches existing experience |
| Frontend | React + TypeScript + Vite + a chart lib (Recharts) | Matches existing experience |
| Quality | pytest, ruff, mypy (light), pre-commit | Discipline |
| Later | Docker, PostgreSQL, auth, CI/CD, monitoring | Not required for MVP |

## 4.4 Engineering conventions
- Python 3.11+, formatted with ruff, line length 100.
- Conventional commits: `feat:`, `fix:`, `docs:`, `exp:`, `test:`, `refactor:`, `chore:`.
- Branches: `main` (stable), `dev`, `feat/<name>`, `exp/<name>`.
- One experiment = one YAML config + one results folder + one entry in DECISIONS.md if it changes direction.

---

# Part 5 — Dataset strategy

## 5.1 Candidate datasets (verify licenses and current versions before use)
| Dataset | Domain | Notes |
|---|---|---|
| UCI Student Performance | Secondary school, grades | Predicts grades, not dropout; different target |
| UCI Predict Students' Dropout and Academic Success | Higher education, dropout | Best candidate for primary dataset |
| Open University Learning Analytics (OULAD) | Online learning, VLE clicks | Very different structure (relational, behavioral logs) |
| Kaggle engagement/dropout sets | Varies | Check provenance and quality first |

## 5.2 Recommended approach
1. **Primary dataset:** choose one strong dataset with a real dropout/outcome target.
2. Build the full pipeline on it alone first.
3. **Secondary dataset:** only as a separate experiment (RQ2).
4. Merge only if the mapping is defensible. Otherwise do **cross-dataset evaluation** (train on A, test on B) instead of merging. That is often more honest and still gives research value.

## 5.3 Merge protocol (all steps required)
1. **Compatibility check:** same domain, comparable feature semantics, target definition unifiable.
2. **Mapping table** (`docs/DATASET_STRATEGY.md`):

| Dataset A | Dataset B | Unified name | Transform | Notes |
|---|---|---|---|---|
| age | Age | age | none | |
| attendance | attendance_rate | attendance | % → 0–1 | |
| grade | final_score | performance | rescale to 0–1 | different grading systems |
| dropout | status | target | map to binary | document class mapping |

3. **Unify units and definitions** (percent vs fraction, grading scales, status labels).
4. **Add `source_dataset` column.** Use it for analysis, but do not let the model use it as a shortcut feature in the final model (test both ways and report).
5. **Distribution shift check:** per-feature KS test / PSI, plus a domain classifier (can a model tell A from B? AUC near 0.5 = good).
6. **Evaluate:** before merge vs after merge, and cross-dataset tests.
7. **Document** every decision in DECISIONS.md.

## 5.4 Red flags (stop and ask)
- Different target meaning (e.g., grade prediction vs dropout).
- Different populations with no overlapping features beyond 3–4 columns.
- Merge improves metrics only because `source_dataset` leaks the label.
- Sensitive attributes (gender, nationality, etc.): handle under the ethics section, do not silently drop or silently use.

---

# Part 6 — Methodology & cost-aware model selection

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

## 6.4 Explainability
- Global: permutation importance + SHAP summary.
- Local: SHAP for individual students (waterfall/force plot).
- Stability: are top features consistent across seeds/folds?
- Caveat (must appear in the dashboard): *feature contributions describe the model, not causes. They are hypotheses for intervention, not proof.*

## 6.5 Reproducibility
- Global seed in `config.py`; every experiment saves: config, git commit hash, package versions, metrics, figures.
- `make train` reproduces the final model from raw data.

---

# Part 7 — Product spec (FastAPI + React)

## 7.1 API endpoints (MVP)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status |
| GET | `/models` | List models + metadata |
| GET | `/models/{id}/metrics` | Performance + cost info |
| POST | `/predict` | Risk score for one student (validated input) |
| POST | `/predict/batch` | Batch CSV scoring |
| POST | `/explain` | SHAP values for one student |
| GET | `/experiments` | Summary of research results |

Rules: Pydantic schemas, input validation with clear errors, no raw data stored, versioned model artifact loaded at startup.

## 7.2 Dashboard pages
1. **Overview:** project identity, key findings, dataset summary.
2. **Risk Explorer:** list/filter students by risk; drill into one student.
3. **SHAP Explorer:** global importance, local explanation, caveat banner.
4. **Model Performance:** metrics, calibration, performance-vs-cost frontier.
5. **Experiments:** results for RQ1–RQ5 (outliers, merge, simple vs complex).
6. **Methodology:** short explanation of the cost-aware philosophy.

## 7.3 UX principles
- Decision-support first: clear risk levels, reasons, suggested review (never automatic decisions about students).
- Plain language for non-technical staff.
- Show uncertainty and limitations visibly.
- Responsive, accessible, RTL-ready (Arabic option is a nice differentiator for the Algerian/Arab-world context).

## 7.4 Ethics & privacy
- Student data is sensitive: use public datasets only for the prototype.
- No automated high-stakes decisions: the tool supports human review.
- Document bias risks, subgroup performance, and intended-use limits in `docs/ETHICS.md`.

---

# Part 8 — Roadmap & definition of done

## Phase 0 — Bootstrap (day 1–2)
- [ ] Create repo, structure, `.gitignore`, `pyproject.toml`, Makefile, pre-commit.
- [ ] Split this file into the docs listed in Part 0.
- [ ] Initialize `PROJECT_MEMORY.md`, `DECISIONS.md`.
- **Done when:** repo clones and `make setup && make test` runs (even with placeholder tests).

## Phase 1 — Dataset strategy (week 1)
- [ ] Select primary dataset, check license, document provenance.
- [ ] Data audit + schema validation.
- [ ] Shortlist secondary dataset and draft mapping (no merge yet).
- **Done when:** `DATASET_STRATEGY.md` is complete and loaders are tested.

## Phase 2 — Methodology core (weeks 2–3)
- [ ] EDA notebook; leakage review.
- [ ] Preprocessing pipeline + splits.
- [ ] Baseline LogReg → RF → XGBoost.
- [ ] Metrics + stability + cost module.
- **Done when:** model comparison table reproducible with one command.

## Phase 3 — Research value (weeks 3–4)
- [ ] RQ1 outlier experiments.
- [ ] RQ2 merge / cross-dataset experiment + shift report.
- [ ] RQ3 simple vs complex + cost frontier.
- [ ] RQ4–RQ5 SHAP analysis.
- **Done when:** each RQ has a result, a figure, a table, and an honest conclusion (including "no significant effect" when that's the truth).

## Phase 4 — Product (weeks 4–6)
- [ ] FastAPI endpoints + tests.
- [ ] React dashboard pages.
- [ ] Integrate SHAP explorer and performance pages.
- **Done when:** end-to-end demo works locally from a clean clone.

## Phase 5 — Documentation & polish (week 6–7)
- [ ] README with architecture diagram, results, screenshots, limitations.
- [ ] `MODEL_SELECTION.md`, `ARCHITECTURE.md`, `DECISIONS.md` final.
- [ ] Short demo video / GIF; optional technical write-up.
- **Done when:** a stranger can understand, run, and evaluate the project in 15 minutes.

## Phase 6 — Optional production steps
Docker, PostgreSQL, authentication, logging/monitoring, CI/CD, deployment. Not required for MVP.

## Global Definition of Done
- Code runs end-to-end from a clean environment.
- Model selection is justified by the cost-aware rule.
- Explainability is integrated and caveated.
- Dashboard and API match the documented spec.
- README, decisions, and memory are up to date.
- Limitations are stated honestly.

---

# Part 9 — PROJECT_MEMORY.md (initial content)

> Copy this part to `PROJECT_MEMORY.md`. The agent updates it at the end of every session. Keep it short and factual; move long reasoning to DECISIONS.md.

```md
# PROJECT MEMORY — Basira

_Last updated: <date> by <human|agent>_

## 1. Identity
- Name: Basira (بصيرة) — Cost-Aware, Explainable Student Analytics Framework
- Positioning: production-oriented research prototype (NOT production-ready)
- Owner: Youcef
- Stack: Python (scikit-learn, XGBoost, SHAP), FastAPI, React + TypeScript

## 2. Philosophy (do not drift)
- Simple-first; escalate complexity only with justified, measured gain.
- Outlier handling and dataset merging are experiments, not defaults.
- Explain every prediction; no causal claims.
- Honest about small data and limitations.

## 3. Current state
- Phase: 0 (Bootstrap)
- Done: —
- In progress: —
- Next: select primary dataset; create repo structure

## 4. Locked decisions
- D-001: Project name = Basira
- D-002: Primary models = LogReg → RF → XGBoost; Autoencoder optional/last
- D-003: PCA before DBSCAN for anomaly detection; compare with Isolation Forest
- D-004: Merge datasets only as a separate experiment with documented mapping
- D-005: Claim "production-oriented research prototype"

## 5. Open questions
- Which dataset is primary? (candidate: UCI Dropout & Academic Success)
- Is a defensible secondary dataset available, or do we use cross-dataset evaluation only?
- Primary metric: macro-F1 vs recall-at-fixed-precision?
- Cost matrix: use explicit assumptions or relative cost only?

## 6. Known risks
- Small dataset → high variance; always report CIs.
- Data leakage via preprocessing before split.
- Merge may introduce domain shift or label leakage via source column.
- SHAP misread as causality.

## 7. Conventions & commands
- `make setup | test | lint | train | api | dashboard`
- Seeds in `src/basira/config.py`
- Experiments: `experiments/configs/*.yaml` → `experiments/runs/`

## 8. Session log (append newest at top)
- <date> — <what was done> — <what's next> — <blockers>

## 9. Things the agent must not forget
- Ask when unclear. Do not exceed scope. No new deps without logging.
- Test set is locked. Fit preprocessing on train only.
- Update this file before ending a session.
```

---

# Part 10 — DECISIONS.md template (ADR style)

```md
# Decision Log

## D-000 Template
- Date:
- Status: proposed | accepted | superseded
- Context:
- Options considered:
- Decision:
- Consequences / trade-offs:
- Revisit when:

## D-001 Project name: Basira
- Date: <date>
- Status: accepted
- Context: Needed a strong, marketable, meaningful name.
- Options: Basira, Mizan, EduPulse, Nabih
- Decision: Basira (insight/foresight; fits early warning + explainability)
- Consequences: Package `basira`, repo `basira-student-analytics`
- Revisit when: trademark/domain conflict found
```

---

# Part 11 — Plan margin notes (corrections & caveats)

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

# Part 12 — Pitch wording (CV / GitHub / companies)

**GitHub description:**
> Basira — a cost-aware, explainable ML framework for student dropout early-warning, with FastAPI + React decision-support dashboard.

**CV line:**
> Designed and built Basira, an interpretable, cost-aware ML framework for student dropout prediction: leakage-safe pipelines, model-selection methodology (LogReg → RF → XGBoost), outlier and dataset-merge experiments, SHAP explanations, FastAPI + React dashboard.

**Short pitch (EN):**
> Many early-warning systems are either too complex to deploy or too opaque to trust. Basira shows how a simple-first, cost-aware, explainable pipeline can support student risk detection while keeping deployment complexity low.

**Pitch court (AR):**
> بصيرة: منظومة تعلّم آلي مفسَّرة وواعية بالتكلفة، تكتشف خطر تسرّب الطلاب مبكرًا وتشرح كل قرار، وتبدأ بالبساطة ولا تتعقّد إلا عند الحاجة.

**Positioning words to use:** interpretable, cost-aware, reproducible, decision support, research-grade MVP.
**Words to avoid:** production-ready, state-of-the-art, AI-powered magic, guaranteed.

---

# Part 13 — Master Mission Prompt (ONE prompt, given once)

> Give this single prompt to the OpenCode agent (in **Plan** mode first). Everything else lives in the files. After this, you do not feed prompts step by step: the agent works from `docs/ROADMAP.md` and `docs/TASKS.md` under the protocol in Part 15, and stops only at **phase gates** or **blockers**.

```text
You are the lead engineer on Basira. Before doing anything, read in order:
AGENTS.md, BASIRA_PROJECT_BRIEF.md (or the docs split from it), PROJECT_MEMORY.md,
docs/DECISIONS.md, docs/ROADMAP.md, docs/TASKS.md.

Operate under the Autonomous Execution Protocol (Part 15) and the Git Flow (Part 14).
Your loop: pick the next task -> write a short plan -> implement on a feature branch ->
run `make verify` -> self-review against the checklist -> commit -> update PROJECT_MEMORY.md
and TASKS.md -> next task.

Continue through the current phase without asking me, except:
- an ambiguity that changes design, scope, dependencies or data semantics -> ask me (batch questions, don't drip them);
- any "Ask first" item in AGENTS.md;
- a failed verification you cannot fix in 3 attempts -> stop and report;
- the end of a phase -> stop at the Phase Gate and present the gate report.

Start now with Phase 0. Do not start the next phase without my approval at the gate.
```

---

# Part 14 — Git Flow (branches for development, stable, and future SaaS)

## 14.1 Why this matters
The project starts as a **research prototype** and may later become a **SaaS**. The branch model must (a) keep `main` always stable, (b) isolate risky agent work, (c) separate research experiments from product code, and (d) allow a clean transition from prototype to SaaS without rewriting history.

## 14.2 Branch types

| Branch | Lifetime | Purpose | Who may push directly |
|---|---|---|---|
| `main` | permanent | Stable, tagged releases only. Always runnable. | Nobody (PR only) |
| `develop` | permanent | Integration branch for finished features. | Nobody (PR only) |
| `feature/<phase>-<name>` | short | One task/feature, branched from `develop`. | Agent / human |
| `exp/<rq>-<name>` | short | Research experiments (RQ1–RQ5). Merge only the code + summary, not raw outputs. | Agent / human |
| `release/<version>` | short | Stabilization before a tag (docs, version bump, final checks). | Human |
| `hotfix/<name>` | short | Urgent fix from `main`, merged to `main` AND `develop`. | Human |
| `docs/<name>` | short | Documentation-only changes. | Agent / human |

## 14.3 Prototype → SaaS transition ("primary user" branches)
- **Keep one codebase.** Do NOT create one long-lived branch per customer: it becomes unmaintainable (every fix must be merged N times).
- Handle customers/tenants through **configuration and data**, not branches: `config/tenants/<name>.yaml`, feature flags, environment variables.
- Use these extra long-lived branches only if they are really needed:
  - `staging` — auto-deploy target for pre-production testing (from `develop`).
  - `production` — optional pointer to the currently deployed release tag (from `main`).
- Version milestones with tags:
  - `v0.x` = research prototype (current stage)
  - `v1.0` = first stable demo / portfolio release
  - `v2.0` = first SaaS-oriented release (auth, DB, multi-tenant config, Docker, CI/CD, monitoring)
- When the SaaS stage starts: open a decision `D-0xx "Move to SaaS"`, create the milestone, and add the SaaS tasks to the roadmap. No branch rewrite is needed.
- If a real customer needs a private variation, prefer a **separate private repo/fork or plugin layer**, decided case by case in DECISIONS.md.

## 14.4 Workflow
```text
develop ──> feature/p2-preprocessing ──(PR + CI green + review)──> develop
develop ──> release/0.1.0 ──(final checks, changelog)──> main (tag v0.1.0) ──> back-merge to develop
main    ──> hotfix/fix-api-crash ──> main (tag) + develop
```

## 14.5 Rules (the agent must follow)
1. Never commit directly to `main` or `develop`. Never force-push. Never rewrite shared history.
2. One task = one branch = one PR. Branch from the latest `develop`.
3. Commit small and often, with Conventional Commits (`feat:`, `fix:`, `exp:`, `docs:`, `test:`, `refactor:`, `chore:`).
4. Before opening a PR: `make verify` must pass locally.
5. PR template must be filled: what / why / how verified / risks / decision log link.
6. Merge strategy: squash-merge features into `develop`; merge commit for `release/*` into `main`; tag on `main`.
7. `main` is only updated through a `release/*` or `hotfix/*` PR approved by the human.
8. Experiment results (`experiments/runs/`) are not committed; commit the config + a summary markdown in `reports/`.

## 14.6 Branch protection (set on GitHub — human task)
- `main`, `develop`: require PR, require CI status checks, disallow force-push and deletion, require linear history on `develop`.
- Optional: require 1 approval (you) on PRs into `main`.

## 14.7 Local hooks (tool-independent enforcement, works whichever model is used)
- `pre-commit`: ruff, formatting, secret scan, large-file check, block commits on `main`/`develop`.
- `pre-push`: run fast tests (`make verify-fast`), block push to protected branches.
- CI (`.github/workflows/ci.yml`): lint + type check + tests + leakage tests on every PR.

## 14.8 PR template (`.github/pull_request_template.md`)
```md
## What
## Why (link task id from docs/TASKS.md)
## How it was verified (paste `make verify` summary)
## Risks / limitations
## Decision log entry (if direction changed)
## Checklist
- [ ] Verified locally  - [ ] No data leakage  - [ ] No secrets/data committed
- [ ] Docs updated      - [ ] PROJECT_MEMORY.md updated
```

---

# Part 15 — Autonomous Execution Protocol (strict plan + verification + validation)

## 15.1 Principle
A free or cheap model will sometimes ignore text rules. So **trust automated gates, not promises.** The agent proceeds only when machine-checkable checks pass. Rules in AGENTS.md define behavior; `make verify`, hooks, and CI enforce it.

## 15.2 Source of truth files
- `docs/ROADMAP.md` — phases and gates (what, in what order).
- `docs/TASKS.md` — the backlog the agent works from.
- `docs/DECISIONS.md` — why things are the way they are.
- `PROJECT_MEMORY.md` — current state, updated every task.

## 15.3 Task format (`docs/TASKS.md`)
```md
### T-014 Build leakage-safe preprocessing pipeline
- Phase: 2          - Branch: feature/p2-preprocessing   - Status: todo | doing | blocked | done
- Depends on: T-012, T-013
- Goal: ColumnTransformer fitted on train only, saved with the model.
- Inputs: data/processed/train.parquet
- Outputs: src/basira/features/preprocessing.py, tests/unit/test_preprocessing.py
- Acceptance criteria (must be machine-checkable where possible):
  1. Test proves fit is called on train only (no val/test statistics used).
  2. Pipeline is serializable and reloads with identical output.
  3. `make verify` passes.
- Out of scope: feature selection, model training.
- Risks: unseen categories at inference.
```
The agent may **add** new tasks it discovers (status `proposed`), but may only start tasks approved or already in the current phase.

## 15.4 The loop (per task)
1. **SELECT** the next `todo` task in the current phase whose dependencies are done.
2. **PLAN** (in plan mode): write 5–10 lines: approach, files to touch, tests to write, risks. If it needs an "Ask first" item → stop and ask.
3. **BRANCH**: `git switch develop && git pull && git switch -c feature/<phase>-<name>`.
4. **TEST FIRST** (when applicable): write the failing test/acceptance check.
5. **IMPLEMENT**: smallest change that satisfies the acceptance criteria. No scope creep.
6. **VERIFY**: run `make verify` (see 15.5). Fix failures. Max 3 repair attempts, then stop and report.
7. **SELF-REVIEW** with the checklist (15.6). Read your own diff (`git diff develop`).
8. **COMMIT & PR**: Conventional commit, PR using template.
9. **RECORD**: update `docs/TASKS.md`, `PROJECT_MEMORY.md` (state + session log), `docs/DECISIONS.md` if needed.
10. **NEXT** task, or stop at the Phase Gate.

## 15.5 `make verify` (single command the agent must run)
```text
verify = lint + format-check + typecheck + unit tests + integration tests + data/leakage checks + reproducibility check
```
| Check | What it proves |
|---|---|
| `ruff check`, `ruff format --check` | Style and obvious bugs |
| `mypy src/` (lenient config) | Type sanity on core modules |
| `pytest tests/unit tests/integration` | Behavior |
| `pytest tests/leakage` | Preprocessing fitted on train only; no test rows in training; target not in features; `source_dataset` not leaking |
| `pytest tests/api` | Endpoints, schemas, error handling |
| `scripts/check_repro.py` | Same seed + config → same metrics (within tolerance) |
| `scripts/check_structure.py` | Files are in the allowed structure (Part 4); no data/models/secrets tracked by git |
| `scripts/check_docs.py` | PROJECT_MEMORY.md and TASKS.md were updated in this branch |

`make verify-fast` = lint + unit tests (used in pre-push).
The agent may **not** weaken, skip, or delete a check to make it pass. Changing a check requires approval and a DECISIONS entry.

## 15.6 Self-review checklist (agent answers each in the PR)
- [ ] Does the diff only touch what the task needs?
- [ ] Any new dependency? (logged and approved?)
- [ ] Any chance of data leakage? (fit on train only, split before transform)
- [ ] Is the test set untouched?
- [ ] Are seeds, configs, and results saved?
- [ ] Are claims in text/docs backed by a result in `reports/`?
- [ ] Would a new contributor understand this from the docs?

## 15.7 Validation vs verification
- **Verification** = "did we build it right?" → automated gates above.
- **Validation** = "did we build the right thing?" → phase gate review by the human against research questions and product spec.

## 15.8 Phase gates (the agent STOPS here)
At the end of every phase the agent produces `reports/gate_phase_<n>.md`:
1. Tasks completed (ids) and tasks deferred.
2. `make verify` output summary.
3. Key results (tables/figures) and what they mean for each affected RQ.
4. Deviations from the plan + decisions logged.
5. Risks and open questions.
6. Proposed next-phase task list.
Then it waits for human approval: **APPROVED / CHANGES REQUESTED**. No silent phase transitions.

## 15.9 Stop conditions (stop and report instead of continuing)
- 3 failed attempts on the same failing check.
- Requirement ambiguity affecting design, data semantics, or metrics.
- Needing a dependency, folder, schema, or contract change.
- Discovering leakage or a data-quality issue that invalidates earlier results.
- Results contradict a locked decision.
- Anything destructive (delete, rewrite history, overwrite data).

## 15.10 Anti-drift rules
- Re-read AGENTS.md and PROJECT_MEMORY.md at the start of each task (cheap, prevents drift on long sessions).
- Keep context small: finish a task, commit, and update memory before starting the next one. If the session gets long or confused, stop and let the human restart a fresh session; the files carry the state.
- Never "fix" an unrelated problem you notice: add it to TASKS.md as `proposed`.

## 15.11 Honest reporting rules
- Report negative results as clearly as positive ones.
- Never claim a metric you did not compute in this branch with a saved config.
- Flag uncertainty: "verified by tests" vs "assumed".

---

# Part 16 — OpenCode setup & model strategy

## 16.1 File naming (important)
OpenCode reads its rules from **`AGENTS.md`** (and Claude Code from `CLAUDE.md`). So name the governance file `AGENTS.md`, not `AGENTS.md`, and, if you also use Claude Code later, add a one-line `CLAUDE.md` pointing to it. Verify against the current OpenCode docs because naming and config keys change between versions.

## 16.2 Suggested `opencode.json` (adapt to your version)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "instructions": ["AGENTS.md", "PROJECT_MEMORY.md", "docs/DECISIONS.md", "docs/ROADMAP.md", "docs/TASKS.md"],
  "permission": {
    "edit": "allow",
    "bash": {
      "*": "ask",
      "git status*": "allow",
      "git diff*": "allow",
      "git log*": "allow",
      "git switch*": "allow",
      "git add*": "allow",
      "git commit*": "allow",
      "make verify*": "allow",
      "pytest*": "allow",
      "ruff*": "allow",
      "git push*": "ask",
      "git merge*": "ask",
      "git reset --hard*": "deny",
      "git push --force*": "deny",
      "rm -rf*": "deny",
      "pip install*": "ask",
      "npm install*": "ask"
    }
  }
}
```
The key idea: routine safe commands are automatic; anything that installs, pushes, merges, or deletes asks you first.

## 16.3 Model strategy (Plan vs Build vs Review)
| Role | What it does | What matters | Suggested choice |
|---|---|---|---|
| **Plan** (think) | Reads docs, plans tasks, designs experiments, reviews results | Reasoning, instruction-following, long context | Strongest model you can access |
| **Build** (implement) | Writes code/tests inside a narrow task | Speed, code quality; safe because gates verify | A good, cheaper/faster model is fine |
| **Review** (optional) | Reads the diff, looks for leakage and scope creep | A *different* model than the one that built | Different family from Build |

- Do the expensive thinking once (plan, decisions, gate reviews), and let a cheaper model do repetitive implementation inside strict tasks + `make verify`.
- Using a different model as reviewer catches errors that the builder model is blind to.
- **Do not choose by model name alone.** Run the same small task (e.g., T-001 of Phase 0 and one preprocessing test) with 2–3 candidates and compare: passes `make verify` on first try? respects scope? asks good questions? needed fewer interventions? Keep the winner for Build, and write the result in DECISIONS.md.
- **Privacy:** free tiers may log prompts or use them for training. This project uses public datasets, so that is acceptable, but never put secrets, `.env` contents, or private data in a session.
- Free models change often and vary in how well they follow long rule files. That is exactly why the rules are backed by hooks, CI, and `make verify`.

## 16.4 Recommended session routine
1. Start a fresh session per phase (state lives in the files, not in the chat).
2. Plan mode: agent reads files, proposes the phase plan; you approve once.
3. Build mode: agent runs the loop in Part 15 on its own.
4. At the gate: switch to Plan/Review model for the gate report, then you approve.
5. Between sessions: only `PROJECT_MEMORY.md` + `TASKS.md` carry context.

---

# Appendix A — .gitignore essentials

```text
data/raw/
data/interim/
data/processed/
models/
experiments/runs/
.env
__pycache__/
.ipynb_checkpoints/
node_modules/
dist/
.venv/
*.pkl
*.joblib
```

# Appendix B — Experiment config template

```yaml
experiment_id: rq1_outliers_iforest_v1
seed: 42
dataset: uci_dropout
split: {type: stratified, test_size: 0.2, val_size: 0.2}
preprocessing: {numeric: standard, categorical: onehot, impute: median}
outlier: {method: isolation_forest, contamination: 0.05, action: flag}   # flag | remove | none
model: {name: random_forest, params: {n_estimators: 300, class_weight: balanced}}
metrics: [macro_f1, balanced_accuracy, pr_auc, recall_at_precision_0.7, brier]
repeats: 5
```

# Appendix C — Pre-commit checklist for every PR

- [ ] Tests pass, lint clean.
- [ ] No data leakage introduced (preprocessing fitted on train only).
- [ ] No secrets or data files committed.
- [ ] Decision logged if direction changed.
- [ ] PROJECT_MEMORY.md updated.
- [ ] README/docs updated if behavior changed.
