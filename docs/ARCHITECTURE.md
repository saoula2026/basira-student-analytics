# Architecture

> Source: `BASIRA_PROJECT_BRIEF.md` (Part 4), split during Phase 0 on 2026-12-12. LLM boundary and model-agnostic revision added below.

## 0. LLM Boundary — Model-Agnostic Hybrid Architecture (D-006)

- **OpenCode is the exclusive gateway and control plane** for every LLM interaction in this
  project: Plan, Build, Review, Research, and any auxiliary agent work.
- **The `basira` application code must never depend on a provider, model name, endpoint, or
  API key.** No LLM SDK imports in `src/basira/`; no model identifiers in application logic.
- **Model and provider registration lives in OpenCode configuration** (machine-level
  `~/.config/opencode/opencode.jsonc` for providers/credentials, project `opencode.json` for
  agents and permissions). The OpenCode config is the source of truth.
- **Documentation is catalog, not configuration:** `docs/MODEL_PROVIDERS.md` and
  `docs/CREDENTIALS.md` describe inventory, capabilities, costs, recommendations, fallbacks,
  and credential handling; they never contain secrets.
- **Providers are replaceable.** Catalog providers (OpenCode Zen, OpenRouter, DeepSeek, Google,
  OpenAI, Anthropic, others via models.dev) and custom OpenAI-compatible endpoints (llama-swap,
  gateways) can be added, removed, or swapped without touching application code.
- **Quality-first:** complex coding, architecture, debugging, and reasoning tasks use capable
  models. OpenCode has no automatic complexity-based router, so routing is implemented with
  documented agent defaults, manual session switching, and a strict escalation policy
  (`docs/MODEL_PROVIDERS.md`). Never auto-downgrade a complex task to a weak model.
- **Local inference is optional** (llama-swap lifecycle-managed, one model at a time). Cloud
  execution stays primary on the lab's 5.2 GB RAM / no-GPU hardware.
- **Security:** credentials come only from environment variables or referenced files; they are
  never committed, logged, or written into this repository.

The ML core (data pipeline → model comparison → SHAP → FastAPI → dashboard) is independent of
this boundary. Basira is a research prototype; it is not "production-ready".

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
├── notebooks/                 # executed narrative workspace (make notebooks)
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb
│   ├── 03_evaluation_and_uncertainty.ipynb
│   ├── 04_robustness_and_transfer.ipynb
│   └── 05_explainability_and_fairness.ipynb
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
