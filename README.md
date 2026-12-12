# Basira — Cost-Aware, Explainable Student Analytics Framework

> **Basira (بصيرة)** — "See risk early. Explain every decision. Spend only the complexity you need."

Basira is an interpretable, cost-aware machine-learning framework for early student-dropout
risk detection, paired with a FastAPI + React decision-support dashboard. It is a
**production-oriented research prototype** — not "production-ready" — built on public datasets
with honest reporting of limits.

**Status:** Phase 0 bootstrap — scaffold, docs, governance, OpenCode configuration, and
verification tooling are in place (gate report pending). Research core starts in Phase 1.

## Why Basira

Educational institutions need early-warning systems, but most ML solutions are either too
complex to deploy and justify, or too opaque to trust. Basira focuses on a methodology:

- **Simple-first:** start with a regularized Logistic Regression; escalate only with a measured,
  cost-justified gain.
- **Cost-aware:** every extra model must justify training time, inference time, maintenance, and
  interpretability loss. Results include a performance-vs-cost frontier.
- **Explainable:** permutation importance and SHAP explanations (with explicit causal caveats).
- **Honest:** small public datasets, reported confidence intervals, stability checks, and
  negative results stated plainly.

## Research questions

| ID | Question |
|---|---|
| RQ1 | Does outlier removal improve performance and stability? |
| RQ2 | Does merging educational datasets improve generalization (or is cross-dataset evaluation more honest)? |
| RQ3 | Is a simple model sufficient compared with complex models, at what cost? |
| RQ4 | Which features drive dropout risk, and are they stable? |
| RQ5 | Can SHAP produce actionable insights for decision-makers (as hypotheses, not causes)? |

Details: [`docs/RESEARCH_QUESTIONS.md`](docs/RESEARCH_QUESTIONS.md).

## Architecture

```text
Raw datasets → Validation → Unified schema → Preprocessing Pipeline (fit on train only)
      → [Outlier experiment] → Model comparison (LogReg → RF → XGBoost)
      → Cost-aware selection → Explainability (SHAP)
      → Saved model artifact → FastAPI → React dashboard
```

**LLM boundary (D-006):** OpenCode is the exclusive gateway for all LLM interactions
(Plan/Build/Review/Research). The `basira` package contains no provider SDK, model name,
endpoint, or API key. Providers and models are registered only in OpenCode configuration;
`docs/MODEL_PROVIDERS.md` and `docs/CREDENTIALS.md` are catalogs, not configuration. Local
inference via llama-swap is optional (lab: 5.2 GB RAM, no GPU).

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quickstart

```bash
make setup     # uv-managed Python 3.12 venv + dev dependencies
make test      # unit, integration, leakage, API tests
make verify    # lint + format + typecheck + docs/structure/secrets/repro/config checks + tests
```

Optional local inference (requires an approved llama.cpp install and model):

```bash
make swap-up   # start llama-swap with config/llama-swap/config.yaml
make verify
```

## Repository layout

```text
src/basira/        Python package (data, features, anomaly, models, evaluation, explain, api)
tests/             unit | integration | leakage | api
experiments/       YAML configs (runs are gitignored)
docs/              research, architecture, methodology, governance, provider/credential catalogs
dashboard/         React + TypeScript (Phase 4)
scripts/           verification and bootstrap helpers
reports/           figures, tables, gate reports
```

## Governance

- [`AGENTS.md`](AGENTS.md) — agent rules, skills policy, LLM/provider policy, verification gates
- [`docs/AGENT_PROTOCOL.md`](docs/AGENT_PROTOCOL.md) — autonomous loop + phase gates
- [`docs/GIT_FLOW.md`](docs/GIT_FLOW.md) — branches, Conventional Commits, PR rules
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — D-001 … D-008
- [`PROJECT_MEMORY.md`](PROJECT_MEMORY.md) — current state and session log

## Documentation

| Document | Contents |
|---|---|
| [Research questions](docs/RESEARCH_QUESTIONS.md) | RQ1–RQ5 and required evidence |
| [Dataset strategy](docs/DATASET_STRATEGY.md) | candidates, merge protocol, red flags |
| [Methodology](docs/METHODOLOGY.md) | pipeline, metrics, explainability, reproducibility |
| [Model selection](docs/MODEL_SELECTION.md) | cost-aware escalation rule (ML, not LLM) |
| [Product spec](docs/PRODUCT_SPEC.md) | API endpoints and dashboard pages |
| [Roadmap](docs/ROADMAP.md) | phases and definition of done |
| [OpenCode setup](docs/OPENCODE_SETUP.md) | gateway config, agents, session switching |
| [LLM providers](docs/MODEL_PROVIDERS.md) | inventory, capabilities, routing, fallbacks |
| [Credentials](docs/CREDENTIALS.md) | env/file secrets, multi-key, rotation |
| [Ethics](docs/ETHICS.md) | privacy, fairness, intended use |
| [Plan margin notes](docs/PLAN_MARGIN_NOTES.md) | corrections and caveats on the plan |
| [QA reports](docs/QA_REPORTS.md) | evidence-backed JSON + HTML verification reports |

## Limitations

- Public datasets are small; results do not imply institution-level performance.
- SHAP describes model behavior, not causes; explanations are hypotheses for intervention.
- The dashboard supports human review; it must not trigger automated high-stakes decisions.
- Local LLM inference on the lab is slow and optional; cloud models are the primary path.

## License

MIT — see [`LICENSE`](LICENSE).
