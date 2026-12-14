# Basira — Cost-Aware, Explainable Student Analytics Framework

> **Basira (بصيرة)** — "See risk early. Explain every decision. Spend only the complexity you need."

Basira is an interpretable, cost-aware machine-learning framework for early student-dropout
risk detection, paired with a FastAPI + React decision-support dashboard. It is a
**production-oriented research prototype** — not "production-ready" — built on public datasets
with honest reporting of limits.

**Status:** Phases 0–4 complete — **Phase 4 APPROVED by owner 2026-12-14**
(`reports/gate_phase_4.md` closure note); V2 research track complete (D-025,
`reports/v2_final_execution_report.md`); Phase 5 documentation polish complete (this tree).
Phase 4 approval is separate from any merge/release decision; no merge has been performed.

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

## Results (headline, with caveats)

Full evidence: `reports/gate_phase_4.md`, `reports/v2_*.md`, `reports/v2_final_execution_report.md`.

- **V1 (Phases 2–3):** Logistic Regression selected under the
  cheapest-within-1-std cost rule (RQ3). Historical locked-test macro-F1 ≈ 0.891
  (LR/RF/XGBoost 0.891–0.894, CIs overlapping). RQ1: outlier removal — no gain beyond
  fold noise. RQ2: OULAD transfer drops modestly, no merge (D-016). RQ4/RQ5: SHAP
  stable, first-semester approved units dominant, non-causal caveats throughout.
- **Evaluation integrity caveat:** the 726-row locked set was scored repeatedly in
  V1 and is now classified **potentially compromised / uncertain** (D-025). It is
  not a pristine untouched test set, and no V2 number uses it.
- **V2 (train-only nested/cross-fitted OOF):** no intervention (class weighting,
  6-candidate tuning, cross-fitted Platt calibration, encoding variants) earned
  adoption over baseline LR — all paired macro-F1 CIs cross zero. The scholarship-
  holder recall gap persists under every strategy (within-holder ranking
  limitation; see `reports/v2_fairness_diagnosis.md` and D-026).
- **Transfer:** zero-shot UCI→OULAD macro-F1 0.802 (within-OULAD 0.815) but poor
  transfer calibration (ECE 0.108); diagnostic target recalibration barely helps.
- **Robustness:** graceful degradation to 10% input noise; unseen categories are
  scored-but-surfaced via the Stage H predict contract (`unsupported_features`).

## Dashboard screenshots

Captured from the live demo (current HEAD; see Phase 5 report for capture protocol):

![Overview (EN)](reports/figures/phase5_screenshots/phase5_overview_en.png)
![Performance (EN)](reports/figures/phase5_screenshots/phase5_performance_en.png)
![Explanations (EN)](reports/figures/phase5_screenshots/phase5_explanations_en.png)
![Predict (EN)](reports/figures/phase5_screenshots/phase5_predict_en.png)

Additional captures (Arabic RTL, dark theme, mobile) live alongside these files in
`reports/figures/phase5_screenshots/`.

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

Full product demo (API + dashboard):

```bash
uv pip install -e ".[dev,ml,api]"   # FastAPI/uvicorn/sklearn/SHAP extras
# place the UCI #697 CSV at data/raw/uci_697/data.csv (gitignored; see docs/DATASET_STRATEGY.md)
make api          # terminal 1: http://127.0.0.1:8000/health
make dashboard    # terminal 2: http://127.0.0.1:5173 (npm install + Vite dev server)
make dashboard-build  # production build/typecheck only (dashboard/dist, gitignored)
```

Read endpoints serve the committed `reports/tables/*.csv` artefacts, so they work without raw
data; `POST /api/v1/predict` additionally needs the local UCI CSV and the `ml` extra.

Research notebooks (need `.[dev,ml]` and the local raw CSV to execute):

```bash
make notebook   # executes notebooks/01_eda.ipynb (data + EDA) in the project venv
make notebooks  # executes the full workspace: 01 EDA, 02 modeling, 03 evaluation/uncertainty,
                # 04 robustness/transfer, 05 explainability/fairness (outputs committed)
```

`make notebook` sets `JUPYTER_PATH` so the notebook uses the project kernel. Opening it with the
system Python kernel fails by design with a message telling you to use `make notebook`; do not
"fix" it by installing the project into the system interpreter.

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
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — D-001 … D-026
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
- The 726-row locked set is classified potentially compromised / uncertain (D-025);
  V2 evidence is train-only nested OOF, not fresh test-set evidence.
- Scholarship-holder dropout recall is materially lower than non-holders (train OOF
  0.454 vs 0.848) under every tested strategy; this gap is disclosed in the product
  and is **not resolved** (see D-026). No per-group thresholds are applied.
- Transfer probabilities do not carry to OULAD (zero-shot ECE 0.108); ranking
  transfers better than calibrated probabilities, and two of five harmonized
  mappings are low-confidence.
- Backend does not range-reject numeric inputs (frontend range warnings only);
  unseen categorical codes are ignored by the encoder but now surfaced as
  `unsupported_features`. Some full-data codes are absent from locked-train support.
- SHAP describes model behavior, not causes; explanations are hypotheses for intervention.
- The dashboard supports human review; it must not trigger automated high-stakes decisions.
- Local LLM inference on the lab is slow and optional; cloud models are the primary path.

## License

MIT — see [`LICENSE`](LICENSE).
