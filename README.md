# Basira — Cost-Aware, Explainable Student Analytics

[![CI](https://img.shields.io/github/actions/workflow/status/saoula2026/basira-student-analytics/ci.yml?branch=develop&label=CI)](https://github.com/saoula2026/basira-student-analytics/actions)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Basira (بصيرة)** — Arabic for *insight / foresight*. The name is the mission: see risk
> early, and understand *why* — without pretending the model knows more than it does.

Basira is a research-oriented machine-learning project for early student-dropout
risk detection, built as a **production-oriented research prototype** (never
"production-ready"). It pairs a leakage-safe, cost-aware modelling methodology
with a FastAPI + React decision-support dashboard (English/Arabic, RTL, light/dark).

> The datasets available are limited in size, so this project does not claim
> industrial-scale performance. It demonstrates a robust, interpretable, and
> cost-aware ML methodology that can be transferred to an institution's own data.
> — *Basira brief, honest positioning statement*

**Status:** Phases 0–5 complete. Phase 4 **APPROVED** by the owner (2026-11-14);
the V2 research track (train-only nested evaluation) and Phase 5 documentation/QA
pass are complete. Results below always state their evaluation protocol.

![Predict — submitted result: 20.0% estimated dropout risk, below the demo cutoff](assets/screenshots/phase5_predict_en.png)

## Why Basira exists — the philosophy

Educational institutions need early-warning systems, but most ML solutions are
either too complex to deploy and justify, or too opaque to trust. Datasets are
also small and heterogeneous. Basira was built around five commitments, kept
from the first project brief to the final code:

1. **Simple-first.** Start with a baseline. Escalate only if the gain is meaningful.
2. **Cost-aware.** Every extra model must justify its cost: training time, inference
   time, maintenance, interpretability loss.
3. **Explainable.** Every prediction can be explained to a non-technical decision-maker.
4. **Honest.** We claim "production-oriented research prototype", never "production-ready".
   We state dataset limits openly.
5. **Spec-first.** Think slow, move fast. Specs and decisions are written before code.

Three tensions run through every experiment in this repository:

- **Performance vs. complexity.** A model that is 0.2 points better and 4,000× larger
  (Random Forest serialized ≈37.9 MB vs Logistic Regression ≈8.9 KB here) has not
  earned its place. Basira selects models by a cheapest-within-1-std rule, not by
  leaderboard order.
- **Explanation vs. causation.** SHAP explains the *model*, in per-model units. It is
  attribution, never evidence that intervening on a feature would change an outcome.
  Every explanation surface in the product says so.
- **Prediction vs. decision.** A probability estimates risk; a threshold is a policy
  choice made by a human. The product keeps them separate — the demo cutoff is
  labelled a policy, near-threshold scores are flagged as uncertain, and no
  subgroup-specific thresholds are applied anywhere.

## Research questions

| ID | Question | What we did | Honest answer |
|---|---|---|---|
| RQ1 | Does outlier removal improve performance and stability? | Isolation Forest & PCA+DBSCAN vs none, train-fold-only detectors | **No.** All policies within fold noise; removal is an experiment, not a default |
| RQ2 | Does merging datasets improve generalization? | Cross-dataset evaluation (UCI ↔ OULAD), no merge | Transfer drops modestly (zero-shot macro-F1 0.802 vs within 0.815) with **poor calibration** (ECE 0.108); merging was rejected in favour of honest cross-evaluation |
| RQ3 | Is a simple model sufficient, and at what cost? | LogReg → Random Forest → XGBoost performance-vs-cost frontier | **Logistic Regression selected.** Complex models' gains stayed within uncertainty while costing orders of magnitude more |
| RQ4 | Which features drive the model's scores, and are they stable? | SHAP global importance + refit/bootstrap/CV-fold stability | First-semester approved units dominate; rankings stable (first-semester performance is genuinely predictive — and non-causal) |
| RQ5 | Can explanations support decision-makers? | Outcome-free local cases (selected by predicted score only) | Useful for *verification prompts* (check the record), not as intervention effects |

## The research journey — including what didn't work

Basira evolved through investigation, comparison, and documented negative results.
Three episodes capture the project's character:

**The Scholarship Holder investigation.** The fairness screen found dropout recall
of 0.454 for scholarship holders vs 0.848 for non-holders (train out-of-fold).
Instead of reaching for a threshold fix, we diagnosed first: within-holder ranking
is genuinely weaker (ROC-AUC ≈0.83 vs ≈0.94, for *every* model family), holder
dropouts' median score is 0.376 vs 0.972, and calibration has a poor tail
(MCE 0.315). We then tested the obvious temptation — **removing the Scholarship
Holder feature**. It narrows the recall gap (−0.395 → −0.326) and raises holder
recall (0.454 → 0.509), but costs overall macro-F1 (0.878 → 0.872) and holder
precision (0.790 → 0.625), and deleting a group-defining feature to chase parity
is a policy decision, not a modelling trick. It was **not adopted as a fix**, and
the gap remains disclosed in the product as unresolved (decision D-026). Later,
class weighting, tuning, and cross-fitted calibration were all tested under an
equal-budget nested protocol — none closed the gap, because the limitation is in
the ranking itself, not the operating point.

**Encoding and validity audits.** A feature-validity audit showed zero
first-semester grades are heterogeneous (100% dropout when enrolled-but-never-assessed
vs 41.7% graduate when never enrolled), that `International` is perfectly redundant
with nationality, and that curricular counters form a correlated block. The refined
encoding this motivated (single-column binaries, ordinal application order,
redundant feature excluded; width 234 → 220) was adopted only after winning on
training CV under a pre-registered rule — and weaker ideas from the same audit
(participation ratios, macro indicators) were tested and **not** adopted.

**V2: complexity on trial.** The second research track re-asked the hard questions
leak-free — persisted out-of-fold predictions, cross-fitted calibration, equal-budget
model comparison with paired bootstrap CIs, formalized OULAD transfer, measured
robustness. Its headline is a negative result, reported as such: **no tested
intervention earned adoption over baseline Logistic Regression** (all paired
macro-F1 CIs cross zero; the sole CI-supported gain, calibrated-RF Brier score,
was rejected on cost). Robustness probing also found a real product hazard —
inputs with every categorical value unseen previously scored ≈0 silently — which
is now surfaced explicitly in the API contract instead of hidden.

## Results (with their protocols)

| Claim | Number | Protocol |
|---|---|---|
| Selected model | Logistic Regression (RQ3 cost rule) | Cheapest within 1 std of best CV macro-F1 |
| Historical test macro-F1 | ≈0.891 (LR/RF/XGB indistinguishable) | Locked 726-row set — **now classified potentially compromised/uncertain** after repeated V1 scoring; not a pristine test set (D-025) |
| Train-OOF macro-F1 (V2 reference) | 0.878 | 5-fold OOF, locked training split only |
| Zero-shot transfer UCI→OULAD | macro-F1 0.802, ECE 0.108 | 5 harmonized features, student-disjoint OULAD test; probabilities do **not** transfer-calibrated |
| Scholarship-holder recall gap | 0.454 vs 0.848 (unresolved) | Train OOF, shared 0.5 threshold; disclosed in product |
| Model costs (full-train refits) | LR 8.9 KB · XGBoost 461 KB · RF 37.9 MB | Measured on the lab machine; single-machine figures |

## Dashboard

![Overview](assets/screenshots/phase5_overview_en.png)
![Performance](assets/screenshots/phase5_performance_en.png)
![Explanations](assets/screenshots/phase5_explanations_en.png)

The dashboard is bilingual (English/Arabic with full RTL), light/dark aware, and
designed for human review: scores are associational estimates with explicit
caveats, near-threshold uncertainty is flagged, unsupported inputs are surfaced,
and the fairness gap is disclosed next to every score. The Predict result shown at the top of this README is captured from the same live session. Additional captures
(Arabic RTL, dark theme, mobile) are in [`assets/screenshots/`](assets/screenshots/).

## Architecture

```mermaid
flowchart LR
  A[UCI #697 raw CSV<br/>local · CC BY 4.0] --> B[Schema validation]
  B --> C[30-feature prediction point<br/>end of 1st semester]
  C --> D[Stratified split · seed 42<br/>hash-verified]
  D --> E[Train-only preprocessing]
  E --> F[LogReg to RF to XGBoost<br/>cost-aware selection]
  F --> G[SHAP attribution<br/>non-causal]
  F --> H[FastAPI + React dashboard<br/>EN/AR · RTL · light/dark]
  I[OULAD] -.->|cross-dataset eval only, never merged| F
```

```text
UCI #697 (raw CSV, local) ──► schema validation ──► 30-feature prediction point
  (end of 1st semester; 2nd-semester columns excluded by construction)
        │
        ├─► stratified split (seed 42; train/test hashes verified)
        ├─► train-only preprocessing pipeline (impute → encode → scale)
        ├─► LogReg → Random Forest → XGBoost, cost-aware selection
        ├─► SHAP attribution (per-model units, normalized shares)
        └─► FastAPI (report tables + train-only predictor)
                    │
                    └─► React dashboard (EN/AR · RTL · light/dark)
                         Overview · Performance · Explanations · Predict
```

Cross-dataset evaluation (OULAD, CC BY 4.0) is a separate transfer protocol —
**datasets are never merged** (D-004/D-016). Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md),
[`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), [`docs/MODEL_SELECTION.md`](docs/MODEL_SELECTION.md).

## Quickstart

```bash
make setup      # uv-managed Python 3.12 venv + dev dependencies
make verify     # lint + format + typecheck + structure/docs/secrets checks + full tests
```

Full product demo:

```bash
uv pip install -e ".[dev,ml,api]"   # FastAPI/uvicorn/scikit-learn/XGBoost/SHAP extras
# Place the UCI #697 dataset CSV (DOI 10.24432/C5MC89, CC BY 4.0) at:
#   data/raw/uci_697/data.csv       (gitignored; provenance in docs/DATASET_STRATEGY.md)
make api          # terminal 1 → http://127.0.0.1:8000/health
make dashboard    # terminal 2 → http://127.0.0.1:5173
```

Read endpoints serve committed report tables, so they work without raw data;
`POST /api/v1/predict` additionally needs the local UCI CSV and the `ml` extra.
Executed research notebooks (EDA → modelling → evaluation → robustness/transfer →
explainability/fairness) run via `make notebooks` (needs `.[dev,ml]` + local CSV).

## Repository layout

```text
src/basira/     Python package: data, features, pipelines, models, evaluation,
                explain (SHAP), reporting, api
dashboard/      React + TypeScript frontend (Vite)
experiments/    YAML experiment configs (run outputs are gitignored)
notebooks/      Executed narrative research workspace
docs/           architecture, methodology, dataset strategy, decisions, ethics
assets/         README screenshots
tests/          unit | integration | leakage | api
scripts/        verification checks and experiment runners
```

## Limitations — stated plainly

- Small public datasets (3,630 primary rows); wide uncertainty, no institution-level
  performance claims. The locked 726-row set is potentially compromised/uncertain (D-025).
- The scholarship-holder recall gap is **unresolved** under every tested strategy;
  it is disclosed in the product and blocks any advisor-facing fairness claim (D-026).
- Transfer probabilities do not carry across datasets (zero-shot ECE 0.108), and two
  of five harmonized OULAD mappings are low-confidence constructs.
- The backend does not range-reject numeric inputs (frontend range warnings only);
  unseen categorical codes are encoder-ignored but surfaced as `unsupported_features`.
  A few legitimate full-data codes are absent from locked-train support.
- SHAP is model attribution, not causality. Scores support human review; they must
  never trigger automated high-stakes decisions about students.

## Documentation

| Document | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | System design and module map |
| [Methodology](docs/METHODOLOGY.md) | Leakage-safe pipeline, metrics, reproducibility |
| [Dataset strategy](docs/DATASET_STRATEGY.md) | UCI #697 primary, OULAD transfer-only, provenance |
| [Model selection](docs/MODEL_SELECTION.md) | Cost-aware escalation rule and measured outcomes |
| [Research questions](docs/RESEARCH_QUESTIONS.md) | RQ1–RQ5 and required evidence |
| [Product spec](docs/PRODUCT_SPEC.md) | API endpoints and dashboard pages |
| [Decisions](docs/DECISIONS.md) | D-001…D-026 — the project's decision record |
| [Ethics](docs/ETHICS.md) | Privacy, fairness, intended use |
| [Roadmap](docs/ROADMAP.md) | Phases and definitions of done |

## Citation

If you use Basira in research, please cite the software via [`CITATION.cff`](CITATION.cff)
(GitHub's *Cite this repository* button reads it). No DOI has been assigned;
please do not invent one — cite the repository and version (v0.2.0) instead.

## License

MIT — see [`LICENSE`](LICENSE). Datasets remain under their own CC BY 4.0 licenses
with attribution in [`docs/DATASET_STRATEGY.md`](docs/DATASET_STRATEGY.md).

## Creator & contact

Designed and built by **A.Y.SAOULA**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/aysaoula/)
[![Website](https://img.shields.io/badge/website-saoula.tech-2563eb?style=for-the-badge&logo=globe&logoColor=white)](https://saoula.tech/)

Questions about the research, the methodology, or collaboration are welcome via
[LinkedIn](https://www.linkedin.com/in/aysaoula/) or my [website](https://saoula.tech/).
