# P3.2 — Hybrid research workspace

_Owner-requested remediation Part 6. Date: 2026-12-14._

Two deliverables: (1) the repeated runner CLI boilerplate now lives once in
`src/basira/cli_common.py`; (2) a five-notebook narrative workspace backed by library calls
and YAML configs, executed via `make notebooks` while `make verify` only checks the
committed artifacts (fast and green).

## 1. CLI deduplication

`src/basira/cli_common.py` provides:

- `resolve_path` — ROOT-relative path resolution (unchanged semantics).
- `load_yaml_config` — YAML mapping loading with validation.
- `config_hash` — canonical YAML SHA-256 (identical values to the former per-script copies).
- `build_standard_parser` — the standard `--config/--data/--phase2-run/--out-dir` family,
  with optional arguments omittable per runner.
- `resolve_standard_paths` — config + CLI overrides + default
  `experiments/runs/{experiment_id}-seed{seed}` output directory (`StandardPaths` dataclass).
- `write_json` — indented JSON result writing (also replaces the multiline
  `json.dumps` blocks in the uncertainty and validity runners).
- `markdown_table` — small GitHub-flavoured table renderer for report code.

All nine experiment runners (`run_phase2`, `run_rq1_outliers`, `run_rq2_cross_dataset`,
`run_rq3_cost`, `run_rq4_shap`, `run_phase4_fairness`, `run_p2_validity`,
`run_p2_uncertainty`, `run_p3_encoding`) keep a thin `_parse_args` wrapper and their domain
`run()` logic; per-script report renderers stay (their tables are domain-specific), only the
shared mechanics moved.

**Verified fact:** after migration, `make uncertainty` was rerun end-to-end and its tables
and figures are byte-identical to the committed Part 5 outputs; every migrated script's
`--help` exits 0. No result, config schema, or CLI contract changed.

## 2. Notebook workspace

| Notebook | Role | Fitting |
|---|---|---|
| `01_eda.ipynb` (existing) | Data audit + EDA + leakage review | none (existing guard: exactly 3 figures) |
| `02_modeling.ipynb` | Locked-split refits, refined-vs-legacy width, CV stability chart | train rows only |
| `03_evaluation_and_uncertainty.ipynb` | Committed CIs/paired differences; train-OOF calibration + threshold demos via `reporting.plots` | train OOF only |
| `04_robustness_and_transfer.ipynb` | RQ1/RQ2/encoding tables with CI charts | none (committed tables) |
| `05_explainability_and_fairness.ipynb` | LR SHAP on a training sample via `explain.shap_analysis`; committed fairness screen | train rows only |

Conventions kept from `01_eda.ipynb`: project kernel via `JUPYTER_PATH`
(`make notebook` still executes 01 alone; new `make notebooks` executes all five in place),
`basira.config.ROOT`-anchored paths, YAML configs loaded through `cli_common`, findings
labelled Verified fact / Observation, non-causal caveats on SHAP/fairness cells.
One implementation note: `reporting.plots` forces the Agg backend, so notebook figures are
saved to a temporary PNG and displayed (the `01_eda` pattern) instead of `plt.show()`.

**Guard:** `tests/unit/test_notebook_artifacts.py` now parametrizes all five notebooks —
complete set present, every code cell executed, no error/stderr outputs, at least one inline
figure each (01 keeps its exact-three assertion). `make verify` never executes notebooks.

## 3. Limitations

- Notebooks 02/03/05 need the local raw CSV and the `ml` extra to re-execute; browsing the
  committed outputs needs neither.
- Notebook 05's SHAP demo uses training rows for brevity; the authoritative RQ4 analysis
  remains `reports/rq4_shap.md`.
- Renderers that are genuinely domain-specific were intentionally not forced into a generic
  framework; only shared mechanics were deduplicated.
- This remains a research prototype, not a production decision system.

## 4. Verification

- New unit tests: `test_cli_common.py` (10 passed) and the extended notebook guard
  (12 tests across all five notebooks).
- All nine migrated runners: `--help` exits 0; `run_phase2` covered by the synthetic
  integration test; `make uncertainty` rerun after migration produced byte-identical
  tables/figures in `reports/`.
- `make notebooks` executed all five notebooks successfully (project kernel via
  `JUPYTER_PATH`); one failure mode was found and fixed during development —
  `plt.show()` emits no inline figure under the Agg backend forced by
  `reporting.plots`, so notebook figures use the save-and-display pattern.
- `make verify` exit 0: ruff/format/mypy clean, structure/docs/secrets/repro/config
  checks pass, pytest **218 passed** (one unrelated Starlette deprecation warning).
  Notebooks are never executed by verify; runtime stays ~30 s.
