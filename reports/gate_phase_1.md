# Phase 1 Gate Report — Dataset Strategy

- Date: 2026-12-12
- Branch: local `develop`
- Status: **PASS — APPROVED by owner 2026-12-12; Phase 2 may start**
- Scope: Phase 1 only (dataset selection, audit, loaders, mapping draft). No Phase 2 work started.

The exact commit verified by a clean clone is printed in the T-105 captured evidence
(`reports/qa/qa_report.json` / `.html`). This report is committed after that verification; it is
included in the clone only if the clean-clone output says so.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-101 Primary dataset selection | UCI #697, CC BY 4.0, binary Dropout vs Graduate (n=3,630) | `docs/DATASET_STRATEGY.md` §5.5; D-009 |
| T-102 Data audit + schema validation | 4,424 x 37; 0 missing, 0 duplicates, no constants; strict pandera schema | `reports/data_audit_uci697.json`; `src/basira/data/schema.py` |
| T-103 Unified schema and loaders | Typed loader/mapping/validation APIs; label-level leakage-safety tests; fixed sample hash | `src/basira/data/{loaders,mapping,validation}.py`; `tests/unit/` |
| T-104 Secondary dataset mapping draft | OULAD shortlisted for cross-evaluation only; target/feature mapping and leakage review | `docs/DATASET_STRATEGY.md` §5.8 |
| T-105 Phase 1 gate verification | Full verify, clean-clone verify, data-audit reproduction, QA integrity | `reports/qa/qa_report.*` |

QA evidence is consolidated in `reports/qa/qa_report.json` and rendered to
`reports/qa/qa_report.html`. Records T-101…T-105 are `PASS`; each status is derived from captured
exit codes, and a report cannot claim PASS with a FAIL check. T-105 verifies the four prior
records and excludes its own in-progress record from that specific check; the record is written
only after its checks finish.

## 2. Verification evidence

| Check | Result |
|---|---|
| `make verify` on local `develop` | 43 passed, 1 skipped (FastAPI placeholder, Phase 4); all checks passed |
| Clean clone of `develop`: `make setup && make verify` | 43 passed, 1 skipped; gate report and QA collection confirmed present in the clone (exact commit `6034ff1` re-verified 2026-12-12: setup + verify exit 0) |
| Real-data audit reproduction | 4,424 x 37; 0 missing; 0 duplicates; counts 2,209 / 1,421 / 794 |
| Raw CSV SHA-256 | `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae` |
| Real-data schema validation | Full frame validates: `(4424, 37)` |
| Real-data binary loader | `(3630, 36)`; 1,421 Dropout / 2,209 Graduate; no target column in features |
| Reproducible sample hash (first 8 rows) | `40161ae440b2a648d0b3f2b095f4d92537cdce8893430c2b01176690e45fa137` |

Real-data checks were run locally against the audited CSV (gitignored). CI and the clean clone
exercise synthetic fixtures and do not include the raw dataset.

## 3. Honest limitations

- **Unpublished branch:** local `develop` is ahead of `origin/develop`; this gate covers the
  local branch only. No push has been performed.
- **Prediction point is unresolved:** `load_uci697_dropout` returns all 36 features, including
  the 12 curricular-unit columns measured during the 1st/2nd semester. There is **no automated
  feature cutoff or leakage guard yet**. Phase 2 must implement an explicit prediction point and
  prove that only pre-cutoff features are used.
- The primary task excludes `Enrolled` rows; results must always state this exclusion and report
  the 3-class view plus the sensitivity run.
- Schema validation checks structure, dtypes, and labels; it does not prove the absence of
  leakage and does not validate undocumented value ranges.
- OULAD has not been downloaded or audited; its mapping is a draft based on the published data
  dictionary, and no merge is planned (D-004).
- The sample hash covers the first 8 rows only; it is a reproducibility check, not a data
  integrity guarantee.
- The clean clone does not include the gitignored raw dataset or live data audit.
- T-101/T-102 records were regenerated at the consolidated commit so test counts reflect the
  current tree; their original evidence remains in git history.
- The first T-105 attempt contained a self-contradictory integrity check (it read the previous
  FAIL record before replacement). The record was regenerated with an assertion on prior records
  only; that earlier attempt is not presented as passing evidence.

## 4. Phase 2 proposal (requires approval)

1. EDA notebook and explicit leakage review at the chosen prediction point.
2. Feature cutoff policy + train/test split with fixed seed; preprocessing fitted on train only.
3. Baselines in order: Logistic Regression → Random Forest → XGBoost.
4. Imbalance-aware metrics (macro-F1, PR-AUC, recall at fixed precision) with confidence
   intervals and stability across seeds; cost-aware comparison table.

Open questions for Phase 2: primary metric and threshold policy; cost-matrix assumptions
(explicit vs relative); exact prediction point for the semester features; whether to prioritize
recall or balanced performance in the dashboard narrative.

## 5. Gate decision

- [x] Approved by owner — Phase 2 may start (2026-12-12)
- [ ] Changes requested (list below)

Approval is required before any Phase 2 task begins.
