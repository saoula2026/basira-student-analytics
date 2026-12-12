# Phase 1 Gate Report — Dataset Strategy

- Date: 2026-12-12
- Branch: `develop`
- Commit: `eebcfe8`
- Status: **PASS — awaiting human approval**
- Scope: Phase 1 only (dataset selection, audit, loaders, mapping draft). No Phase 2 work started.

## 1. Deliverables

| Task | Result | Evidence |
|---|---|---|
| T-101 Primary dataset selection | UCI #697, CC BY 4.0, binary Dropout vs Graduate (n=3,630) | `docs/DATASET_STRATEGY.md` §5.5; D-009 |
| T-102 Data audit + schema validation | 4,424 x 37; 0 missing, 0 duplicates, no constants; strict pandera schema | `reports/data_audit_uci697.json`; `src/basira/data/schema.py` |
| T-103 Unified schema and loaders | Typed loader/mapping/validation APIs; leakage-safe tests; fixed sample hash | `src/basira/data/{loaders,mapping,validation}.py`; `tests/unit/` |
| T-104 Secondary dataset mapping draft | OULAD shortlisted for cross-evaluation only; target/feature mapping and leakage review | `docs/DATASET_STRATEGY.md` §5.8 |

QA evidence is consolidated in `reports/qa/qa_report.json` and `reports/qa/qa_report.html`
(T-101, T-102, T-103, T-104). All four records are `PASS`; each status is derived from captured
exit codes, with no manual override.

## 2. Verification evidence

| Check | Result |
|---|---|
| `make verify` on `develop` | 43 passed, 1 skipped (FastAPI placeholder, Phase 4) |
| Clean clone at `eebcfe8`: `make setup && make verify` | 43 passed, 1 skipped; `VERIFY: all checks passed` |
| Real-data schema validation | Full frame validates: `(4424, 37)` |
| Real-data binary loader | `(3630, 36)`; 1,421 Dropout / 2,209 Graduate |
| Reproducible sample hash (first 8 rows) | `40161ae440b2a648d0b3f2b095f4d92537cdce8893430c2b01176690e45fa137` |

Raw data is gitignored; real-data checks were run locally against the audited CSV
(SHA-256 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`). CI/synthetic tests
do not depend on the raw file.

## 3. Honest limitations

- The primary task excludes `Enrolled` rows; results must always state this exclusion and report
  the 3-class view plus the sensitivity run.
- The 12 curricular-unit features are semester measurements, not enrollment-time data; the
  prediction point must be stated explicitly in Phase 2.
- Schema validation checks structure, dtypes, and labels; it does not prove the absence of
  leakage and does not validate undocumented value ranges.
- OULAD has not been downloaded or audited; its mapping is a draft based on the published data
  dictionary, and no merge is planned (D-004).
- The sample hash covers the first 8 rows only; it is a reproducibility check, not a data
  integrity guarantee.
- No clean-clone run includes the gitignored raw dataset or live data audit.
- No modeling, preprocessing, or metrics work has started.

## 4. Phase 2 proposal (requires approval)

1. EDA notebook and explicit leakage review at the chosen prediction point.
2. Train/test split with fixed seed; preprocessing fitted on train only (sklearn Pipeline).
3. Baselines in order: Logistic Regression → Random Forest → XGBoost.
4. Imbalance-aware metrics (macro-F1, PR-AUC, recall at fixed precision) with confidence
   intervals and stability across seeds; cost-aware comparison table.

Open questions for Phase 2: primary metric and threshold policy; cost-matrix assumptions
(explicit vs relative); exact prediction point for the semester features; whether to prioritize
recall or balanced performance in the dashboard narrative.

## 5. Gate decision

- [ ] Approved by owner — Phase 2 may start
- [ ] Changes requested (list below)

Approval is required before any Phase 2 task begins.
