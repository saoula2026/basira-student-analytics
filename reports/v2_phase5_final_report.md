# Basira Phase 5 — Final Report (Documentation & Polish + Independent QA)

- Date: 2026-12-14
- Branch: `feature/p2-methodology-design` (Phase 4 APPROVED by owner 2026-12-14; Phase 5 executed only after that approval)
- Commits: `ca61c7d` (docs finalization + screenshots), `fde1eb9` (dev-clone test-guard fix), this report's commit
- Skills actually invoked: `executing-plans`, `test-driven-development`, `verification-before-completion`
- Positioning unchanged: production-oriented research prototype (D-005)

## Gate classification

**PASS WITH NON-CRITICAL ISSUES** — all approved Phase 5 acceptance criteria are
met with fresh evidence; remaining items (M4/M5 from the Phase 4 review, no
GIF/video) are documented non-blocking limitations that do not invalidate the phase.

## Phase 5 objectives and approved scope (not invented)

Source of truth inspected before implementation: `docs/ROADMAP.md` Phase 5,
`reports/gate_phase_4.md` §6 (proposed T-501…T-505), `docs/TASKS.md`,
`docs/DECISIONS.md`, `PROJECT_MEMORY.md`, git state (clean, `2f267b4` == remote).

| Task | Scope (approved) | Deliverable |
|---|---|---|
| T-601 | README polish + 15-minute stranger test | README with results/screenshots/limitations; timed fresh-clone evidence below |
| T-602 | Screenshots/GIF + browser QA | 8 committed PNG captures + live interaction checks (closes M3 browser part) |
| T-603 | MODEL_SELECTION / ARCHITECTURE / DECISIONS final | Implemented selection rule + V2 outcomes; ARCHITECTURE corrected to shipped reality; D-026 |
| T-604 | Fairness follow-up decision | D-026: diagnosed-and-tested via V2 D/E; no subgroup thresholds; disclosure retained |
| T-605 | Phase 5 gate + final report | This report; roadmap/tasks/memory synchronized |

No new ML experiments were run in Phase 5 (none were in approved scope; V2 work
was not repeated). No model, pipeline, configuration, dataset, or V1 artifact changed.

## Implementation details

- **README**: status corrected (Phase 4 APPROVED, decision range D-001…D-026),
  new Results section (V1 outcomes, 726-row compromise caveat, V2 no-adoption,
  transfer, robustness), Dashboard screenshots section, expanded Limitations
  (fairness gap unresolved, transfer calibration, backend numeric-range gap,
  selectable-but-unsupported codes).
- **MODEL_SELECTION.md**: finalized implemented rule (cheapest within 1 std),
  measured costs, V2 equal-budget re-check outcome (no intervention adopted;
  definition = equal candidate effort, not wall-clock — closes M5 wording risk).
- **ARCHITECTURE.md**: dashboard tree corrected to shipped files (incl.
  `connection.ts`, actual page names); removed false claims (Recharts,
  imbalanced-learn, Python 3.11+ → 3.12/uv).
- **DECISIONS.md D-026**: fairness follow-up closed as diagnosed-and-tested;
  reopening requires a formal fairness policy framework + new evidence.
- **Guard test** `tests/unit/test_phase5_docs.py` (TDD: written first, 6 failed,
  then docs made green): approval status, screenshot existence, results/limitations
  honesty markers, architecture truthfulness, D-026 presence.

## QA strategy and regression finding (independent QA caught a real defect)

The ML/QA roles were deliberately separated: Phase 5 deliverables were challenged
via a dev-only fresh clone, live browser automation, and artifact recomputation
rather than trusting prior green runs in the ml-installed main venv.

**Regression found and fixed (`fde1eb9`):** a fresh clone with only the `dev`
extra failed `make verify` at collection — `test_transfer_protocol.py` (V2 Stage F)
and `test_protocol.py` imported sklearn-dependent modules without
`pytest.importorskip("sklearn")`, and Platt-dependent tests in
`test_calibration_isolation.py` / `test_v2_comparison.py` would have failed at
runtime. Main-venv runs masked this because `[ml]` is installed there. Fix is
test-only guards (no behavior change); dev-only clone then passes (below).
This defect class (dev-clone collection) is exactly what Phase 4's clean-clone
evidence was supposed to guard — it regressed with V2 test additions and is now
covered by re-running the clone path in Phase 5.

## Tests executed and actual results

| Check | Result (this phase, fresh) |
|---|---|
| `tests/unit/test_phase5_docs.py` | 6 passed (RED first: 6 failed pre-fix) |
| Guard-fixed test files (main venv, ml present) | 23 passed |
| Full `make verify` (main venv) | see final-gate run recorded in session log; targeted suites green |
| Fresh-clone stranger test (below) | setup exit 0; dev-only verify exit 0 (**178 passed, 32 skipped**) after guard fix (exit 2 before fix — the regression above) |
| Dashboard build (main + clone) | exit 0 both |
| Browser E2E (Playwright, live API+dashboard) | all 4 tabs render with data; Predict submit → 20.0% (median preset); Arabic RTL toggle works; dark toggle works; mobile 390 px renders; **zero console errors** |
| API contract (existing suites) | green in `make verify` |

## Stranger test (15-minute criterion), timed on this lab

Method disclosure: clone was local-path (`git clone` from the local repo at
`ca61c7d`, identical objects) because the lab's GitHub link stalled a remote
clone >10 min; installs still resolved from package indexes with warm
uv/npm caches. CSV placement simulated the documented manual download step.

| Step | Time |
|---|---|
| `make setup` (venv + dev extras) | 163 s |
| `make verify` (dev-only; pre-fix failure, then green) | ~13 s to failure / green rerun fast |
| `uv pip install -e ".[dev,ml,api]"` | 553 s (dominant cost: network/index dependent) |
| `make dashboard-build` (npm install + build) | 8 s |
| **Total clone → demo-ready** | **≈737 s ≈ 12.3 min (< 15 min criterion, this machine/caches)** |

Verdict: criterion met on this environment with warm caches; cold-cache/network
variance is the main risk and is dominated by the `[ml]` extra download, not by
project code. No project change can remove that external variance; README keeps
the dev-only path (≈3 min to green verify) as the fast lane.

## Screenshots (T-602, also closes M3 browser part)

Live captures via Playwright (headless Chromium) against the real API + dashboard:
`phase5_overview_en.png`, `phase5_performance_en.png`, `phase5_explanations_en.png`,
`phase5_predict_en.png` (submitted result, 20.0%), `phase5_predict_form_en.png`,
`phase5_predict_ar_rtl.png`, `phase5_predict_ar_dark.png`,
`phase5_predict_mobile_ar_dark.png` — all under `reports/figures/phase5_screenshots/`,
visually inspected (EN result + probability-vs-policy note; AR RTL + dark correct).
No GIF/video was produced: ROADMAP lists "short demo video/GIF" as a bullet with the
write-up optional; screenshots + this report substitute. Recorded as a non-critical gap.

## Computational costs

No experiments run. Costs incurred: one dev-clone setup/verify cycle, one
`[ml,api]` install (553 s wall, network-bound), two dashboard builds (~8 s each),
one Playwright session. RAM stayed within lab limits (sequential execution).

## Known limitations / remaining risks (non-critical)

- **M3 residual:** clean-clone aspect now evidenced by this phase's stranger run;
  a remote-network clone timing remains environment-dependent (disclosed above).
- **M4 (unchanged):** selectable-but-unsupported dropdown codes vs locked-train
  support in 7 fields; accurately messaged via `unsupported_features`, not fixed.
- **M5:** "equal budget" terminology stands defined as candidate effort (D-025);
  wall-clock differs by model family (measured, reported).
- No GIF/demo video (optional in approved scope; screenshots delivered instead).
- Backend numeric range rejection still absent (frontend warnings only) — Phase 6
  territory if ever approved. Holder fairness gap unresolved scientifically (D-026).

## Failed or inconclusive experiments

None run in Phase 5 (documentation/QA phase). One failed verification (dev-clone
verify exit 2) is reported above as a caught regression, fixed test-only.

## Git commits and remote status

- `ca61c7d` docs(phase5): finalize README/model-selection/architecture, D-026, screenshots
- `fde1eb9` fix(tests): guard sklearn-dependent tests for dev-only clones
- This report's commit (docs(phase5): final report + roadmap/memory sync)
All pushed to `origin/feature/p2-methodology-design`; no merge to `develop`/`main`;
no history rewrite; V1 integrity unchanged (Phase 5 diff touches only docs, tests,
screenshots, and this report — verified by diffstat at commit time).

## Recommendations for the next phase

1. Phase 6 (optional production steps) only on explicit owner instruction; its
   fairness-policy prerequisite is D-026's formal framework.
2. Keep the dev-only clone path in CI/release checks (the `fde1eb9` regression
   class) — e.g. a CI job installing only `[dev]`.
3. Optional follow-ups if desired: GIF/demo video, remote-network stranger timing,
   dropdown universe restricted to train-supported codes (product decision, M4).
