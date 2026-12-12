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
- Date: 2026-12-12
- Status: accepted
- Context: Needed a strong, marketable, meaningful name.
- Options: Basira, Mizan, EduPulse, Nabih
- Decision: Basira (insight/foresight; fits early warning + explainability)
- Consequences: Package `basira`, repo `basira-student-analytics`
- Revisit when: trademark/domain conflict found

## D-002 Primary model ladder
- Date: 2026-12-12
- Status: accepted
- Context: Cost-aware comparison requires a simple baseline and justified escalation.
- Options: LogReg → RF → XGBoost; deep learning; Autoencoder first
- Decision: LogReg baseline → Random Forest → XGBoost; optional MLP/Autoencoder only if justified
- Consequences: Report a performance-vs-cost frontier; no deep learning by default
- Revisit when: RQ3 results show a justified gap

## D-003 Anomaly detection approach
- Date: 2026-12-12
- Status: accepted
- Context: High-dimensional distance concentration weakens clustering-based outliers.
- Options: Isolation Forest; PCA+DBSCAN; autoencoder
- Decision: Isolation Forest is the reference; compare PCA+DBSCAN; autoencoder optional/last
- Consequences: Report sensitivity of eps/min_samples; prefer flagging over removing at-risk rows
- Revisit when: RQ1 results demand a different method

## D-004 Dataset merging policy
- Date: 2026-12-12
- Status: accepted
- Context: Candidate datasets differ in population, target definition, and structure.
- Options: Merge by default; merge as experiment; cross-dataset evaluation only
- Decision: Merge only as a separate experiment with documented mapping, shift checks, and no
  source-leakage; else prefer cross-dataset evaluation
- Consequences: RQ2 may end with a negative or "cross-dataset only" result; that is acceptable
- Revisit when: dataset audit is complete

## D-005 Positioning statement
- Date: 2026-12-12
- Status: accepted
- Context: Small public datasets cannot support industrial-scale claims.
- Decision: Use "production-oriented research prototype"; never "production-ready"
- Consequences: Docs, README, pitch, and reports must follow this wording
- Revisit when: never for this prototype; a future SaaS requires a new decision

## D-006 Model-Agnostic Hybrid Architecture
- Date: 2026-12-12
- Status: accepted (locked)
- Context: The project needs many LLM providers without coupling application code; the lab is
  RAM-constrained with no GPU; provider APIs and free models change frequently.
- Options considered:
  1. Hardcode one provider SDK in the app (rejected: coupling, key handling, vendor lock-in).
  2. Custom model router service (rejected: unnecessary complexity; OpenCode already provides
     provider abstraction, auth, discovery, and agent-level model selection).
  3. Model-agnostic hybrid through OpenCode (selected).
- Decision: OpenCode is the exclusive LLM gateway and control plane. Providers/models are
  registered only in OpenCode config (machine-level providers/credentials; project agents and
  permissions). Application code contains no provider SDK, model name, endpoint, or key.
  Local inference via llama-swap is optional. Documentation catalogs providers, capabilities,
  costs, recommendations, and fallbacks but is not configuration.
- Consequences:
  - Provider/model changes never require application-code changes.
  - Quality-first routing is implemented with agent defaults + manual/session switching; no
    custom router is built.
  - OpenCode version constraints apply (v1.18.31 uses v1 `provider`/`agent` keys; v2
    `providers` is unsupported until upgrade).
  - Local inference must be measured on the lab and stays optional.
- Revisit when: OpenCode 2.x migration, or a product feature genuinely needs runtime LLM access
  (separate decision required; the app does not get provider SDKs by default).

## D-007 Credentials & multi-key policy
- Date: 2026-12-12
- Status: accepted (locked)
- Context: Multiple providers and potentially multiple accounts per provider must be supported
  without leaking keys or hardcoding credentials.
- Options considered:
  1. Commit keys or store them in config values (rejected: unsafe, violates policy).
  2. One credential per provider only (insufficient: no multi-account support).
  3. Environment variables or referenced files + distinct provider IDs per account (selected).
- Decision:
  - Secrets only via `{env:VAR}` or `{file:path}` references; `.env` is gitignored;
    `.env.example` contains placeholders only; file secrets live outside the repo with 0600.
  - OpenCode's auth store is keyed by provider ID; the safest supported multi-key approach is
    one provider ID per account (for example `openrouter-work`, `openrouter-personal`), each with
    its own env/file reference and native package.
  - Rotation/replacement never requires application-code changes: re-login via
    `opencode providers login`, or replace the env/file value and restart.
  - `scripts/check_no_secrets.py` scans tracked files in `make verify` and pre-commit.
- Consequences: More provider entries when multiple accounts are used, but no shared-secret
  ambiguity and no dependency on undocumented behavior.
- Revisit when: OpenCode adds first-class multi-account support under one provider ID.

## D-008 Quality-first routing & fallback
- Date: 2026-12-12
- Status: accepted (locked)
- Context: Cost savings must never silently reduce quality on complex tasks; OpenCode offers
  no automatic complexity-based routing.
- Options considered:
  1. Automatic custom router (rejected: not needed; violates the no-custom-router constraint).
  2. Single model for everything (rejected: misses quality/cost balance).
  3. Agent defaults + documented manual escalation/fallback (selected).
- Decision:
  - Agent defaults: Plan and Research use the strongest available reasoning model; Build uses a
    capable coding model; Review uses a different model family.
  - Escalation triggers: architecture, multi-file refactors, debugging, security, data-leakage
    review, or ambiguous requirements. Switch via `/models` or `opencode -m`; record the switch
    in the session.
  - Small or local models are allowed only for simple, well-specified tasks with verified
    output quality. Never auto-downgrade.
  - Fallback chains are documented in `docs/MODEL_PROVIDERS.md` and executed manually; a quality
    floor applies (local models are not a fallback for complex work).
- Consequences: Model IDs appear only in OpenCode config and dated documentation; they are
  expected to change and require no code changes.
- Revisit when: provider catalogs change or a stronger free-tier model becomes available.
