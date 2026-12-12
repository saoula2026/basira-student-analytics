# LLM Providers, Models & Routing Policy

> This document is the **catalog and policy** for LLM providers. It is not configuration.
> OpenCode configuration is the source of truth (`docs/OPENCODE_SETUP.md`, D-006).
> Not to be confused with `docs/MODEL_SELECTION.md`, which covers ML model escalation
> (LogReg → RandomForest → XGBoost) and cost-aware selection for the research itself.

## 1. Core policy

- OpenCode is the exclusive gateway for every LLM interaction (D-006).
- Quality takes priority over marginal cost savings (D-008).
- No hardcoded provider, model, endpoint, or key in application code.
- Local models are optional resources, never mandatory execution engines.
- No custom router: OpenCode selects models per agent/session; complexity routing is manual and
  documented here.

## 2. Provider inventory (lab status, 2026-12-12)

| Provider | OpenCode ID | Runtime package | Credential | Status on lab |
|---|---|---|---|---|
| OpenCode Zen | `opencode` | built-in | none (free tier) | **Active** — 11 free models |
| OpenRouter | `openrouter` | `@openrouter/ai-sdk-provider` | `OPENROUTER_API_KEY` | Not connected |
| DeepSeek | `deepseek` | `@ai-sdk/openai-compatible` | `DEEPSEEK_API_KEY` | Not connected |
| Google Gemini | `google` | `@ai-sdk/google` | `GOOGLE_API_KEY` / `GOOGLE_GENERATIVE_AI_API_KEY` / `GEMINI_API_KEY` | Not connected |
| OpenAI | `openai` | `@ai-sdk/openai` | `OPENAI_API_KEY` | Not connected |
| Anthropic | `anthropic` | `@ai-sdk/anthropic` | `ANTHROPIC_API_KEY` | Not connected |
| llama-swap (local) | `llama-swap` (custom) | `@ai-sdk/openai-compatible` | none | Binary installed; **no backend/model yet (optional)** |
| Any OpenAI-compatible | custom ID | `@ai-sdk/openai-compatible` | `{env:...}` / `{file:...}` | Pattern documented |

Provider status is recorded here; live status is always `opencode providers list` and
`opencode models`.

## 3. Model capability catalog

**Canonical source:** <https://models.dev> (the catalog OpenCode uses) plus provider documentation
for limits, pricing, modalities, and tool support. Do not trust stale numbers in this file.

Rules for this section:
- Record a snapshot only when a recommendation depends on it, with a date.
- Never duplicate pricing as "current truth"; link and timestamp.
- Context/output limits and capabilities must be verified with `opencode models` or models.dev
  before relying on them.
- Snapshot date for this Phase 0 document: **2026-12-12**.

### Current free defaults (verified selectable on lab)

| Model ID | Role default | Notes |
|---|---|---|
| `opencode/big-pickle` | Plan, Research | Strongest free reasoning default on the Zen tier |
| `opencode/deepseek-v4.1-flash-free` | Build | Fast coding model |
| `opencode/nemotron-3.5-super-vl-free` | Review | Different family from Build |
| `opencode/mimo-v2.6-flash-free` | small_model | Cheap helper tasks |

### Paid / alternate candidates (connect first; choose by measured quality)

| Role | Preferred families | When to escalate |
|---|---|---|
| Plan / Research | Anthropic Claude, OpenAI GPT, Google Gemini, top OpenRouter reasoning models | Architecture, experiment design, ambiguous specs, long-context synthesis |
| Build | OpenRouter/DeepSeek coding models, provider coder models | Multi-file changes, tricky refactors, hard debugging |
| Review | A family different from Build (for example Gemini/Claude when Build is DeepSeek) | Always for final reviews |

Do not pin exact paid versions here; select current IDs from `opencode models` after connecting.

## 4. Agent-to-model recommendations

| Agent | Quality requirement | Default (free) | Escalate to |
|---|---|---|---|
| `plan` | High reasoning, long context, instruction following | `opencode/big-pickle` | Strongest connected model |
| `build` | Strong coding, tool use, speed | `opencode/deepseek-v4.1-flash-free` | Coding model from another provider if failing |
| `review` | Independent family, skeptical review | `opencode/nemotron-3.5-super-vl-free` | Different vendor than Build |
| `research` | Long context, synthesis, source discipline | `opencode/big-pickle` | Gemini/Claude long-context when connected |

Changing a default is a configuration change, not architecture. Ask first if it affects cost or
provider registration; log the reason in the session and, if directional, in DECISIONS.

## 5. Quality-first routing & escalation

Escalate immediately (switch with `/models` or `opencode -m provider/model`) when:

- architecture, data semantics, or API contracts are being designed or changed;
- multi-file refactors, tricky debugging, security, or leakage review;
- requirements are ambiguous and a wrong assumption is expensive;
- the current model fails the same task twice (wrong fixes, ignored constraints).

Rules:
- Never automatically downgrade a complex task to a weaker model to save cost.
- Cheap models are acceptable only for simple, well-specified tasks whose output is verified
  (`make verify`, tests, human-readable diff).
- Record the switch in the session summary; update agent defaults only after repeated evidence.

## 6. Fallback policy (manual, documented)

There is no automatic fallback router. When the primary model/provider fails:

1. Retry once (transient provider errors are common).
2. Switch to the secondary model for the same role (different provider, comparable tier).
3. If only weak/local models remain, **stop complex work** and report the blocker; do not
   silently produce low-quality results.
4. Local `llama-swap` models are a last resort for simple/offline tasks only; they are not a
   fallback for architecture, debugging, or review of significant changes.

Example chain (Plan): strong connected cloud model → secondary same-tier cloud → stop and ask.
Example chain (Build): default coder → alternate coder → stop and ask.
Example chain (Review): different-family cloud reviewer → second different-family candidate →
human review required before merge.

## 7. Local inference (llama-swap) role

- Optional. One model at a time (llama-swap swaps on demand), TTL unload, CPU-only on this lab.
- Hardware reality: 5.2 GB RAM, 8 cores, no GPU. OpenCode + MCP servers already use memory. A
  1.5–1.7B Q4 model is the practical ceiling; expect slow tokens/s.
- Use only for trivial, offline, or privacy-limited tasks with verified output.
- Before relying on it, measure: tokens/s and peak RSS (`make bench-local` once implemented) and
  record the numbers here.
- Never present local inference as a substitute for capable cloud models on complex work.

## 8. Adding or changing providers/models (no code changes)

1. `opencode providers login` (or export the provider env var).
2. Verify the model list: `opencode models`.
3. Optionally override limits/capabilities for custom endpoints in OpenCode config.
4. Update the inventory table here with date/status; never add secrets.
5. Re-run `make check-config` and `make verify`.
6. Model changes in `opencode.json` are Ask-first if they change cost exposure.

## 9. Session switching cheatsheet

| Need | Action |
|---|---|
| Change model for this session | `/models` |
| Start with a model | `opencode -m provider/model` |
| Switch primary agent | Tab (cycle) |
| Invoke a subagent | `@review`, `@research` |
| Change default agent | `default_agent` in config |
| See credentials | `opencode providers list` |
| See available models | `opencode models [provider]` |
