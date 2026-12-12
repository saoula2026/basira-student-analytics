# OpenCode Setup & Model Strategy

OpenCode is the **exclusive gateway and control plane** for all LLM interactions in Basira
(D-006). Application code never imports a provider SDK or hardcodes a model, endpoint, or key.

## Installed state (lab, 2026-12-12)

| Item | Value |
|---|---|
| OpenCode | 2.5.1 |
| Machine config | `~/.config/opencode/opencode.jsonc` |
| Credentials store | `~/.local/share/opencode/auth.json` (machine-specific; see `opencode auth list`) |
| Available models | Catalog + connected providers (see `opencode models`) |
| MCP servers | context7, github, playwright, memory |
| Config schema | v1 (`provider`, `agent`, `permission`); 2.5.1 accepts v1, v2 keys not adopted yet (D-014) |

The served schema at <https://opencode.ai/config.json> contains both v1 and v2 keys for forward
compatibility. **Schema-valid is not necessarily what the project uses**: OpenCode 2.5.1 accepts
the v1 keys below, and `scripts/check_opencode_config.py` validates both the vendored schema and
the runtime's resolved agents (v1 dict or v2 document list, D-014). The project config stays on
v1 keys until a separate migration decision.

## Configuration split (source of truth)

OpenCode merges configuration from several locations. Basira uses two layers:

1. **Machine-level** — `~/.config/opencode/opencode.jsonc`
   Providers, credentials, MCP servers. Machine-specific; never committed to the repo.
   Secrets only through `{env:VAR}` / `{file:path}` references (see `docs/CREDENTIALS.md`).
2. **Project-level** — `opencode.json` (repository root)
   Agents (`plan`, `build`, `review`, `research`), permissions, instruction files. Committed;
   contains no secrets and no machine-specific endpoints.

`docs/MODEL_PROVIDERS.md` and `docs/CREDENTIALS.md` are catalogs and runbooks — they are **not**
configuration. If the two disagree, OpenCode config wins.

## Provider registration

### Catalog providers (no config needed)

OpenCode ships a provider catalog from models.dev. A provider becomes available when you run
`/connect` (`opencode providers login`) or export its environment variable:

| Provider | Provider ID | Env variable(s) | Notes |
|---|---|---|---|
| OpenCode Zen | `opencode` | — (free tier) | Active by default |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | Native runtime |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | OpenAI-compatible |
| Google Gemini | `google` | `GOOGLE_API_KEY`, `GOOGLE_GENERATIVE_AI_API_KEY`, `GEMINI_API_KEY` | Native |
| OpenAI | `openai` | `OPENAI_API_KEY` | Native |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | Native |

Other OpenCode-supported providers are added the same way; the catalog refreshes from models.dev.

### Custom / OpenAI-compatible providers

```jsonc
"provider": {
  "llama-swap": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "llama-swap (local, optional)",
    "options": { "baseURL": "http://127.0.0.1:9292/v1" },
    "models": {
      "qwen-coder-1.5b": {
        "name": "Qwen3 Coder 1.5B (local)",
        "limit": { "context": 8192, "output": 4096 }
      }
    }
  }
}
```

`config/opencode/global.example.json` contains the validated machine-level template, including a
multi-account provider-ID example.

### Multiple accounts for one provider

OpenCode's auth store is keyed by provider ID. Use one provider ID per account (for example
`openrouter-work`, `openrouter-personal`), each with its own `{env:...}` / `{file:...}` reference
and native package. Details: `docs/CREDENTIALS.md` (D-007).

## Agent assignments

Project `opencode.json` assigns one model per role:

| Agent | Mode | Purpose | Current default (replaceable) |
|---|---|---|---|
| `plan` | primary | Analysis, plans, architecture; edit denied | `opencode/big-pickle` |
| `build` | primary | Implementation inside strict tasks | `opencode/deepseek-v4.1-flash-free` |
| `review` | subagent | Diff review: leakage, scope, security, quality | `opencode/nemotron-3.5-super-vl-free` |
| `research` | subagent | Long-context research, provider/model evaluation | `opencode/big-pickle` |

These are **defaults, not dependencies**. Change them in `opencode.json` or per session:

- `/models` — switch model for the current session
- Tab — cycle primary agents; `@review` / `@research` — invoke subagents
- `opencode -m provider/model` — start with a specific model
- `opencode --agent plan` — start with a specific agent
- `default_agent` — change the default primary agent

Quality-first rules and fallback chains: `docs/MODEL_PROVIDERS.md` (D-008).

## Validated project configuration

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "opencode/deepseek-v4.1-flash-free",
  "small_model": "opencode/mimo-v2.6-flash-free",
  "instructions": ["AGENTS.md", "PROJECT_MEMORY.md", "docs/DECISIONS.md", "docs/ROADMAP.md", "docs/TASKS.md"],
  "agent": {
    "plan":     { "mode": "primary",  "model": "opencode/big-pickle", "permission": { "edit": "deny" } },
    "build":    { "mode": "primary",  "model": "opencode/deepseek-v4.1-flash-free" },
    "review":   { "mode": "subagent", "model": "opencode/nemotron-3.5-super-vl-free",
                  "description": "Reviews diffs for leakage, scope creep, security, quality",
                  "permission": { "edit": "deny" } },
    "research": { "mode": "subagent", "model": "opencode/big-pickle",
                  "description": "Long-context research and provider/model evaluation",
                  "permission": { "edit": "deny" } }
  },
  "permission": {
    "edit": "allow",
    "bash": {
      "*": "ask",
      "git status*": "allow", "git diff*": "allow", "git log*": "allow",
      "git switch*": "allow", "git add*": "allow", "git commit*": "allow",
      "make verify*": "allow", "pytest*": "allow", "ruff*": "allow",
      "git push*": "ask", "git merge*": "ask",
      "git reset --hard*": "deny", "git push --force*": "deny",
      "rm -rf*": "deny", "pip install*": "ask", "npm install*": "ask", "uv add*": "ask"
    }
  }
}
```

## Validation workflow

```bash
make check-config                              # schema + v1 compatibility + runtime check
.venv/bin/python scripts/check_opencode_config.py --update-schema   # refresh vendored schema
opencode debug config                          # resolved runtime config (run in repo)
opencode providers list                        # connected credentials
opencode models                                # selectable models
opencode debug skill                           # discovered skills
```

Evidence (2026-12-12): project config and `config/opencode/global.example.json` validated against
the official schema (Draft 2020-12) with `jsonschema`; runtime check resolves all four agents.

## Skills

OpenCode discovers skills from the global skill directories. The project requires the always-on
skills policy in `AGENTS.md` (load the matching skill before acting). Verify discovery with
`opencode debug skill`.

## Upgrade notes (OpenCode 2.x)

- 2.5.1 is installed; `opencode debug config` returns a list of configuration documents. The
  checker supports both the v1 dict and v2 list shapes (D-014); project config still uses v1 keys.
- Re-run `scripts/check_opencode_config.py --update-schema` after future upgrades, then
  `make verify`.
- v2 introduces `providers`/`agents` (plural) and different permission semantics. Migrate config
  only as a separate approved change, after verifying examples in the installed version's docs.
- Model IDs remain in config/docs only; no application code changes are expected.

## Troubleshooting

| Symptom | Check |
|---|---|
| `Model unavailable: provider/model` | Provider not connected, model ID typo, or model removed from catalog |
| Empty credential | `{env:VAR}` set? For files, check path/permissions; `opencode providers list` |
| v2 key rejected | Project still uses v1 keys (D-014); inspect `opencode debug config` before migrating |
| llama-swap model fails | Is `llama-swap` running? Is `llama-server` + model installed? `curl :9292/v1/models` |
| Provider not listed | Export env var or run `opencode providers login`; restart the session |
