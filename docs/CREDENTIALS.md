# Credentials & Secret Management

Credentials are never committed, logged, or pasted into sessions or documentation. This runbook
implements D-007 (the multi-key credentials policy) and supports rotation and multiple accounts
without application-code changes.

## 1. Principles

- Secrets only via **environment variables** (`{env:VAR}`) or **referenced files**
  (`{file:path}`) in OpenCode configuration.
- The repository contains only names/placeholders; `.env.example` has empty values.
- `.env`, `secrets/`, `config/opencode/secrets/`, `*.key`, and `*.pem` are gitignored.
- OpenCode is the only consumer of provider keys. `src/basira/` never reads them.

## 2. Where credentials live

| Method | Location | Use when |
|---|---|---|
| OpenCode auth store | `~/.local/share/opencode/auth.json` (managed by `opencode providers login`) | Interactive use, OAuth, simplest path |
| Environment variables | shell profile, `direnv`, or a local `.env` you source | CI-like or scripted sessions |
| Referenced files | `~/.secrets/opencode/<provider>-<account>.key`, mode `0600` | Multiple accounts, stricter separation |

Never store a key in `opencode.json` (project) and never in any tracked file.

## 3. Environment variable method

```bash
# e.g. in ~/.profile or a local, gitignored .env that you source
export OPENROUTER_API_KEY="..."
export DEEPSEEK_API_KEY="..."
export GEMINI_API_KEY="..."
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
```

OpenCode resolves catalog providers from these variables. The project `.env.example` lists the
names; it must never contain real values.

## 4. File method

```bash
mkdir -p ~/.secrets/opencode
chmod 700 ~/.secrets/opencode
printf '%s' 'KEY_VALUE' > ~/.secrets/opencode/openrouter-work.key
chmod 600 ~/.secrets/opencode/openrouter-work.key
```

```jsonc
"openrouter-work": {
  "npm": "@openrouter/ai-sdk-provider",
  "name": "OpenRouter (work)",
  "options": { "apiKey": "{file:~/.secrets/opencode/openrouter-work.key}" }
}
```

Relative `{file:...}` paths resolve from the config file directory; prefer absolute or `~` paths
for machine-level config.

## 5. Multiple keys for the same provider (investigation result)

OpenCode identifies connected accounts by **provider ID**; the auth store is keyed by provider ID.
There is no documented first-class "two keys under one provider ID" mode.

**Safest supported approach:** one provider ID per account/key.

```jsonc
"provider": {
  "openrouter-personal": {
    "npm": "@openrouter/ai-sdk-provider",
    "name": "OpenRouter (personal)",
    "options": { "apiKey": "{file:~/.secrets/opencode/openrouter-personal.key}" }
  },
  "openrouter-work": {
    "npm": "@openrouter/ai-sdk-provider",
    "name": "OpenRouter (work)",
    "options": { "apiKey": "{env:OPENROUTER_WORK_API_KEY}" }
  }
}
```

- Model references then use `openrouter-personal/<model>` or `openrouter-work/<model>`.
- Never duplicate the same key in multiple entries.
- Keep account naming consistent (`<provider>-<account>`) so rotation is predictable.
- For catalog providers (OpenAI, Anthropic, Google, DeepSeek), the same pattern applies with the
  provider's native package from `docs/MODEL_PROVIDERS.md`.

## 6. Rotation & revocation

1. Create the new key at the provider.
2. Update the env var or replace the file (`0600`).
3. Restart the OpenCode session (or re-run `opencode providers login` for auth-store accounts).
4. Verify with a minimal request and `opencode providers list`.
5. Revoke the old key at the provider.
6. If a key was exposed: revoke immediately, purge it from any file/history, and record an
   incident note in the session log (never the key itself).

No application code changes are required or allowed for rotation.

## 7. Leak prevention

- `scripts/check_no_secrets.py` scans git-tracked files in `make verify` and pre-commit.
- `.gitignore` covers `.env*` (except example), `secrets/`, `config/opencode/secrets/`, `*.key`,
  `*.pem`.
- Never run `opencode --print-logs` with secrets in the environment for a shared session.
- Never paste keys into prompts, issues, docs, or memory files.
- Prefer short-lived keys and least-privilege provider settings when available.

## 8. Incident response

1. Revoke/rotate the exposed key at the provider.
2. Remove the secret from files and replace with a reference.
3. If committed: rewrite history only with explicit human approval, then re-verify the secret
   scan; assume the key is compromised regardless of history cleanup.
4. Run `make check-secrets` and `make verify`.
5. Document the incident (no secret values) in `PROJECT_MEMORY.md` session log.
