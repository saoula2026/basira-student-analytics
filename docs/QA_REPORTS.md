# QA Reports

QA evidence is stored as **JSON** (machine-readable) and **HTML** (human-readable) under
`reports/qa/`. Each report is self-contained; HTML is generated from the JSON.

## Honesty rules

- A report status is derived from captured command exit codes. There is **no manual PASS
  override**.
- `PASS` is impossible when any captured check has `result: FAIL`.
- Commands, exit codes, and captured output are recorded verbatim (output truncated to the last
  4,000 characters; truncation is labeled).
- Claims not backed by a captured command belong in findings with an explicit source URL, and
  must not be presented as command evidence.
- Limitations (skipped checks, deferred work, re-runs) must be listed; silent omissions are not
  allowed.

## Format (`reports/qa/<task>.json`)

| Field | Meaning |
|---|---|
| `id`, `title` | Task identifier and human title |
| `date` | UTC generation timestamp |
| `branch`, `commit` | Git context when checks ran |
| `status` | `PASS`, `FAIL`, or `BLOCKED`, derived from checks |
| `summary` | One-paragraph scope statement |
| `checks[]` | `label`, `command`, `result`, `exit_code`, `output` |
| `findings[]` | Factual results, including manual source verification |
| `limitations[]` | What was not verified or was deferred |
| `next_steps[]` | Follow-up work |

## Commands

```bash
# Descriptive dataset audit (real data lives in data/raw/, gitignored)
make audit-data

# Create a QA report while running the checks (writes JSON + HTML)
.venv/bin/python scripts/qa_report.py \
  --id T-102 --title "Data audit and schema validation" \
  --summary "Scope of this verification." \
  --check "unit tests::pytest tests/unit -q" \
  --check "full verify::make verify" \
  --finding "Observed fact with evidence." \
  --limitation "Not verified: clean clone." \
  --next "Next task." \
  --out reports/qa/t102-data-audit

# Re-render all JSON reports to HTML
make qa-render
```

The JSON report is committed alongside its HTML. Raw data, secrets, and machine-specific paths
must not appear in reports.
