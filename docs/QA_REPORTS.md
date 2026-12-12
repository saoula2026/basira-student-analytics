# QA Reports

QA evidence is stored in **one consolidated JSON collection** (machine-readable) and **one
HTML file** (human-readable): `reports/qa/qa_report.json` and `reports/qa/qa_report.html`.
The collection is updated after each finished QA run; a record with the same task `id` is
replaced, so there is exactly one current record per task.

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

## Format (`reports/qa/qa_report.json`)

The top level is `{generated_at_utc, reports[]}`; each report has:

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
  --next "Next task."
# default --file reports/qa/qa_report.json; replaces the T-102 record if it exists

# Validate the collection and re-render the single HTML file
make qa-render
```

The consolidated JSON and its HTML are committed together. Raw data, secrets, and
machine-specific paths must not appear in reports. Do not create per-task JSON/HTML files;
`scripts/qa_report.py` upserts into the single collection.
