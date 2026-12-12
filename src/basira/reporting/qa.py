"""Evidence-backed QA reports: one validated JSON collection plus one HTML file.

A report is only allowed to claim ``PASS`` when every captured check has
result ``PASS`` or ``SKIP``. Command output and exit codes are recorded
verbatim; there is no manual PASS override. ``upsert_report`` replaces a
record with the same id, so the collection is updated after each QA run.
"""

from __future__ import annotations

import html
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "title",
    "date",
    "branch",
    "commit",
    "status",
    "summary",
    "checks",
    "findings",
    "limitations",
    "next_steps",
)
VALID_STATUS = {"PASS", "FAIL", "BLOCKED"}
VALID_CHECK_RESULTS = {"PASS", "FAIL", "SKIP"}


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_report(report: dict[str, Any]) -> None:
    """Reject structurally invalid or self-contradicting reports."""
    missing = [field for field in REQUIRED_FIELDS if field not in report]
    if missing:
        raise ValueError(f"missing required field(s): {', '.join(missing)}")

    status = report["status"]
    if status not in VALID_STATUS:
        raise ValueError(f"invalid status {status!r}; expected one of {sorted(VALID_STATUS)}")

    checks = report["checks"]
    if not isinstance(checks, list) or not checks:
        raise ValueError("checks must be a non-empty list")

    for index, check in enumerate(checks):
        if not isinstance(check, dict):
            raise ValueError(f"check {index} must be an object")
        for field in ("label", "command", "result", "output"):
            if field not in check:
                raise ValueError(f"check {index} missing field {field!r}")
        if check["result"] not in VALID_CHECK_RESULTS:
            raise ValueError(f"check {index} has invalid result {check['result']!r}")

    for field in ("findings", "limitations", "next_steps"):
        value = report[field]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"{field} must be a list of strings")

    if status == "PASS" and any(check["result"] == "FAIL" for check in checks):
        raise ValueError("status PASS requires all checks to pass; found a FAIL check")


def validate_collection(collection: dict[str, Any]) -> None:
    """Validate the consolidated collection, including unique report ids."""
    if not isinstance(collection, dict):
        raise ValueError("collection must be an object")
    for field in ("generated_at_utc", "reports"):
        if field not in collection:
            raise ValueError(f"collection missing field {field!r}")
    reports = collection["reports"]
    if not isinstance(reports, list):
        raise ValueError("collection 'reports' must be a list")
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError("each report must be an object")
        validate_report(report)
    ids = [str(report["id"]) for report in reports]
    duplicates = sorted({report_id for report_id in ids if ids.count(report_id) > 1})
    if duplicates:
        raise ValueError(f"duplicate report ids: {', '.join(duplicates)}")


def empty_collection() -> dict[str, Any]:
    return {"generated_at_utc": _now(), "reports": []}


def upsert_report(collection: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Return a collection with ``report`` replacing any record of the same id."""
    validate_report(report)
    reports = [dict(item) for item in collection.get("reports", [])]
    report_id = report["id"]
    for index, item in enumerate(reports):
        if item.get("id") == report_id:
            reports[index] = report
            break
    else:
        reports.append(report)
    return {"generated_at_utc": _now(), "reports": reports}


def _list_section(title: str, items: list[str]) -> str:
    if not items:
        return (
            f"<section><h3>{html.escape(title)}</h3>"
            '<p class="muted">None recorded.</p></section>'
        )
    rows = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return f"<section><h3>{html.escape(title)}</h3><ul>{rows}</ul></section>"


def _report_section(report: dict[str, Any], anchor: str) -> str:
    status = report["status"]
    badge = html.escape(status.lower())
    check_rows = []
    for check in report["checks"]:
        result = check["result"]
        check_rows.append(
            "<tr>"
            f"<td>{html.escape(str(check['label']))}</td>"
            f"<td><code>{html.escape(str(check['command']))}</code></td>"
            f'<td><span class="badge {html.escape(result.lower())}">'
            f"{html.escape(result)}</span></td>"
            f"<td>{html.escape(str(check.get('exit_code', '')))}</td>"
            f"<td><pre>{html.escape(str(check['output']))}</pre></td>"
            "</tr>"
        )

    return f"""<section id="{anchor}">
  <h2>{html.escape(str(report["id"]))} — {html.escape(str(report["title"]))}
    <span class="badge {badge}">{html.escape(status)}</span></h2>
  <p>{html.escape(str(report["summary"]))}</p>
  <div class="meta">
    <strong>Date (UTC)</strong><span>{html.escape(str(report["date"]))}</span>
    <strong>Branch</strong><span><code>{html.escape(str(report["branch"]))}</code></span>
    <strong>Commit</strong><span><code>{html.escape(str(report["commit"]))}</code></span>
  </div>
  <h3>Checks</h3>
  <table>
    <thead><tr>
      <th>Check</th><th>Command</th><th>Result</th><th>Exit</th><th>Captured output</th>
    </tr></thead>
    <tbody>{''.join(check_rows)}</tbody>
  </table>
  {_list_section("Findings", report["findings"])}
  {_list_section("Limitations", report["limitations"])}
  {_list_section("Next steps", report["next_steps"])}
</section>"""


def _overall_status(reports: list[dict[str, Any]]) -> str:
    statuses = {report["status"] for report in reports}
    if "FAIL" in statuses:
        return "FAIL"
    if "BLOCKED" in statuses:
        return "BLOCKED"
    return "PASS"


def render_collection_html(collection: dict[str, Any]) -> str:
    """Render the whole collection to one standalone HTML document."""
    validate_collection(collection)
    reports = collection["reports"]
    overall = _overall_status(reports)
    overall_class = overall.lower()

    summary_rows = []
    sections = []
    for index, report in enumerate(reports):
        anchor = f"report-{index + 1}"
        summary_rows.append(
            "<tr>"
            f'<td><a href="#{anchor}">{html.escape(str(report["id"]))}</a></td>'
            f"<td>{html.escape(str(report['title']))}</td>"
            f'<td><span class="badge {report["status"].lower()}">'
            f"{html.escape(str(report['status']))}</span></td>"
            f"<td>{html.escape(str(report['date']))}</td>"
            f"<td><code>{html.escape(str(report['commit']))}</code></td>"
            "</tr>"
        )
        sections.append(_report_section(report, anchor))

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Basira QA report</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto;
         padding: 0 1rem; line-height: 1.5; }}
  header {{ border-bottom: 3px solid
           {("#1a7f37" if overall == "PASS" else "#c62828")}; padding-bottom: 1rem; }}
  .badge {{ display: inline-block; padding: .1rem .5rem; border-radius: 4px;
           font-weight: 600; font-size: .9em; }}
  .badge.pass {{ background: #1a7f37; color: white; }}
  .badge.fail {{ background: #c62828; color: white; }}
  .badge.skip {{ background: #6c757d; color: white; }}
  .badge.blocked {{ background: #9c6500; color: white; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ border: 1px solid #8884; padding: .5rem; text-align: left;
           vertical-align: top; }}
  pre {{ white-space: pre-wrap; word-break: break-word; margin: 0;
         max-height: 18rem; overflow: auto; }}
  .meta {{ display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1rem; }}
  .muted {{ color: #6c757d; }}
  section {{ margin-top: 2rem; }}
  footer {{ margin-top: 2rem; border-top: 1px solid #8884; padding-top: 1rem; }}
</style>
</head>
<body>
<header>
  <h1>Basira QA report</h1>
  <p>Overall: <span class="badge {overall_class}">{html.escape(overall)}</span></p>
  <p class="muted">Generated {html.escape(str(collection["generated_at_utc"]))};
     updated after each QA run. Status is derived from captured exit codes.</p>
</header>
<section>
  <h2>Reports</h2>
  <table>
    <thead><tr><th>Task</th><th>Title</th><th>Status</th><th>Date</th><th>Commit</th></tr></thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table>
</section>
{''.join(sections)}
<footer class="muted">
  Generated by basira.reporting.qa; PASS requires every captured check to pass or skip.
  No manual PASS override exists.
</footer>
</body>
</html>
"""


def write_collection(collection: dict[str, Any], base_path: str | Path) -> tuple[Path, Path]:
    """Write the consolidated ``.json`` and rendered ``.html``; return both paths."""
    base = Path(base_path)
    if base.suffix in {".json", ".html"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    html_text = render_collection_html(collection)
    json_path = base.with_suffix(".json")
    html_path = base.with_suffix(".html")
    json_path.write_text(json.dumps(collection, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")
    return json_path, html_path


def capture_check(
    label: str,
    command: str,
    *,
    cwd: str | Path | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Run a command and record its result, exit code, and combined output."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = proc.stdout + proc.stderr
        exit_code: int | None = proc.returncode
        result = "PASS" if proc.returncode == 0 else "FAIL"
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        output = f"TIMEOUT after {timeout}s\n{stdout}{stderr}"
        exit_code = None
        result = "FAIL"

    if len(output) > 4000:
        output = "[truncated; last 4000 chars]\n" + output[-4000:]

    return {
        "label": label,
        "command": command,
        "result": result,
        "exit_code": exit_code,
        "output": output.rstrip(),
    }


def make_report(
    *,
    report_id: str,
    title: str,
    summary: str,
    branch: str,
    commit: str,
    checks: list[dict[str, Any]],
    findings: list[str] | None = None,
    limitations: list[str] | None = None,
    next_steps: list[str] | None = None,
) -> dict[str, Any]:
    """Build a report with a status derived from captured checks only."""
    status = "PASS" if all(check["result"] != "FAIL" for check in checks) else "FAIL"
    return {
        "id": report_id,
        "title": title,
        "date": _now(),
        "branch": branch,
        "commit": commit,
        "status": status,
        "summary": summary,
        "checks": checks,
        "findings": findings or [],
        "limitations": limitations or [],
        "next_steps": next_steps or [],
    }
