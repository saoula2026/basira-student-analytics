"""Evidence-backed QA reports: validated JSON plus a standalone HTML render.

A report is only allowed to claim ``PASS`` when every captured check has
result ``PASS`` or ``SKIP``. Command output and exit codes are recorded
verbatim; there is no manual PASS override.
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


def _list_section(title: str, items: list[str]) -> str:
    if not items:
        return (
            f'<section><h2>{html.escape(title)}</h2><p class="muted">None recorded.</p></section>'
        )
    rows = "".join(f"<li>{html.escape(item)}</li>" for item in items)
    return f"<section><h2>{html.escape(title)}</h2><ul>{rows}</ul></section>"


def render_html(report: dict[str, Any]) -> str:
    """Render a validated report to a standalone HTML document."""
    validate_report(report)

    status = report["status"]
    check_rows = []
    for check in report["checks"]:
        result = check["result"]
        exit_code = check.get("exit_code", "")
        output = str(check["output"])
        badge = html.escape(result.lower())
        result_text = html.escape(result)
        check_rows.append(
            "<tr>"
            f"<td>{html.escape(str(check['label']))}</td>"
            f"<td><code>{html.escape(str(check['command']))}</code></td>"
            f'<td><span class="badge {badge}">{result_text}</span></td>'
            f"<td>{html.escape(str(exit_code))}</td>"
            f"<td><pre>{html.escape(output)}</pre></td>"
            "</tr>"
        )

    page_title = f"{html.escape(str(report['id']))} — {html.escape(str(report['title']))}"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto;
         padding: 0 1rem; line-height: 1.5; }}
  header {{ border-bottom: 3px solid
           {("#1a7f37" if status == "PASS" else "#c62828")}; padding-bottom: 1rem; }}
  .badge {{ display: inline-block; padding: .1rem .5rem; border-radius: 4px; font-weight: 600; }}
  .badge.pass {{ background: #1a7f37; color: white; }}
  .badge.fail {{ background: #c62828; color: white; }}
  .badge.skip {{ background: #6c757d; color: white; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ border: 1px solid #8884; padding: .5rem; text-align: left; vertical-align: top; }}
  pre {{ white-space: pre-wrap; word-break: break-word; margin: 0;
         max-height: 18rem; overflow: auto; }}
  .meta {{ display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1rem; }}
  .muted {{ color: #6c757d; }}
  footer {{ margin-top: 2rem; border-top: 1px solid #8884; padding-top: 1rem; }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(str(report["title"]))}</h1>
  <p><span class="badge {"pass" if status == "PASS" else "fail"}">{html.escape(status)}</span></p>
  <p>{html.escape(str(report["summary"]))}</p>
</header>
<section>
  <h2>Metadata</h2>
  <div class="meta">
    <strong>Task</strong><span>{html.escape(str(report["id"]))}</span>
    <strong>Date (UTC)</strong><span>{html.escape(str(report["date"]))}</span>
    <strong>Branch</strong><span><code>{html.escape(str(report["branch"]))}</code></span>
    <strong>Commit</strong><span><code>{html.escape(str(report["commit"]))}</code></span>
  </div>
</section>
<section>
  <h2>Checks</h2>
  <table>
    <thead><tr>
      <th>Check</th><th>Command</th><th>Result</th><th>Exit</th><th>Captured output</th>
    </tr></thead>
    <tbody>{"".join(check_rows)}</tbody>
  </table>
  <p class="muted">Status PASS is only allowed when every captured check passes or skips.</p>
</section>
{_list_section("Findings", report["findings"])}
{_list_section("Limitations", report["limitations"])}
{_list_section("Next steps", report["next_steps"])}
<footer class="muted">
  Generated by basira.reporting.qa from captured command output; no manual PASS override.
</footer>
</body>
</html>
"""


def write_report(report: dict[str, Any], base_path: str | Path) -> tuple[Path, Path]:
    """Write ``<base>.json`` and ``<base>.html``; return both paths."""
    base = Path(base_path)
    if base.suffix in {".json", ".html"}:
        base = base.with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)

    html_text = render_html(report)
    json_path = base.with_suffix(".json")
    html_path = base.with_suffix(".html")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
        "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "branch": branch,
        "commit": commit,
        "status": status,
        "summary": summary,
        "checks": checks,
        "findings": findings or [],
        "limitations": limitations or [],
        "next_steps": next_steps or [],
    }


def render_reports(directory: str | Path) -> list[Path]:
    """Render every ``*.json`` report in a directory to a sibling ``.html``."""
    report_dir = Path(directory)
    rendered: list[Path] = []
    for json_path in sorted(report_dir.glob("*.json")):
        report = json.loads(json_path.read_text(encoding="utf-8"))
        html_path = json_path.with_suffix(".html")
        html_path.write_text(render_html(report), encoding="utf-8")
        rendered.append(html_path)
    return rendered
