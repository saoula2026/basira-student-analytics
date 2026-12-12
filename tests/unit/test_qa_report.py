from __future__ import annotations

import json
from pathlib import Path

import pytest

from basira.reporting.qa import capture_check, render_html, validate_report, write_report


def make_report(**overrides: object) -> dict[str, object]:
    report: dict[str, object] = {
        "id": "T-000",
        "title": "Example QA report",
        "date": "2026-12-12T00:00:00Z",
        "branch": "feature/example",
        "commit": "abc1234",
        "status": "PASS",
        "summary": "All checks ran.",
        "checks": [
            {
                "label": "unit tests",
                "command": "pytest",
                "result": "PASS",
                "exit_code": 0,
                "output": "1 passed",
            }
        ],
        "findings": [],
        "limitations": [],
        "next_steps": [],
    }
    report.update(overrides)
    return report


def test_validate_rejects_pass_with_failing_check() -> None:
    report = make_report(
        checks=[
            {
                "label": "unit tests",
                "command": "pytest",
                "result": "FAIL",
                "exit_code": 1,
                "output": "1 failed",
            }
        ]
    )

    with pytest.raises(ValueError, match="status PASS"):
        validate_report(report)


def test_validate_rejects_missing_required_field() -> None:
    report = make_report()
    del report["commit"]

    with pytest.raises(ValueError, match="commit"):
        validate_report(report)


def test_render_escapes_html_and_includes_evidence() -> None:
    report = make_report(findings=["<script>alert(1)</script>"])

    html = render_html(report)

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "pytest" in html
    assert "All checks ran." in html


def test_write_report_creates_separate_json_and_html(tmp_path: Path) -> None:
    json_path, html_path = write_report(make_report(), tmp_path / "reports" / "t000")

    assert json.loads(json_path.read_text())["id"] == "T-000"
    assert "Example QA report" in html_path.read_text()


def test_capture_check_records_success_and_output() -> None:
    check = capture_check("echo", "printf hello")

    assert check["result"] == "PASS"
    assert check["exit_code"] == 0
    assert "hello" in str(check["output"])


def test_capture_check_records_failure() -> None:
    check = capture_check("fail", "exit 3")

    assert check["result"] == "FAIL"
    assert check["exit_code"] == 3


def test_make_report_derives_fail_status_from_checks() -> None:
    from basira.reporting.qa import make_report

    report = make_report(
        report_id="T-001",
        title="failing",
        summary="one check failed",
        branch="b",
        commit="c",
        checks=[{"label": "x", "command": "false", "result": "FAIL", "exit_code": 1, "output": ""}],
    )

    assert report["status"] == "FAIL"


def test_render_reports_creates_html_for_each_json(tmp_path: Path) -> None:
    from basira.reporting.qa import render_reports

    json_path, html_path = write_report(make_report(), tmp_path / "one")
    json_path_2, html_path_2 = write_report(
        make_report(report_id="T-002", title="Second report"), tmp_path / "two"
    )
    html_path.unlink()
    html_path_2.unlink()

    rendered = render_reports(tmp_path)

    assert sorted(path.name for path in rendered) == ["one.html", "two.html"]
    assert html_path.exists() and html_path_2.exists()
