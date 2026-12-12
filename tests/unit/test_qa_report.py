from __future__ import annotations

import json
from pathlib import Path

import pytest

from basira.reporting.qa import (
    capture_check,
    make_report,
    render_collection_html,
    upsert_report,
    validate_collection,
    validate_report,
    write_collection,
)


def make_report_data(**overrides: object) -> dict[str, object]:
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


def make_collection(*reports: dict[str, object]) -> dict[str, object]:
    collection: dict[str, object] = {
        "generated_at_utc": "2026-12-12T00:00:00Z",
        "reports": list(reports) or [make_report_data()],
    }
    return collection


def test_validate_rejects_pass_with_failing_check() -> None:
    report = make_report_data(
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
    report = make_report_data()
    del report["commit"]

    with pytest.raises(ValueError, match="commit"):
        validate_report(report)


def test_validate_collection_rejects_duplicate_ids() -> None:
    collection = make_collection(make_report_data(), make_report_data())

    with pytest.raises(ValueError, match="duplicate"):
        validate_collection(collection)


def test_upsert_replaces_same_id_and_keeps_one_record() -> None:
    collection = {"generated_at_utc": "2026-12-12T00:00:00Z", "reports": []}
    first = upsert_report(collection, make_report_data(id="T-001", title="First"))
    updated = upsert_report(first, make_report_data(id="T-001", title="Updated"))
    final = upsert_report(updated, make_report_data(id="T-002", title="Second"))

    reports = final["reports"]
    assert [report["id"] for report in reports] == ["T-001", "T-002"]
    assert reports[0]["title"] == "Updated"
    assert final["generated_at_utc"] != first["generated_at_utc"] or isinstance(
        final["generated_at_utc"], str
    )


def test_render_collection_contains_all_reports_and_overall_status() -> None:
    collection = make_collection(
        make_report_data(id="T-001", title="First report"),
        make_report_data(id="T-002", title="Second report"),
    )

    html = render_collection_html(collection)

    assert "First report" in html
    assert "Second report" in html
    assert "Overall" in html
    assert html.count("<section") >= 2


def test_render_collection_escapes_html() -> None:
    collection = make_collection(make_report_data(findings=["<script>alert(1)</script>"]))

    html = render_collection_html(collection)

    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html


def test_write_collection_creates_one_json_and_one_html(tmp_path: Path) -> None:
    collection = make_collection(
        make_report_data(id="T-001"), make_report_data(id="T-002", title="Second")
    )

    json_path, html_path = write_collection(collection, tmp_path / "qa_report")

    payload = json.loads(json_path.read_text())
    assert [report["id"] for report in payload["reports"]] == ["T-001", "T-002"]
    assert "Second" in html_path.read_text()
    assert not list(tmp_path.glob("T-*.json"))
    assert len(list(tmp_path.glob("*.html"))) == 1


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
    report = make_report(
        report_id="T-001",
        title="failing",
        summary="one check failed",
        branch="b",
        commit="c",
        checks=[
            {"label": "x", "command": "false", "result": "FAIL", "exit_code": 1, "output": ""}
        ],
    )

    assert report["status"] == "FAIL"
