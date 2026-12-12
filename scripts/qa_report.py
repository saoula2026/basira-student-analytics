#!/usr/bin/env python3
"""Add or replace one evidence-backed QA record in the consolidated report.

The single ``reports/qa/qa_report.json`` file is updated in place and its
``reports/qa/qa_report.html`` sibling is re-rendered. Status is derived from
command exit codes. There is no manual PASS override.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from basira.reporting.qa import (
    capture_check,
    empty_collection,
    make_report,
    upsert_report,
    validate_collection,
    write_collection,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "reports" / "qa" / "qa_report.json"


def git_output(*args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def parse_check(value: str) -> tuple[str, str]:
    label, separator, command = value.partition("::")
    if not separator or not label.strip() or not command.strip():
        raise argparse.ArgumentTypeError("expected 'LABEL::COMMAND'")
    return label.strip(), command.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="report_id")
    parser.add_argument("--title", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--branch", default=None)
    parser.add_argument("--commit", default=None)
    parser.add_argument(
        "--check",
        action="append",
        type=parse_check,
        required=True,
        help="Repeatable 'LABEL::COMMAND'; captured verbatim",
    )
    parser.add_argument("--finding", action="append", default=[])
    parser.add_argument("--limitation", action="append", default=[])
    parser.add_argument("--next", action="append", default=[], dest="next_steps")
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_FILE,
        help="Consolidated JSON report to update (default: reports/qa/qa_report.json)",
    )
    args = parser.parse_args()

    if args.file.exists():
        collection = json.loads(args.file.read_text(encoding="utf-8"))
        validate_collection(collection)
    else:
        collection = empty_collection()

    checks = [capture_check(label, command, cwd=ROOT) for label, command in args.check]
    report = make_report(
        report_id=args.report_id,
        title=args.title,
        summary=args.summary,
        branch=args.branch or git_output("branch", "--show-current"),
        commit=args.commit or git_output("rev-parse", "--short", "HEAD"),
        checks=checks,
        findings=args.finding,
        limitations=args.limitation,
        next_steps=args.next_steps,
    )
    collection = upsert_report(collection, report)
    json_path, html_path = write_collection(collection, args.file)

    print(f"status: {report['status']}")
    print(f"json: {json_path}")
    print(f"html: {html_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
