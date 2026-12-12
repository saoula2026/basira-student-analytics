#!/usr/bin/env python3
"""Create an evidence-backed QA report (JSON + HTML) from captured checks.

Status is derived from command exit codes. There is no manual PASS override.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from basira.reporting.qa import capture_check, make_report, write_report

ROOT = Path(__file__).resolve().parents[1]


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
    parser.add_argument("--out", type=Path, required=True, help="Base path (no suffix)")
    args = parser.parse_args()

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
    json_path, html_path = write_report(report, args.out)

    print(f"status: {report['status']}")
    print(f"json: {json_path}")
    print(f"html: {html_path}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
