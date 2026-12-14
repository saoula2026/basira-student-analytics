#!/usr/bin/env python3
"""Validate and render the consolidated QA JSON report to its HTML sibling."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from basira.reporting.qa import validate_collection, write_collection

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "reports" / "qa" / "qa_report.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()

    if not args.file.exists():
        print(f"no consolidated QA report found at {args.file}")
        return 1

    collection = json.loads(args.file.read_text(encoding="utf-8"))
    validate_collection(collection)
    json_path, html_path = write_collection(collection, args.file)
    print(f"reports: {len(collection['reports'])}")
    print(f"json: {json_path}")
    print(f"html: {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
