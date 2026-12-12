#!/usr/bin/env python3
"""Render every JSON QA report in a directory to a sibling HTML file."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from basira.reporting.qa import render_reports

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "reports" / "qa")
    args = parser.parse_args()

    rendered = render_reports(args.dir)
    if not rendered:
        print(f"no JSON reports found in {args.dir}")
        return 1
    for path in rendered:
        print(f"rendered {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
