#!/usr/bin/env python3
"""Verify required documentation and key governance content exist."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DOCS = [
    "README.md",
    "docs/ARCHITECTURE.md",
    "docs/DATASET_STRATEGY.md",
    "docs/DECISIONS.md",
    "docs/ETHICS.md",
    "docs/METHODOLOGY.md",
    "docs/MODEL_SELECTION.md",
    "docs/PITCH.md",
    "docs/PRODUCT_SPEC.md",
    "docs/RESEARCH_QUESTIONS.md",
    "docs/ROADMAP.md",
]

REQUIRED_CONTENT = [
    ("README.md", "production-oriented research prototype"),
    ("docs/DECISIONS.md", "D-006"),
    ("docs/DECISIONS.md", "D-007"),
    ("docs/DECISIONS.md", "D-008"),
]


def main() -> int:
    if not (ROOT / "docs" / "ARCHITECTURE.md").exists():
        print("DOC CHECK SKIPPED (documentation split not yet created)")
        return 0

    failures: list[str] = []
    for rel in REQUIRED_DOCS:
        if not (ROOT / rel).is_file():
            failures.append(f"missing document: {rel}")

    for rel, needle in REQUIRED_CONTENT:
        path = ROOT / rel
        if path.is_file() and needle.lower() not in path.read_text(encoding="utf-8").lower():
            failures.append(f"{rel} missing required content: {needle!r}")

    if failures:
        print("DOC CHECK FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("DOC CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
