#!/usr/bin/env python3
"""Scan git-tracked text files for likely credentials. Never prints secrets."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = [
    ("openai/anthropic-style key", re.compile(r"sk-(?:ant-)?[A-Za-z0-9_-]{20,}")),
    ("google api key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("github token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("aws access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("slack token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
]

ALLOWED_FILES = {".env.example"}
ALLOWED_MARKERS = ("{env:", "{file:", "CHANGE_ME", "<your", "example")


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    return [line for line in out.splitlines() if line]


def main() -> int:
    findings: list[str] = []

    for rel in tracked_files():
        if rel in ALLOWED_FILES:
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if any(marker in line for marker in ALLOWED_MARKERS):
                continue
            for label, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{lineno} possible {label}")

    if findings:
        print("SECRET CHECK FAILED")
        for finding in findings:
            print(f"  - {finding}")
        print("Remove the secret, rotate it, and use {env:VAR} or {file:path} instead.")
        return 1

    print("SECRET CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
