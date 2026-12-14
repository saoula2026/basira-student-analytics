#!/usr/bin/env python3
"""Verify the repository structure and that forbidden artifacts are untracked."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "pyproject.toml",
    "Makefile",
    "src/basira/__init__.py",
    "src/basira/config.py",
    "tests/unit",
    "tests/integration",
    "tests/leakage",
    "tests/api",
    "scripts",
    "experiments/configs",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "models",
    "notebooks",
    "dashboard",
]

FORBIDDEN_TRACKED = [
    (".env", "environment file"),
    ("secrets/", "secrets directory"),
    (".key", "private key"),
    (".pem", "certificate/key"),
    (".gguf", "model binary"),
]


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
    failures: list[str] = []

    for rel in REQUIRED_PATHS:
        if not (ROOT / rel).exists():
            failures.append(f"missing required path: {rel}")

    for path in tracked_files():
        if path == ".env.example":
            continue
        for token, label in FORBIDDEN_TRACKED:
            if path == ".env" or path.startswith(token) or path.endswith(token):
                failures.append(f"forbidden tracked {label}: {path}")
        if path.startswith("data/") and not path.endswith(".gitkeep"):
            failures.append(f"forbidden tracked data file: {path}")
        if path.startswith("models/") and not path.endswith(".gitkeep"):
            failures.append(f"forbidden tracked model artifact: {path}")
        if path.startswith("reports/"):
            failures.append(f"internal reports must not be tracked: {path}")
        if path.startswith("experiments/runs/") and not path.endswith(".gitkeep"):
            failures.append(f"forbidden tracked experiment output: {path}")

    if failures:
        print("STRUCTURE CHECK FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("STRUCTURE CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
