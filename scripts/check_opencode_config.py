#!/usr/bin/env python3
"""Validate OpenCode configuration against the official schema snapshot.

Also checks the installed runtime's resolved configuration, supporting both
the v1 (1.18.x) dict output and the v2 (2.x) list-of-documents output from
`opencode debug config`. Run `--update-schema` to refresh the vendored schemas.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = Path(__file__).resolve().parent / "schema"
CONFIG_SCHEMA = SCHEMA_DIR / "opencode-config.schema.json"
MODELS_SCHEMA = SCHEMA_DIR / "models-dev-model-schema.json"

CONFIG_FILES = [
    ROOT / "opencode.json",
    ROOT / "config" / "opencode" / "global.example.json",
]

V2_ONLY_TOP_LEVEL = {"providers", "agents"}
CONFIG_SCHEMA_URL = "https://opencode.ai/config.json"
MODELS_SCHEMA_URL = "https://models.dev/model-schema.json"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "basira-check/0.1"})
    return urllib.request.urlopen(request, timeout=30).read()


def update_schema() -> int:
    SCHEMA_DIR.mkdir(parents=True, exist_ok=True)
    for url, target in [(CONFIG_SCHEMA_URL, CONFIG_SCHEMA), (MODELS_SCHEMA_URL, MODELS_SCHEMA)]:
        target.write_bytes(fetch(url))
        print(f"updated {target.relative_to(ROOT)} from {url}")
    return 0


def load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_configs() -> list[str]:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    failures: list[str] = []
    schema = load_json(CONFIG_SCHEMA)
    registry = Registry().with_resource(CONFIG_SCHEMA_URL, Resource.from_contents(schema))
    if MODELS_SCHEMA.exists():
        registry = registry.with_resource(
            MODELS_SCHEMA_URL, Resource.from_contents(load_json(MODELS_SCHEMA))
        )

    validator = Draft202012Validator(schema, registry=registry)

    for config_path in CONFIG_FILES:
        if not config_path.exists():
            continue
        config = load_json(config_path)
        rel = config_path.relative_to(ROOT)

        if isinstance(config, dict):
            banned = V2_ONLY_TOP_LEVEL.intersection(config)
            if banned:
                failures.append(
                    f"{rel}: v2-only top-level keys {sorted(banned)} are not adopted by "
                    "this project yet (D-014); use 'provider'/'agent'"
                )

        errors = sorted(validator.iter_errors(config), key=lambda e: list(e.path))
        for error in errors[:20]:
            location = "/".join(str(part) for part in error.path) or "<root>"
            failures.append(f"{rel}: {location}: {error.message[:300]}")

    return failures


def runtime_check() -> list[str]:
    binary = shutil.which("opencode")
    config_path = ROOT / "opencode.json"
    if binary is None or not config_path.exists():
        print("runtime check skipped (opencode binary or repo config absent)")
        return []

    proc = subprocess.run(
        [binary, "debug", "config"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        return [f"opencode debug config failed (exit {proc.returncode}): {proc.stderr[:500]}"]

    try:
        resolved = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return [f"opencode debug config did not emit JSON: {exc}"]

    failures: list[str] = []
    if isinstance(resolved, dict):
        agents = resolved.get("agent") or {}
    elif isinstance(resolved, list):
        agents = {}
        for document in resolved:
            if not isinstance(document, dict):
                continue
            info = document.get("info")
            if not isinstance(info, dict):
                continue
            layer_agents = info.get("agents") or info.get("agent") or {}
            if isinstance(layer_agents, dict):
                agents.update(layer_agents)
    else:
        return [f"opencode debug config emitted unexpected JSON type: {type(resolved).__name__}"]

    for name in ("plan", "build", "review", "research"):
        if name not in agents:
            failures.append(f"runtime config missing agent: {name}")
    return failures


def main() -> int:
    if "--update-schema" in sys.argv:
        return update_schema()

    if not CONFIG_SCHEMA.exists():
        print("CONFIG CHECK SKIPPED (vendored schema absent; run --update-schema)")
        return 0

    if not any(path.exists() for path in CONFIG_FILES):
        print("CONFIG CHECK SKIPPED (no OpenCode configs yet)")
        return 0

    failures = validate_configs()
    failures.extend(runtime_check())

    if failures:
        print("OPENCODE CONFIG CHECK FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("OPENCODE CONFIG CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
