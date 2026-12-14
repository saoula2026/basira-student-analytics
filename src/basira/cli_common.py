"""Shared CLI/config boilerplate for experiment runners (Part 6 dedupe).

Runner scripts keep their domain logic in ``run()``; this module owns the
repeated mechanics: ROOT-relative path resolution, YAML config loading,
canonical config hashing, the standard ``--config/--data/--phase2-run/
--out-dir`` argument family, default run-directory resolution, JSON result
writing, and tiny Markdown table rendering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from basira.config import ROOT


@dataclass(frozen=True)
class StandardPaths:
    """Resolved inputs for a standard experiment runner."""

    config: dict[str, Any]
    data_path: Path | None
    phase2_run_dir: Path | None
    out_dir: Path


def resolve_path(path: str | Path) -> Path:
    """Resolve ``path`` against the project root unless it is absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file; require a top-level mapping."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return config


def config_hash(config: dict[str, Any]) -> str:
    """Stable SHA-256 of the canonical YAML dumps of ``config``."""
    canonical = yaml.safe_dump(config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_standard_parser(
    description: str,
    *,
    default_config: str | Path,
    include_data: bool = True,
    include_phase2_run: bool = True,
    include_out_dir: bool = True,
) -> argparse.ArgumentParser:
    """ArgumentParser with the standard runner argument family."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(default_config))
    if include_data:
        parser.add_argument("--data", default=None, help="override config data_path")
    if include_phase2_run:
        parser.add_argument("--phase2-run", default=None, help="override config phase2_run")
    if include_out_dir:
        parser.add_argument("--out-dir", default=None, help="run output directory")
    return parser


def resolve_standard_paths(
    args: argparse.Namespace,
    *,
    require_data: bool = False,
    require_phase2_run: bool = False,
    data_key: str = "data_path",
    phase2_key: str = "phase2_run",
) -> StandardPaths:
    """Resolve config/data/phase2-run/out-dir from parsed args + config values.

    CLI overrides win over config values; relative paths anchor at the project
    root. The default output directory is
    ``experiments/runs/{experiment_id}-seed{seed}``.
    """
    config = load_yaml_config(resolve_path(args.config))

    data_override = getattr(args, "data", None)
    if data_override:
        data_path: Path | None = resolve_path(data_override)
    elif data_key in config:
        data_path = resolve_path(config[data_key])
    elif require_data:
        raise ValueError(f"config is missing required key {data_key!r} and no --data override")
    else:
        data_path = None

    phase2_override = getattr(args, "phase2_run", None)
    if phase2_override:
        phase2_run_dir: Path | None = resolve_path(phase2_override)
    elif phase2_key in config:
        phase2_run_dir = resolve_path(config[phase2_key])
    elif require_phase2_run:
        raise ValueError(
            f"config is missing required key {phase2_key!r} and no --phase2-run override"
        )
    else:
        phase2_run_dir = None

    if getattr(args, "out_dir", None):
        out_dir = resolve_path(args.out_dir)
    else:
        out_dir = ROOT / "experiments" / "runs" / f"{config['experiment_id']}-seed{config['seed']}"

    return StandardPaths(
        config=config,
        data_path=data_path,
        phase2_run_dir=phase2_run_dir,
        out_dir=out_dir,
    )


def write_json(path: str | Path, payload: Any) -> Path:
    """Write ``payload`` as indented JSON, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Render a GitHub-flavoured Markdown table from pre-formatted cells."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines
