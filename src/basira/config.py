"""Global configuration: paths, seeds, constants.

No model or provider identifiers belong in application code. LLM access is
exclusively configured in OpenCode (see docs/OPENCODE_SETUP.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SEED: int = 42
RANDOM_STATE: int = SEED

ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """Canonical project paths."""

    root: Path = ROOT
    data_raw: Path = ROOT / "data" / "raw"
    data_interim: Path = ROOT / "data" / "interim"
    data_processed: Path = ROOT / "data" / "processed"
    data_external: Path = ROOT / "data" / "external"
    experiments_configs: Path = ROOT / "experiments" / "configs"
    experiments_runs: Path = ROOT / "experiments" / "runs"
    models: Path = ROOT / "models"
    reports_figures: Path = ROOT / "reports" / "figures"
    reports_tables: Path = ROOT / "reports" / "tables"


def get_paths() -> Paths:
    """Return the canonical project paths."""
    return Paths()
