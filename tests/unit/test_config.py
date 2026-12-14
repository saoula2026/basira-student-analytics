"""Unit tests for global configuration."""

from __future__ import annotations

import random

from basira.config import RANDOM_STATE, SEED, get_paths


def test_seed_is_fixed() -> None:
    assert SEED == 42
    assert RANDOM_STATE == SEED


def test_seed_reproducible() -> None:
    def draw() -> list[float]:
        rng = random.Random(SEED)
        return [rng.random() for _ in range(5)]

    assert draw() == draw()


def test_project_paths_exist() -> None:
    paths = get_paths()
    assert paths.root.is_dir()
    assert paths.data_raw.is_dir()
    assert paths.models.is_dir()
    # reports/ is a local-only workspace (gitignored in the public tree);
    # assert the configured location, not its presence in a fresh clone.
    assert paths.reports_figures.name == "figures"
    assert paths.reports_figures.parent.name == "reports"
