"""Integration smoke test for the repository layout."""

from __future__ import annotations

from basira.config import get_paths


def test_repository_layout() -> None:
    paths = get_paths()
    assert (paths.root / "pyproject.toml").is_file()
    assert (paths.root / "Makefile").is_file()
    assert paths.experiments_configs.is_dir()
