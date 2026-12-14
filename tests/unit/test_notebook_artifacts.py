"""Guards for the committed research-workspace notebook artifacts.

Notebooks are committed with outputs so a reader can inspect them without
rerunning. These checks catch the failure modes found during QA: an
unexecuted notebook, error/stderr outputs, and missing inline figures.
Execution itself happens only via ``make notebooks`` (never in
``make verify``) so verification stays fast.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parents[2] / "notebooks"
EXPECTED_NOTEBOOKS = [
    "01_eda.ipynb",
    "02_modeling.ipynb",
    "03_evaluation_and_uncertainty.ipynb",
    "04_robustness_and_transfer.ipynb",
    "05_explainability_and_fairness.ipynb",
]


def _notebook(name: str) -> tuple[Path, dict]:
    path = NOTEBOOKS_DIR / name
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_workspace_notebook_set_is_complete() -> None:
    present = sorted(path.name for path in NOTEBOOKS_DIR.glob("0*.ipynb"))
    assert present == EXPECTED_NOTEBOOKS


@pytest.mark.parametrize("name", EXPECTED_NOTEBOOKS)
def test_notebook_is_executed_without_errors(name: str) -> None:
    path, notebook = _notebook(name)
    assert path.is_file()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 4, f"{name} has too few code cells"
    for index, cell in enumerate(code_cells):
        assert cell.get("execution_count"), f"{name} code cell {index} was never executed"
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"{name} cell {index} has an error output"
            if output.get("output_type") == "stream":
                assert output.get("name") != "stderr", f"{name} cell {index} wrote to stderr"


@pytest.mark.parametrize("name", EXPECTED_NOTEBOOKS)
def test_notebook_embeds_inline_figures(name: str) -> None:
    _, notebook = _notebook(name)
    images = [
        output
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    assert len(images) >= 1, f"{name} has no inline figure"


def test_eda_notebook_embeds_the_three_eda_figures() -> None:
    _, notebook = _notebook("01_eda.ipynb")
    images = [
        output
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    assert len(images) == 3
