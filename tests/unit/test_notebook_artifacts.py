"""Guards for the committed EDA notebook artifacts.

The notebook is committed with outputs so a reader can inspect it without the
raw data. These checks catch the failure modes found during QA: an unexecuted
notebook, error/stderr outputs, and missing inline figures.
"""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "01_eda.ipynb"


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_notebook_exists_and_has_code_cells() -> None:
    assert NOTEBOOK.is_file()
    cells = _notebook()["cells"]
    assert sum(1 for cell in cells if cell["cell_type"] == "code") >= 5


def test_every_code_cell_is_executed_without_errors() -> None:
    code_cells = [cell for cell in _notebook()["cells"] if cell["cell_type"] == "code"]
    for index, cell in enumerate(code_cells):
        assert cell.get("execution_count"), f"code cell {index} was never executed"
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"code cell {index} has an error output"
            if output.get("output_type") == "stream":
                assert output.get("name") != "stderr", f"code cell {index} wrote to stderr"


def test_notebook_embeds_the_three_eda_figures() -> None:
    images = [
        output
        for cell in _notebook()["cells"]
        if cell["cell_type"] == "code"
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    assert len(images) == 3
