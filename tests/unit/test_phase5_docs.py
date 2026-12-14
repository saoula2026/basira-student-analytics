"""Phase 5 documentation guards: README/ARCHITECTURE/MODEL_SELECTION truthfulness.

Failures here mean public docs drifted from the shipped system (stale status,
missing screenshots/results, invented components). Artifact-existence checks
only; wording stays free-form.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_readme_status_reflects_approval_and_v2() -> None:
    readme = _read("README.md")
    assert "APPROVED" in readme
    assert "approval pending" not in readme.lower()
    assert "D-025" in readme or "D-026" in readme


def test_readme_references_existing_screenshots() -> None:
    readme = _read("README.md")
    assert "reports/figures/phase5_screenshots/" in readme
    for name in (
        "phase5_overview_en.png",
        "phase5_performance_en.png",
        "phase5_explanations_en.png",
        "phase5_predict_en.png",
    ):
        assert (ROOT / "reports/figures/phase5_screenshots" / name).is_file(), name


def test_readme_has_results_and_limitations_sections() -> None:
    readme = _read("README.md").lower()
    assert "## results" in readme
    assert "## limitations" in readme
    # Honest-scope markers that must survive polish.
    assert "potentially compromised" in readme
    assert "production-oriented research prototype" in readme


def test_architecture_matches_actual_dashboard() -> None:
    arch = _read("docs/ARCHITECTURE.md")
    for page in ("Overview", "Performance", "Explanations", "Predict"):
        assert page in arch
    assert "connection.ts" in arch
    assert "Recharts" not in arch
    assert "imbalanced-learn" not in arch


def test_model_selection_records_v1_and_v2_outcomes() -> None:
    doc = _read("docs/MODEL_SELECTION.md")
    assert "cheapest within 1 std" in doc.lower()
    assert "no intervention" in doc.lower() or "not adopted" in doc.lower()
    assert "D-025" in doc


def test_decisions_has_fairness_followup_decision() -> None:
    decisions = _read("docs/DECISIONS.md")
    assert "## D-026" in decisions
    assert "Scholarship" in decisions.split("## D-026", 1)[1]
