"""Guards for Part 1 dashboard remediation: manual-input ranges and framing.

The dashboard has no JS test runner (adding one needs dependency approval),
so following the ``test_notebook_artifacts.py`` precedent these checks read
the committed TypeScript sources and assert the contract the form relies on:

- grade fields carry the documented scales (semester grade 0-20, previous /
  admission grades 0-200) as hard ``min``/``max`` bounds;
- count fields are non-negative whole numbers with dataset-observed maxima
  used for warnings;
- every plain numeric/code input has a visible range/scale hint;
- user-facing Predict copy uses general completed-semester framing, while
  the API feature ``name:`` keys stay exactly as the backend expects.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FEATURES_TS = ROOT / "dashboard" / "src" / "features.ts"
PREDICT_TSX = ROOT / "dashboard" / "src" / "pages" / "Predict.tsx"
APP_TSX = ROOT / "dashboard" / "src" / "App.tsx"


def _feature_blocks() -> dict[str, str]:
    """Map each FEATURES entry name to its source block (name -> next entry)."""
    text = FEATURES_TS.read_text(encoding="utf-8")
    entries = text.split('name: "')[1:]
    blocks: dict[str, str] = {}
    for entry in entries:
        name, _, rest = entry.partition('"')
        blocks[name] = rest.split('name: "')[0]
    return blocks


def test_semester_grade_uses_hard_0_to_20_scale() -> None:
    block = _feature_blocks()["Curricular units 1st sem (grade)"]
    assert "min: 0" in block
    assert "max: 20" in block
    assert "0–20 scale" in block
    assert "not 0–100" in block


def test_previous_and_admission_grades_use_hard_0_to_200_scale() -> None:
    blocks = _feature_blocks()
    for name in ("Previous qualification (grade)", "Admission grade"):
        assert "min: 0" in blocks[name], name
        assert "max: 200" in blocks[name], name
        assert "0–200 scale" in blocks[name], name
        assert "not 0–100" in blocks[name], name


def test_semester_counts_are_non_negative_integers_with_observed_maxima() -> None:
    blocks = _feature_blocks()
    expected_maxima = {
        "Curricular units 1st sem (credited)": "observedMax: 20",
        "Curricular units 1st sem (enrolled)": "observedMax: 26",
        "Curricular units 1st sem (evaluations)": "observedMax: 45",
        "Curricular units 1st sem (approved)": "observedMax: 26",
        "Curricular units 1st sem (without evaluations)": "observedMax: 12",
    }
    for name, observed in expected_maxima.items():
        assert "min: 0" in blocks[name], name
        assert "integer: true" in blocks[name], name
        assert observed in blocks[name], name


def test_every_plain_input_has_a_range_or_scale_hint() -> None:
    blocks = _feature_blocks()
    plain = {name: block for name, block in blocks.items() if "options:" not in block}
    dropdowns = {name: block for name, block in blocks.items() if "options:" in block}
    # Part 4: categorical codes became <select> dropdowns (18 fields);
    # the remaining plain numeric inputs still require scale hints.
    assert len(plain) >= 10
    assert len(dropdowns) >= 18
    for name, block in plain.items():
        assert "hint:" in block, f"{name} is a plain input without a hint"


def test_predict_copy_uses_general_semester_framing() -> None:
    features = FEATURES_TS.read_text(encoding="utf-8")
    predict = PREDICT_TSX.read_text(encoding="utf-8")
    app = APP_TSX.read_text(encoding="utf-8")
    assert "Latest semester performance" in features
    assert "First-semester performance" not in features
    assert "end-of-first-semester" not in predict
    assert "end-of-first-semester" not in app
    for line in features.splitlines():
        stripped = line.strip()
        if stripped.startswith(("hint:", "title:", "description:", "label:")):
            assert "1st semester" not in stripped, stripped
            assert "First-semester" not in stripped, stripped


def test_api_feature_names_are_unchanged() -> None:
    blocks = _feature_blocks()
    assert "Curricular units 1st sem (grade)" in blocks
    assert "Curricular units 1st sem (approved)" in blocks
    assert len(blocks) == 30


def test_predict_form_validates_ranges_inline_and_on_submit() -> None:
    predict = PREDICT_TSX.read_text(encoding="utf-8")
    features = FEATURES_TS.read_text(encoding="utf-8")
    assert "validateFeatureValue" in features
    assert "rangeWarning" in features
    assert "validateFeatureValue" in predict
    assert "rangeWarning" in predict
    assert "aria-describedby" in predict
    assert "aria-invalid" in predict
    assert "noValidate" in predict
