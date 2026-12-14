"""Guards for Part 4: UCI dropdowns, optional fields, full Arabic audit.

Source-level guards (dashboard has no JS test runner): categorical fields
render as verified-codebook dropdowns, optional fields support explicit
omission with backend baselines, secondary groups are collapsible, the
Predict fairness box is replaced by a calm result-panel advisory, and
the remaining pages consume the en/ar dictionaries (no hard-coded copy
left in page components). Real-code checks run against the local UCI
CSV where available via the contract tests in tests/api.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "dashboard" / "src"


def _text(rel: str) -> str:
    return (SRC / rel).read_text(encoding="utf-8")


def test_codebook_has_verified_uci_labels() -> None:
    codebook = _text("codebook.ts")
    # UCI API codebook (dataset 697): Gender 1=male, 0=female.
    assert 'en: "Male (1)"' in codebook
    assert 'en: "Female (0)"' in codebook
    assert 'en: "Nursing (9500)"' in codebook
    assert 'en: "Portuguese (1)"' in codebook
    assert "archive.ics.uci.edu/api/dataset?id=697" in codebook


def test_categorical_fields_use_dropdown_options() -> None:
    features = _text("features.ts")
    for name in (
        "Marital status",
        "Gender",
        "Nacionality",
        "Application mode",
        "Application order",
        "Course",
        "Previous qualification",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
    ):
        assert f'UCI_CODE_OPTIONS["{name}"]' in features, name


def test_optional_fields_are_flagged_and_omittable() -> None:
    features = _text("features.ts")
    assert features.count("optional: true") == 7
    predict = _text("pages/Predict.tsx")
    assert "toggleOmitted" in predict
    assert "t.predict.notProvided" in predict
    assert "continue; // omitted optional" in predict


def test_secondary_groups_are_collapsible() -> None:
    predict = _text("pages/Predict.tsx")
    assert "collapsible-group" in predict
    assert "<details" in predict
    assert 'group.id === "family"' in predict
    assert 'group.id === "context"' in predict


def test_fairness_box_replaced_by_calm_result_advisory() -> None:
    predict = _text("pages/Predict.tsx")
    assert "fairness-note" not in predict
    assert "t.predict.resultAdvisory" in predict
    assert "t.predict.imputedNotice" in predict
    assert "result-imputed-notice" in predict


def test_remaining_pages_consume_dictionary() -> None:
    overview = _text("pages/Overview.tsx")
    performance = _text("pages/Performance.tsx")
    explanations = _text("pages/Explanations.tsx")
    for page in (overview, performance, explanations):
        assert "usePreferences" in page
    # Former hard-coded strings now live only in i18n.ts.
    for stale in ("Selected model (RQ3)", "What the study found", "Subgroup recall is not uniform"):
        assert stale not in overview, stale
    for stale in ("Test metrics", "Cost frontier", "Does outlier removal help?"):
        assert stale not in performance, stale
    for stale in ("What drives the model overall?", "Do rankings survive refits?"):
        assert stale not in explanations, stale


def test_arabic_grammar_and_api_error_coverage() -> None:
    i18n = _text("i18n.ts")
    # Dual form for exactly 2 unavailable endpoints (Part 4 grammar fix).
    assert "خدمتان غير متاحتان" in i18n
    assert "apiErrors" in i18n
    assert "تعذّر الوصول إلى خادم الواجهة البرمجية" in i18n


def test_backend_optional_contract_surface() -> None:
    service = (ROOT / "src" / "basira" / "api" / "service.py").read_text(encoding="utf-8")
    assert "OPTIONAL_FEATURES" in service
    assert "predict_detailed" in service
    schemas = (ROOT / "src" / "basira" / "api" / "schemas.py").read_text(encoding="utf-8")
    assert "imputed_features" in schemas
    assert "imputed_count" in schemas
