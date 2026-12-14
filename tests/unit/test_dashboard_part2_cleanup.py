"""Guards for Part 2 dashboard cleanup: API status feedback and plain copy.

Following the ``test_dashboard_predict_ranges.py`` precedent (the dashboard
has no JS test runner), these checks read the committed sources and assert:

- API failures surface friendly, mapped messages — never the backend's raw
  ``detail`` (which can embed absolute local paths) and never a bare
  ``GET ... failed (status): detail`` string;
- Predict distinguishes "API unreachable" (with retry) from "server
  reachable but scorer unavailable";
- user-facing copy drops research/internal jargon (locked-train medians,
  train out-of-fold, raw data paths, ``p =`` chips, cutoff/test-split chips);
- backend predictor-unavailable messages carry no absolute data path.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "dashboard" / "src"
PREDICT = SRC / "pages" / "Predict.tsx"
APP = SRC / "App.tsx"
API_TS = SRC / "api.ts"
FEATURES_TS = SRC / "features.ts"
OVERVIEW = SRC / "pages" / "Overview.tsx"
COMPONENTS = SRC / "components.tsx"
SERVICE_PY = ROOT / "src" / "basira" / "api" / "service.py"


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_api_client_maps_errors_to_friendly_messages() -> None:
    api = _text(API_TS)
    i18n = (SRC / "i18n.ts").read_text(encoding="utf-8")
    # Part 4: failures are coded (ApiClientError) and localised via i18n.
    assert "ApiClientError" in api
    assert "Cannot reach the API server" in i18n
    assert "Prediction failed (${response.status}): ${detail}" not in api
    assert "GET ${path} failed" not in api


def test_predict_distinguishes_unreachable_from_unavailable() -> None:
    predict = _text(PREDICT)
    app = _text(APP)
    i18n = (SRC / "i18n.ts").read_text(encoding="utf-8")
    assert "unreachable" in predict
    # Copy moved to the i18n dictionary in Part 3; Predict consumes it.
    assert "Cannot reach the API server" in i18n
    assert "t.predict.unreachableTitle" in predict
    assert "unreachable=" in app
    assert "onRetry" in predict


def test_predict_copy_is_plain_and_path_free() -> None:
    predict = _text(PREDICT)
    for raw in (
        "locked-train medians",
        "Train out-of-fold",
        "out-of-fold predictions",
        "data/raw/uci_697",
        "p = {fmt",
    ):
        assert raw not in predict, raw
    # English result copy now lives in the i18n dictionary (Part 3).
    i18n = (SRC / "i18n.ts").read_text(encoding="utf-8")
    assert "demo cutoff" in i18n
    assert "estimated dropout risk" in i18n
    assert "t.predict.demoCutoff" in predict


def test_app_and_preset_copy_is_plain() -> None:
    app = _text(APP)
    features = _text(FEATURES_TS)
    for raw in ("30 cutoff features", "test split locked", "train rows only"):
        assert raw not in app, raw
    assert "Locked-train medians and modes; the reference profile" not in features


def test_overview_fairness_copy_is_plain() -> None:
    overview = _text(OVERVIEW)
    i18n = (SRC / "i18n.ts").read_text(encoding="utf-8")
    assert "train OOF" not in overview
    assert "out-of-fold predictions on train rows only" not in overview
    # Copy now lives in the i18n dictionary (Part 3/4).
    assert "Scoring model not available" in i18n
    assert "ov.predictorUnavailableSub" in overview


def test_errorbox_default_hint_has_no_raw_commands() -> None:
    components = _text(COMPONENTS)
    assert "make api" not in components
    assert ".[dev,ml,api]" not in components


def test_backend_unavailable_messages_carry_no_absolute_path() -> None:
    service = _text(SERVICE_PY)
    assert "{self.data_path}" not in service
