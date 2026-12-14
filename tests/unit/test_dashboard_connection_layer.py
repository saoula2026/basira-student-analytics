"""Guards for the explicit dashboard connection-status pipeline layer.

Part 2 fixed disconnected/unavailable states inline in ``App.tsx``. This
step-before-Part-3 extracts that logic into a named, pure layer
(``dashboard/src/connection.ts``) sitting between the data hook and the UI,
with a comment stating its exact pipeline position and why it matters.
The dashboard has no JS test runner, so — following the earlier dashboard
guards — these checks read the committed sources and assert the contract:

- ``connection.ts`` exists and exports the derivation + its types;
- its header comment pins the pipeline position and rationale;
- ``App.tsx`` consumes the layer and no longer carries the ad-hoc
  threshold logic inline;
- the unreachable-vs-unavailable distinction still reaches ``Predict``.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "dashboard" / "src"
CONNECTION = SRC / "connection.ts"
APP = SRC / "App.tsx"


def test_connection_layer_exists_with_named_exports() -> None:
    assert CONNECTION.is_file()
    text = CONNECTION.read_text(encoding="utf-8")
    assert "export function deriveConnectionStatus" in text
    assert "export type ConnectionKind" in text
    assert "export interface ConnectionStatus" in text
    assert "export type PredictorAvailability" in text


def test_connection_layer_comment_pins_pipeline_position_and_rationale() -> None:
    text = CONNECTION.read_text(encoding="utf-8")
    for marker in (
        "PIPELINE POSITION",
        "api.ts",
        "data.ts",
        "useDashboardData",
        "App.tsx",
        "Predict.tsx",
        "WHY THIS LAYER EXISTS",
    ):
        assert marker in text, marker


def test_app_consumes_layer_instead_of_inline_logic() -> None:
    app = APP.read_text(encoding="utf-8")
    assert 'from "./connection"' in app
    assert "deriveConnectionStatus" in app
    # Tone is consumed as-is; the label is localised from `kind` in Part 3.
    assert "connection.pillTone" in app
    assert "t.connectionPartial(connection.failedCount)" in app
    assert "connection.unreachable" in app
    # The ad-hoc threshold now lives only in the layer, as a named constant.
    assert "failedCount >= 5" not in app
    assert "UNREACHABLE_THRESHOLD = 5" in CONNECTION.read_text(encoding="utf-8")


def test_unreachable_vs_unavailable_distinction_is_preserved() -> None:
    text = CONNECTION.read_text(encoding="utf-8")
    assert "unreachable" in text
    assert "unavailable" in text
    assert "API unreachable" in text
    assert "API connected" in text
