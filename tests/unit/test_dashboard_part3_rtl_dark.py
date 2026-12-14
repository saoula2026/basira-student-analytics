"""Guards for Part 3: Arabic RTL + dark mode, strictly dashboard-scoped.

The dashboard has no JS test runner, so following the earlier guards these
checks read the committed sources and assert the Part 3 contract:

- an ``en``/``ar`` dictionary and a preferences provider exist, persist
  choices, and are wired in ``main.tsx``;
- App applies ``dir``/``lang``/``data-theme`` on the dashboard root only,
  renders language/theme controls, and still consumes the connection
  layer (`connection.ts` untouched by Part 3);
- the Predict page (primary manual-entry surface) is localised through
  the dictionary, including Arabic feature labels;
- styles carry a scoped dark theme (`[data-theme="dark"]`) and RTL
  logical-alignment overrides (`[dir="rtl"]`).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "dashboard" / "src"


def _text(rel: str) -> str:
    return (SRC / rel).read_text(encoding="utf-8")


def test_i18n_dictionary_covers_en_and_ar() -> None:
    i18n = _text("i18n.ts")
    assert 'export type Lang = "en" | "ar"' in i18n
    assert "export const translations" in i18n
    # Arabic script present in both chrome and Predict feature labels.
    assert "تحليلات الطلاب" in i18n
    assert "الوحدات" in i18n


def test_preferences_provider_persists_lang_and_theme() -> None:
    prefs = _text("preferences.tsx")
    assert "PreferencesProvider" in prefs
    assert "usePreferences" in prefs
    assert "basira-lang" in prefs
    assert "basira-theme" in prefs
    assert '"rtl"' in prefs and '"ltr"' in prefs


def test_main_wraps_app_in_preferences_provider() -> None:
    main = _text("main.tsx")
    assert "PreferencesProvider" in main
    assert "<App />" in main


def test_app_applies_dir_lang_theme_on_dashboard_root_only() -> None:
    app = _text("App.tsx")
    assert 'from "./connection"' in app  # connection layer consumed as-is
    assert "deriveConnectionStatus" in app
    assert "data-theme={theme}" in app
    assert "dir={dir}" in app
    assert "lang={lang}" in app
    assert "dash-root" in app


def test_topbar_has_language_and_theme_controls() -> None:
    app = _text("App.tsx")
    assert "toggleLanguage" in app
    assert "toggleTheme" in app


def test_predict_is_localised_via_dictionary() -> None:
    predict = _text("pages/Predict.tsx")
    assert "usePreferences" in predict
    assert "t.features[feature.name]" in predict
    assert "t.groups[group.id]" in predict
    assert "t.presets[preset.id]" in predict


def test_validation_messages_accept_language() -> None:
    features = _text("features.ts")
    assert "lang: Lang" in features
    assert "الرقم" in features or "رقمًا" in features


def test_styles_have_scoped_dark_theme_and_rtl_overrides() -> None:
    styles = _text("styles.css")
    assert '.dash-root[data-theme="dark"]' in styles
    assert '[dir="rtl"]' in styles
    assert "color-scheme: dark" in styles
    assert "Noto Sans Arabic" in styles


def test_connection_layer_unchanged_by_part3() -> None:
    connection = _text("connection.ts")
    assert "PIPELINE POSITION" in connection
    assert "deriveConnectionStatus" in connection
