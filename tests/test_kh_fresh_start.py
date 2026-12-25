"""A freshly started app must agree with its UI: the fugashi engine is Japanese, so the KH settings window
offers KH Coder's Japanese word types, and the correlation result opens coloured by Correlation."""

from __future__ import annotations

import pytest

import kwic_pdf_gui as g
from qwik_patch import patch_global


@pytest.fixture()
def fresh_app(monkeypatch):
    tk = pytest.importorskip("tkinter")
    # module defaults, as on a cold start
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")
    try:
        app = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    app.withdraw()
    yield app
    app.destroy()


def test_a_fresh_app_has_matching_globals_and_japanese_rules(monkeypatch):
    tk = pytest.importorskip("tkinter")
    # the bug state: engine fugashi but language still "en" before the app syncs its UI
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "en")
    try:
        app = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    try:
        app.withdraw()
        assert g.TOKENIZER_ENGINE == app.tokenizer_engine_var.get() == "fugashi"
        assert g.TOKENIZER_LANGUAGE == app.tokenizer_language_var.get() == "ja"
        assert g._rules_japanese() is True
    finally:
        app.destroy()


def test_kh_settings_offer_japanese_pos_names_in_a_fresh_app(fresh_app):
    import qwik.khwords as qkhwords

    window = g.KHNetworkSettingsWindow(fresh_app)
    try:
        names = window._pos_list()
        assert names == list(qkhwords.KH_POS_ORDER)
        assert "名詞" in names and "noun" not in names
    finally:
        window.destroy()


def test_rules_are_japanese_for_fugashi_and_only_for_stanford_japanese(monkeypatch):
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "en")
    assert g._rules_japanese() is True
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "stanford")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "en")
    assert g._rules_japanese() is False
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")
    assert g._rules_japanese() is True


def test_correlation_opens_the_result_coloured_by_correlation():
    assert g.kh_initial_colour(dict(g.KH_NETWORK_DEFAULTS, correlation="Position")) == "Correlation"
    assert g.kh_initial_colour(dict(g.KH_NETWORK_DEFAULTS, correlation="Position", color_mode="None")) == "Correlation"


def test_without_correlation_the_saved_colour_is_used():
    assert g.kh_initial_colour(dict(g.KH_NETWORK_DEFAULTS, correlation="None")) == g.KH_NETWORK_DEFAULTS["color_mode"]
    assert g.kh_initial_colour(dict(g.KH_NETWORK_DEFAULTS, correlation="None", color_mode="None")) == "None"
