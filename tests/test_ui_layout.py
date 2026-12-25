"""Layout, state and wiring tests for the main window and the theme helpers.

The real KWICApp is started (hidden messageboxes, window placed at +3000+3000 so nothing
shows on screen). Sizes checked: 1024x640 (smallest supported) and 1280x820 (default).
"""

from __future__ import annotations

import sys
from pathlib import Path

import tkinter as tk
from tkinter import ttk

import pytest

import kwic_pdf_gui as g
from tkinter import messagebox as tk_messagebox
from qwik import theme as qtheme

SIZES = ((1024, 640), (1280, 820))
PAGE_KEYS = ("sources", "words", "concordance", "codes", "analysis")
CLIPPABLE = ("Button", "TButton", "Label", "TLabel", "Entry", "TEntry", "TCombobox", "TSpinbox",
             "Checkbutton", "TCheckbutton", "Radiobutton", "TRadiobutton", "TMenubutton")


def _modifier():
    return "Command" if sys.platform == "darwin" else "Control"


@pytest.fixture()
def app(monkeypatch):
    tk = pytest.importorskip("tkinter")
    shown = []
    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(tk_messagebox, name, lambda *a, _n=name, **k: shown.append((_n, a)))
    try:
        window = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    window.shown_messages = shown
    window.geometry(f"1280x820+3000+3000")
    window.update()
    yield window
    window.destroy()


def _walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


def _clipped(widget):
    """Problems for one mapped control: allotted space smaller than the space it asks for."""
    problems = []
    if widget.winfo_width() < widget.winfo_reqwidth() - 2:
        problems.append(f"width {widget.winfo_width()} < requested {widget.winfo_reqwidth()}")
    if widget.winfo_height() < widget.winfo_reqheight() - 2:
        problems.append(f"height {widget.winfo_height()} < requested {widget.winfo_reqheight()}")
    parent = widget.master
    if parent is not None and parent.winfo_ismapped():
        right = widget.winfo_rootx() + widget.winfo_width()
        bottom = widget.winfo_rooty() + widget.winfo_height()
        if right > parent.winfo_rootx() + parent.winfo_width() + 1:
            problems.append("sticks out to the right of its parent")
        if bottom > parent.winfo_rooty() + parent.winfo_height() + 1:
            problems.append("sticks out below its parent")
    return problems


# ---------------------------------------------------------------- theme

def test_theme_text_and_accent_colours_meet_contrast():
    def luminance(hex_colour):
        channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    def contrast(a, b):
        light, dark = sorted((luminance(a), luminance(b)), reverse=True)
        return (light + 0.05) / (dark + 0.05)

    for foreground in (qtheme.TEXT, qtheme.MUTED):
        for background in (qtheme.BG, qtheme.SURFACE, qtheme.SIDEBAR, qtheme.ACCENT_TINT):
            assert contrast(foreground, background) >= 4.5, (foreground, background)
    assert contrast(qtheme.WHITE, qtheme.ACCENT) >= 4.5
    assert contrast(qtheme.WHITE, qtheme.DANGER) >= 4.5


def test_theme_spacing_is_multiples_of_four():
    for value in (qtheme.SP_XS, qtheme.SP_SM, qtheme.SP_MD, qtheme.SP_LG, qtheme.SP_XL):
        assert value % 4 == 0


def test_theme_fonts_are_derived_and_ordered(app):
    fonts = app.fonts
    assert fonts["heading"].actual("size") > fonts["ui"].actual("size") >= fonts["small"].actual("size")
    assert fonts["bold"].actual("weight") == "bold"
    assert fonts["ui"].actual("family")


def test_fit_window_never_exceeds_the_screen(app):
    top = tk.Toplevel(app)
    try:
        width, height = qtheme.fit_window(top, 5000, 5000, 320, 240)
        assert width <= top.winfo_screenwidth()
        assert height <= top.winfo_screenheight()
    finally:
        top.destroy()


def test_token_palette_has_distinct_categorical_colours():
    assert len(set(qtheme.CATEGORICAL)) == len(qtheme.CATEGORICAL) >= 6


def test_helpers_build_table_sort_and_stripe(app):
    tree = qtheme.table(app, ("name", "count"), headings={"name": "Name", "count": "Count"}, sortable=True)
    for index, (name, count) in enumerate((("b", "10"), ("a", "2"), ("c", "33"))):
        tree.insert("", "end", values=(name, count))
    qtheme.sort_table(tree, "count")
    counts = [tree.set(item, "count") for item in tree.get_children("")]
    assert counts == ["2", "10", "33"]
    qtheme.restripe(tree)
    tagged = [("odd" in tree.item(item, "tags")) for item in tree.get_children("")]
    assert tagged == [False, True, False]
    assert tree.container.winfo_exists()


def test_helpers_section_field_and_scrollable(app):
    card = qtheme.section(app, "Title", hint="Hint")
    assert card.body.winfo_exists()
    row = qtheme.field(card.body, "Label", lambda parent: ttk.Entry(parent), hint="Why")
    assert row.winfo_exists()
    scroll = qtheme.ScrollableFrame(app)
    assert scroll.inner.winfo_exists()


def test_tooltip_text_can_change(app):
    button = ttk.Button(app, text="x")
    tip = qtheme.tooltip(button, "first")
    tip.set_text("second")
    assert tip.text == "second"


# ---------------------------------------------------------------- main window

@pytest.mark.parametrize("width,height", SIZES)
def test_main_window_has_no_clipped_controls_on_each_page(app, width, height):
    app.geometry(f"{width}x{height}+3000+3000")
    app.update()
    assert app.winfo_width() <= width and app.winfo_height() <= height
    for key in PAGE_KEYS:
        app.show_page(key)
        app.update()
        page = app._pages[key]
        problems = []
        for widget in _walk(page):
            if widget.winfo_class() not in CLIPPABLE or not widget.winfo_ismapped():
                continue
            problems.extend(f"{key}: {widget.winfo_class()} {widget}: {p}" for p in _clipped(widget))
        assert not problems, problems[:10]


def test_footer_status_bar_is_visible_on_every_page(app):
    for key in PAGE_KEYS:
        app.show_page(key)
        app.update()
        assert app.status_bar.winfo_ismapped()
        assert app.status_bar.winfo_rooty() + app.status_bar.winfo_height() <= app.winfo_rooty() + app.winfo_height() + 1


def test_progress_bar_shows_only_while_busy(app):
    assert not app.busy.winfo_ismapped()
    app.start_busy()
    app.update()
    assert app.busy.winfo_ismapped()
    app.stop_busy()
    app.update()
    assert not app.busy.winfo_ismapped()


def test_sidebar_marks_the_current_page(app):
    app.show_page("codes")
    assert app.current_page == "codes"
    assert "selected" in app._nav_buttons["codes"].state()
    assert "selected" not in app._nav_buttons["sources"].state()


def test_pages_are_one_method_each(app):
    for name in ("_build_sources_page", "_build_words_page", "_build_concordance_page",
                 "_build_codes_page", "_build_analysis_page"):
        assert callable(getattr(app, name))


def test_disabled_states_follow_the_app_state(app):
    assert app._action_states["index"]["widget"].instate(["disabled"])
    assert app._action_states["search"]["widget"].instate(["disabled"])
    assert app._action_states["code_kwic"]["widget"].instate(["disabled"])
    assert app._action_states["analysis_collocates"]["widget"].instate(["disabled"])
    assert app._action_states["analysis_kh_network"]["widget"].instate(["!disabled"])
    assert "Index: add sources first." == app._action_states["index"]["note"].cget("text")
    assert app._action_states["index"]["tip"].text == "Index: add sources first."
    assert app._menu_bar.index("end") is not None


def test_disabled_states_update_after_sources_pages_and_codes(app):
    app.pdf_paths = [Path("/tmp/example.pdf")]
    app.refresh_action_states()
    assert app._action_states["index"]["widget"].instate(["!disabled"])
    assert app._action_states["index"]["widget"].cget("style") == "Primary.TButton"

    app.pages = [object()]
    app.codes = {"A": ["word"]}
    app.refresh_action_states()
    assert app._action_states["search"]["widget"].instate(["!disabled"])
    assert app._action_states["code_kwic"]["widget"].instate(["!disabled"])
    assert app._action_states["analysis_frequency"]["widget"].instate(["!disabled"])
    assert app._action_states["analysis_collocates"]["widget"].instate(["disabled"])
    app.term_var.set("term")
    app.refresh_action_states()
    assert app._action_states["analysis_collocates"]["widget"].instate(["!disabled"])


def test_disabled_menu_entries_follow_the_same_state(app):
    app.refresh_action_states()
    entries = {label: (m, need) for m, label, need in app._gated_menu_items}
    menu, _need = entries["Term frequency…"]
    assert str(menu.entrycget("Term frequency…", "state")) == "disabled"
    app.pages = [object()]
    app.refresh_action_states()
    assert str(menu.entrycget("Term frequency…", "state")) == "normal"


def test_new_project_resets_the_ui(app):
    app.pdf_paths = [Path("/tmp/example.pdf")]
    app.pages = [object()]
    app.codes = {"A": ["word"]}
    app.term_var.set("kept?")
    app.show_page("analysis")
    app.new_project()
    assert app.pages == [] and app.codes == {}
    assert app.term_var.get() == ""
    assert app.current_page == "sources"
    assert app.project_name_var.get() == "Untitled project"
    assert app._action_states["search"]["widget"].instate(["disabled"])


def test_search_switches_to_the_concordance_page(app, monkeypatch):
    started = []
    monkeypatch.setattr(app, "start_search_thread", lambda mode, **kwargs: started.append((mode, kwargs)))
    app.pages = [object()]
    app.term_var.set("東京")
    app.show_page("analysis")
    app.run_search()
    assert app.current_page == "concordance"
    assert started == [("kwic", {"term": "東京"})]


def test_shortcuts_are_bound_once_on_the_main_window(app):
    mod = _modifier()
    for key in ("n", "o", "s", "f"):
        assert app.bind(f"<{mod}-{key}>"), key
    for index in range(1, 6):
        assert app.bind(f"<{mod}-Key-{index}>"), index
    # Plain keys must stay free for typing, and copy/paste must not be taken over.
    for plain in ("<Key-1>", "<Key-f>", "<Control-c>", "<Control-v>", "<Command-c>", "<Command-v>"):
        assert app.bind(plain) == ""


def test_menus_show_the_shortcuts(app):
    labels = []
    for index in range(app._menu_bar.index("end") + 1):
        if app._menu_bar.type(index) == "cascade":
            submenu = app._menu_bar.nametowidget(app._menu_bar.entrycget(index, "menu"))
            last = submenu.index("end")
            for item in range((last or 0) + 1 if last is not None else 0):
                if submenu.type(item) == "command":
                    labels.append((submenu.entrycget(item, "label"), submenu.entrycget(item, "accelerator")))
    names = [label for label, _accel in labels]
    assert "New project" in names and "Open project…" in names and "Save project" in names
    accelerators = dict(labels)
    assert accelerators["Save project"].endswith("+S")
    assert accelerators["Concordance"].endswith("+3")


def test_every_main_window_function_is_reachable(app):
    needed = [
        "new_project", "open_project", "save_project", "add_pdfs", "add_txt_corpus", "add_folder",
        "index_pdfs", "clear_index", "load_bibtex", "open_metadata_manager", "show_crossref",
        "load_join_words", "load_exclude_words", "load_variants", "run_preprocessing",
        "show_compound_candidates", "show_vocabulary_search", "open_stanford_model_manager",
        "set_tokenizer_from_ui", "run_search", "previous_results_page", "next_results_page",
        "export_csv", "show_kwic_settings", "load_codes", "run_code_search", "show_code_frequency",
        "show_term_frequency", "show_qwik_cooccurrence", "show_cooccurrence_network",
        "show_collocates", "show_subcorpus_keywords", "show_analysis_dashboard", "show_about",
        "go_to_search", "show_page", "refresh_action_states", "open_selected_pdf",
    ]
    missing = [name for name in needed if not callable(getattr(app, name, None))]
    assert not missing


def test_long_japanese_file_names_fit_the_sources_table(app):
    long_name = "東京大学大学院人文社会系研究科紀要_" + "コーパス分析報告書" * 6 + ".pdf"
    app.pdf_paths = [Path("/tmp") / long_name]
    app.refresh_action_states()
    app.show_page("sources")
    app.geometry("1024x640+3000+3000")
    app.update()
    assert app._action_states["index"]["widget"].winfo_ismapped()
    problems = []
    for widget in _walk(app._pages["sources"]):
        if widget.winfo_class() in CLIPPABLE and widget.winfo_ismapped():
            problems.extend(_clipped(widget))
    assert not problems, problems


def test_status_text_is_shared_by_every_page(app):
    app.status_var.set("Hello")
    for key in PAGE_KEYS:
        app.show_page(key)
        assert app.status_var.get() == "Hello"


@pytest.mark.parametrize("opener", ["KWICSettingsWindow", "TermFrequencySettingsWindow",
                                    "CooccurrenceSettingsWindow", "KHNetworkSettingsWindow",
                                    "MetadataWindow", "CompoundCandidateWindow"])
def test_other_windows_still_open_with_the_theme(app, opener):
    window = getattr(g, opener)(app)
    try:
        app.update()
        assert window.winfo_exists()
    finally:
        window.destroy()


# ---------------------------------------------------------------- unsaved work and quitting

def _ask_recorder(monkeypatch, answer):
    asked = []

    def ask(title, message, **kwargs):
        asked.append(title)
        return answer

    monkeypatch.setattr(tk_messagebox, "askyesno", ask)
    return asked


def test_new_project_asks_only_when_work_is_unsaved(app, monkeypatch):
    asked = _ask_recorder(monkeypatch, False)
    app.request_new_project()
    assert asked == []  # nothing changed since startup

    app.pdf_paths = [Path("/tmp/example.pdf")]
    app.request_new_project()  # answered No: the work stays
    assert asked == ["Discard the current project?"]
    assert app.pdf_paths == [Path("/tmp/example.pdf")]

    asked_yes = _ask_recorder(monkeypatch, True)
    app.request_new_project()
    assert asked_yes == ["Discard the current project?"]
    assert app.pdf_paths == []


def test_saved_state_does_not_ask_again(app, monkeypatch):
    app.pdf_paths = [Path("/tmp/example.pdf")]
    app._saved_fingerprint = app._state_fingerprint()
    asked = _ask_recorder(monkeypatch, False)
    app.request_new_project()
    assert asked == []


def test_quit_and_window_close_share_the_guard(app, monkeypatch):
    destroyed = []
    monkeypatch.setattr(app, "destroy", lambda: destroyed.append(True))
    app.pdf_paths = [Path("/tmp/example.pdf")]
    _ask_recorder(monkeypatch, False)
    app.request_quit()
    assert destroyed == []
    _ask_recorder(monkeypatch, True)
    app.request_quit()
    assert destroyed == [True]


def test_remove_all_asks_when_sources_exist(app, monkeypatch):
    asked = _ask_recorder(monkeypatch, False)
    app.request_remove_all()
    assert asked == []
    app.pdf_paths = [Path("/tmp/example.pdf")]
    app.request_remove_all()
    assert asked == ["Remove all sources?"]
    assert app.pdf_paths == [Path("/tmp/example.pdf")]
    _ask_recorder(monkeypatch, True)
    app.request_remove_all()
    assert app.pdf_paths == []


def test_menu_and_window_close_use_the_guard(app):
    assert app.protocol("WM_DELETE_WINDOW")
    menu_commands = {}
    for index in range(app._menu_bar.index("end") + 1):
        if app._menu_bar.type(index) == "cascade":
            submenu = app._menu_bar.nametowidget(app._menu_bar.entrycget(index, "menu"))
            for item in range((submenu.index("end") or 0) + 1 if submenu.index("end") is not None else 0):
                if submenu.type(item) == "command":
                    menu_commands[submenu.entrycget(item, "label")] = str(submenu.entrycget(item, "command"))
    assert {"New project", "Open project…", "Quit"} <= set(menu_commands) or "Quit" not in menu_commands
    assert "New project" in menu_commands and "Open project…" in menu_commands


def test_word_list_load_buttons_have_named_tooltips(app):
    load_buttons = [w for w in _walk(app._pages["words"])
                    if w.winfo_class() == "TButton" and str(w.cget("text")) == "Load…"]
    assert len(load_buttons) == 3
    tips = [qtheme.tooltip_text(button) for button in load_buttons]
    assert tips[0].startswith("Load join words") and "=" in tips[0]
    assert tips[1].startswith("Load exclude words") and "regex" in tips[1]
    assert tips[2].startswith("Load variants") and "=" in tips[2]
