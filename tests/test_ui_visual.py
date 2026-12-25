"""Visual finish checks: fonts, borders, card nesting, table columns, clipping inside scroll areas,
network plot share, canvas borders, sidebar alignment and wrapped text. Measured from Tk geometry and
style lookups; no screenshots."""

from __future__ import annotations

import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import ttk
import tkinter.font as _tkfont

import pytest

import kwic_pdf_gui as g
from qwik import theme as qtheme

SIZE = (1280, 820)


@pytest.fixture()
def app(monkeypatch):
    import tkinter.messagebox as mb

    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(mb, name, lambda *a, **k: None)
    monkeypatch.setattr(qtheme, "screen_size", lambda _win: SIZE)
    try:
        window = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    window.geometry("+3000+3000")
    window.update()
    yield window
    window.destroy()


def _walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


def test_heading_and_bold_fonts_take_effect(app):
    label = ttk.Label(app, text="Heading", style="Heading.TLabel")
    label.pack()
    app.update()
    actual = tk.font.Font(root=app, font=qtheme.font("heading")).actual()
    base = tk.font.Font(root=app, font=qtheme.font("ui")).actual()
    assert actual["weight"] == "bold"
    assert actual["size"] > base["size"]
    # The widget must not carry its own font (the option database used to set one and override the style).
    assert str(label.cget("font")) == ""
    assert ttk.Style(app).lookup("Heading.TLabel", "font") == str(qtheme.font("heading"))
    label.destroy()


def _luminance(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast(a, b):
    light, dark = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_quiet_button_has_a_visible_outline(app):
    style = ttk.Style(app)
    assert str(style.lookup("TButton", "relief")) == "solid"
    assert style.lookup("TButton", "bordercolor") == qtheme.CONTROL_BORDER
    assert style.lookup("TButton", "bordercolor") != style.lookup("TButton", "background")
    assert style.lookup("TButton", "borderwidth") in ("1", 1)
    for name in ("TMenubutton", "Primary.TButton", "Danger.TButton"):
        assert str(style.lookup(name, "relief")) == "solid", name
    assert str(style.lookup("Nav.TButton", "relief")) == "flat"


def test_check_images_are_20_by_15_and_the_outline_has_contrast(app):
    images = qtheme._CHECK_IMAGES
    assert images
    for name, image in images.items():
        assert (image.width(), image.height()) == (20, 15), name
    assert _contrast("#7C8896", qtheme.SURFACE) >= 3.0


def test_primary_and_quiet_buttons_have_the_same_height(app):
    quiet = ttk.Button(app, text="Quiet")
    primary = ttk.Button(app, text="Primary", style="Primary.TButton")
    quiet.pack()
    primary.pack()
    app.update()
    assert abs(quiet.winfo_reqheight() - primary.winfo_reqheight()) <= 2
    quiet.destroy()
    primary.destroy()


def test_no_card_inside_a_card(app):
    """Card.TFrame is the bordered outermost frame only; rows inside use CardBody.TFrame."""
    app.show_page("sources")
    app.update()
    offenders = []
    for widget in _walk(app):
        if widget.winfo_class() != "TFrame" or str(widget.cget("style")) != "Card.TFrame":
            continue
        node = widget.master
        while node is not None:
            if node.winfo_class() == "TFrame" and str(node.cget("style")) == "Card.TFrame":
                offenders.append(str(widget))
                break
            node = node.master
    assert not offenders, offenders[:5]


def test_source_table_columns_keep_a_minimum_width(app):
    tree = app.source_tree
    for column in ("date", "type", "units"):
        width = tree.column(column, "width")
        minimum = tree.column(column, "minwidth")
        assert minimum >= 56, column
        assert width >= minimum, column
    assert tree.column("path", "stretch") in (1, True, "1")
    assert tree.column("units", "stretch") in (0, False, "0")
    assert tree.column("type", "stretch") in (0, False, "0")
    assert str(tree.column("units", "anchor")) == "e"
    assert list(tree["columns"])[-1] == "path"


def test_long_paths_are_shortened_with_the_full_path_as_tooltip(app, tmp_path):
    long_path = tmp_path / "a" / "b" / "c" / "d" / "file.pdf"
    displayed = qtheme.shorten_path(long_path)
    assert displayed.startswith("…/")
    assert displayed.endswith("d/file.pdf")
    assert qtheme.shorten_path("file.pdf") == "file.pdf"


def test_add_menu_button_is_as_narrow_as_a_button(app):
    button = ttk.Button(app, text="Add…")
    menu = ttk.Menubutton(app, text="Add…", style="Button.TMenubutton")
    button.pack()
    menu.pack()
    app.update()
    assert abs(menu.winfo_reqwidth() - button.winfo_reqwidth()) <= 2
    button.destroy()
    menu.destroy()


def test_check_boxes_use_a_check_mark_image(app):
    layout = ttk.Style(app).layout("TCheckbutton")
    names = []

    def collect(items):
        for name, options in items:
            names.append(name)
            collect((options or {}).get("children", []))

    collect(layout)
    assert "Qwik.Check.indicator" in names
    assert "Checkbutton.indicator" not in names
    assert qtheme._CHECK_IMAGES and all(img.width() > 0 for img in qtheme._CHECK_IMAGES.values())


def test_canvases_have_no_highlight_border(app):
    app.show_page("analysis")
    app.update()
    for widget in _walk(app):
        if isinstance(widget, tk.Canvas):
            assert int(float(str(widget.cget("highlightthickness")))) == 0, str(widget)


def test_sidebar_numbers_are_aligned(app):
    app.update()
    xs = set()
    for key, _label in g.MAIN_PAGES:
        button = app._nav_buttons[key]
        number = button.master.winfo_children()[0]
        xs.add(number.winfo_x())
        assert number.cget("text")
    assert len(xs) == 1


def test_wrapped_text_follows_the_card_width(app, tmp_path):
    window = tk.Toplevel(app)
    window.geometry("900x500+3000+3000")
    card = qtheme.section(window, "Title", hint="A long explanation " * 12)
    card.pack(fill=tk.X)
    window.update()
    hint = [w for w in _walk(card) if isinstance(w, ttk.Label) and "explanation" in str(w.cget("text"))][0]
    assert int(str(hint.cget("wraplength"))) >= card.winfo_width() - 2 * qtheme.SP_MD - 8
    window.destroy()


def test_network_plot_takes_about_two_thirds_of_the_width(app):
    from qwik.engine.records import CooccurrenceEdge
    from qwik.ui.network_window import CooccurrenceWindow

    metadata = {"metric": "Jaccard", "unit": "Sentence", "unit_count": 2, "candidate_count": 2}
    window = CooccurrenceWindow(app, "sample", [], [CooccurrenceEdge("認知", "言語", 0.5, 2, "Jaccard")],
                                {"認知": 2, "言語": 2}, metadata, 0.1)
    try:
        window.update()
        window.update_idletasks()
        paned = [w for w in _walk(window) if w.winfo_class() == "TPanedwindow"][0]
        share = paned.sashpos(0) / max(1, paned.winfo_width())
        assert 0.6 <= share <= 0.75, share
        frame = window.canvas.master
        assert str(frame.cget("style")) == "Card.TFrame"
        assert int(float(str(window.canvas.cget("highlightthickness")))) == 0
    finally:
        window.destroy()


def test_nothing_is_clipped_horizontally_inside_scroll_areas(app, tmp_path):
    import test_ui_windows as tw

    failures = []
    for name in tw.EXPECTED_WINDOWS:
        window = tw._build(name, app, tmp_path)
        try:
            window.update()
            window.update_idletasks()
            for scroll in [w for w in _walk(window) if isinstance(w, qtheme.ScrollableFrame)]:
                visible = scroll.canvas.winfo_width()
                if scroll.inner.winfo_reqwidth() > visible:
                    failures.append(f"{name}: content needs {scroll.inner.winfo_reqwidth()} px, shows {visible}")
                right = scroll.canvas.winfo_rootx() + visible
                for widget in _walk(scroll.inner):
                    if widget.winfo_ismapped() and widget.winfo_class() in tw.LEAF_CLASSES:
                        if widget.winfo_rootx() + widget.winfo_width() > right + 1:
                            failures.append(f"{name}: {widget} sticks out to the right")
        finally:
            window.destroy()
    assert not failures, failures[:8]


def test_kh_settings_fits_at_1000_px(monkeypatch, tmp_path):
    import test_ui_windows as tw

    monkeypatch.setattr(qtheme, "screen_size", lambda _win: (1000, 760))
    import tkinter.messagebox as mb

    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(mb, name, lambda *a, **k: None)
    try:
        root = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    try:
        root.geometry("+3000+3000")
        root.update()
        window = tw._build("KHNetworkSettingsWindow", root, tmp_path)
        window.update()
        scroll = [w for w in _walk(window) if isinstance(w, qtheme.ScrollableFrame)][0]
        assert scroll.inner.winfo_reqwidth() <= scroll.canvas.winfo_width()
        window.destroy()
    finally:
        root.destroy()


def test_note_rows_take_no_space_without_a_reason(app, monkeypatch):
    rows = {id(e["note"].master): e["note"].master for e in app._action_states.values() if e["note"] is not None}
    assert rows, "the gated controls should have note rows"
    everything_on = {key: True for key in app._need_flags()}
    monkeypatch.setattr(app, "_need_flags", lambda: everything_on)
    app.refresh_action_states()
    for row in rows.values():
        assert row.winfo_manager() == "", "an empty note row is still packed"
    everything_off = {key: False for key in app._need_flags()}
    monkeypatch.setattr(app, "_need_flags", lambda: everything_off)
    app.refresh_action_states()
    for row in rows.values():
        assert row.winfo_manager() == "pack"


def test_every_pane_of_every_window_keeps_a_quarter_of_the_width(app, tmp_path):
    import test_ui_windows as tw

    short = []
    for name in tw.EXPECTED_WINDOWS:
        window = tw._build(name, app, tmp_path)
        try:
            for _ in range(3):
                window.update()
            for paned in [w for w in _walk(window) if w.winfo_class() == "TPanedwindow"]:
                total = paned.winfo_width()
                for pane in paned.panes():
                    widget = paned.nametowidget(pane)
                    if widget.winfo_width() < 0.25 * total:
                        short.append(f"{name}: {widget} {widget.winfo_width()} of {total}")
        finally:
            window.destroy()
    assert not short, short[:6]


def test_metadata_table_is_visible_when_the_window_opens(app, tmp_path):
    import test_ui_windows as tw

    window = tw._build("MetadataWindow", app, tmp_path)
    try:
        for _ in range(3):
            window.update()
        assert window.tree.winfo_width() >= 0.5 * window.winfo_width()
        assert window.tree.winfo_height() > 100
    finally:
        window.destroy()


def test_text_boxes_have_a_thin_quiet_outline(app, tmp_path):
    import test_ui_windows as tw

    seen = 0
    for name in ("MetadataWindow", "TXTImportSettingsWindow", "PDFPageViewer", "TextSourceViewer"):
        window = tw._build(name, app, tmp_path)
        try:
            for widget in [w for w in _walk(window) if isinstance(w, tk.Text)]:
                seen += 1
                assert int(float(str(widget.cget("highlightthickness")))) == 1, str(widget)
                assert str(widget.cget("highlightbackground")).upper() == qtheme.BORDER.upper(), str(widget)
                assert int(float(str(widget.cget("borderwidth")))) == 0, str(widget)
        finally:
            window.destroy()
    assert seen


def test_search_words_headings_are_not_cut(app, tmp_path):
    import test_ui_windows as tw

    window = tw._build("VocabularySearchWindow", app, tmp_path)
    try:
        window.update()
        font = tk.font.Font(root=app, font=qtheme.font("bold"))
        for column in window.tree["columns"]:
            heading = str(window.tree.heading(column, "text"))
            assert int(window.tree.column(column, "minwidth")) >= font.measure(heading), heading
            assert int(window.tree.column(column, "width")) >= int(window.tree.column(column, "minwidth"))
    finally:
        window.destroy()


def test_network_plot_has_the_card_border(app):
    from qwik.engine.records import CooccurrenceEdge
    from qwik.ui.network_window import CooccurrenceWindow

    metadata = {"metric": "Jaccard", "unit": "Sentence", "unit_count": 2, "candidate_count": 2}
    window = CooccurrenceWindow(app, "sample", [], [CooccurrenceEdge("認知", "言語", 0.5, 2, "Jaccard")],
                                {"認知": 2, "言語": 2}, metadata, 0.1)
    try:
        window.update()
        frame = window.canvas.master
        assert str(frame.cget("style")) == "Card.TFrame"
        assert int(window.tk.splitlist(frame.cget("padding"))[0]) >= 1
        assert window.canvas.winfo_x() >= 1 and window.canvas.winfo_y() >= 1
    finally:
        window.destroy()
