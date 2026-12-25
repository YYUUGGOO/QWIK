"""Every Toplevel window of the app, opened at the two supported main-window sizes.

The list of windows is derived from kwic_pdf_gui: a class that is added without an entry in
EXPECTED_WINDOWS (or an entry whose class is gone) fails the suite. Each window must fit inside the
main window, keep its footer buttons on screen, avoid clipped controls outside scroll areas, and
close on Esc. Windows open at +3000+3000 so nothing shows on screen.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

import tkinter as tk
from tkinter import ttk

import kwic_pdf_gui as g
from tkinter import messagebox as tk_messagebox
from qwik import theme as qtheme

SIZES = ((1024, 640), (1280, 820))

EXPECTED_WINDOWS = (
    "StanfordModelManagerWindow", "AnalysisDashboardWindow", "VocabularySearchWindow",
    "VocabularyStatsWindow", "KWICSettingsWindow", "FrequencyWindow", "CollocateWindow",
    "KeywordComparisonWindow", "TXTImportSettingsWindow", "MetadataWindow", "CompoundCandidateWindow",
    "CrossrefWindow", "TermFrequencySettingsWindow", "CooccurrenceSettingsWindow", "CodeFrequencyWindow",
    "CooccurrenceWindow", "KHNetworkSettingsWindow", "KHNetworkWindow", "NodeExamplesWindow",
    "EdgeExamplesWindow", "TextSourceViewer", "PDFPageViewer",
)

# Settings dialogs whose Return runs the primary action (apply / create / OK).
SETTINGS_WITH_RETURN = (
    "KWICSettingsWindow", "TXTImportSettingsWindow", "TermFrequencySettingsWindow",
    "CooccurrenceSettingsWindow", "KHNetworkSettingsWindow",
)


def _window_classes():
    return {
        name: obj
        for name, obj in vars(g).items()
        if isinstance(obj, type) and issubclass(obj, tk.Toplevel) and obj.__module__.startswith(("kwic_pdf_gui", "qwik.ui."))
    }


def test_every_toplevel_class_is_listed():
    found = set(_window_classes())
    assert found == set(EXPECTED_WINDOWS), (
        f"not listed: {sorted(found - set(EXPECTED_WINDOWS))}; listed but gone: {sorted(set(EXPECTED_WINDOWS) - found)}"
    )


@pytest.fixture()
def app(monkeypatch, request):
    """The app with the usable screen patched to request.param (default 1280x820); param "real" keeps the real screen."""
    tk_mod = pytest.importorskip("tkinter")
    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(tk_messagebox, name, lambda *a, **k: None)
    monkeypatch.setattr(tk_messagebox, "askyesno", lambda *a, **k: False)
    param = getattr(request, "param", SIZES[1])
    if param != "real":
        monkeypatch.setattr(qtheme, "screen_size", lambda _win, _size=param: _size)
    try:
        window = g.KWICApp()
    except tk_mod.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    window.geometry("+3000+3000")
    window.update()
    yield window
    window.destroy()


# Preferred sizes (width, height) of each window on a screen large enough for them; capped to the screen otherwise.
PREFERRED = {
    "CooccurrenceWindow": (1240, 860), "KHNetworkWindow": (1240, 860), "AnalysisDashboardWindow": (1240, 840),
    "PDFPageViewer": (1400, 860), "KHNetworkSettingsWindow": (1000, 760), "CooccurrenceSettingsWindow": (860, 780),
    "StanfordModelManagerWindow": (680, 510), "KWICSettingsWindow": (560, 620),
    "TXTImportSettingsWindow": (980, 780), "TermFrequencySettingsWindow": (620, 740),
}


def _tmp_txt(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("認知言語学は言語と認知を結びつける。\n", encoding="utf-8")
    return path


def _tmp_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "sample.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()
    return path


def _kh_result():
    import numpy as np

    from qwik import khnet

    names = ["甲", "乙", "丙", "丁"]
    matrix = np.array([[1, 1, 0, 1], [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1]], dtype=float)
    net = khnet.build_network(matrix, names, method="binary", edges=6, threshold=None)
    layout = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    settings = dict(g.KH_NETWORK_DEFAULTS, method="Jaccard", plot_size=800, color_mode="Subgraph: modularity")
    return {"net": net, "names": names, "matrix": matrix, "layout": layout, "units": [],
            "variables": False, "settings": settings, "note": ""}


def _edge():
    return g.CooccurrenceEdge("認知", "言語", 0.5, 2, "Jaccard")


def _build(name, app, tmp_path):
    """One window of each class, with small sample data."""
    from qwik.coding import CodeUnitTable

    cls = _window_classes()[name]
    if name == "StanfordModelManagerWindow":
        return cls(app)
    if name == "AnalysisDashboardWindow":
        return cls(app, [], "認知", [], set(), ["Noun"])
    if name == "VocabularyStatsWindow":
        stats = {"total_tokens": 10, "total_types": 5, "analyzed_tokens": 8, "analyzed_types": 4,
                 "tf_df": [("認知", "Noun", 3, 2), ("言語", "Noun", 2, 1)]}
        return cls(app, stats)
    if name == "FrequencyWindow":
        return cls(app, "sample", [("認知", 3, 2), ("言語", 2, 1)])
    if name == "CollocateWindow":
        return cls(app, "認知", 3, [("言語", 2), ("研究", 1)])
    if name == "KeywordComparisonWindow":
        return cls(app, "sample", [("認知", 2, 1, 3.0, 1.5)])
    if name == "TXTImportSettingsWindow":
        return cls(app, [_tmp_txt(tmp_path)])
    if name == "CrossrefWindow":
        return cls(app, Counter({"Smith 2001": 2}), {"doc": Counter({"Smith 2001": 2})},
                   {"Smith 2001": ["Smith 2001 is cited here."]})
    if name == "CodeFrequencyWindow":
        table = CodeUnitTable(total_units=2, codes=["都市"], unit_counts=Counter({"都市": 1}),
                              hit_counts=Counter({"都市": 1}), no_code_units=1,
                              document_units={"doc": Counter({"都市": 1})},
                              document_hits={"doc": Counter({"都市": 1})})
        return cls(app, "sample", table, ["都市"])
    if name == "CooccurrenceWindow":
        metadata = {"metric": "Jaccard", "unit": "Sentence", "unit_count": 2, "candidate_count": 2}
        return cls(app, "sample", [], [_edge()], {"認知": 2, "言語": 2}, metadata, 0.1)
    if name == "KHNetworkWindow":
        return cls(app, "sample", [], _kh_result())
    if name == "NodeExamplesWindow":
        return cls(app, "認知", [])
    if name == "EdgeExamplesWindow":
        return cls(app, _edge(), [])
    if name == "TextSourceViewer":
        return cls(app, {"path": str(tmp_path / "sample.txt"), "title": "Sample", "page": 1,
                         "keyword": "認知", "left": "言語と", "right": "を結びつける"})
    if name == "PDFPageViewer":
        return cls(app, _tmp_pdf(tmp_path), 1, "認知")
    return cls(app)


def _inside_scroll_area(widget):
    node = widget.master
    while node is not None:
        if isinstance(node, qtheme.ScrollableFrame):
            return True
        node = node.master
    return False


LEAF_CLASSES = ("Button", "TButton", "Label", "TLabel", "Entry", "TEntry", "TCombobox", "TSpinbox",
                "Checkbutton", "TCheckbutton", "Radiobutton", "TRadiobutton", "TMenubutton")


def _clipped(widget):
    """Only leaf controls are checked: trees, text boxes, canvases and notebooks scroll, so they may ask for more."""
    if widget.winfo_class() not in LEAF_CLASSES:
        return []
    problems = []
    if widget.winfo_width() < widget.winfo_reqwidth() - 2:
        problems.append(f"{widget} width {widget.winfo_width()} < requested {widget.winfo_reqwidth()}")
    if widget.winfo_height() < widget.winfo_reqheight() - 2:
        problems.append(f"{widget} height {widget.winfo_height()} < requested {widget.winfo_reqheight()}")
    return problems


def _walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


@pytest.mark.parametrize("app", SIZES, ids=["1024x640", "1280x820"], indirect=True)
@pytest.mark.parametrize("name", EXPECTED_WINDOWS)
def test_window_fits_the_usable_screen(name, app, tmp_path):
    usable_w, usable_h = qtheme.screen_size(app)
    window = _build(name, app, tmp_path)
    try:
        window.update()
        window.update_idletasks()
        assert window.winfo_width() <= usable_w, "wider than the usable screen"
        assert window.winfo_height() <= usable_h, "taller than the usable screen"

        footers = [w for w in window.winfo_children() if getattr(w, "is_footer", False)]
        assert footers, "no footer bar (use qtheme.button_bar)"
        footer = footers[0]
        assert footer.winfo_rooty() + footer.winfo_height() <= window.winfo_rooty() + window.winfo_height() + 1
        buttons = [w for w in _walk(footer) if isinstance(w, (tk.Button, )) or w.winfo_class() in ("TButton", "TMenubutton")]
        assert buttons, "footer has no buttons"
        for button in buttons:
            assert button.winfo_ismapped(), f"footer button {button.cget('text')!r} not shown"
            assert button.winfo_rooty() + button.winfo_height() <= window.winfo_rooty() + window.winfo_height() + 1

        problems = []
        for widget in _walk(window):
            if widget.winfo_ismapped() and not _inside_scroll_area(widget):
                problems.extend(_clipped(widget))
        assert not problems, problems[:5]
    finally:
        window.destroy()


@pytest.mark.parametrize("app", ["real"], indirect=True)
@pytest.mark.parametrize("name", EXPECTED_WINDOWS)
def test_preferred_size_is_used_on_the_real_screen(name, app, tmp_path):
    usable_w, usable_h = qtheme.screen_size(app)
    want_w, want_h = PREFERRED.get(name, (None, None))
    window = _build(name, app, tmp_path)
    try:
        window.update()
        if want_w is None:
            return  # no preferred size: fits the usable screen (see test above)
        assert window.winfo_width() == min(want_w, usable_w)
        assert window.winfo_height() == min(want_h, usable_h)
    finally:
        window.destroy()


@pytest.mark.parametrize("name", EXPECTED_WINDOWS)
def test_esc_closes_the_window(name, app, tmp_path):
    window = _build(name, app, tmp_path)
    window.focus_force()  # key events need the focus, also when the app is in the background
    window.update()
    window.event_generate("<Escape>", when="now")
    window.update()
    assert not window.winfo_exists()


@pytest.mark.parametrize("name", SETTINGS_WITH_RETURN)
def test_settings_dialogs_bind_return_to_the_primary_action(name, app, tmp_path):
    window = _build(name, app, tmp_path)
    try:
        assert window.bind("<Return>"), "Return has no binding"
    finally:
        window.destroy()


def test_return_does_not_run_the_primary_action_from_multi_line_text(monkeypatch):
    runs = []
    try:
        root = tk.Tk()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    try:
        root.geometry("+3000+3000")
        win = tk.Toplevel(root)
        text = tk.Text(win)
        text.pack()
        entry = tk.Entry(win)
        entry.pack()
        qtheme.bind_keys(win, win.destroy, primary=lambda: runs.append("go"))
        win.update()
        text.focus_force()
        win.update()
        text.event_generate("<Return>", when="now")
        win.update()
        assert runs == []
        assert win.winfo_exists()
        entry.focus_force()
        win.update()
        entry.event_generate("<Return>", when="now")
        win.update()
        assert runs == ["go"]
    finally:
        root.destroy()


def _wheel(window, widget, delta=-1):
    """A wheel event with the pointer over widget (x_root/y_root are what the router reads)."""
    window.event_generate("<MouseWheel>", rootx=widget.winfo_rootx() + 5, rooty=widget.winfo_rooty() + 5,
                          delta=delta, when="now")
    window.update()


def _tall_scroll_window(root, rows=80):
    top = tk.Toplevel(root)
    top.geometry("420x300+3000+3000")
    frame = qtheme.ScrollableFrame(top)
    frame.pack(fill=tk.BOTH, expand=True)
    for index in range(rows):
        ttk.Label(frame.inner, text=f"row {index}").pack(anchor=tk.W)
    top.update()
    return top, frame


def _count_steps(frame):
    calls = []
    original = frame.canvas.yview_scroll

    def counting(number, what):
        calls.append(number)
        original(number, what)

    frame.canvas.yview_scroll = counting
    return calls


@pytest.fixture()
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    root.geometry("+3000+3000")
    yield root
    root.destroy()


def test_one_wheel_event_scrolls_one_step_however_often_the_pointer_enters(tk_root):
    top, frame = _tall_scroll_window(tk_root)
    calls = _count_steps(frame)
    for _ in range(4):  # enter/leave several times
        frame.canvas.event_generate("<Enter>")
        frame.inner.event_generate("<Enter>")
        frame.canvas.event_generate("<Leave>")
        top.update()
    _wheel(top, frame.canvas)
    assert calls == [1]
    top.destroy()


def test_no_scrolling_when_the_content_fits(tk_root):
    top, frame = _tall_scroll_window(tk_root, rows=2)
    calls = _count_steps(frame)
    _wheel(top, frame.canvas)
    assert calls == []
    top.destroy()


def test_closing_one_window_keeps_the_wheel_working_in_another(tk_root):
    first, _first_frame = _tall_scroll_window(tk_root)
    second, second_frame = _tall_scroll_window(tk_root)
    calls = _count_steps(second_frame)
    first.destroy()
    _wheel(second, second_frame.canvas)
    assert calls == [1]
    second.destroy()


def test_controls_with_their_own_wheel_are_not_scrolled_by_the_frame(tk_root):
    top, frame = _tall_scroll_window(tk_root)
    tree = ttk.Treeview(frame.inner, height=3)
    tree.pack()
    top.update()
    calls = _count_steps(frame)
    _wheel(top, tree)
    assert calls == []
    top.destroy()


def test_scrolling_settings_dialogs_use_a_scroll_area(app, tmp_path):
    for name in ("CooccurrenceSettingsWindow", "KHNetworkSettingsWindow", "KWICSettingsWindow",
                 "TXTImportSettingsWindow", "StanfordModelManagerWindow"):
        window = _build(name, app, tmp_path)
        try:
            assert any(isinstance(w, qtheme.ScrollableFrame) for w in _walk(window)), name
        finally:
            window.destroy()
