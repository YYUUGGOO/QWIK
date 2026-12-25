"""KH file mode in the co-occurrence network: settings window, worker and result examples.

The file is synthetic (written by the test). The background job of the settings window is replaced by
a recorder, and message boxes are recorded instead of shown."""

from __future__ import annotations

import queue

import pytest

import kwic_pdf_gui as g
from tkinter import messagebox as tk_messagebox
from qwik_patch import patch_global
from qwik import khmorph as km

WORDS = ["林檎", "蜜柑", "芭蕉", "葡萄", "桃"]


def _sample_text():
    lines = ["<H1>\t<H1>\t<H1>\tタグ\t\t", "果物\t果物\t果物\t名詞-一般\t\t", "</H1>\t</H1>\t</H1>\tタグ\t\t", "EOS"]
    for i in range(16):
        chosen = [WORDS[(i + k) % len(WORDS)] for k in range(3 + i % 2)]
        for word in chosen:
            lines.append(f"{word}\t{word}\t{word}\t名詞-一般\t\t")
        lines.append("。\t。\t。\t記号-句点\t\t")
        lines.append("EOS")
    return "\n".join(lines) + "\n"


@pytest.fixture()
def kh_file(tmp_path):
    path = tmp_path / "project_ch.txt"
    path.write_bytes(_sample_text().encode("utf-8"))
    return path


@pytest.fixture()
def dialog(monkeypatch, kh_file):
    tk = pytest.importorskip("tkinter")
    shown = []
    monkeypatch.setattr(tk_messagebox, "showerror", lambda *a, **k: shown.append(("error", a)))
    monkeypatch.setattr(tk_messagebox, "showwarning", lambda *a, **k: shown.append(("warning", a)))
    jobs = []
    monkeypatch.setattr(g.KHNetworkSettingsWindow, "_start_background",
                        lambda self, job, done: jobs.append((job, done)))
    try:
        app = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    app.withdraw()
    started = []
    monkeypatch.setattr(app, "start_kh_network", lambda settings: started.append(settings))
    win = g.KHNetworkSettingsWindow(app)
    win.after = lambda *_a, **_k: "0"
    yield app, win, jobs, started, shown
    win.destroy()
    app.destroy()


def _choose_kh_file(win, path):
    """What the Choose… button does, without the file dialog."""
    win.morph_path = str(path)
    win.morph_sig = km.file_signature(path)
    win.morph_name_var.set(path.name)
    win.split_var.set("kh")
    win._split_changed()


def _deliver(win, done, value):
    done(("ok", value))
    win._poll_check()


# ------------------------------------------------------------------ functions without Tk

def test_units_need_a_file_and_refuse_a_changed_one(kh_file):
    with pytest.raises(km.MorphFileError, match="Choose the KH Coder"):
        g.kh_morph_units("", "Page")
    signature = km.file_signature(kh_file)
    units = g.kh_morph_units(str(kh_file), "Page", None, signature)
    assert units and units[0].records
    kh_file.write_bytes(_sample_text().encode("utf-8") + b"\n")
    with pytest.raises(km.MorphFileError, match="has changed since it was chosen"):
        g.kh_morph_units(str(kh_file), "Page", None, signature)


def test_node_and_edge_examples_come_from_the_units_text(kh_file):
    units = g.kh_morph_units(str(kh_file), "Sentence")
    examples = g.kh_unit_examples(units, "林檎")
    assert examples and all("林檎" in row["snippet"] for row in examples)
    assert examples[0]["title"] == kh_file.name
    edge = g.kh_edge_examples(units, "林檎", "蜜柑")
    assert edge
    assert g.kh_unit_examples(units, "存在しない語") == []


def test_exclude_words_apply_in_file_mode(kh_file):
    exclude = g.normalize_wordlist(["蜜柑"])
    units = g.kh_morph_units(str(kh_file), "Page", exclude)
    flags = {record["surface"]: record["coding_excluded"] for record in units[0].records}
    assert flags["蜜柑"] is True and flags["林檎"] is False


# ------------------------------------------------------------------ settings window

def test_ok_in_file_mode_without_a_file_says_so(dialog):
    _app, win, _jobs, started, shown = dialog
    win.split_var.set("kh")
    win._split_changed(refresh=False)
    win.ok()
    assert started == []
    assert shown and shown[-1][0] == "warning"
    assert "Choose the KH Coder word-splitting file" in shown[-1][1][1]


def test_ok_in_file_mode_starts_without_any_indexed_source(dialog, kh_file):
    app, win, jobs, started, shown = dialog
    app.pages = []
    _choose_kh_file(win, kh_file)
    win.ok()                      # the automatic minimum TF is still counting: OK waits for it
    assert started == []
    _job, done = jobs[-1]
    _deliver(win, done, 2)
    assert shown == []
    assert len(started) == 1
    settings = started[0]
    assert settings["split_source"] == "kh"
    assert settings["morph_path"] == str(kh_file)
    assert settings["morph_signature"] is not None


def test_ok_in_qwik_mode_without_sources_gives_the_index_message(dialog):
    app, win, _jobs, started, shown = dialog
    app.pages = []
    win.ok()
    assert started == []
    assert shown[-1][0] == "warning" and shown[-1][1][0] == "Not indexed"


def test_ok_refuses_a_file_changed_after_it_was_chosen(dialog, kh_file):
    app, win, _jobs, started, shown = dialog
    app.pages = []
    _choose_kh_file(win, kh_file)
    kh_file.write_bytes(_sample_text().encode("utf-8") + b"\n")
    win.ok()
    assert started == []
    assert "changed since it was chosen" in shown[-1][1][1]


def test_level_is_disabled_in_file_mode(dialog, kh_file):
    _app, win, _jobs, _started, _shown = dialog
    _choose_kh_file(win, kh_file)
    assert all(child.instate(["disabled"]) for child in win.level_frame.winfo_children())
    win.split_var.set("qwik")
    win._split_changed(refresh=False)
    assert not any(child.instate(["disabled"]) for child in win.level_frame.winfo_children())


def test_automatic_min_tf_counts_the_file_and_is_requested_again_when_it_changes(dialog, kh_file):
    _app, win, jobs, _started, _shown = dialog
    before = len(jobs)
    _choose_kh_file(win, kh_file)
    assert len(jobs) == before + 1
    job, done = jobs[-1]
    value = job()
    assert isinstance(value, int) and value >= 0
    # a result for the previous request (a different file) is dropped
    other = kh_file.with_name("other_ch.txt")
    other.write_bytes(_sample_text().encode("utf-8"))
    win.morph_path = str(other)
    win.morph_sig = km.file_signature(other)
    win.refresh_default_tf()
    _deliver(win, done, 999)
    assert win.entries["min_tf"].get() != "999"


def test_a_failed_automatic_count_is_shown_and_ok_is_released(dialog, kh_file):
    _app, win, jobs, started, shown = dialog
    _choose_kh_file(win, kh_file)
    _job, done = jobs[-1]
    win.ok()  # waits for the automatic value
    assert win.ok_button.instate(["disabled"])
    done(("error", "The KH Coder word-splitting file cannot be read: project_ch.txt"))
    win._poll_check()
    assert shown[-1][0] == "error"
    assert not win.ok_button.instate(["disabled"])
    assert started == []


# ------------------------------------------------------------------ worker

def test_worker_builds_the_network_from_the_file(dialog, kh_file):
    app, win, _jobs, _started, _shown = dialog
    settings = dict(g.KH_NETWORK_DEFAULTS, split_source="kh", morph_path=str(kh_file),
                    morph_signature=km.file_signature(kh_file), unit="Sentence",
                    pos_names=["名詞"], min_tf=1, max_tf=None, min_df=1, max_df=None,
                    edge_type="words - words", variable="Heading1", edges=60, threshold=None,
                    filter="Top", method="Jaccard", standardize=False, mst_only=False)
    app.events = queue.Queue()
    app._kh_network_worker([], "KH Coder word splitting: project_ch.txt", settings)
    kind, title, pages, result, _settings, error = app.events.get_nowait()
    assert kind == "kh_network_done" and error is None
    assert pages == []
    assert len(result["net"].nodes) >= 3
    assert all(unit.document == kh_file.name for unit in result["units"])


def test_network_units_match_the_exclude_list_on_the_base_form(monkeypatch, tmp_path):
    """KH Coder's ignored words match the base form: 行く excludes the token 行っ (base 行く), 行っ does not."""
    import tempfile  # noqa: F401  (kept for parity with the other fixtures)

    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")
    def record(surface, lemma, pos1):
        return {"surface": surface, "normalized": surface, "lemma": lemma, "pos_raw": f"{pos1},自立",
                "pos1": pos1, "pos2": "自立", "pos3": "", "conj_type": "", "conj_form": ""}

    # a second, ordinary word keeps the unit: a unit with only excluded words is dropped, as before
    patch_global(monkeypatch, "tokenize_text_records", lambda text: [
        record("行っ", "行く", "動詞"), record("猫", "猫", "名詞"),
    ])
    path = tmp_path / "exclude_ch.txt"
    path.write_text("<H2>節</H2>\n行っ猫\n", encoding="utf-8")
    pages = g.build_heading_units(path)

    def flags(exclude):
        units = g.kh_network_units(pages, "H2", g.normalize_wordlist(exclude))
        return {r["coding_excluded"] for unit in units for r in unit.records if r.get("surface") == "行っ"}

    assert flags(["行く"]) == {True}     # the token 行っ has the base form 行く
    assert flags(["行っ"]) == {False}    # the surface does not count
