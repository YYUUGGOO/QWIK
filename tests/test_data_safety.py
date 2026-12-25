"""Regression tests for data-loss paths in the KWIC GUI.

The real KWICApp methods are bound to a lightweight stub, so no Tk window is needed.
"""

import queue
from pathlib import Path
from unittest.mock import MagicMock

import kwic_pdf_gui as gui
from qwik_patch import patch_global
from kwic_pdf_gui import BibEntry, KWICApp

NUMERIC_VARS = {
    "context_var",
    "top_terms_var",
    "min_jaccard_var",
    "cooc_window_var",
    "min_cooc_var",
    "min_term_count_var",
    "max_term_count_var",
    "min_unit_count_var",
    "max_unit_count_var",
    "ignore_top_terms_var",
    "max_term_percent_var",
    "top_edges_var",
}

BOUND_METHODS = [
    "refresh_action_states",
    "_need_flags",
    "_state_fingerprint",
    "show_page",
    "new_project",
    "open_project",
    "save_project",
    "clear_index",
    "_add_paths",
    "_process_events",
    "apply_metadata_overrides",
    "_metadata_override_for",
    "apply_bib_matches",
    "_assign_bib_matches",
    "refresh_source_view",
    "document_metadata_rows",
]


class FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class FakeWidget:
    def configure(self, **_kwargs):
        pass


class StubApp:
    """Holds the state KWICApp methods read and write; Tk variables are created on demand."""

    def __init__(self):
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation = 0
        self.pages = []
        self.results = []
        self.tree_result_indexes = {}
        self.project_path = None
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = "list"
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.variant_dictionary = {}
        self.txt_parse_settings = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.join_rules = []
        self.exclude_words = gui.normalize_wordlist([])
        self.kwic_pos_filter = list(gui.POS_CATEGORIES)
        self.cooc_pos_filter = list(gui.DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(gui.DEFAULT_TERM_FREQUENCY_POS)
        self.indexing = False
        self.events = queue.Queue()
        self.code_combo = FakeWidget()
        self.stop_calls = 0
        self.status_var = FakeVar()
        self.tokenizer_engine_var = FakeVar("fugashi")
        self.tokenizer_language_var = FakeVar("ja")

    def __getattr__(self, name):
        if name.endswith("_var"):
            var = FakeVar(0 if name in NUMERIC_VARS else "")
            self.__dict__[name] = var
            return var
        raise AttributeError(name)

    def start_busy(self):
        pass

    def stop_busy(self):
        self.stop_calls += 1

    def after(self, _ms, _func):
        pass

    def _clear_results(self):
        self.tree_result_indexes = {}


for _name in BOUND_METHODS:
    setattr(StubApp, _name, getattr(KWICApp, _name))


def make_page(path, text, source_type="pdf", title=""):
    return gui.make_text_unit(path, source_type, "Page", 1, text, page=1, char_end=len(text), title=title)


def use_dialogs(monkeypatch, project_file=None):
    dialogs = MagicMock()
    files = MagicMock()
    files.askopenfilename.return_value = str(project_file or "")
    patch_global(monkeypatch, "messagebox", dialogs)
    patch_global(monkeypatch, "filedialog", files)
    return dialogs


def test_colliding_document_ids_both_survive_save_and_legacy_metadata_applies(tmp_path, monkeypatch):
    spaced = tmp_path / "report 1 2.pdf"
    compact = tmp_path / "report 12.pdf"
    spaced.write_bytes(b"%PDF-1.4 spaced")
    compact.write_bytes(b"%PDF-1.4 compact")
    database = tmp_path / "project.kwicdb"

    assert gui.source_document_id(spaced) != gui.source_document_id(compact)
    assert gui.legacy_document_id(gui.source_document_id(compact)) == gui.compact_text(str(compact.resolve()))
    assert gui.legacy_document_id(gui.source_document_id(compact, "2020:Part")) == gui.compact_text(
        str(compact.resolve())
    ) + ":" + gui.compact_text("2020:Part")

    use_dialogs(monkeypatch)
    app = StubApp()
    app.pdf_paths = [spaced, compact]
    app.pages = [make_page(spaced, "Spaced text"), make_page(compact, "Compact text")]
    app.project_path = database
    # Metadata written by an older version is keyed by the digest-free document ID.
    app.metadata_overrides = {gui.compact_text(str(compact.resolve())): {"title": "Manual title", "author": "Author"}}
    app.save_project()

    reopened = StubApp()
    use_dialogs(monkeypatch, database)
    reopened.open_project()

    assert sorted(path.name for path in reopened.pdf_paths) == ["report 1 2.pdf", "report 12.pdf"]
    assert len({page.document_id for page in reopened.pages}) == 2
    assert sorted(page.text for page in reopened.pages) == ["Compact text", "Spaced text"]
    titles = {page.path.name: page.title for page in reopened.pages}
    assert titles["report 12.pdf"] == "Manual title"
    # Note: old digest-free keys cannot tell "report 1 2.pdf" from "report 12.pdf", so the
    # legacy fallback may also apply to the spaced name; that case is deliberately not asserted.


def test_missing_source_survives_save_reindex_and_readd(tmp_path, monkeypatch):
    kept = tmp_path / "kept.pdf"
    gone = tmp_path / "gone.pdf"
    kept.write_bytes(b"%PDF-1.4 kept")
    database = tmp_path / "project.kwicdb"

    use_dialogs(monkeypatch)
    seed = StubApp()
    seed.pdf_paths = [kept, gone]
    seed.pages = [make_page(kept, "Kept text"), make_page(gone, "Gone text")]
    seed.project_path = database
    seed.save_project()

    app = StubApp()
    dialogs = use_dialogs(monkeypatch, database)
    app.open_project()
    dialogs.showwarning.assert_called_once()
    assert app.missing_paths == [gone]
    assert [path.name for path in app.pdf_paths] == ["kept.pdf"]

    app.save_project()
    assert str(gone) in gui.load_project_db(database)["pdf_paths"]

    reloaded = StubApp()
    use_dialogs(monkeypatch, database)
    reloaded.open_project()
    assert reloaded.missing_paths == [gone]
    assert str(gone) in gui.load_project_db(database)["pdf_paths"]

    # Re-indexing the kept source must not discard the missing source's indexed text.
    reloaded.indexing = True
    reloaded.events.put(("indexed", [make_page(kept, "Kept text v2")], [], reloaded.project_generation))
    reloaded._process_events()
    assert reloaded.indexing is False
    assert [page.text for page in reloaded.pages if page.path == kept] == ["Kept text v2"]
    assert [page.text for page in reloaded.pages if page.path == gone] == ["Gone text"]

    # Adding the file back removes it from the missing list and keeps it saved exactly once.
    gone.write_bytes(b"%PDF-1.4 gone")
    reloaded._add_paths([gone])
    assert reloaded.missing_paths == []
    assert gone in reloaded.pdf_paths
    reloaded.save_project()
    saved = gui.load_project_db(database)["pdf_paths"]
    assert saved.count(str(gone)) == 1


def test_stale_background_results_do_not_change_current_project(tmp_path, monkeypatch):
    dialogs = use_dialogs(monkeypatch)
    current_pdf = tmp_path / "current.pdf"
    stale_pdf = tmp_path / "stale.pdf"
    current_pdf.write_bytes(b"x")
    stale_pdf.write_bytes(b"x")

    app = StubApp()
    current_page = make_page(current_pdf, "Current text")
    app.pages = [current_page]
    app.pdf_paths = [current_pdf]
    app.project_generation = 2
    app.indexing = True

    stale_entry = BibEntry(key="stale", title="Stale Paper", author="Stale Author")
    app.events.put(("indexed", [make_page(stale_pdf, "Stale text")], [], 1))
    app.events.put(("preprocessed", 5, RuntimeError("stale failure"), 1))
    app.events.put(("bibtex_done", tmp_path / "stale.bib", [stale_entry], {}, None, 1))
    app._process_events()

    assert app.pages == [current_page]
    assert app.indexing is False
    assert app.status_var.get() == "Discarded indexing results from the previous project."
    assert app.stop_calls == 3
    assert app.bib_entries == []
    assert app.bibtex_path is None
    dialogs.showerror.assert_not_called()
    dialogs.showwarning.assert_not_called()

    new_page = make_page(current_pdf, "Re-indexed text")
    app.indexing = True
    app.events.put(("indexed", [new_page], [], 2))
    app.events.put(("preprocessed", 7, None, 2))
    current_entry = BibEntry(key="current", title="Current Paper", author="Current Author")
    app.events.put(("bibtex_done", tmp_path / "current.bib", [current_entry], {}, None, 2))
    app._process_events()

    assert app.indexing is False
    assert app.pages == [new_page]
    assert app.status_var.get() == "BibTeX loaded."
    assert app.bib_entries == [current_entry]
    assert app.bibtex_path == tmp_path / "current.bib"


def test_clear_index_and_new_project_advance_generation(monkeypatch):
    use_dialogs(monkeypatch)
    app = StubApp()
    app.clear_index()
    assert app.project_generation == 1
    app.new_project()
    assert app.project_generation == 2


def test_bibtex_load_keeps_txt_titles_and_manual_overrides(tmp_path, monkeypatch):
    use_dialogs(monkeypatch)
    matched_pdf = tmp_path / "matched.pdf"
    manual_pdf = tmp_path / "manual.pdf"
    corpus = tmp_path / "corpus.txt"
    for path in (matched_pdf, manual_pdf, corpus):
        path.write_bytes(b"x")

    entries = [BibEntry(key="matched", title="Matched Paper", author="Matched Author")]
    app = StubApp()
    app.pdf_paths = [matched_pdf, manual_pdf, corpus]
    app.pages = [
        make_page(matched_pdf, "Body of Matched Paper"),
        make_page(manual_pdf, "Body of Matched Paper"),
        make_page(corpus, "Corpus body", source_type="txt", title="TXT Heading Title"),
    ]
    app.metadata_overrides = {gui.source_document_id(manual_pdf): {"title": "Manual title", "author": "Manual author"}}
    matches = gui.match_bib_titles_to_pages(app.pages, entries)
    assert str(matched_pdf.resolve()) in matches

    app.events.put(("bibtex_done", tmp_path / "refs.bib", entries, matches, None, app.project_generation))
    app._process_events()

    titles = {page.path.name: page.title for page in app.pages}
    assert titles["matched.pdf"] == "Matched Paper"
    assert app.pages[0].author == "Matched Author"
    assert titles["manual.pdf"] == "Manual title"
    assert titles["corpus.txt"] == "TXT Heading Title"
    assert app.bib_entries == entries
