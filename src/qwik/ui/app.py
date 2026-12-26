"""The main window class KWICApp: layout, project actions and state."""

import hashlib
import queue
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import coding as qcoding
from qwik import theme as qtheme

from qwik.engine.codes import has_saved_rule_notation
from qwik.engine.concordance import valid_sort_key
from qwik.engine.project import load_project_db, save_project_db
from qwik.engine.records import DEFAULT_COOCCURRENCE_POS, DEFAULT_COOCCURRENCE_UNIT, DEFAULT_TERM_FREQUENCY_POS, json_dumps
from qwik.engine.tokens import normalize_join_rules, normalize_tokenizer_engine, normalize_wordlist, POS_CATEGORIES, set_tokenizer_engine, wordlist_words
from qwik.ui.analysis_page import AnalysisPageMixin
from qwik.ui.codes_page import CodesPageMixin
from qwik.ui.common import MAIN_PAGES
from qwik.ui.concordance_page import ConcordancePageMixin
from qwik.ui.kh_network_window import KHNetworkWindow
from qwik.ui.menus import MenusMixin
from qwik.ui.network_window import CooccurrenceWindow
from qwik.ui.result_windows import CodeFrequencyWindow
from qwik.ui.sources_page import SourcesPageMixin
from qwik.ui.words_page import WordsPageMixin


class KWICApp(SourcesPageMixin, WordsPageMixin, ConcordancePageMixin, CodesPageMixin, AnalysisPageMixin, MenusMixin, tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("QWIK")
        self.fonts = qtheme.apply_theme(self)

        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation = 0
        self.pages = []
        self.results = []
        self.tree_result_indexes = {}
        self.events = queue.Queue()
        self.project_path = None
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.variant_dictionary = {}
        self.txt_parse_settings = {}
        self.txt_parse_settings = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.join_rules = []
        self.exclude_words = normalize_wordlist([])
        self.indexing = False
        self.searching = False
        self.analysis_running = False
        self.results_page = 0
        self.results_page_size = 100
        self.results_has_more = False
        self.current_search = None
        self.tokenizer_engine_var = tk.StringVar(value="fugashi")
        self.tokenizer_language_var = tk.StringVar(value="ja")
        # globals and the UI agree from the start (the UI variables are the source of truth)
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        self.kwic_mode_var = tk.StringVar(value="Literal")
        self.context_mode_var = tk.StringVar(value="Characters")
        self.analysis_unit_var = tk.StringVar(value="Page")
        self.kwic_target_var = tk.StringVar(value="raw text")
        self.kwic_match_mode_var = tk.StringVar(value="literal")
        self.kwic_sort_var = tk.StringVar(value="document order")
        self.kwic_pos_filter = list(POS_CATEGORIES)

        self._build_ui()
        self.after(100, self._process_events)

    def _build_ui(self):
        """Main window: menu bar, sidebar with one entry per page, the pages, and a status bar.

        Every page is built by its own _build_<page>_page method. Controls that need indexed
        sources, a codebook or results are registered with _gate() and kept up to date by
        refresh_action_states().
        """
        self.status_var = tk.StringVar(value="Add sources, then index them.")
        self.project_name_var = tk.StringVar(value="Untitled project")
        self.project_name_var.trace_add("write", lambda *_: self.title(f"{self.project_name_var.get()} \u2014 QWIK"))
        self.join_status_var = tk.StringVar(value="None loaded")
        self.exclude_status_var = tk.StringVar(value="None loaded")
        self.variant_status_var = tk.StringVar(value="None loaded")
        self.bib_status_var = tk.StringVar(value="No BibTeX loaded.")
        self.code_status_var = tk.StringVar(value="No codebook loaded.")
        self.results_page_var = tk.StringVar(value="No KWIC results.")
        self.term_var = tk.StringVar()
        self.context_var = tk.IntVar(value=60)
        self.exclude_references_var = tk.BooleanVar(value=False)
        self.code_var = tk.StringVar()
        self.source_item_paths = {}
        self.source_item_documents = {}
        self._action_states = {}
        self._gated_menu_items = []
        self._nav_buttons = {}
        self._pages = {}
        self.current_page = None
        self.context_cell_value = ""
        self._create_analysis_vars()

        self._build_menus()
        self._build_status_bar()
        shell = ttk.Frame(self)
        shell.pack(fill=tk.BOTH, expand=True)
        shell.rowconfigure(0, weight=1)
        shell.columnconfigure(1, weight=1)
        self._build_sidebar(shell)

        host = ttk.Frame(shell, padding=(qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_SM))
        host.grid(row=0, column=1, sticky="nsew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)
        builders = {
            "sources": self._build_sources_page,
            "words": self._build_words_page,
            "concordance": self._build_concordance_page,
            "codes": self._build_codes_page,
            "analysis": self._build_analysis_page,
        }
        for key, _label in MAIN_PAGES:
            page = builders[key](host)
            page.grid(row=0, column=0, sticky="nsew")
            self._pages[key] = page

        self._build_shortcuts()
        qtheme.fit_window(self, *qtheme.MAIN_WINDOW, *qtheme.MIN_WINDOW)
        self.show_page("sources")
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def _build_sidebar(self, parent):
        side = ttk.Frame(parent, style="Sidebar.TFrame", padding=(qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_MD), width=200)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        ttk.Label(side, text="Project", style="Sidebar.TLabel").pack(anchor="w")
        ttk.Label(side, textvariable=self.project_name_var, style="Sidebar.TLabel", wraplength=168).pack(
            anchor="w", pady=(qtheme.SP_XS, 0)
        )
        ttk.Separator(side).pack(fill=tk.X, pady=qtheme.SP_MD)
        for index, (key, label) in enumerate(MAIN_PAGES, start=1):
            row = ttk.Frame(side, style="Sidebar.TFrame")
            row.pack(fill=tk.X, pady=2)
            # The number sits in its own fixed-width column so the labels line up; clicking it also opens the page.
            number = ttk.Label(row, text=str(index), style="Sidebar.TLabel", width=2, anchor="e")
            number.pack(side=tk.LEFT, padx=(0, qtheme.SP_SM))
            button = ttk.Button(
                row,
                text=label,
                style="Nav.TButton",
                command=lambda page_key=key: self.show_page(page_key),
            )
            button.pack(side=tk.LEFT, fill=tk.X, expand=True)
            number.bind("<Button-1>", lambda _event, page_key=key: self.show_page(page_key))
            self._nav_buttons[key] = button

    def _build_status_bar(self):
        bar = ttk.Frame(self, style="StatusBar.TFrame", padding=(qtheme.SP_MD, qtheme.SP_XS))
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bar, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.busy = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.status_bar = bar

    def show_page(self, key):
        """Raise one page and mark its sidebar entry. Ignored before the pages exist."""
        pages = self.__dict__.get("_pages")
        if not pages or key not in pages:
            return
        pages[key].tkraise()
        for name, button in self._nav_buttons.items():
            button.state(["selected"] if name == key else ["!selected"])
        self.current_page = key

    def _page_header(self, page, title, hint):
        ttk.Label(page, text=title, style="Heading.TLabel").pack(anchor="w")
        hint_label = ttk.Label(page, text=hint, style="Muted.TLabel", wraplength=720, justify="left")
        hint_label.pack(anchor="w", pady=(qtheme.SP_XS, qtheme.SP_MD))
        qtheme.follow_width(hint_label, page)

    def _note_row(self, parent, card=False):
        """A line under a row of controls that holds the reasons for disabled controls."""
        row = ttk.Frame(parent, style="CardBody.TFrame" if card else "TFrame")
        row.pack(fill=tk.X, pady=(qtheme.SP_XS, 0))
        row.note_style = "CardHint.TLabel" if card else "Hint.TLabel"
        row.note_visible = True
        return row

    @staticmethod
    def _set_note_row_visible(row, visible):
        """An empty note row takes no space: it is unmapped when it holds no reason."""
        if visible == row.note_visible:
            return
        row.note_visible = visible
        if visible:
            row.pack(fill=tk.X, pady=(qtheme.SP_XS, 0))
        else:
            row.pack_forget()

    def _gate(self, key, widget, need, desc, reason, note_parent=None):
        """Register a control whose enabled state follows refresh_action_states().

        need: a key of _need_flags(); desc: tooltip when enabled; reason: shown on the note line
        (a _note_row) and as tooltip when disabled. Pack the widget before calling this."""
        note = None
        if note_parent is not None:
            note = ttk.Label(note_parent, style=getattr(note_parent, "note_style", "Hint.TLabel"))
            note.pack(side=tk.LEFT, padx=(0, qtheme.SP_MD))
        tip = qtheme.tooltip(widget, desc)
        self._action_states[key] = {
            "widget": widget,
            "need": need,
            "desc": desc,
            "reason": reason,
            "note": note,
            "tip": tip,
        }
        return widget

    def _need_flags(self):
        """What each gate needs, computed from the app state. Stub-safe: missing attributes count as empty."""
        indexing = bool(getattr(self, "indexing", False))
        searching = bool(getattr(self, "searching", False))
        pages = bool(self.pages)
        term = bool(self.term_var.get().strip())
        results_page = getattr(self, "results_page", 0)
        return {
            "always": True,
            "sources": bool(self.pdf_paths) and not indexing,
            "pages": pages,
            "pages_term": pages and term,
            "codes": pages and bool(self.codes),
            "search": pages and not searching,
            "results": bool(self.results),
            "prev": results_page > 0,
            "next": bool(getattr(self, "results_has_more", False)),
        }

    def refresh_action_states(self):
        """Recompute every enabled/disabled state, reason, tooltip, menu entry and status text.

        Called after indexing, Remove all, new/open project, save, codebook load, word-list load and
        search, so no control or label can show a stale state. Safe on test stubs."""
        needs = self._need_flags()
        entries = list(self.__dict__.get("_action_states", {}).values())
        reason_rows = {}
        for entry in entries:
            enabled = needs.get(entry["need"], True)
            entry["widget"].state(["!disabled"] if enabled else ["disabled"])
            entry["tip"].set_text(entry["desc"] if enabled else entry["reason"])
            if entry["note"] is not None:
                entry["note"].configure(text="" if enabled else entry["reason"])
                row = entry["note"].master
                reason_rows[id(row)] = (row, reason_rows.get(id(row), (row, False))[1] or not enabled)
        for row, has_reason in reason_rows.values():
            self._set_note_row_visible(row, has_reason)
        for menu, label, need in self.__dict__.get("_gated_menu_items", []):
            menu.entryconfigure(label, state="normal" if needs.get(need, True) else "disabled")

        index_entry = self.__dict__.get("_action_states", {}).get("index")
        if index_entry is not None:
            index_entry["widget"].configure(style="Primary.TButton" if self.pdf_paths else "TButton")
        hint = self.__dict__.get("source_hint")
        if hint is not None:
            if self.pdf_paths:
                hint.place_forget()
            else:
                hint.place(relx=0.5, rely=0.45, anchor="center")

        self.project_name_var.set(Path(self.project_path).stem if self.project_path else "Untitled project")
        self.join_status_var.set(
            f"{len(self.join_rules)} rules from {self.join_rules_path.name}" if self.join_rules_path else "None loaded"
        )
        if self.exclude_words_path:
            words = len(wordlist_words(self.exclude_words))
            self.exclude_status_var.set(f"{words} words from {self.exclude_words_path.name}")
        else:
            self.exclude_status_var.set("None loaded")
        self.variant_status_var.set(
            f"{len(self.variant_dictionary)} entries from {self.variant_dictionary_path.name}"
            if self.variant_dictionary_path
            else "None loaded"
        )

    def start_busy(self):
        self.busy.pack(side=tk.RIGHT)
        self.busy.start(50)

    def stop_busy(self):
        self.busy.stop()
        self.busy.pack_forget()

    def _state_fingerprint(self):
        """Cheap fingerprint of what save_project writes: sources, codebook, word lists, metadata, search term, tokenizer."""
        state = {
            "sources": [str(path) for path in self.pdf_paths],
            "codes": self.codes,
            "codebook": str(self.codebook_path or ""),
            "bibtex": str(self.bibtex_path or ""),
            "metadata": self.metadata_overrides,
            "join": str(self.join_rules_path or ""),
            "join_rules": self.join_rules,
            "exclude": str(self.exclude_words_path or ""),
            "variants": str(self.variant_dictionary_path or ""),
            "txt": self.txt_parse_settings,
            "term": self.term_var.get(),
            "tokenizer": [self.tokenizer_engine_var.get(), self.tokenizer_language_var.get()],
        }
        encoded = json_dumps(state).encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()

    def _unsaved_summary(self):
        parts = [f"{len(self.pdf_paths)} sources", f"{len(self.codes)} codes"]
        if self.metadata_overrides:
            parts.append("metadata edits")
        if self.term_var.get().strip():
            parts.append(f"search term “{self.term_var.get().strip()}”")
        return ", ".join(parts)

    def confirm_discard(self, action):
        """Ask before work that is not saved is thrown away. True when nothing changed since the last save, open or new."""
        if self._state_fingerprint() == self._saved_fingerprint:
            return True
        return messagebox.askyesno(
            "Discard the current project?",
            f"{action} will discard unsaved work: {self._unsaved_summary()}.\n\n"
            "Save the project first if you want to keep it. Continue?",
            default=messagebox.NO,
            icon=messagebox.WARNING,
            parent=self,
        )

    def request_new_project(self):
        if self.confirm_discard("New project"):
            self.new_project()

    def request_open_project(self):
        if self.confirm_discard("Opening a project"):
            self.open_project()

    def request_quit(self):
        if self.confirm_discard("Quitting"):
            self.destroy()

    def new_project(self):
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation += 1
        self.pages = []
        self.results = []
        self.project_path = None
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.variant_dictionary = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.join_rules = []
        self.exclude_words = normalize_wordlist([])
        self.tokenizer_engine_var.set("fugashi")
        self.tokenizer_language_var.set("ja")
        set_tokenizer_engine("fugashi", "ja")
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.results_has_more = False
        self.current_search = None
        self.term_var.set("")
        self.kwic_mode_var.set("Literal")
        self.context_mode_var.set("Characters")
        self.analysis_unit_var.set("Page")
        self.kwic_target_var.set("raw text")
        self.kwic_match_mode_var.set("literal")
        self.kwic_sort_var.set("document order")
        self.kwic_pos_filter = list(POS_CATEGORIES)
        self.context_var.set(60)
        self.exclude_references_var.set(False)
        self.analysis_level_var.set("Corpus")
        self.top_terms_var.set(50)
        self.min_jaccard_var.set(0.05)
        self.cooc_metric_var.set("Jaccard")
        self.cooc_unit_var.set(DEFAULT_COOCCURRENCE_UNIT)
        self.cooc_window_var.set(100)
        self.min_cooc_var.set(2)
        self.min_term_count_var.set(2)
        self.max_term_count_var.set(0)
        self.min_unit_count_var.set(1)
        self.max_unit_count_var.set(0)
        self.ignore_top_terms_var.set(0)
        self.max_term_percent_var.set(80.0)
        self.top_edges_var.set(120)
        self.network_color_mode_var.set("Modularity communities")
        self.network_edge_width_var.set(False)
        self.network_edge_labels_var.set(False)
        self.network_mst_highlight_var.set(True)
        self.network_mst_only_var.set(False)
        self.network_small_nodes_var.set(False)
        self.cooc_pos_filter = list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var.set("Term frequency")
        self.code_var.set("")
        self.code_combo.configure(values=[])
        self.code_status_var.set("No codebook loaded.")
        self.bib_status_var.set("No BibTeX loaded.")
        self.results_page_var.set("No KWIC results.")
        self.refresh_source_view()
        self._clear_results()
        self.status_var.set("New project.")
        self._saved_fingerprint = self._state_fingerprint()
        self.show_page("sources")
        self.refresh_action_states()

    def open_project(self):
        project_file = filedialog.askopenfilename(
            title="Open KWIC project",
        )
        if not project_file:
            return

        try:
            data = load_project_db(project_file)
        except Exception as exc:
            messagebox.showerror("Open project failed", str(exc))
            return

        self.project_generation += 1
        missing = []
        paths = []
        for raw_path in data.get("pdf_paths", []):
            path = Path(raw_path)
            if path.is_file():
                paths.append(path)
            else:
                missing.append(str(path))

        self.pdf_paths = []
        self.missing_paths = [Path(raw_path) for raw_path in missing]
        self.pages = data.get("pages", [])
        self.results = []
        self.project_path = Path(project_file)
        self.term_var.set(data.get("search_term", ""))
        self.context_var.set(int(data.get("context_chars", 60)))
        self.kwic_mode_var.set(data.get("kwic_mode", "Literal"))
        self.context_mode_var.set(data.get("context_mode", "Characters"))
        self.analysis_unit_var.set(data.get("analysis_unit", "Page"))
        self.kwic_target_var.set(data.get("kwic_target", "raw text"))
        self.kwic_match_mode_var.set(data.get("kwic_match_mode", "literal"))
        self.kwic_sort_var.set(valid_sort_key(data.get("kwic_sort", "document order")))
        self.kwic_pos_filter = [pos for pos in data.get("kwic_pos_filter", POS_CATEGORIES) if pos in POS_CATEGORIES] or list(POS_CATEGORIES)
        self.tokenizer_engine_var.set(normalize_tokenizer_engine(data.get("tokenizer_engine", "fugashi")))
        stored_engine = self.tokenizer_engine_var.get()
        self.tokenizer_language_var.set(data.get("tokenizer_language", "ja" if stored_engine == "fugashi" else "en"))
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        self.exclude_references_var.set(bool(data.get("exclude_references", False)))
        self.analysis_level_var.set(data.get("analysis_level", "Corpus"))
        self.top_terms_var.set(int(data.get("top_terms", 50)))
        self.min_jaccard_var.set(float(data.get("min_jaccard", 0.05)))
        self.cooc_metric_var.set(data.get("cooc_metric", "Jaccard"))
        self.cooc_unit_var.set(data.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT))
        self.cooc_window_var.set(int(data.get("cooc_window", 100)))
        self.min_cooc_var.set(int(data.get("min_cooc", 2)))
        self.min_term_count_var.set(int(data.get("min_term_count", 2)))
        self.max_term_count_var.set(int(data.get("max_term_count", 0)))
        self.min_unit_count_var.set(int(data.get("min_unit_count", 1)))
        self.max_unit_count_var.set(int(data.get("max_unit_count", 0)))
        self.ignore_top_terms_var.set(int(data.get("ignore_top_terms", 0)))
        self.max_term_percent_var.set(float(data.get("max_term_percent", 80.0)))
        self.top_edges_var.set(int(data.get("top_edges", 120)))
        self.network_color_mode_var.set(data.get("network_color_mode", "Modularity communities"))
        self.network_edge_width_var.set(bool(data.get("network_edge_width", False)))
        self.network_edge_labels_var.set(bool(data.get("network_edge_labels", False)))
        self.network_mst_highlight_var.set(bool(data.get("network_mst_highlight", True)))
        self.network_mst_only_var.set(bool(data.get("network_mst_only", False)))
        self.network_small_nodes_var.set(bool(data.get("network_small_nodes", False)))
        self.cooc_pos_filter = [
            pos for pos in data.get("cooc_pos_filter", DEFAULT_COOCCURRENCE_POS) if pos in POS_CATEGORIES
        ] or list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = [
            pos for pos in data.get("termfreq_pos_filter", DEFAULT_TERM_FREQUENCY_POS) if pos in POS_CATEGORIES
        ] or list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var.set(data.get("frequency_mode", "Term frequency"))
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = data.get("bib_entries", [])
        self.bib_matches = {}
        self.metadata_overrides = data.get("metadata", {})
        self.variant_dictionary_path = Path(data["variant_dictionary_path"]) if data.get("variant_dictionary_path") else None
        self.variant_dictionary = data.get("variant_dictionary", {})
        self.txt_parse_settings = data.get("txt_parse_settings", {})
        self.join_rules_path = Path(data["join_rules_path"]) if data.get("join_rules_path") else None
        self.exclude_words_path = Path(data["exclude_words_path"]) if data.get("exclude_words_path") else None
        self.join_rules = normalize_join_rules(data.get("join_rules", []))
        self.exclude_words = normalize_wordlist(data.get("exclude_words", []))
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.code_var.set("")
        self.code_combo.configure(values=[])
        self.code_status_var.set("No codebook loaded.")
        self.bib_status_var.set(
            f"{len(self.bib_entries)} BibTeX entries loaded from project DB"
            if self.bib_entries
            else "No BibTeX loaded."
        )

        saved_codes = data.get("codes", {})
        self.codebook_format = data.get("codebook_format") or qcoding.LIST_FORMAT
        if saved_codes:
            self.codes = saved_codes
            code_names = list(saved_codes)
            self.code_combo.configure(values=code_names)
            self.code_status_var.set(f"{len(saved_codes)} codes loaded from project DB")
            if self.codebook_format != qcoding.RULES_FORMAT and has_saved_rule_notation(saved_codes):
                self.code_status_var.set("Reload the codebook to use KH Coder rules")

        codebook_path = data.get("codebook_path")
        if not saved_codes and codebook_path and Path(codebook_path).is_file():
            self.load_codes_from_path(Path(codebook_path))

        saved_code = data.get("selected_code", "")
        if saved_code in self.codes:
            self.code_var.set(saved_code)
        elif self.codes and not self.code_var.get():
            self.code_var.set(next(iter(self.codes)))

        bibtex_path = data.get("bibtex_path")
        if not self.bib_entries and bibtex_path and Path(bibtex_path).exists():
            self.load_bibtex_from_path(Path(bibtex_path), show_errors=False)

        self.apply_metadata_overrides()
        self.refresh_source_view()
        self._clear_results()
        self._add_paths(paths)

        status = f"Opened project: {self.project_path.name}. Sources selected: {len(self.pdf_paths)}. Index to search."
        if missing:
            status += f" Missing sources: {len(missing)}"
            messagebox.showwarning("Missing sources", "\n".join(missing[:30]))
        self.status_var.set(status)
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def save_project(self):
        previous_project_path = self.project_path
        if self.project_path is None:
            project_file = filedialog.asksaveasfilename(
                title="Save KWIC project",
            )
            if not project_file:
                return
            self.project_path = Path(project_file)
            if self.project_path.suffix == "":
                self.project_path = self.project_path.with_suffix(".kwicdb")

        pdf_paths = list(dict.fromkeys([str(path.resolve()) for path in self.pdf_paths] + [str(path) for path in self.missing_paths]))
        data = {
            "version": 1,
            "pdf_paths": pdf_paths,
            "tokenizer_engine": self.tokenizer_engine_var.get(),
            "tokenizer_language": self.tokenizer_language_var.get(),
            "search_term": self.term_var.get(),
            "context_chars": int(self.context_var.get()),
            "kwic_mode": self.kwic_mode_var.get(),
            "context_mode": self.context_mode_var.get(),
            "analysis_unit": self.analysis_unit_var.get(),
            "kwic_target": self.kwic_target_var.get(),
            "kwic_match_mode": self.kwic_match_mode_var.get(),
            "kwic_sort": self.kwic_sort_var.get(),
            "kwic_pos_filter": self.kwic_pos_filter,
            "exclude_references": bool(self.exclude_references_var.get()),
            "analysis_level": self.analysis_level_var.get(),
            "top_terms": int(self.top_terms_var.get()),
            "min_jaccard": float(self.min_jaccard_var.get()),
            "cooc_metric": self.cooc_metric_var.get(),
            "cooc_unit": self.cooc_unit_var.get(),
            "cooc_window": int(self.cooc_window_var.get()),
            "min_cooc": int(self.min_cooc_var.get()),
            "min_term_count": int(self.min_term_count_var.get()),
            "max_term_count": int(self.max_term_count_var.get()),
            "min_unit_count": int(self.min_unit_count_var.get()),
            "max_unit_count": int(self.max_unit_count_var.get()),
            "ignore_top_terms": int(self.ignore_top_terms_var.get()),
            "max_term_percent": float(self.max_term_percent_var.get()),
            "top_edges": int(self.top_edges_var.get()),
            "network_color_mode": self.network_color_mode_var.get(),
            "network_edge_width": bool(self.network_edge_width_var.get()),
            "network_edge_labels": bool(self.network_edge_labels_var.get()),
            "network_mst_highlight": bool(self.network_mst_highlight_var.get()),
            "network_mst_only": bool(self.network_mst_only_var.get()),
            "network_small_nodes": bool(self.network_small_nodes_var.get()),
            "cooc_pos_filter": self.cooc_pos_filter,
            "termfreq_pos_filter": self.termfreq_pos_filter,
            "frequency_mode": self.frequency_mode_var.get(),
            "codebook_path": str(self.codebook_path.resolve()) if self.codebook_path else "",
            "bibtex_path": str(self.bibtex_path.resolve()) if self.bibtex_path else "",
            "selected_code": self.code_var.get(),
            "codebook_format": self.codebook_format,
            "codes": self.codes,
            "bib_entries": self.bib_entries,
            "metadata": self.metadata_overrides,
            "variant_dictionary_path": str(self.variant_dictionary_path.resolve()) if self.variant_dictionary_path else "",
            "variant_dictionary": self.variant_dictionary,
            "txt_parse_settings": self.txt_parse_settings,
            "pages": self.pages,
            "join_rules_path": str(self.join_rules_path.resolve()) if self.join_rules_path else "",
            "exclude_words_path": str(self.exclude_words_path.resolve()) if self.exclude_words_path else "",
            "join_rules": self.join_rules,
            "exclude_words": self.exclude_words,
        }

        try:
            save_project_db(self.project_path, data)
        except Exception as exc:
            self.project_path = previous_project_path
            messagebox.showerror("Save project failed", str(exc))
            return

        self.status_var.set(f"Saved project: {self.project_path}")
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "status":
                    self.status_var.set(event[1])
                elif event[0] == "indexed":
                    if event[3] != self.project_generation:
                        self.indexing = False
                        self.stop_busy()
                        self.status_var.set("Discarded indexing results from the previous project.")
                        continue
                    missing_keys = {str(missing.resolve()).casefold() for missing in self.missing_paths}
                    kept_pages = [page for page in self.pages if str(page.path.resolve()).casefold() in missing_keys]
                    self.pages = event[1] + kept_pages
                    self.apply_bib_matches()
                    self.apply_metadata_overrides()
                    errors = event[2]
                    encoding_notes = event[4] if len(event) > 4 else []
                    self.indexing = False
                    self.stop_busy()
                    status = f"Indexed {len(self.pdf_paths)} sources, {len(self.pages)} text units."
                    if encoding_notes:
                        status += " Not UTF-8, please check: " + ", ".join(encoding_notes) + "."
                    if errors:
                        status += f" Errors: {len(errors)}"
                        messagebox.showwarning("Indexing errors", "\n".join(errors[:20]))
                    self.status_var.set(status)
                    self.refresh_action_states()
                elif event[0] == "search_done":
                    rows = event[1]
                    label = event[2]
                    mode = event[3]
                    offset = event[4]
                    limit = event[5]
                    has_more = event[6]
                    error = event[7]
                    self.searching = False
                    self.stop_busy()
                    if error:
                        messagebox.showerror("Search failed", str(error))
                        self.status_var.set("Search failed.")
                        continue
                    self.results = rows
                    self.results_has_more = has_more
                    self._render_results()
                    self.refresh_action_states()
                    end = offset + len(rows)
                    if rows:
                        more = " More available." if has_more else ""
                        self.status_var.set(f"Matches {offset + 1}-{end} for {label}.{more}")
                    else:
                        self.status_var.set(f"No matches for {label}.")
                elif event[0] == "code_frequency_done":
                    _event_name, title, table, names, codebook_format, generation, error = event
                    self.analysis_running = False
                    self.stop_busy()
                    if generation != self.project_generation:
                        self.status_var.set("Discarded code frequency results from the previous project.")
                        continue
                    if error:
                        messagebox.showerror("Code frequency failed", str(error), parent=self)
                        self.status_var.set("Code frequency failed.")
                        continue
                    note = getattr(table, "note", "") if table is not None else ""
                    if note:
                        self.status_var.set(note)
                    CodeFrequencyWindow(self, title, table, names, codebook_format)
                    self.status_var.set("Code frequency ready.")
                elif event[0] == "kh_network_confirm":
                    count, box = event[1], event[2]
                    box["answer"] = messagebox.askyesno(
                        "Many words",
                        f"{count} words are selected. Networks with more than 300 words can be slow to draw. Continue?",
                        parent=self,
                    )
                    box["event"].set()
                    if not box["answer"]:
                        self.status_var.set("Network cancelled.")
                elif event[0] == "kh_network_done":
                    _name, title, pages, result, settings, error = event
                    self.analysis_running = False
                    self.stop_busy()
                    if error == "cancelled":
                        self.status_var.set("Network cancelled.")
                        continue
                    if error:
                        if error == "No edges to draw!":
                            messagebox.showinfo("Co-occurrence network", error, parent=self)
                        else:
                            messagebox.showerror("Co-occurrence network failed", error, parent=self)
                        self.status_var.set("Co-occurrence network failed.")
                        continue
                    KHNetworkWindow(self, title, pages, result)
                    self.status_var.set("KH Coder-compatible network ready.")
                elif event[0] == "cooccurrence_done":
                    (
                        _event_name,
                        title,
                        scoped_pages,
                        edges,
                        node_weights,
                        metadata,
                        settings,
                        min_score,
                        tokenizer,
                        error,
                    ) = event
                    self.analysis_running = False
                    self.stop_busy()
                    if error:
                        messagebox.showerror("Co-occurrence analysis failed", str(error), parent=self)
                        self.status_var.set("Co-occurrence analysis failed.")
                        continue
                    CooccurrenceWindow(
                        self,
                        title,
                        scoped_pages,
                        edges,
                        node_weights,
                        metadata,
                        min_score,
                        color_mode=settings["color_mode"],
                        edge_width=settings["edge_width"],
                        edge_labels=settings["edge_labels"],
                        mst_highlight=settings["mst_highlight"],
                        mst_only=settings["mst_only"],
                        small_nodes=settings["small_nodes"],
                    )
                    self.status_var.set(f"Co-occurrence network ready ({tokenizer}).")
                elif event[0] == "preprocessed":
                    total_tokens, error = event[1], event[2]
                    self.stop_busy()
                    if event[3] != self.project_generation:
                        continue
                    if error:
                        messagebox.showerror("Pre-processing failed", str(error))
                        self.status_var.set("Pre-processing failed.")
                        continue
                    if self.project_path is not None:
                        try:
                            self.save_project()
                        except Exception:
                            pass
                    self.status_var.set(f"Pre-processing complete: {total_tokens} tokens cached.")
                elif event[0] == "bibtex_done":
                    path, entries, matches, error = event[1], event[2], event[3], event[4]
                    self.stop_busy()
                    if event[5] != self.project_generation:
                        continue
                    if error:
                        messagebox.showerror("Load BibTeX failed", str(error))
                        self.status_var.set("BibTeX load failed.")
                        continue
                    self.bibtex_path = path
                    self.bib_entries = entries
                    self.bib_matches = matches
                    self._assign_bib_matches()
                    self.apply_metadata_overrides()
                    self.bib_status_var.set(f"{len(entries)} BibTeX entries; {len(matches)} PDFs matched")
                    self.status_var.set("BibTeX loaded.")
        except queue.Empty:
            pass

        self.after(100, self._process_events)
