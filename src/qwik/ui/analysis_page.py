"""Analysis page of the main window: analysis scope and analysis windows."""

import math
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import numpy as np
from qwik import theme as qtheme
from qwik import khnet as qkhnet
from qwik import khwords as qkhwords

from qwik.engine.codes import _rules_japanese
from qwik.engine.concordance import term_collocates
from qwik.engine.cooccurrence import cooccurrence_network
from qwik.engine.frequency import frequency_rows, keyword_comparison
from qwik.engine.khunits import KH_METHOD_CODES, kh_word_source
from qwik.engine.records import DEFAULT_COOCCURRENCE_POS, DEFAULT_COOCCURRENCE_UNIT, DEFAULT_TERM_FREQUENCY_POS, LOGGER
from qwik.engine.sources import pages_for_scope, units_for_analysis
from qwik.engine.tokens import get_fugashi_tagger
from qwik.ui.common import require_tokenizer
from qwik.ui.dashboard import AnalysisDashboardWindow
from qwik.ui.kh_settings_window import KHNetworkSettingsWindow
from qwik.ui.result_windows import CollocateWindow, FrequencyWindow, KeywordComparisonWindow
from qwik.ui.settings_windows import CooccurrenceSettingsWindow, TermFrequencySettingsWindow
from qwik.engine import tokens as _tokens


class AnalysisPageMixin:
    """Analysis page methods of the main window."""

    def _create_analysis_vars(self):
        self.analysis_level_var = tk.StringVar(value="Corpus")
        self.top_terms_var = tk.IntVar(value=50)
        self.min_jaccard_var = tk.DoubleVar(value=0.05)
        self.cooc_metric_var = tk.StringVar(value="Jaccard")
        self.cooc_unit_var = tk.StringVar(value=DEFAULT_COOCCURRENCE_UNIT)
        self.cooc_window_var = tk.IntVar(value=100)
        self.min_cooc_var = tk.IntVar(value=2)
        self.min_term_count_var = tk.IntVar(value=2)
        self.max_term_count_var = tk.IntVar(value=0)
        self.min_unit_count_var = tk.IntVar(value=1)
        self.max_unit_count_var = tk.IntVar(value=0)
        self.ignore_top_terms_var = tk.IntVar(value=0)
        self.max_term_percent_var = tk.DoubleVar(value=80.0)
        self.top_edges_var = tk.IntVar(value=120)
        self.network_color_mode_var = tk.StringVar(value="Modularity communities")
        self.network_edge_width_var = tk.BooleanVar(value=False)
        self.network_edge_labels_var = tk.BooleanVar(value=False)
        self.network_mst_highlight_var = tk.BooleanVar(value=True)
        self.network_mst_only_var = tk.BooleanVar(value=False)
        self.network_small_nodes_var = tk.BooleanVar(value=False)
        self.cooc_pos_filter = list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var = tk.StringVar(value="Term frequency")

    def _build_analysis_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Analysis",
            "Choose the scope, then an analysis. Collocates and the dashboard use the Term, the same as the concordance search.",
        )
        scope = ttk.Frame(page)
        scope.pack(fill=tk.X, pady=(0, qtheme.SP_MD))
        ttk.Label(scope, text="Scope").pack(side=tk.LEFT)
        ttk.Combobox(
            scope, textvariable=self.analysis_level_var, values=["Corpus", "Selected document"],
            state="readonly", width=18,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG))
        ttk.Label(scope, text="Top terms").pack(side=tk.LEFT)
        ttk.Spinbox(scope, from_=10, to=300, increment=10, textvariable=self.top_terms_var, width=5).pack(
            side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG)
        )
        ttk.Label(scope, text="Term").pack(side=tk.LEFT)
        ttk.Entry(scope, textvariable=self.term_var, width=18).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))

        cards = ttk.Frame(page)
        cards.pack(fill=tk.BOTH, expand=True)
        cards.columnconfigure(0, weight=1, uniform="analysis")
        cards.columnconfigure(1, weight=1, uniform="analysis")
        entries = (
            ("analysis_frequency", "Term frequency",
             "Counts how often each word occurs, by word type.", "Show term frequency",
             self.show_term_frequency, "pages"),
            ("analysis_qwik_network", "Co-occurrence network (QWIK)",
             "Links words that appear close together in the text.", "Open QWIK network settings",
             self.show_qwik_cooccurrence, "pages"),
            ("analysis_kh_network", "Co-occurrence network (KH Coder compatible)",
             "KH Coder-style network from a KH Coder file. Works without sources.", "Open KH Coder network",
             self.show_cooccurrence_network, "always"),
            ("analysis_collocates", "Collocates",
             "Words that appear near the search term.", "Show collocates",
             self.show_collocates, "pages_term"),
            ("analysis_keywords", "Subcorpus keywords",
             "Words that are unusually frequent in the chosen scope compared with the rest.", "Show keywords",
             self.show_subcorpus_keywords, "pages"),
            ("analysis_dashboard", "Analysis dashboard",
             "Charts for the indexed text: overview, terms, timeline and similarity.", "Open dashboard",
             self.show_analysis_dashboard, "pages"),
        )
        for index, (key, title, explanation, button_text, command, need) in enumerate(entries):
            card = qtheme.section(cards, title, hint=explanation, wraplength=380)
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=(0, qtheme.SP_MD) if index % 2 == 0 else 0,
                      pady=(0, qtheme.SP_MD))
            button = ttk.Button(card.body, text=button_text, command=command)
            button.pack(anchor="w")
            notes = self._note_row(card.body, card=True)
            self._gate(key, button, need, explanation, "Index sources first." if need != "pages_term"
                       else "Index sources and enter a search term first.", note_parent=notes)
        return page

    def analysis_pages(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return []

        scope = self.analysis_level_var.get()
        selected_path = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        if scope == "Selected document" and selected_path is None and selected_document_id is None:
            messagebox.showwarning("No document selected", "Select a source document first.")
            return []

        if scope == "Selected document" and selected_document_id:
            scoped_pages = [page for page in self.pages if getattr(page, "document_id", "") == selected_document_id]
        else:
            scoped_pages = pages_for_scope(self.pages, scope, selected_path)
        scoped_pages = units_for_analysis(scoped_pages, self.analysis_unit_var.get())
        if not scoped_pages:
            messagebox.showwarning("No text", "No indexed text is available for this analysis scope.")
        return scoped_pages

    def analysis_title(self):
        if self.analysis_level_var.get() == "Selected document":
            selected_document_id = self.selected_document_id()
            for row in self.document_metadata_rows():
                if row["document_id"] == selected_document_id:
                    return row["title"] or row["filename"]
            selected = self.selected_pdf_path()
            return selected.name if selected else "Selected document"
        return "Corpus"

    def show_term_frequency(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        TermFrequencySettingsWindow(self)

    def show_analysis_dashboard(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        term = self.term_var.get().strip()
        AnalysisDashboardWindow(self, self.pages, term, self.join_rules, self.exclude_words, self.termfreq_pos_filter)

    def build_term_frequency(self, settings):
        self.analysis_level_var.set(settings["analysis_level"])
        self.analysis_unit_var.set(settings.get("analysis_unit", self.analysis_unit_var.get()))
        self.frequency_mode_var.set(settings.get("frequency_mode", "Term frequency"))
        self.top_terms_var.set(settings["top_terms"])
        self.termfreq_pos_filter = list(settings["pos_filter"])

        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        try:
            tokenizer = require_tokenizer(self)
        except RuntimeError:
            return

        limit = 1_000_000 if settings.get("all_words") else max(1, int(settings["top_terms"]))
        try:
            rows = frequency_rows(
                scoped_pages,
                limit,
                settings.get("frequency_mode", "Term frequency"),
                settings["pos_filter"],
                self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        FrequencyWindow(self, self.analysis_title(), rows)
        self.status_var.set(f"Term frequency ready ({tokenizer}).")

    def analysis_pages_for_level(self, level):
        """Pages for the analysis level without any dialog (safe to call from worker threads)."""
        if level != "Selected document":
            return list(self.pages)
        selected_document_id = self.selected_document_id()
        selected_path = self.selected_pdf_path()
        if selected_document_id:
            return [page for page in self.pages if getattr(page, "document_id", None) == selected_document_id]
        if selected_path is not None:
            key = str(Path(selected_path).resolve())
            return [page for page in self.pages if str(page.path.resolve()) == key]
        return []

    def kh_apply_unknown(self, units):
        """KH Coder's MeCab unknown-word type (未知語) for Japanese IPADIC records; network only."""
        if not _rules_japanese() or _tokens.TOKENIZER_ENGINE != "fugashi":
            return units
        tagger = get_fugashi_tagger()
        if tagger is None:
            raise RuntimeError("Fugashi/IPADIC is unavailable. Install it with: uv sync")
        return qkhwords.apply_unknown_words(units, qkhwords.make_unknown_checker(tagger))

    def start_kh_network(self, settings):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        if settings.get("split_source") == "kh":
            pages = []   # KH Coder's word splitting: the file is the text
            title = f"KH Coder word splitting: {Path(settings.get('morph_path') or '').name}"
        else:
            pages = self.analysis_pages_for_level(settings["analysis_level"])
            if not pages:
                messagebox.showwarning("No text", "No text units for the chosen analysis level.")
                return
            title = self.analysis_title()
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building the KH Coder-compatible network in worker thread...")
        self.kh_confirm = {}
        threading.Thread(
            target=self._kh_network_worker,
            args=(pages, title, settings),
            daemon=True,
            name="kh-network-worker",
        ).start()

    def _kh_network_worker(self, pages, title, settings):
        started = time.perf_counter()
        try:
            file_mode = settings.get("split_source") == "kh"
            if not file_mode:
                require_tokenizer()
            # KH Coder's splitting: no tagger, no join rules, no unknown-word pass (the file has them)
            units, corpus = kh_word_source(
                file_mode, settings["unit"], self.exclude_words, pages=pages, join_rules=self.join_rules,
                apply_unknown=None if file_mode else self.kh_apply_unknown,
                path=settings.get("morph_path"), signature=settings.get("morph_signature"),
            )
            variable_mode = settings["edge_type"] != "words - words"
            if variable_mode:
                units = qkhwords.drop_missing_units(units, settings["variable"])
            table = qkhwords.build_word_table(
                units, settings["pos_names"], settings["min_tf"], settings["max_tf"],
                settings["min_df"], settings["max_df"], japanese=_rules_japanese(), corpus_tf=corpus,
            )
            if len(table.names) < 3:
                raise ValueError("Please select at least 3 words.")
            if len(table.names) > 300:
                token = threading.Event()
                self.kh_confirm = {"event": token, "answer": False}
                self.events.put(("kh_network_confirm", len(table.names), self.kh_confirm))
                token.wait()
                if not self.kh_confirm.get("answer"):
                    self.events.put(("kh_network_done", title, None, None, settings, "cancelled"))
                    return
            matrix = table.matrix.astype(float)
            names = list(table.names)
            n_variables = 0
            if variable_mode:
                rows = qkhwords.variable_rows(units, settings["variable"])
                matrix = np.vstack([matrix, rows.matrix.astype(float)])
                names += rows.names
                n_variables = len(rows.names)
            net = qkhnet.build_network(
                matrix,
                names,
                doc_lengths=table.doc_lengths,
                method=KH_METHOD_CODES[settings["method"]],
                edges=settings["edges"],
                threshold=settings["threshold"] if settings["filter"] == "Coef" else None,
                mst_only=settings["mst_only"],
                n_variables=n_variables,
                standardize=settings["standardize"],
            )
            note = ""
            layout_fn = getattr(qkhnet, "layout", None)
            if layout_fn is None:
                note = "Layout is not available in khnet yet: showing a circle layout."
                count = len(net.nodes)
                angles = [2 * math.pi * index / max(1, count) for index in range(count)]
                layout = np.array([[math.cos(a), math.sin(a)] for a in angles]) if count else np.zeros((0, 2))
            else:
                layout = np.asarray(layout_fn(net), dtype=float)
            result = {
                "net": net,
                "names": names,
                "matrix": matrix,
                "layout": layout,
                "units": units,
                "variables": variable_mode,
                "settings": settings,
                "note": note,
            }
            LOGGER.info("KH network built nodes=%d edges=%d elapsed=%.3fs",
                        len(net.nodes), len(net.edges), time.perf_counter() - started)
            self.events.put(("kh_network_done", title, pages, result, settings, None))
        except qkhnet.NoEdgesError:
            self.events.put(("kh_network_done", title, None, None, settings, "No edges to draw!"))
        except Exception as exc:
            LOGGER.exception("KH network failed after %.3fs", time.perf_counter() - started)
            self.events.put(("kh_network_done", title, None, None, settings, str(exc) or repr(exc)))

    def show_qwik_cooccurrence(self):
        """Direct entry to the QWIK co-occurrence settings (the KH Coder-compatible network has its own entry)."""
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        CooccurrenceSettingsWindow(self)

    def show_cooccurrence_network(self):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        KHNetworkSettingsWindow(self)

    def show_collocates(self):
        term = self.term_var.get().strip()
        if not term:
            messagebox.showwarning("No term", "Enter a search term first.")
            return
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        try:
            require_tokenizer(self)
            target_count, rows = term_collocates(
                scoped_pages,
                term,
                window=max(1, int(self.context_var.get())),
                limit=max(1, int(self.top_terms_var.get())),
                variant_dictionary=self.variant_dictionary,
                pos_filter=self.termfreq_pos_filter,
                excluded_words=self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        CollocateWindow(self, term, target_count, rows)

    def show_subcorpus_keywords(self):
        selected = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        if selected is None and selected_document_id is None:
            messagebox.showwarning("No source selected", "Select a source in File Prep & Metadata first.")
            return
        if selected_document_id:
            focus = [page for page in self.pages if getattr(page, "document_id", "") == selected_document_id]
            reference = [page for page in self.pages if getattr(page, "document_id", "") != selected_document_id]
        else:
            focus = pages_for_scope(self.pages, "Selected document", selected)
            reference = [page for page in self.pages if str(page.path.resolve()) != str(selected.resolve())]
        focus = units_for_analysis(focus, self.analysis_unit_var.get())
        reference = units_for_analysis(reference, self.analysis_unit_var.get())
        if not focus or not reference:
            messagebox.showwarning("Need comparison data", "Index the selected source and at least one reference source.")
            return
        try:
            rows = keyword_comparison(
                focus,
                reference,
                limit=max(1, int(self.top_terms_var.get())),
                pos_filter=self.termfreq_pos_filter,
                excluded_words=self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        KeywordComparisonWindow(self, self.analysis_title(), rows)

    def build_cooccurrence_network(self, settings):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        self.analysis_level_var.set(settings["analysis_level"])
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return

        self.top_terms_var.set(settings["top_terms"])
        self.min_jaccard_var.set(settings["min_score"])
        self.cooc_metric_var.set(settings["metric"])
        self.cooc_unit_var.set(settings["unit"])
        self.cooc_window_var.set(settings["window_size"])
        self.min_cooc_var.set(settings["min_cooccurrences"])
        self.min_term_count_var.set(settings["min_term_count"])
        self.max_term_count_var.set(settings["max_term_count"])
        self.min_unit_count_var.set(settings["min_unit_count"])
        self.max_unit_count_var.set(settings["max_unit_count"])
        self.ignore_top_terms_var.set(settings["ignore_top_terms"])
        self.max_term_percent_var.set(settings["max_term_percent"])
        self.top_edges_var.set(settings["top_edges"])
        self.cooc_pos_filter = list(settings["pos_filter"])

        limit = max(2, int(settings["top_terms"]))
        min_score = float(settings["min_score"])
        metric = settings["metric"]
        if metric != "PMI":
            min_score = max(0.0, min(1.0, min_score))
        top_edges = max(1, int(settings["top_edges"]))
        min_cooc = max(1, int(settings["min_cooccurrences"]))
        min_term_count = max(1, int(settings["min_term_count"]))
        max_term_count = max(0, int(settings["max_term_count"])) or None
        min_unit_count = max(1, int(settings["min_unit_count"]))
        max_unit_count = max(0, int(settings["max_unit_count"])) or None
        ignore_top_terms = max(0, int(settings["ignore_top_terms"]))
        max_term_percent = max(1.0, min(100.0, float(settings["max_term_percent"])))
        unit = settings["unit"]
        window_size = max(10, int(settings["window_size"]))
        pos_filter = settings["pos_filter"]
        network_args = {
            "top_terms": limit,
            "top_edges": top_edges,
            "min_score": min_score,
            "min_term_count": min_term_count,
            "max_term_percent": max_term_percent,
            "min_cooccurrences": min_cooc,
            "metric": metric,
            "unit": unit,
            "window_size": window_size,
            "join_rules": list(self.join_rules),
            "excluded_words": self.exclude_words,
            "pos_filter": list(pos_filter),
            "min_term_frequency": min_term_count,
            "max_term_frequency": max_term_count,
            "min_unit_frequency": min_unit_count,
            "max_unit_frequency": max_unit_count,
            "ignore_top_terms": ignore_top_terms,
        }
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building co-occurrence network in worker thread...")
        analysis_title = self.analysis_title()
        LOGGER.info(
            "Starting co-occurrence analysis pages=%d unit=%s metric=%s top_terms=%d",
            len(scoped_pages),
            unit,
            metric,
            limit,
        )
        threading.Thread(
            target=self._cooccurrence_worker,
            args=(scoped_pages, analysis_title, settings, network_args),
            daemon=True,
            name="cooccurrence-worker",
        ).start()

    def _cooccurrence_worker(self, scoped_pages, analysis_title, settings, network_args):
        started = time.perf_counter()
        try:
            tokenizer = require_tokenizer()
            LOGGER.info("Co-occurrence tokenizer ready engine=%s", tokenizer)
            edges, node_weights, metadata = cooccurrence_network(
                scoped_pages,
                **network_args,
            )
            LOGGER.info(
                "Finished co-occurrence analysis tokenizer=%s edges=%d nodes=%d elapsed=%.3fs",
                tokenizer,
                len(edges),
                len(node_weights),
                time.perf_counter() - started,
            )
            self.events.put(
                (
                    "cooccurrence_done",
                    analysis_title,
                    scoped_pages,
                    edges,
                    node_weights,
                    metadata,
                    settings,
                    network_args["min_score"],
                    tokenizer,
                    None,
                )
            )
        except Exception as exc:
            LOGGER.exception("Co-occurrence analysis failed after %.3fs", time.perf_counter() - started)
            self.events.put(("cooccurrence_done", analysis_title, None, None, None, None, settings, 0, "", exc))
