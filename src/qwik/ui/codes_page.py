"""Codes page of the main window: codebook and code searches."""

import copy
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import coding as qcoding
from qwik import theme as qtheme

from qwik.engine.codes import _rules_japanese, code_term_hit_counter, coding_units
from qwik.engine.records import LOGGER
from qwik.engine.sources import _strict_shift_jis_text, decode_text_file
from qwik.ui.common import require_tokenizer
from qwik.engine import tokens as _tokens


class CodesPageMixin:
    """Codes page methods of the main window."""

    def _build_codes_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Codes",
            "Load a codebook (word lists or KH Coder rules) to search, count or show its codes in context.",
        )
        codebook = qtheme.section(page, "Codebook", hint="The codebook file is read as plain text.")
        codebook.pack(fill=tk.X)
        row = ttk.Frame(codebook.body, style="CardBody.TFrame")
        row.pack(fill=tk.X)
        ttk.Button(row, text="Load codebook…", command=self.load_codes).pack(side=tk.LEFT)
        ttk.Label(row, textvariable=self.code_status_var, style="CardStatus.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))

        codes = qtheme.section(page, "Code list", hint="Choose a code, then show its hits or its frequency.")
        codes.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(codes.body, style="CardBody.TFrame")
        row.pack(fill=tk.X)
        ttk.Label(row, text="Code", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.code_combo = ttk.Combobox(row, textvariable=self.code_var, values=[], state="readonly", width=36)
        self.code_combo.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0), fill=tk.X, expand=True)
        buttons = ttk.Frame(codes.body, style="CardBody.TFrame")
        buttons.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        kwic_button = ttk.Button(buttons, text="Show in concordance", style="Primary.TButton", command=self.run_code_search)
        kwic_button.pack(side=tk.LEFT)
        frequency_button = ttk.Button(buttons, text="Code frequency…", command=self.show_code_frequency)
        frequency_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        notes = self._note_row(codes.body, card=True)
        self._gate("code_kwic", kwic_button, "codes", "Show the hits of this code in the concordance.",
                   "Show in concordance: load a codebook and index sources first.", note_parent=notes)
        self._gate("code_frequency", frequency_button, "codes", "Count the documents and hits per code.",
                   "Code frequency: load a codebook and index sources first.", note_parent=notes)
        return page

    def load_codes(self):
        codebook_file = filedialog.askopenfilename(
            title="Load codebook",
        )
        if not codebook_file:
            return
        self.load_codes_from_path(Path(codebook_file))

    def load_codes_from_path(self, path):
        try:
            text, encoding = decode_text_file(path)
            if encoding == "GB18030" and not str(_tokens.TOKENIZER_LANGUAGE).casefold().startswith("zh"):
                # Short Japanese text without kana is not recognised as Shift-JIS by decode_text_file.
                shift_jis = _strict_shift_jis_text(path)
                if shift_jis is not None:
                    text, encoding = shift_jis, "Shift-JIS"
            codebook = qcoding.parse_codebook_file(text)
            if codebook.format == qcoding.RULES_FORMAT:
                qcoding.compile_codebook(codebook.codes)
        except Exception as exc:
            messagebox.showerror("Load codes failed", str(exc))
            return

        self.codebook_path = path
        self.codes = codebook.codes
        self.codebook_format = codebook.format
        code_names = list(self.codes)
        self.code_combo.configure(values=code_names)
        if code_names and self.code_var.get() not in self.codes:
            self.code_var.set(code_names[0])
        kind = "KH Coder rules" if codebook.format == qcoding.RULES_FORMAT else "word lists"
        if encoding != "UTF-8":
            kind = f"{kind}, {encoding}"
        self.code_status_var.set(f"{len(self.codes)} codes loaded from {path.name} ({kind})")
        self.refresh_action_states()

    def run_code_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching.")
            return
        if not self.codes:
            messagebox.showwarning("No codes", "Load a codebook first.")
            return
        self.show_page("concordance")

        code_name = self.code_var.get()
        if code_name not in self.codes:
            messagebox.showwarning("No code selected", "Select a code.")
            return

        if self.codebook_format == qcoding.RULES_FORMAT:
            try:
                require_tokenizer(self)
            except RuntimeError:
                return
        self.results_page = 0
        self.current_search = {"mode": "code", "code_name": code_name}
        self.start_search_thread("code", code_name=code_name)

    def show_code_frequency(self):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        if not self.codes:
            messagebox.showwarning("No codes", "Load a codebook first.")
            return
        if self.codebook_format == qcoding.RULES_FORMAT:
            try:
                require_tokenizer(self)
            except RuntimeError:
                return
        codes = {name: list(terms) for name, terms in self.codes.items()}
        codebook_format = self.codebook_format
        join_rules = list(self.join_rules)
        exclude_words = copy.deepcopy(self.exclude_words)
        japanese = _rules_japanese()
        exclude_references = bool(self.exclude_references_var.get())
        analysis_title = self.analysis_title()
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building code frequency in worker thread...")
        threading.Thread(
            target=self._code_frequency_worker,
            args=(
                scoped_pages,
                analysis_title,
                codes,
                codebook_format,
                exclude_references,
                join_rules,
                self.project_generation,
                exclude_words,
                japanese,
            ),
            daemon=True,
            name="code-frequency-worker",
        ).start()

    def _code_frequency_worker(
        self,
        scoped_pages,
        title,
        codes,
        codebook_format,
        exclude_references,
        join_rules,
        generation,
        exclude_words=None,
        japanese=False,
    ):
        started = time.perf_counter()
        names = list(codes)  # codebook order
        try:
            if codebook_format == qcoding.RULES_FORMAT:
                require_tokenizer()
                compiled = qcoding.compile_codebook(codes, japanese=japanese)
                units = coding_units(scoped_pages, exclude_references, join_rules, exclude_words=exclude_words)
                hits_for = compiled.evaluate
            else:
                units = coding_units(scoped_pages, exclude_references, None, tokenize=False)
                hits_for = code_term_hit_counter(codes)
            table = qcoding.code_unit_table(units, names, hits_for)
            if codebook_format == qcoding.RULES_FORMAT:
                table.note = qcoding.unusable_word_message(qcoding.unusable_rule_words(compiled, units))
            LOGGER.info(
                "Finished code frequency format=%s units=%d codes=%d elapsed=%.3fs",
                codebook_format,
                table.total_units,
                len(names),
                time.perf_counter() - started,
            )
            self.events.put(("code_frequency_done", title, table, names, codebook_format, generation, None))
        except Exception as exc:
            LOGGER.exception("Code frequency failed after %.3fs", time.perf_counter() - started)
            self.events.put(("code_frequency_done", title, None, names, codebook_format, generation, exc))
