"""Words page of the main window: tokenizer, word lists and pre-processing."""

import re
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import coding as qcoding
from qwik import theme as qtheme

from qwik.engine.records import LOGGER
from qwik.engine.tokens import normalize_wordlist, parse_join_rules, parse_variant_dictionary, parse_wordlist, set_tokenizer_engine, STANFORD_LANGUAGE_OPTIONS, STANFORD_TAGGERS, tokenize_text_records, wordlist_words
from qwik.ui.common import require_tokenizer
from qwik.ui.settings_windows import KWICSettingsWindow, StanfordModelManagerWindow
from qwik.ui.word_windows import CompoundCandidateWindow, VocabularySearchWindow


class WordsPageMixin:
    """Words page methods of the main window."""

    def _build_words_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Words",
            "Set how text is split into words, load word lists, then run pre-processing before analysis.",
        )

        tokenizer = qtheme.section(page, "Tokenizer", hint="How the Japanese text is split into words.")
        tokenizer.pack(fill=tk.X)
        row = ttk.Frame(tokenizer.body, style="CardBody.TFrame")
        row.pack(fill=tk.X)
        ttk.Radiobutton(
            row, text="fugashi (IPADIC)", value="fugashi",
            variable=self.tokenizer_engine_var, command=self.set_tokenizer_from_ui, style="Card.TRadiobutton",
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            row, text="Stanford POS", value="stanford",
            variable=self.tokenizer_engine_var, command=self.set_tokenizer_from_ui, style="Card.TRadiobutton",
        ).pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        ttk.Label(row, text="Language", style="CardMuted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_LG, qtheme.SP_XS))
        language_selector = ttk.Combobox(
            row,
            textvariable=self.tokenizer_language_var,
            values=[language for _label, language, _model in STANFORD_LANGUAGE_OPTIONS],
            state="readonly",
            width=9,
        )
        language_selector.pack(side=tk.LEFT)
        language_selector.bind("<<ComboboxSelected>>", lambda _event: self.set_tokenizer_from_ui())
        ttk.Button(row, text="Stanford POS models…", command=self.open_stanford_model_manager).pack(
            side=tk.LEFT, padx=(qtheme.SP_LG, 0)
        )

        lists = qtheme.section(page, "Word lists", hint="Each list is read from a plain text file, one entry per line.")
        lists.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        grid = ttk.Frame(lists.body, style="CardBody.TFrame")
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)
        word_lists = (
            ("Join words", "Joins tokens that belong together.", self.join_status_var, self.load_join_words,
             "Load join words: a UTF-8 text file, one rule per line, e.g. JoinedWord = part1, part2."),
            ("Exclude words", "Left out of co-occurrence and term counts.", self.exclude_status_var, self.load_exclude_words,
             "Load exclude words: a UTF-8 text file, words separated by commas or lines; /regex/ entries allowed."),
            ("Variants", "Maps spelling variants to one form.", self.variant_status_var, self.load_variants,
             "Load variants: a UTF-8 text file, one group per line, e.g. canonical = variant1, variant2."),
        )
        for row_index, (label, hint, status_var, command, tip) in enumerate(word_lists):
            ttk.Label(grid, text=label, style="CardHeading.TLabel").grid(
                row=row_index, column=0, sticky="w", padx=(0, qtheme.SP_MD), pady=qtheme.SP_XS
            )
            text_column = ttk.Frame(grid, style="CardBody.TFrame")
            text_column.grid(row=row_index, column=1, sticky="w", pady=qtheme.SP_XS)
            ttk.Label(text_column, text=hint, style="CardHint.TLabel").pack(anchor="w")
            ttk.Label(text_column, textvariable=status_var, style="CardStatus.TLabel").pack(anchor="w")
            load_button = ttk.Button(grid, text="Load…", command=command)
            load_button.grid(row=row_index, column=2, sticky="e", pady=qtheme.SP_XS)
            qtheme.tooltip(load_button, tip)

        actions = qtheme.section(page, "Prepare and search", hint="These need indexed sources.")
        actions.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(actions.body, style="CardBody.TFrame")
        row.pack(fill=tk.X)
        run_button = ttk.Button(row, text="Run pre-processing", style="Primary.TButton", command=self.run_preprocessing)
        run_button.pack(side=tk.LEFT)
        notes = self._note_row(actions.body, card=True)
        self._gate("preprocess", run_button, "pages", "Split all text units with the current settings.", "Run pre-processing: index sources first.", note_parent=notes)
        compounds_button = ttk.Button(row, text="Find compounds…", command=self.show_compound_candidates)
        compounds_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("compounds", compounds_button, "pages", "Suggest compound words to join.", "Find compounds: index sources first.", note_parent=notes)
        words_button = ttk.Button(row, text="Search words…", command=self.show_vocabulary_search)
        words_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("words", words_button, "pages", "Look up words and their counts.", "Search words: index sources first.", note_parent=notes)
        return page

    def set_tokenizer_from_ui(self):
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        for page in self.pages:
            page.tokens = None
            page.token_pos = None
            if hasattr(page, "_token_records"):
                delattr(page, "_token_records")
        language = self.tokenizer_language_var.get() if self.tokenizer_engine_var.get() == "stanford" else "Japanese"
        self.status_var.set(f"Tokenizer set to {self.tokenizer_engine_var.get()} ({language}).")

    def open_stanford_model_manager(self):
        StanfordModelManagerWindow(self)

    def stanford_models_changed(self):
        """Drop cached Java taggers and token records after model changes."""
        for tagger in STANFORD_TAGGERS.values():
            if tagger is not False:
                tagger.close()
        STANFORD_TAGGERS.clear()
        if self.tokenizer_engine_var.get() == "stanford":
            self.set_tokenizer_from_ui()

    def run_preprocessing(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before pre-processing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        self.start_busy()
        self.status_var.set("Pre-processing text units...")
        threading.Thread(target=self._preprocess_worker, args=(list(self.pages), self.project_generation), daemon=True).start()

    def _preprocess_worker(self, pages, generation):
        started = time.perf_counter()
        LOGGER.info("Starting pre-processing text_units=%d", len(pages))
        try:
            total_tokens = 0
            for index, page in enumerate(pages, start=1):
                records = tokenize_text_records(page.text)
                page._token_records = records
                page.token_pos = [(record["normalized"], record["pos_kh"]) for record in records]
                page.tokens = [record["normalized"] for record in records]
                total_tokens += len(records)
                if index % 25 == 0:
                    self.events.put(("status", f"Pre-processed {index}/{len(pages)} text units..."))
            LOGGER.info(
                "Finished pre-processing text_units=%d tokens=%d elapsed=%.3fs",
                len(pages),
                total_tokens,
                time.perf_counter() - started,
            )
            self.events.put(("preprocessed", total_tokens, None, generation))
        except Exception as exc:
            LOGGER.exception("Pre-processing failed after %.3fs", time.perf_counter() - started)
            self.events.put(("preprocessed", 0, exc, generation))

    def show_vocabulary_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching vocabulary.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        VocabularySearchWindow(self)

    def show_kwic_settings(self):
        KWICSettingsWindow(self)

    def add_vocabulary_word_to_codebook(self, word):
        code_name = self.code_var.get() or "Vocabulary"
        if self.codebook_format == qcoding.RULES_FORMAT:
            term = qcoding.quote_rule_word(word)
            conditions = self.codes.get(code_name) or []
            base = conditions[0] if conditions else ""
            if base.strip() and qcoding.condition_has_alternative(base, word):
                self.status_var.set(f"{word} is already an alternative of code {code_name}.")
                return
            self.codes[code_name] = [f"{base} | {term}" if base.strip() else term]
        else:
            self.codes.setdefault(code_name, [])
            if word not in self.codes[code_name]:
                self.codes[code_name].append(word)
        code_names = list(self.codes)
        self.code_combo.configure(values=code_names)
        self.code_var.set(code_name)
        self.code_status_var.set(f"{len(self.codes)} codes available.")
        self.status_var.set(f"Added {word} to code {code_name}.")

    def add_vocabulary_word_to_exclude_list(self, word):
        words = wordlist_words(self.exclude_words)
        if word not in words:
            words.append(word)
        self.exclude_words = {"words": words, "regexes": normalize_wordlist(self.exclude_words)["regexes"]}
        self.status_var.set(f"Added {word} to exclude list.")

    def add_vocabulary_join_candidate(self, word):
        parts = tuple(part for part in re.split(r"\s+", word.strip()) if part)
        if len(parts) >= 2 and all(parts != existing for existing, _joined in self.join_rules):
            self.join_rules.append((parts, "".join(parts)))
            self.status_var.set(f"Added join candidate for {word}.")
        else:
            self.status_var.set(f"No join rule added for {word}.")

    def load_join_words(self):
        path = filedialog.askopenfilename(title="Load token join wordlist")
        if not path:
            return
        try:
            self.join_rules = parse_join_rules(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load join words failed", str(exc))
            return
        self.join_rules_path = Path(path)
        for page in self.pages:
            page.tokens = None
            page.token_pos = None
        self.status_var.set(f"Loaded {len(self.join_rules)} token join rules.")
        self.refresh_action_states()

    def load_exclude_words(self):
        path = filedialog.askopenfilename(title="Load co-occurrence exclude wordlist")
        if not path:
            return
        try:
            self.exclude_words = parse_wordlist(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load exclude words failed", str(exc))
            return
        self.exclude_words_path = Path(path)
        words = len(wordlist_words(self.exclude_words))
        regexes = len(normalize_wordlist(self.exclude_words)["regexes"])
        self.status_var.set(f"Loaded {words} excluded words and {regexes} excluded regexes.")
        self.refresh_action_states()

    def load_variants(self):
        path = filedialog.askopenfilename(title="Load variant dictionary")
        if not path:
            return
        try:
            self.variant_dictionary = parse_variant_dictionary(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load variants failed", str(exc))
            return
        self.variant_dictionary_path = Path(path)
        self.status_var.set(f"Loaded {len(self.variant_dictionary)} variant lookup entries.")
        self.refresh_action_states()

    def show_compound_candidates(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before finding compounds.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        CompoundCandidateWindow(self)

    def add_join_rules(self, candidates):
        existing = {parts for parts, _joined in self.join_rules}
        added = 0
        for candidate in candidates:
            if candidate.parts in existing:
                continue
            self.join_rules.append((candidate.parts, candidate.joined))
            existing.add(candidate.parts)
            added += 1
        if added:
            for page in self.pages:
                page.tokens = None
                page.token_pos = None
                if hasattr(page, "_token_records"):
                    delattr(page, "_token_records")
        self.status_var.set(f"Added {added} compound join rules.")
        return added
