"""Settings dialogs (KWIC, TXT import, term frequency, co-occurrence) and Stanford model manager."""

import queue
import shutil
import tempfile
import threading
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme

from qwik.engine.records import ANALYSIS_UNIT_TYPES, COOCCURRENCE_METRICS, DEFAULT_COOCCURRENCE_POS, DEFAULT_TERM_FREQUENCY_POS, DEFAULT_TXT_PARSE_SETTINGS, LOGGER, NETWORK_COLOR_MODES
from qwik.engine.sources import decode_text_file, normalize_txt_parse_settings, txt_corpus_samples
from qwik.engine.tokens import download_stanford_bundle, POS_CATEGORIES, STANFORD_LANGUAGE_OPTIONS, stanford_model_status


try:
    from qwik.tokenization import (
        STANFORD_MODEL_FILES,
        STANFORD_TAGGER_URL,
        StanfordPOSTagger,
        stanford_model_path,
        stanford_tagger_home,
    )
except ImportError:
    STANFORD_MODEL_FILES = {}
    STANFORD_TAGGER_URL = ""
    StanfordPOSTagger = None
    stanford_model_path = None
    stanford_tagger_home = None


class StanfordModelManagerWindow(tk.Toplevel):
    """Embedded manager for the Stanford POS Tagger Java distribution."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent_app = parent
        self.title("Stanford POS models")
        qtheme.dialog_size(self, 680, 510, 600, 420)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.events = queue.Queue()
        self.downloading = False
        self.language_vars = {}
        self.status_vars = {}
        self.status_var = tk.StringVar(value="Select languages, then download the Stanford bundle.")
        self.model_dir_var = tk.StringVar(value=f"Installed at {stanford_tagger_home()}")
        self.download_button = None
        self._build_ui()
        self.refresh_status()
        self.after(100, self._process_events)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        self.download_button = ttk.Button(footer, text="Download selected", command=self.download_selected, style="Primary.TButton")
        self.download_button.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        scroll = qtheme.ScrollableFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(scroll.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            outer,
            text=(
                "Download the Stanford POS Tagger 4.2.0 bundle. QWIK keeps one Java "
                "tagger server alive and reuses it across the corpus. Java 8+ is required."
            ),
            wraplength=600,
        ).pack(anchor=tk.W)
        ttk.Label(outer, textvariable=self.model_dir_var, style="Muted.TLabel", wraplength=600).pack(
            anchor=tk.W, pady=(qtheme.SP_XS, qtheme.SP_MD)
        )

        language_card = qtheme.section(outer, "Language models", wraplength=600)
        language_card.pack(fill=tk.BOTH, expand=True)
        language_frame = language_card.body
        language_frame.columnconfigure(1, weight=1)
        ttk.Label(language_frame, text="Download", style="CardHeading.TLabel").grid(row=0, column=0, sticky=tk.W, padx=(0, qtheme.SP_LG))
        ttk.Label(language_frame, text="Language", style="CardHeading.TLabel").grid(row=0, column=1, sticky=tk.W)
        ttk.Label(language_frame, text="Status", style="CardHeading.TLabel").grid(row=0, column=2, sticky=tk.W, padx=(qtheme.SP_LG, 0))

        for row, (label, language, _model) in enumerate(STANFORD_LANGUAGE_OPTIONS, start=1):
            selected = tk.BooleanVar(value=language in {"en", "zh", "de"})
            status = tk.StringVar(value="Checking...")
            self.language_vars[language] = selected
            self.status_vars[language] = status
            ttk.Checkbutton(language_frame, variable=selected, style="Card.TCheckbutton").grid(row=row, column=0, sticky=tk.W)
            ttk.Label(language_frame, text=f"{label} ({language})", style="Card.TLabel").grid(row=row, column=1, sticky=tk.W, pady=2)
            ttk.Label(language_frame, textvariable=status, style="CardMuted.TLabel").grid(row=row, column=2, sticky=tk.W, padx=(qtheme.SP_LG, 0))

        actions = ttk.Frame(outer)
        actions.pack(fill=tk.X, pady=(qtheme.SP_MD, qtheme.SP_SM))
        ttk.Button(actions, text="Select common", command=self.select_common).pack(side=tk.LEFT)
        ttk.Button(actions, text="Refresh", command=self.refresh_status).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))

        status_card = qtheme.section(outer, "Activity", wraplength=600)
        status_card.pack(fill=tk.X)
        ttk.Label(status_card.body, textvariable=self.status_var, style="Card.TLabel", wraplength=600).pack(anchor=tk.W)

    def select_common(self):
        for language, variable in self.language_vars.items():
            variable.set(language in {"en", "ar", "zh"})

    def refresh_status(self):
        for language, variable in self.status_vars.items():
            variable.set(stanford_model_status(language))
        if not self.downloading:
            if not shutil.which("java"):
                self.status_var.set("Java 8+ is required to run the Stanford POS Tagger.")
            else:
                self.status_var.set("Select languages, then download the Stanford bundle.")
            if self.download_button is not None:
                self.download_button.configure(state=tk.NORMAL)

    def download_selected(self):
        if self.downloading:
            return
        selected = [language for language, variable in self.language_vars.items() if variable.get()]
        if not selected:
            messagebox.showwarning("No languages selected", "Select at least one language model.", parent=self)
            return
        self.downloading = True
        self.download_button.configure(state=tk.DISABLED)
        self.status_var.set("Preparing to download the Stanford POS Tagger bundle (about 75 MB)...")
        threading.Thread(target=self._download_worker, args=(selected,), daemon=True).start()

    def _download_worker(self, languages):
        completed = []
        errors = []
        temporary_directory = None
        try:
            LOGGER.info("Starting Stanford POS bundle download url=%s", STANFORD_TAGGER_URL)
            temporary_directory = Path(tempfile.mkdtemp(prefix="qwik-stanford-"))
            archive_path = temporary_directory / "stanford-tagger.zip"
            self.events.put(("status", "Downloading Stanford POS bundle..."))
            download_stanford_bundle(archive_path)

            extraction_directory = temporary_directory / "extracted"
            extraction_directory.mkdir()
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise RuntimeError("The Stanford download contained an unsafe archive path.")
                archive.extractall(extraction_directory)
            source_directory = next(
                (path.parent for path in extraction_directory.rglob("stanford-postagger.jar")),
                None,
            )
            if source_directory is None:
                raise RuntimeError("The Stanford download did not contain stanford-postagger.jar.")
            target_directory = stanford_tagger_home()
            target_directory.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_directory, target_directory, dirs_exist_ok=True)
            completed = languages
            LOGGER.info("Finished Stanford POS bundle install directory=%s", target_directory)
            self.events.put(("status", "Stanford POS bundle installed."))
        except Exception as exc:
            LOGGER.exception("Stanford POS bundle download failed")
            errors.append(str(exc))
        finally:
            if temporary_directory is not None:
                shutil.rmtree(temporary_directory, ignore_errors=True)
        self.events.put(("complete", completed, errors))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "status":
                    self.status_var.set(event[1])
                elif event[0] == "complete":
                    completed, errors = event[1], event[2]
                    self.downloading = False
                    self.refresh_status()
                    if completed:
                        self.parent_app.stanford_models_changed()
                    if errors:
                        self.status_var.set(
                            f"Downloaded {len(completed)} model(s); error: {errors[0]}"
                        )
                    else:
                        self.status_var.set(f"Downloaded {len(completed)} model(s).")
                    self.download_button.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._process_events)


class KWICSettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Concordance settings (KWIC)")
        self.pos_vars = {}
        qtheme.dialog_size(self, 560, 620, 480, 420)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.apply)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Apply", style="Primary.TButton", command=self.apply).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Search and display", hint="What counts as a hit and how hits are shown.")
        basic.pack(fill=tk.X)
        grid = basic.body
        fields = [
            ("Search target", "target", self.parent.kwic_target_var, ["raw text", "surface", "lemma", "normalized", "POS", "conjugation type", "conjugation form"], "The text the term is matched against."),
            ("Search mode", "mode", self.parent.kwic_match_mode_var, ["literal", "regex", "complete match", "partial match", "forward match", "backward match"], "How the term must match."),
            ("Context kind", "context", self.parent.context_mode_var, ["Characters", "Tokens", "Sentence", "Paragraph", "Selected unit"], "How much text is shown around a hit."),
            ("Unit", "unit", self.parent.analysis_unit_var, ANALYSIS_UNIT_TYPES, "The piece of text searched as one item."),
            ("Sort", "sort", self.parent.kwic_sort_var, ["document order", "title", "author", "keyword", "L1", "L2", "L3", "L4", "L5", "R1", "R2", "R3", "R4", "R5"], "The order of the hits."),
        ]
        self.vars = {}
        for row, (label, key, parent_var, values, hint) in enumerate(fields):
            var = tk.StringVar(value=parent_var.get())
            self.vars[key] = var
            qtheme.field(
                grid, label,
                lambda row, var=var, values=values: ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=24),
                hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel",
            ).pack(fill=tk.X, pady=qtheme.SP_XS)

        self.exclude_var = tk.BooleanVar(value=self.parent.exclude_references_var.get())
        ttk.Checkbutton(grid, text="Exclude references", variable=self.exclude_var, style="Card.TCheckbutton").pack(
            anchor="w", pady=(qtheme.SP_SM, 0)
        )

        advanced = qtheme.section(outer, "Advanced: word types (POS)", hint="POS = part of speech. Only hits whose word is one of the checked types are shown.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        pos_frame = advanced.body
        selected = set(self.parent.kwic_pos_filter or POS_CATEGORIES)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )

    def apply(self):
        self.parent.kwic_target_var.set(self.vars["target"].get())
        self.parent.kwic_match_mode_var.set(self.vars["mode"].get())
        self.parent.context_mode_var.set(self.vars["context"].get())
        self.parent.analysis_unit_var.set(self.vars["unit"].get())
        self.parent.kwic_sort_var.set(self.vars["sort"].get())
        self.parent.exclude_references_var.set(self.exclude_var.get())
        self.parent.kwic_pos_filter = [pos for pos, var in self.pos_vars.items() if var.get()]
        self.destroy()


class TXTImportSettingsWindow(tk.Toplevel):
    TAGS = ["H1", "H2", "H3", "H4", "H5"]

    def __init__(self, parent, paths):
        super().__init__(parent)
        self.parent = parent
        self.paths = [Path(path) for path in paths]
        self.title("TXT corpus tags")
        self.body_vars = {}
        qtheme.dialog_size(self, 980, 780, 640, 420)
        self._build_ui()
        self.refresh_sample()
        qtheme.bind_keys(self, self.destroy, primary=self.apply)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Add TXT", style="Primary.TButton", command=self.apply).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(outer)
        top.pack(fill=tk.X)
        ttk.Label(top, text=f"{len(self.paths)} TXT file(s) selected", style="Heading.TLabel").pack(side=tk.LEFT)
        self.encoding_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.encoding_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_LG, 0))

        basic = qtheme.section(outer, "Tags", hint="A tag is a line that starts with the tag name in the file, e.g. H1 = a top-level heading.")
        basic.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        self.date_tag_var = tk.StringVar(value=DEFAULT_TXT_PARSE_SETTINGS["date_tag"])
        qtheme.field(
            basic.body, "Date tag",
            lambda row: ttk.Combobox(row, textvariable=self.date_tag_var, values=self.TAGS, state="readonly", width=8),
            hint="Line that holds the date.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        self.title_tag_var = tk.StringVar(value=DEFAULT_TXT_PARSE_SETTINGS["title_tag"])
        qtheme.field(
            basic.body, "Title tag",
            lambda row: ttk.Combobox(row, textvariable=self.title_tag_var, values=self.TAGS, state="readonly", width=8),
            hint="Line that holds the title.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        body_row = ttk.Frame(basic.body, style="CardBody.TFrame")
        body_row.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        ttk.Label(body_row, text="Body tags", style="CardMuted.TLabel", width=18, anchor="w").pack(side=tk.LEFT)
        defaults = set(DEFAULT_TXT_PARSE_SETTINGS["body_tags"])
        for tag in self.TAGS:
            var = tk.BooleanVar(value=tag in defaults)
            self.body_vars[tag] = var
            ttk.Checkbutton(body_row, text=tag, variable=var, command=self.refresh_sample, style="Card.TCheckbutton").pack(
                side=tk.LEFT, padx=(0, qtheme.SP_MD)
            )
        self.date_tag_var.trace_add("write", lambda *_args: self.refresh_sample())
        self.title_tag_var.trace_add("write", lambda *_args: self.refresh_sample())

        preview = qtheme.section(outer, "Preview", hint="The first documents as they will be parsed.")
        preview.pack(fill=tk.BOTH, expand=True, pady=(qtheme.SP_MD, 0))
        self.sample_tree = qtheme.table(preview.body, ("date", "title", "body"),
                                        headings={"date": "Date", "title": "Title", "body": "Body sample"},
                                        widths={"date": 100, "title": 240, "body": 380}, height=6,
                                        text_columns=("title", "body"))
        self.sample_tree.container.pack(fill=tk.BOTH, expand=True)

        advanced = qtheme.section(outer, "Advanced: text sample", hint="The beginning of the file as read, to check the encoding and the tags.")
        advanced.pack(fill=tk.BOTH, expand=True, pady=(qtheme.SP_MD, 0))
        raw_frame = advanced.body
        self.raw_text = tk.Text(raw_frame, height=6, wrap=tk.WORD, **qtheme.TEXT_OPTIONS)
        raw_scroll = ttk.Scrollbar(raw_frame, orient=tk.VERTICAL, command=self.raw_text.yview)
        self.raw_text.configure(yscrollcommand=raw_scroll.set)
        self.raw_text.grid(row=0, column=0, sticky="nsew")
        raw_scroll.grid(row=0, column=1, sticky="ns")
        raw_frame.rowconfigure(0, weight=1)
        raw_frame.columnconfigure(0, weight=1)

    def settings(self):
        return normalize_txt_parse_settings(
            {
                "date_tag": self.date_tag_var.get(),
                "title_tag": self.title_tag_var.get(),
                "body_tags": [tag for tag, var in self.body_vars.items() if var.get()],
            }
        )

    def refresh_sample(self):
        if not hasattr(self, "sample_tree"):
            return
        for item in self.sample_tree.get_children():
            self.sample_tree.delete(item)
        path = self.paths[0]
        try:
            samples = txt_corpus_samples(path, self.settings(), limit=8)
            raw_text_value, encoding_label = decode_text_file(path)
            raw = raw_text_value[:4000]
        except Exception as exc:
            samples = [{"date": "", "title": "Parse failed", "body": str(exc)}]
            raw = ""
            encoding_label = "unknown"
        self.encoding_var.set(f"Detected encoding: {encoding_label}")
        for sample in samples:
            self.sample_tree.insert("", tk.END, values=(sample["date"], sample["title"], sample["body"]))
        qtheme.restripe(self.sample_tree)
        self.raw_text.delete("1.0", tk.END)
        self.raw_text.insert("1.0", raw)

    def apply(self):
        settings = self.settings()
        if not settings["body_tags"]:
            messagebox.showwarning("No body tags", "Select at least one body tag.", parent=self)
            return
        self.parent.add_txt_paths_with_settings(self.paths, settings)
        self.destroy()


class TermFrequencySettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Term frequency settings")
        self.pos_vars = {}
        qtheme.dialog_size(self, 620, 740, 560, 420)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.show_frequency)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Show frequency", style="Primary.TButton", command=self.show_frequency).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Basic", hint="What to count and how to show it.")
        basic.pack(fill=tk.X)
        self.analysis_level_var = tk.StringVar(value=self.parent.analysis_level_var.get())
        self.top_terms_var = tk.IntVar(value=self.parent.top_terms_var.get())
        self.frequency_mode_var = tk.StringVar(value=self.parent.frequency_mode_var.get())
        qtheme.field(
            basic.body, "Analyze level",
            lambda row: ttk.Combobox(row, textvariable=self.analysis_level_var, values=["Corpus", "Selected document"], state="readonly", width=22),
            hint="Whole corpus, or the selected source.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        qtheme.field(
            basic.body, "Top terms",
            lambda row: ttk.Spinbox(row, from_=10, to=1000, increment=10, textvariable=self.top_terms_var, width=10),
            hint="How many terms are listed.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        qtheme.field(
            basic.body, "Frequency mode",
            lambda row: ttk.Combobox(row, textvariable=self.frequency_mode_var, values=["Term frequency", "Document/unit frequency", "By POS"], state="readonly", width=22),
            hint="Occurrences, or in how many units the term appears.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)

        self.content_words_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(basic.body, text="Content words only", variable=self.content_words_var,
                        command=self.select_content_from_toggle, style="Card.TCheckbutton").pack(anchor="w", pady=(qtheme.SP_SM, 0))
        types = qtheme.section(basic.body, "Word types from tokenizer", hint="Tick the word types (part of speech) to count.")
        types.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        selected = set(self.parent.termfreq_pos_filter or DEFAULT_TERM_FREQUENCY_POS)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(types.body, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )
        pos_buttons = ttk.Frame(types.body, style="CardBody.TFrame")
        pos_buttons.grid(row=len(POS_CATEGORIES) // 3 + 1, column=0, columnspan=3, sticky=tk.W, pady=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="Content words", command=self.select_content_pos).pack(side=tk.LEFT)
        ttk.Button(pos_buttons, text="All", command=self.select_all_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="None", command=self.clear_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))

        advanced = qtheme.section(outer, "Advanced", hint="Rarely needed: the unit and the raw extracted words.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        self.analysis_unit_var = tk.StringVar(value=self.parent.analysis_unit_var.get())
        qtheme.field(
            advanced.body, "Analysis unit",
            lambda row: ttk.Combobox(row, textvariable=self.analysis_unit_var, values=ANALYSIS_UNIT_TYPES, state="readonly", width=22),
            hint="The piece of text counted as one unit.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        self.all_words_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(advanced.body, text="All extracted words (including those not in the word types above)",
                        variable=self.all_words_var, style="Card.TCheckbutton").pack(anchor="w", pady=(qtheme.SP_SM, 0))

    def select_content_pos(self):
        selected = set(DEFAULT_TERM_FREQUENCY_POS)
        for pos, var in self.pos_vars.items():
            var.set(pos in selected)

    def select_all_pos(self):
        for var in self.pos_vars.values():
            var.set(True)

    def clear_pos(self):
        for var in self.pos_vars.values():
            var.set(False)

    def settings(self):
        return {
            "analysis_level": self.analysis_level_var.get(),
            "analysis_unit": self.analysis_unit_var.get(),
            "frequency_mode": self.frequency_mode_var.get(),
            "all_words": self.all_words_var.get(),
            "top_terms": int(self.top_terms_var.get()),
            "pos_filter": [pos for pos, var in self.pos_vars.items() if var.get()],
        }

    def select_content_from_toggle(self):
        if self.content_words_var.get():
            self.select_content_pos()

    def show_frequency(self):
        settings = self.settings()
        if not settings["pos_filter"]:
            messagebox.showwarning("No word types", "Select at least one tokenizer word type.", parent=self)
            return
        self.destroy()
        self.parent.build_term_frequency(settings)


class CooccurrenceSettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Co-occurrence network settings (QWIK)")
        self.pos_vars = {}
        qtheme.dialog_size(self, 860, 780, 720, 480)
        self.resizable(True, True)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.create_network)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Create network", style="Primary.TButton", command=self.create_network).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Basic", hint="Which words are linked, and how strong a link must be.")
        basic.pack(fill=tk.X)
        self.analysis_level_var = tk.StringVar(value=self.parent.analysis_level_var.get())
        self.metric_var = tk.StringVar(value=self.parent.cooc_metric_var.get())
        self.unit_var = tk.StringVar(value=self.parent.cooc_unit_var.get())
        self.numeric_vars = {}

        def combo(key_var, values, width=22):
            return lambda row: ttk.Combobox(row, textvariable=key_var, values=values, state="readonly", width=width)

        def spin(key, label, value, from_value, to_value, increment):
            var = tk.DoubleVar(value=value) if isinstance(value, float) else tk.IntVar(value=value)
            self.numeric_vars[key] = var
            return lambda row: ttk.Spinbox(row, from_=from_value, to=to_value, increment=increment, textvariable=var, width=10)

        basic_rows = [
            ("Analyze level", combo(self.analysis_level_var, ["Corpus", "Selected document"]), "Whole corpus, or the selected source."),
            ("Metric", combo(self.metric_var, COOCCURRENCE_METRICS), "How the link strength is calculated."),
            ("Co-occurrence unit", combo(self.unit_var, ["Sliding window"] + ANALYSIS_UNIT_TYPES), "Where two words count as close."),
            ("Top terms", spin("top_terms", "Top terms", self.parent.top_terms_var.get(), 10, 500, 10), "Number of words in the network."),
            ("Visible edges", spin("top_edges", "Visible edges", self.parent.top_edges_var.get(), 10, 2000, 10), "Strongest links to draw."),
            ("Min co-occurrences", spin("min_cooccurrences", "Min co-occurrences", self.parent.min_cooc_var.get(), 1, 100, 1), "A pair must occur together at least this often."),
            ("Min score", spin("min_score", "Min score", self.parent.min_jaccard_var.get(), -10.0, 10.0, 0.01), "Lowest link strength to draw."),
        ]
        for label, factory, hint in basic_rows:
            qtheme.field(basic.body, label, factory, hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(
                fill=tk.X, pady=qtheme.SP_XS
            )
        types = qtheme.section(basic.body, "Word types from tokenizer", hint="Tick the word types (part of speech) to link.")
        types.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        selected = set(self.parent.cooc_pos_filter or DEFAULT_COOCCURRENCE_POS)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(types.body, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )
        pos_buttons = ttk.Frame(types.body, style="CardBody.TFrame")
        pos_buttons.grid(row=len(POS_CATEGORIES) // 3 + 1, column=0, columnspan=3, sticky=tk.W, pady=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="Content words", command=self.select_content_pos).pack(side=tk.LEFT)
        ttk.Button(pos_buttons, text="All", command=self.select_all_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="None", command=self.clear_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))

        advanced = qtheme.section(outer, "Advanced", hint="Frequency limits, layout and display. Change only with a reason.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        rare_rows = [
            ("Min term frequency", spin("min_term_count", "", self.parent.min_term_count_var.get(), 1, 500, 1), "Words rarer than this are left out."),
            ("Max term frequency", spin("max_term_count", "", self.parent.max_term_count_var.get(), 0, 100000, 10), "0 = no limit."),
            ("Min unit frequency", spin("min_unit_count", "", self.parent.min_unit_count_var.get(), 1, 100000, 1), "Units in which a word must occur."),
            ("Max unit frequency", spin("max_unit_count", "", self.parent.max_unit_count_var.get(), 0, 100000, 10), "0 = no limit."),
            ("Ignore most frequent terms", spin("ignore_top_terms", "", self.parent.ignore_top_terms_var.get(), 0, 500, 1), "Skip this many of the most frequent words."),
            ("Max term coverage %", spin("max_term_percent", "", self.parent.max_term_percent_var.get(), 1.0, 100.0, 5.0), "Drop words found in more than this share of units."),
            ("Window size", spin("window_size", "", self.parent.cooc_window_var.get(), 20, 1000, 20), "Tokens per window (sliding window unit)."),
        ]
        for label, factory, hint in rare_rows:
            qtheme.field(advanced.body, label, factory, hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(
                fill=tk.X, pady=qtheme.SP_XS
            )
        network = qtheme.section(advanced.body, "Network display", hint="Colours and drawing options.")
        network.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        self.color_mode_var = tk.StringVar(value=self.parent.network_color_mode_var.get())
        qtheme.field(network.body, "Colour / grouping",
                     combo(self.color_mode_var, NETWORK_COLOR_MODES, width=28), hint="How nodes are coloured.",
                     hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(fill=tk.X, pady=qtheme.SP_XS)
        self.edge_width_var = tk.BooleanVar(value=self.parent.network_edge_width_var.get())
        self.edge_labels_var = tk.BooleanVar(value=self.parent.network_edge_labels_var.get())
        self.mst_highlight_var = tk.BooleanVar(value=self.parent.network_mst_highlight_var.get())
        self.mst_only_var = tk.BooleanVar(value=self.parent.network_mst_only_var.get())
        self.small_nodes_var = tk.BooleanVar(value=self.parent.network_small_nodes_var.get())
        checks = [
            ("Strong edges are thicker", self.edge_width_var), ("Show edge coefficients", self.edge_labels_var),
            ("Highlight Prim minimum spanning tree", self.mst_highlight_var), ("Draw MST only", self.mst_only_var),
            ("Use small circles for nodes", self.small_nodes_var),
        ]
        checks_frame = ttk.Frame(network.body, style="CardBody.TFrame")
        checks_frame.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        for index, (text, var) in enumerate(checks):
            ttk.Checkbutton(checks_frame, text=text, variable=var, style="Card.TCheckbutton").grid(
                row=index // 2, column=index % 2, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )

    def select_content_pos(self):
        selected = set(DEFAULT_COOCCURRENCE_POS)
        for pos, var in self.pos_vars.items():
            var.set(pos in selected)

    def select_all_pos(self):
        for var in self.pos_vars.values():
            var.set(True)

    def clear_pos(self):
        for var in self.pos_vars.values():
            var.set(False)

    def settings(self):
        pos_filter = [pos for pos, var in self.pos_vars.items() if var.get()]
        return {
            "analysis_level": self.analysis_level_var.get(),
            "metric": self.metric_var.get(),
            "unit": self.unit_var.get(),
            "top_terms": int(self.numeric_vars["top_terms"].get()),
            "top_edges": int(self.numeric_vars["top_edges"].get()),
            "min_score": float(self.numeric_vars["min_score"].get()),
            "min_cooccurrences": int(self.numeric_vars["min_cooccurrences"].get()),
            "min_term_count": int(self.numeric_vars["min_term_count"].get()),
            "max_term_count": int(self.numeric_vars["max_term_count"].get()),
            "min_unit_count": int(self.numeric_vars["min_unit_count"].get()),
            "max_unit_count": int(self.numeric_vars["max_unit_count"].get()),
            "ignore_top_terms": int(self.numeric_vars["ignore_top_terms"].get()),
            "max_term_percent": float(self.numeric_vars["max_term_percent"].get()),
            "window_size": int(self.numeric_vars["window_size"].get()),
            "pos_filter": pos_filter,
            "color_mode": self.color_mode_var.get(),
            "edge_width": bool(self.edge_width_var.get()),
            "edge_labels": bool(self.edge_labels_var.get()),
            "mst_highlight": bool(self.mst_highlight_var.get()),
            "mst_only": bool(self.mst_only_var.get()),
            "small_nodes": bool(self.small_nodes_var.get()),
        }

    def create_network(self):
        settings = self.settings()
        if not settings["pos_filter"]:
            messagebox.showwarning("No word types", "Select at least one tokenizer word type.", parent=self)
            return
        self.destroy()
        self.parent.build_cooccurrence_network(settings)
