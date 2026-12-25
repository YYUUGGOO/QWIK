"""KH Coder compatible network settings window."""

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme
from qwik import khmorph as qkhmorph
from qwik import khwords as qkhwords

from qwik.engine.codes import _rules_japanese
from qwik.engine.khunits import _kh_number, KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, kh_default_unit, KH_METHOD_CODES, KH_NETWORK_DEFAULTS, KH_NETWORK_UNIT_TYPES, kh_word_source
from qwik.engine.records import LOGGER
from qwik.ui.common import _discard_kh_window
from qwik.ui.settings_windows import CooccurrenceSettingsWindow


class KHNetworkSettingsWindow(tk.Toplevel):
    """KH Coder's 'Co-occurrence Network' settings, in two columns for a 13 inch screen."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Co-occurrence Network (KH Coder compatible)")
        qtheme.dialog_size(self, 1000, 760, 900, 560)
        self.settings = dict(KH_NETWORK_DEFAULTS)
        self.settings.update(getattr(parent, "kh_network_settings", {}) or {})
        self.check_queue = queue.Queue()
        self.pos_vars = {}
        # automatic minimum TF: each request has a generation and the settings it was made for
        self._tf_generation = 0
        self._tf_running = False
        self._tf_requested_key = None
        self._tf_user_generation = None   # generation during which the user last typed a minimum TF
        self._tf_quiet = False            # True while the program itself writes the minimum TF
        self._ok_waiting = False
        self._build_ui()
        self._fill_defaults()
        self._poll_after_id = self.after(100, self._poll_check)
        qtheme.bind_keys(self, self._discard, primary=self.ok)

    def _discard(self):
        """Close on the main thread and free the Tk variables now (see _discard_kh_window)."""
        _discard_kh_window(self, "_poll_after_id")

    # ------------------------------------------------------------- layout
    def _build_ui(self):
        footer = qtheme.button_bar(self, pad=(8, 4, 8, 8))
        ttk.Button(footer, text="QWIK's own network…", command=self.open_qwik_network).pack(side=tk.LEFT)
        self.ok_button = ttk.Button(footer, text="OK", style="Primary.TButton", command=self.ok)
        self.ok_button.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Cancel", command=self._discard).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        self.calc_var = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.calc_var).pack(side=tk.RIGHT, padx=(0, qtheme.SP_MD))

        scroll = qtheme.ScrollableFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True)
        body = ttk.Frame(scroll.inner, padding=8)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(body, text="Select the unit & words", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right = ttk.LabelFrame(body, text="Co-Occurrence Network Options", padding=8)
        right.grid(row=0, column=1, sticky="nsew")

        self.level_var = tk.StringVar(value="Corpus")
        ttk.Label(left, text="Analyze level").grid(row=0, column=0, sticky="w")
        level_frame = ttk.Frame(left)
        level_frame.grid(row=0, column=1, sticky="w")
        self.level_frame = level_frame
        ttk.Radiobutton(level_frame, text="Corpus", value="Corpus", variable=self.level_var).pack(side=tk.LEFT)
        ttk.Radiobutton(level_frame, text="Selected document", value="Selected document",
                        variable=self.level_var).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(left, text="Unit").grid(row=1, column=0, sticky="w", pady=4)
        self.unit_var = tk.StringVar()
        self.unit_box = ttk.Combobox(left, textvariable=self.unit_var, state="readonly",
                                     values=list(KH_NETWORK_UNIT_TYPES), width=14)
        self.unit_box.grid(row=1, column=1, sticky="w", pady=4)
        self.unit_box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_default_tf())

        self.entries = {}
        for row, (key, label) in enumerate(
            (("min_tf", "Min. TF"), ("max_tf", "Max. TF"), ("min_df", "Min. DF"), ("max_df", "Max. DF")), start=2
        ):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            ttk.Entry(left, textvariable=var, width=10).grid(row=row, column=1, sticky="w", pady=2)
            self.entries[key] = var
        self.entries["min_tf"].trace_add("write", self._on_min_tf_written)

        ttk.Label(left, text="Part of speech").grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 2))
        pos_frame = ttk.Frame(left)
        pos_frame.grid(row=7, column=0, columnspan=2, sticky="nsew")
        left.rowconfigure(7, weight=1)
        canvas = tk.Canvas(pos_frame, height=160, width=220, highlightthickness=0, borderwidth=0)
        scroll = ttk.Scrollbar(pos_frame, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        last_region = {}

        def fit_width(event):
            # The inner frame takes the canvas width; the scroll region changes only when its size does.
            canvas.itemconfigure(window_id, width=event.width)

        def update_region(_event=None):
            region = canvas.bbox("all")
            if region and region != last_region.get("value"):
                last_region["value"] = region
                canvas.configure(scrollregion=region)

        canvas.bind("<Configure>", fit_width)
        inner.bind("<Configure>", update_region)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.pos_inner = inner
        self.pos_canvas = canvas

        buttons = ttk.Frame(left)
        buttons.grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(buttons, text="All", command=lambda: self._set_pos(True)).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Default", command=lambda: self._set_pos_default()).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Clear", command=lambda: self._set_pos(False)).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Check", command=self.check_words).pack(side=tk.LEFT, padx=(12, 0))
        self.count_var = tk.StringVar(value="Number of selected words: -")
        ttk.Label(left, textvariable=self.count_var).grid(row=9, column=0, columnspan=2, sticky="w", pady=(4, 0))
        split = ttk.LabelFrame(left, text="Word splitting", padding=4)
        split.grid(row=11, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.split_var = tk.StringVar(value="qwik")
        self.morph_path = ""
        self.morph_sig = None
        ttk.Radiobutton(split, text="QWIK (MeCab)", value="qwik", variable=self.split_var,
                        command=self._split_changed).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(split, text="KH Coder project file", value="kh", variable=self.split_var,
                        command=self._split_changed).grid(row=0, column=1, sticky="w")
        self.morph_button = ttk.Button(split, text="Choose…", command=self.choose_morph_file)
        self.morph_button.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.morph_name_var = tk.StringVar(value="No file chosen")
        ttk.Label(split, textvariable=self.morph_name_var).grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Label(split, text="KH Coder: config/khcN/khcN_ch.txt", foreground="gray").grid(
            row=2, column=0, columnspan=2, sticky="w")
        self.split_note_var = tk.StringVar(value="")
        ttk.Label(split, textvariable=self.split_note_var, wraplength=380, justify=tk.LEFT).grid(
            row=3, column=0, columnspan=2, sticky="w")
        join_note = ttk.Label(
            left, wraplength=340, justify=tk.LEFT,
            text="Join rules act as KH Coder's forced words; the exclude list acts as its ignored words.",
        )
        join_note.grid(row=10, column=0, columnspan=2, sticky="w", pady=(4, 0))
        qtheme.follow_width(join_note, left, inset=2 * qtheme.SP_MD + 16)

        self._build_options(right)

    def _build_options(self, right):
        self.opt = {}
        edge_frame = ttk.Frame(right)
        edge_frame.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(edge_frame, text="Type of edges").grid(row=0, column=0, sticky="w")
        self.edge_type_var = tk.StringVar(value="words - words")
        for index, label in enumerate(("words - words", "words - variables", "headings")):
            ttk.Radiobutton(edge_frame, text=label, value=label, variable=self.edge_type_var,
                            command=self._update_option_state).grid(row=1 + index, column=0, sticky="w")
        ttk.Label(edge_frame, text="Variable").grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.variable_var = tk.StringVar(value="Heading1")
        self.variable_box = ttk.Combobox(edge_frame, textvariable=self.variable_var, state="readonly",
                                         values=["Heading1", "Heading2", "Heading3", "Heading4", "Heading5",
                                                 "Title", "Author", "Date"], width=12)
        self.variable_box.grid(row=4, column=1, sticky="w", pady=(4, 0))

        filter_frame = ttk.LabelFrame(right, text="Filter edges", padding=4)
        filter_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(filter_frame, text="coefficient").grid(row=0, column=0, sticky="w")
        self.method_var = tk.StringVar(value="Jaccard")
        ttk.Combobox(filter_frame, textvariable=self.method_var, state="readonly", width=10,
                     values=list(KH_METHOD_CODES)).grid(row=0, column=1, sticky="w")
        self.filter_var = tk.StringVar(value="Top")
        ttk.Radiobutton(filter_frame, text="Top", value="Top", variable=self.filter_var,
                        command=self._update_option_state).grid(row=1, column=0, sticky="w")
        self.edges_var = tk.StringVar(value="60")
        ttk.Entry(filter_frame, textvariable=self.edges_var, width=8).grid(row=1, column=1, sticky="w")
        ttk.Radiobutton(filter_frame, text="Coef. >=", value="Coef", variable=self.filter_var,
                        command=self._update_option_state).grid(row=2, column=0, sticky="w")
        self.threshold_var = tk.StringVar(value="0.2")
        ttk.Entry(filter_frame, textvariable=self.threshold_var, width=8).grid(row=2, column=1, sticky="w")

        self.checks = {}
        items = (
            ("standardize", "Standardize coef. (variables only; Top only)", True),
            ("darker_lines", "Darker lines for stronger edges", False),
            ("show_coef", "Show coef.", False),
            ("bubble", "Bubble plot", True),
            ("smaller_nodes", "Smaller Nodes (excludes bubble plot)", False),
            ("mst_highlight", "Highlight the minimum spanning tree", False),
            ("mst_only", "Draw the minimum spanning tree only", False),
            ("avoid_overlap", "Avoid overlapping of labels", True),
            ("transparent", "Transparent colours", True),
            ("grayscale", "Grayscale", False),
            ("bold", "Bold", False),
        )
        row = 2
        for key, label, default in items:
            var = tk.BooleanVar(value=default)
            check = ttk.Checkbutton(right, text=label, variable=var)
            check.grid(row=row, column=0, columnspan=3, sticky="w")
            self.checks[key] = (var, check)
            row += 1

        bubble_row = ttk.Frame(right)
        bubble_row.grid(row=row, column=0, columnspan=3, sticky="w")
        ttk.Label(bubble_row, text="size").pack(side=tk.LEFT, padx=(18, 4))
        self.bubble_var = tk.StringVar(value="100")
        ttk.Entry(bubble_row, textvariable=self.bubble_var, width=6).pack(side=tk.LEFT)
        ttk.Label(bubble_row, text="%").pack(side=tk.LEFT)
        row += 1

        corr_row = ttk.Frame(right)
        corr_row.grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.correlation_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(corr_row, text="Explore changes in co-occurrence: correlation with",
                        variable=self.correlation_on, command=self._update_option_state).pack(anchor="w")
        self.correlation_var = tk.StringVar(value="Position")
        self.correlation_box = ttk.Combobox(corr_row, textvariable=self.correlation_var, width=12, state="readonly",
                                            values=["Position", "Heading1", "Heading2", "Heading3", "Heading4", "Heading5"])
        self.correlation_box.pack(anchor="w", padx=(24, 0), pady=(2, 0))
        row += 1

        size_row = ttk.LabelFrame(right, text="Plot", padding=4)
        size_row.grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        self.font_var = tk.StringVar(value="100")
        self.plot_var = tk.StringVar(value="640")
        self.edge_line_var = tk.StringVar(value="100")
        self.node_line_var = tk.StringVar(value="100")
        for index, (label, var) in enumerate((("Font size %", self.font_var), ("Plot size", self.plot_var),
                                              ("Line width: edge %", self.edge_line_var),
                                              ("node %", self.node_line_var))):
            ttk.Label(size_row, text=label).grid(row=index // 2, column=(index % 2) * 2, sticky="w", padx=(0, 4))
            ttk.Entry(size_row, textvariable=var, width=7).grid(row=index // 2, column=(index % 2) * 2 + 1, sticky="w")
        self.color_box_values = list(KH_COMMUNITY_CODES) + list(KH_CENTRALITY_CODES) + ["None"]

    def _update_option_state(self):
        variables = self.edge_type_var.get() != "words - words"
        self.variable_box.configure(state="readonly" if variables else "disabled")
        standardize_var, standardize_check = self.checks["standardize"]
        top = self.filter_var.get() == "Top"
        standardize_check.configure(state="normal" if (variables and top) else "disabled")
        if not (variables and top):
            standardize_var.set(False)
        mst_only_var, mst_only_check = self.checks["mst_only"]
        mst_only_check.configure(state="disabled" if variables else "normal")
        if variables:
            mst_only_var.set(False)
        self.correlation_box.configure(state="readonly" if self.correlation_on.get() else "disabled")
        bubble_var, bubble_check = self.checks["bubble"]
        small_var, _small = self.checks["smaller_nodes"]
        if small_var.get():
            bubble_var.set(False)

    # ------------------------------------------------------------- defaults
    def _fill_defaults(self):
        pages = list(getattr(self.parent, "pages", []) or [])
        last = self.settings.get("unit")
        if not last or last not in KH_NETWORK_UNIT_TYPES:
            last = kh_default_unit(pages)
        self.unit_var.set(last)
        self.level_var.set(self.settings.get("analysis_level", "Corpus"))
        def text_of(value):
            return "" if value in (None, "") else str(value)

        self.entries["min_tf"].set(text_of(self.settings.get("min_tf", 2)))
        self.entries["max_tf"].set(text_of(self.settings.get("max_tf")))
        self.entries["min_df"].set(text_of(self.settings.get("min_df", 1)))
        self.entries["max_df"].set(text_of(self.settings.get("max_df")))
        self.edge_type_var.set(self.settings.get("edge_type", "words - words"))
        self.variable_var.set(self.settings.get("variable", "Heading1"))
        self.split_var.set(self.settings.get("split_source", "qwik"))
        self.morph_path = self.settings.get("morph_path", "") or ""
        self.morph_sig = self.settings.get("morph_signature")
        self.morph_name_var.set(Path(self.morph_path).name if self.morph_path else "No file chosen")
        self._split_changed(refresh=False)
        self.method_var.set(self.settings.get("method", "Jaccard"))
        self.filter_var.set("Coef" if self.settings.get("filter") == "Coef" else "Top")
        self.edges_var.set(str(self.settings.get("edges", 60)))
        self.threshold_var.set(text_of(self.settings.get("threshold", 0.2)))
        for key, (var, _check) in self.checks.items():
            var.set(bool(self.settings.get(key, KH_NETWORK_DEFAULTS.get(key, False))))
        self.bubble_var.set(text_of(self.settings.get("bubble_percent", 100)))
        self.font_var.set(text_of(self.settings.get("font_percent", 100)))
        self.plot_var.set(text_of(self.settings.get("plot_size", 640)))
        self.edge_line_var.set(text_of(self.settings.get("edge_line_percent", 100)))
        self.node_line_var.set(text_of(self.settings.get("node_line_percent", 100)))
        self.correlation_on.set(self.settings.get("correlation", "None") != "None")
        if self.settings.get("correlation", "None") != "None":
            self.correlation_var.set(self.settings["correlation"])
        self._build_pos_checks()
        chosen = self.settings.get("pos_names")
        if chosen is None:
            self._set_pos_default()
        else:
            self._set_pos(False)
            for name in chosen:
                if name in self.pos_vars:
                    self.pos_vars[name].set(True)
        self._update_option_state()
        self.refresh_default_tf()

    def _pos_list(self):
        return list(qkhwords.KH_POS_ORDER) if _rules_japanese() else list(qkhwords.KH_POS_ORDER_EN)

    def _build_pos_checks(self):
        for child in self.pos_inner.winfo_children():
            child.destroy()
        self.pos_vars = {}
        for name in self._pos_list():
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.pos_inner, text=name, variable=var).pack(anchor="w")
            self.pos_vars[name] = var
        # The list shows whole rows only: its height is a whole number of rows (at most eight).
        rows = self.pos_inner.winfo_children()
        if rows:
            row_height = max(child.winfo_reqheight() for child in rows)
            self.pos_canvas.configure(height=min(8, len(rows)) * row_height)

    def _set_pos(self, value):
        for var in self.pos_vars.values():
            var.set(value)

    def _set_pos_default(self):
        order = qkhwords.KH_POS_ORDER if _rules_japanese() else qkhwords.KH_POS_ORDER_EN
        names = set(qkhwords.default_pos_names(order))
        for name, var in self.pos_vars.items():
            var.set(name in names)

    def selected_pos(self):
        return [name for name in self._pos_list() if self.pos_vars.get(name) and self.pos_vars[name].get()]

    # ------------------------------------------------------------- checks
    def _start_background(self, job, done):
        def run():
            try:
                done(("ok", job()))
            except Exception as exc:  # reported to the user, never swallowed
                LOGGER.exception("KH network check failed")
                done(("error", str(exc)))

        threading.Thread(target=run, daemon=True, name="kh-network-check").start()

    def _on_min_tf_written(self, *_args):
        if not self._tf_quiet:
            self._tf_user_generation = self._tf_generation

    def _tf_key(self):
        """The settings the automatic minimum TF depends on (read on the main thread)."""
        return (self.level_var.get(), self.unit_var.get(), self.edge_type_var.get(),
                self.variable_var.get(), tuple(self.selected_pos()), self.split_var.get(), self.morph_path)

    def _split_changed(self, refresh=True):
        kh = self.split_var.get() == "kh"
        for child in self.level_frame.winfo_children():
            child.configure(state="disabled" if kh else "normal")
        self.morph_button.configure(state="normal" if kh else "disabled")
        self.split_note_var.set("KH Coder word splitting: the exclude list applies; join rules do not."
                                if kh else "")
        if refresh:
            self.refresh_default_tf()

    def choose_morph_file(self):
        path = filedialog.askopenfilename(
            parent=self, title="KH Coder word-splitting file",
            filetypes=[("KH Coder word splitting", "*_ch.txt"), ("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        self.morph_path = path
        self.morph_sig = qkhmorph.file_signature(path)
        self.morph_name_var.set(Path(path).name)
        self.split_var.set("kh")
        self._split_changed()

    def _poll_check(self):
        try:
            while True:
                kind, payload = self.check_queue.get_nowait()
                if kind == "default_tf":
                    generation, key, result = payload
                    if generation != self._tf_generation:
                        continue  # superseded by a later request
                    self._tf_running = False
                    if result[0] == "error":
                        if self._ok_waiting:
                            self._ok_waiting = False
                            self.ok_button.state(["!disabled"])
                        self.calc_var.set("")
                        messagebox.showerror("Word splitting", result[1], parent=self)
                        continue
                    if key != self._tf_key():
                        self.refresh_default_tf()  # settings changed while it ran: ask again
                        continue
                    if result[0] == "ok" and self._tf_user_generation != generation:
                        self._tf_quiet = True
                        try:
                            self.entries["min_tf"].set(str(result[1]))
                        finally:
                            self._tf_quiet = False
                    if self._ok_waiting:
                        self._ok_waiting = False
                        self.ok_button.state(["!disabled"])
                        self.calc_var.set("")
                        self.ok()
                        if not self.winfo_exists():
                            return
                elif kind == "count":
                    if payload[0] == "ok":
                        self.count_var.set(f"Number of selected words: {payload[1]}")
                    else:
                        self.count_var.set("Number of selected words: -")
                        messagebox.showerror("Check failed", payload[1], parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self._poll_after_id = self.after(100, self._poll_check)

    def refresh_default_tf(self):
        order = qkhwords.KH_POS_ORDER if _rules_japanese() else qkhwords.KH_POS_ORDER_EN
        if self.split_var.get() == "kh" and not self.morph_path:
            self._tf_running = False
            return  # nothing to count until a file is chosen
        snap = self._snapshot()
        pos_names = snap["pos_names"] or qkhwords.default_pos_names(order)
        self._tf_generation += 1
        generation = self._tf_generation
        key = self._tf_key()
        self._tf_requested_key = key
        self._tf_running = True

        def job():
            table, _units = self._word_table_for(snap, pos_names)
            return qkhwords.default_min_tf(table.tf.tolist(), japanese=_rules_japanese())

        self._start_background(job, lambda result: self.check_queue.put(("default_tf", (generation, key, result))))

    def _snapshot(self):
        """Tk values read on the main thread, for the worker to use."""
        level = self.level_var.get()
        return {
            "split_source": self.split_var.get(),
            "morph_path": self.morph_path,
            "morph_sig": self.morph_sig,
            "exclude_words": self.parent.exclude_words,
            "pages": list(self.parent.analysis_pages_for_level(level)) if self.split_var.get() != "kh" else [],
            "unit": self.unit_var.get(),
            "variable_mode": self.edge_type_var.get() != "words - words",
            "variable": self.variable_var.get(),
            "pos_names": self.selected_pos(),
        }

    def _word_table_for(self, snap, pos_names, limits=None):
        """(word table, units) for a snapshot of the dialog and a POS list; ``limits`` are the parsed TF/DF values."""
        units, corpus = kh_word_source(
            snap["split_source"] == "kh", snap["unit"], snap["exclude_words"],
            pages=snap["pages"], join_rules=self.parent.join_rules, apply_unknown=self.parent.kh_apply_unknown,
            path=snap["morph_path"], signature=snap["morph_sig"],
        )
        # TF is the whole text's count, taken before the units without the variable are dropped
        if snap["variable_mode"]:
            units = qkhwords.drop_missing_units(units, snap["variable"])
        if limits is None:
            limits = {"min_tf": 1, "max_tf": None, "min_df": 1, "max_df": None}
        table = qkhwords.build_word_table(units, pos_names, limits["min_tf"], limits["max_tf"],
                                          limits["min_df"], limits["max_df"], corpus_tf=corpus)
        return table, units

    def check_words(self):
        try:
            parsed = qkhwords.kh_network_settings({
                "min_tf": self.entries["min_tf"].get(),
                "max_tf": self.entries["max_tf"].get(),
                "min_df": self.entries["min_df"].get(),
                "max_df": self.entries["max_df"].get(),
            })
        except qkhwords.NetworkSettingsError as exc:
            messagebox.showerror("Check", str(exc), parent=self)
            return
        snap = self._snapshot()
        pos_names = snap["pos_names"]
        self.count_var.set("Number of selected words: counting...")

        def job():
            table, _units = self._word_table_for(snap, pos_names, parsed)
            return len(table.names)

        self._start_background(job, lambda result: self.check_queue.put(("count", result)))

    # ------------------------------------------------------------- OK
    def open_qwik_network(self):
        self._discard()
        CooccurrenceSettingsWindow(self.parent)

    def ok(self):
        kh = self.split_var.get() == "kh"
        if kh:
            if not self.morph_path:
                messagebox.showwarning("Word splitting", "Choose the KH Coder word-splitting file "
                                       "(config/khcN/khcN_ch.txt) first.", parent=self)
                return
            if qkhmorph.file_signature(self.morph_path) is None:
                messagebox.showerror("Word splitting", "The KH Coder word-splitting file cannot be read: "
                                     f"{Path(self.morph_path).name}", parent=self)
                return
            if qkhmorph.file_signature(self.morph_path) != self.morph_sig:
                messagebox.showwarning("Word splitting", "The file has changed since it was chosen. "
                                       "Choose it again.", parent=self)
                return
        elif not self.parent.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.", parent=self)
            return
        if self._tf_user_generation != self._tf_generation:
            # the user has not typed a minimum TF since the last request: use the automatic value
            if self._tf_key() != self._tf_requested_key:
                self.refresh_default_tf()
            if self._tf_running:
                self._ok_waiting = True
                self.ok_button.state(["disabled"])
                self.calc_var.set("Calculating the minimum TF…")
                return
        try:
            raw = {
                "min_tf": self.entries["min_tf"].get(),
                "max_tf": self.entries["max_tf"].get(),
                "min_df": self.entries["min_df"].get(),
                "max_df": self.entries["max_df"].get(),
                "edges": self.edges_var.get(),
                "threshold": self.threshold_var.get() if self.filter_var.get() == "Coef" else "",
                "size_percent": 100,
                "font_percent": self.font_var.get(),
                "line_percent": self.edge_line_var.get(),
                "plot_size": self.plot_var.get(),
            }
            if self.filter_var.get() == "Top":
                raw["threshold"] = ""
            parsed = qkhwords.kh_network_settings(raw)
            pos_names = self.selected_pos()
            if not pos_names:
                raise qkhwords.NetworkSettingsError("Select at least one part of speech.")
            if self.filter_var.get() == "Coef" and parsed["threshold"] is None:
                raise qkhwords.NetworkSettingsError("Coef. >=: enter a number between 0 and 1.")
            bubble = _kh_number(self.bubble_var.get(), "Bubble size %", minimum=1)
        except qkhwords.NetworkSettingsError as exc:
            messagebox.showerror("Co-occurrence network", str(exc), parent=self)
            return
        settings = {
            "analysis_level": self.level_var.get(),
            "unit": self.unit_var.get(),
            "split_source": "kh" if kh else "qwik",
            "morph_path": self.morph_path if kh else "",
            "morph_signature": self.morph_sig if kh else None,
            "min_tf": parsed["min_tf"],
            "max_tf": parsed["max_tf"],
            "min_df": parsed["min_df"],
            "max_df": parsed["max_df"],
            "pos_names": pos_names,
            "edge_type": self.edge_type_var.get(),
            "variable": self.variable_var.get(),
            "method": self.method_var.get(),
            "filter": self.filter_var.get(),
            "edges": parsed["edges"],
            "threshold": parsed["threshold"],
            "standardize": bool(self.checks["standardize"][0].get()),
            "darker_lines": bool(self.checks["darker_lines"][0].get()),
            "show_coef": bool(self.checks["show_coef"][0].get()),
            "bubble": bool(self.checks["bubble"][0].get()),
            "bubble_percent": bubble,
            "smaller_nodes": bool(self.checks["smaller_nodes"][0].get()),
            "mst_highlight": bool(self.checks["mst_highlight"][0].get()),
            "mst_only": bool(self.checks["mst_only"][0].get()),
            "correlation": self.correlation_var.get() if self.correlation_on.get() else "None",
            "avoid_overlap": bool(self.checks["avoid_overlap"][0].get()),
            "transparent": bool(self.checks["transparent"][0].get()),
            "grayscale": bool(self.checks["grayscale"][0].get()),
            "font_percent": parsed["font_percent"],
            "bold": bool(self.checks["bold"][0].get()),
            "plot_size": parsed["plot_size"],
            "edge_line_percent": parsed["line_percent"],
            "node_line_percent": _kh_number(self.node_line_var.get(), "Node line width %", minimum=1),
            "color_mode": self.settings.get("color_mode", KH_NETWORK_DEFAULTS["color_mode"]),
        }
        self.parent.kh_network_settings = dict(settings)
        self._discard()
        self.parent.start_kh_network(settings)
