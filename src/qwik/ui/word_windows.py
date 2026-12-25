"""Compound candidate, vocabulary search and vocabulary statistics windows."""

import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme

from qwik.engine.concordance import compound_candidates
from qwik.engine.frequency import search_vocabulary, vocabulary_statistics
from qwik.engine.records import DEFAULT_TERM_FREQUENCY_POS
from qwik.engine.tokens import POS_CATEGORIES


class VocabularySearchWindow(tk.Toplevel):
    TARGETS = {
        "Lemma/baseform": "lemma",
        "Surface form": "surface",
        "POS": "pos",
        "Conjugation type": "conj_type",
        "Conjugation form": "conj_form",
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Search words")
        qtheme.dialog_size(self, 1050, 760, 880, 420)
        self.rows = []
        self.pos_vars = {}
        self._build_ui()
        self.refresh()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Stats…", command=self.show_stats).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Search").pack(side=tk.LEFT)
        self.query_var = tk.StringVar()
        entry = ttk.Entry(toolbar, textvariable=self.query_var, width=28)
        entry.pack(side=tk.LEFT, padx=(6, 8))
        entry.bind("<Return>", lambda _event: self.refresh())

        self.mode_var = tk.StringVar(value="Partial match")
        ttk.Combobox(
            toolbar,
            textvariable=self.mode_var,
            values=["Complete match", "Partial match", "Forward match", "Backward match", "Regex"],
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.target_var = tk.StringVar(value="Lemma/baseform")
        ttk.Combobox(
            toolbar,
            textvariable=self.target_var,
            values=list(self.TARGETS),
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="Search", command=self.refresh, style="Primary.TButton").pack(side=tk.LEFT)

        pos_frame = ttk.LabelFrame(self, text="POS filter", padding=6)
        pos_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in DEFAULT_TERM_FREQUENCY_POS)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var).grid(row=index // 7, column=index % 7, sticky=tk.W)

        columns = ("lemma", "surfaces", "pos", "raw_pos", "tf", "df", "conj_type", "conj_form")
        self.tree = ttk.Treeview(self, columns=columns, show="headings")
        headings = {
            "lemma": "Lemma",
            "surfaces": "Surface forms",
            "pos": "KH POS",
            "raw_pos": "Raw POS",
            "tf": "TF",
            "df": "DF (cases)",
            "conj_type": "Conj. type",
            "conj_form": "Conj. form",
        }
        widths = {"lemma": 180, "surfaces": 220, "pos": 100, "raw_pos": 180, "tf": 70, "df": 70, "conj_type": 120, "conj_form": 120}
        for column, text in headings.items():
            self.tree.heading(column, text=text)
            self.tree.column(column, width=widths[column], anchor=tk.E if column in {"tf", "df"} else tk.W)
        y_scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)
        qtheme.fit_column_minimums(self.tree)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        self.tree.bind("<Double-1>", lambda _event: self.open_kwic_for_selection("lemma"))

        self.menu = tk.Menu(self, tearoff=False)
        self.menu.add_command(label="Open lemma KWIC", command=lambda: self.open_kwic_for_selection("lemma"))
        self.menu.add_command(label="Open surface KWIC", command=lambda: self.open_kwic_for_selection("surface"))
        self.menu.add_command(label="Copy word", command=self.copy_selection)
        self.menu.add_separator()
        self.menu.add_command(label="Add to codebook", command=self.add_to_codebook)
        self.menu.add_command(label="Add to exclude list", command=self.add_to_exclude)
        self.menu.add_command(label="Add join candidate", command=self.add_join_candidate)
        self.tree.bind("<Button-2>", self.show_menu)
        self.tree.bind("<Button-3>", self.show_menu)

    def selected_pos(self):
        return [pos for pos, var in self.pos_vars.items() if var.get()]

    def refresh(self):
        try:
            scoped = self.parent.analysis_pages() or self.parent.pages
            self.rows = search_vocabulary(
                scoped,
                self.query_var.get().strip(),
                self.mode_var.get(),
                self.TARGETS[self.target_var.get()],
                self.selected_pos(),
            )
        except RuntimeError as exc:
            messagebox.showerror("Vocabulary search failed", str(exc), parent=self)
            return
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(self.rows):
            self.tree.insert(
                "",
                tk.END,
                iid=str(index),
                values=(
                    row.lemma,
                    ", ".join(row.surfaces[:8]),
                    row.pos_kh,
                    ", ".join(row.pos_raw[:4]),
                    row.tf,
                    row.df,
                    ", ".join(row.conj_types[:4]),
                    ", ".join(row.conj_forms[:4]),
                ),
            )
        self.parent.status_var.set(f"Vocabulary search returned {len(self.rows)} rows.")

    def selected_entry(self):
        selection = self.tree.selection()
        if not selection:
            return None
        return self.rows[int(selection[0])]

    def selected_word(self, target="lemma"):
        entry = self.selected_entry()
        if entry is None:
            return ""
        return entry.surfaces[0] if target == "surface" and entry.surfaces else entry.lemma

    def open_kwic_for_selection(self, target):
        word = self.selected_word(target)
        if not word:
            return
        self.parent.term_var.set(word)
        self.parent.kwic_target_var.set("surface" if target == "surface" else "lemma")
        self.parent.context_mode_var.set("Tokens")
        self.parent.run_search()

    def copy_selection(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.copy_to_clipboard(word)

    def add_to_codebook(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.add_vocabulary_word_to_codebook(word)

    def add_to_exclude(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.add_vocabulary_word_to_exclude_list(word)

    def add_join_candidate(self):
        word = self.selected_word("surface")
        if word:
            self.parent.add_vocabulary_join_candidate(word)

    def show_menu(self, event):
        item_id = self.tree.identify_row(event.y)
        if item_id:
            self.tree.selection_set(item_id)
            self.menu.tk_popup(event.x_root, event.y_root)

    def show_stats(self):
        scoped = self.parent.analysis_pages() or self.parent.pages
        VocabularyStatsWindow(self, vocabulary_statistics(scoped, self.selected_pos()))

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save vocabulary CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["lemma", "surface_forms", "kh_pos", "raw_pos", "tf", "df", "conj_types", "conj_forms"])
            for row in self.rows:
                writer.writerow(
                    [
                        row.lemma,
                        "; ".join(row.surfaces),
                        row.pos_kh,
                        "; ".join(row.pos_raw),
                        row.tf,
                        row.df,
                        "; ".join(row.conj_types),
                        "; ".join(row.conj_forms),
                    ]
                )


class VocabularyStatsWindow(tk.Toplevel):
    def __init__(self, parent, stats):
        super().__init__(parent)
        self.title("Vocabulary statistics")
        qtheme.dialog_size(self, 900, 760, 700, 420)
        self.stats = stats
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        top = ttk.Frame(self, padding=10)
        top.pack(fill=tk.X)
        metrics = [
            ("Total tokens", self.stats["total_tokens"]),
            ("Total types", self.stats["total_types"]),
            ("Analyzed tokens", self.stats["analyzed_tokens"]),
            ("Analyzed types", self.stats["analyzed_types"]),
        ]
        for label, value in metrics:
            ttk.Label(top, text=f"{label}: {value}").pack(side=tk.LEFT, padx=(0, 18))
        canvas = tk.Canvas(self, background="white")
        canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        canvas.after(100, lambda: self.draw(canvas))

    def draw(self, canvas):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 380)
        data = self.stats["tf_df"]
        if not data:
            canvas.create_text(20, 20, anchor=tk.NW, text="No vocabulary data.")
            return
        max_tf = max(tf for _term, _pos, tf, _df in data) or 1
        max_df = max(df for _term, _pos, _tf, df in data) or 1
        canvas.create_text(20, 20, anchor=tk.NW, text="TF-DF scatter")
        canvas.create_line(60, height - 50, width - 30, height - 50, fill="#444")
        canvas.create_line(60, 50, 60, height - 50, fill="#444")
        for _term, _pos, tf, df in data[:2500]:
            x = 60 + (df / max_df) * (width - 100)
            y = height - 50 - (tf / max_tf) * (height - 110)
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#4e79a7", outline="")


class CompoundCandidateWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Compound candidates")
        qtheme.dialog_size(self, 980, 760, 760, 420)
        self.candidates = []
        self.item_indexes = {}
        self.pos_vars = {}
        self._build_ui()
        self.refresh_candidates()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Add all visible", command=self.add_all).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Add selected to join words", command=self.add_selected, style="Primary.TButton").pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        controls = ttk.Frame(self, padding=8)
        controls.pack(fill=tk.X)

        ttk.Label(controls, text="Min count").pack(side=tk.LEFT)
        self.min_count_var = tk.IntVar(value=2)
        ttk.Spinbox(controls, from_=1, to=100, increment=1, textvariable=self.min_count_var, width=5).pack(
            side=tk.LEFT,
            padx=(6, 12),
        )

        ttk.Label(controls, text="Limit").pack(side=tk.LEFT)
        self.limit_var = tk.IntVar(value=200)
        ttk.Spinbox(controls, from_=20, to=2000, increment=20, textvariable=self.limit_var, width=6).pack(
            side=tk.LEFT,
            padx=(6, 12),
        )

        ttk.Button(controls, text="Refresh", command=self.refresh_candidates).pack(side=tk.LEFT)

        pos_frame = ttk.LabelFrame(self, text="Word types", padding=8)
        pos_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        selected = {"Noun", "Proper noun", "Verb", "Adjective"}
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var).grid(
                row=index // 5,
                column=index % 5,
                sticky=tk.W,
                padx=(0, 14),
                pady=2,
            )

        columns = ("joined", "parts", "count", "score", "left_count", "right_count")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("joined", text="Compound")
        self.tree.heading("parts", text="Join rule parts")
        self.tree.heading("count", text="Pair count")
        self.tree.heading("score", text="Association")
        self.tree.heading("left_count", text="Left freq")
        self.tree.heading("right_count", text="Right freq")
        self.tree.column("joined", width=220, anchor=tk.W)
        self.tree.column("parts", width=260, anchor=tk.W)
        self.tree.column("count", width=90, anchor=tk.E)
        self.tree.column("score", width=100, anchor=tk.E)
        self.tree.column("left_count", width=90, anchor=tk.E)
        self.tree.column("right_count", width=90, anchor=tk.E)

        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        qtheme.fit_column_minimums(self.tree)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))

    def selected_pos(self):
        return [pos for pos, var in self.pos_vars.items() if var.get()]

    def refresh_candidates(self):
        pos_filter = self.selected_pos()
        if not pos_filter:
            messagebox.showwarning("No word types", "Select at least one word type.", parent=self)
            return
        try:
            self.candidates = compound_candidates(
                self.parent.pages,
                limit=max(1, int(self.limit_var.get())),
                min_count=max(1, int(self.min_count_var.get())),
                pos_filter=pos_filter,
                excluded_words=self.parent.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return

        self.item_indexes = {}
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, candidate in enumerate(self.candidates):
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(
                    candidate.joined,
                    " ".join(candidate.parts),
                    candidate.count,
                    f"{candidate.score:.3f}",
                    candidate.left_count,
                    candidate.right_count,
                ),
            )
            self.item_indexes[item_id] = index

    def selected_candidates(self):
        selected = []
        for item in self.tree.selection():
            index = self.item_indexes.get(item)
            if index is not None:
                selected.append(self.candidates[index])
        return selected

    def add_selected(self):
        candidates = self.selected_candidates()
        if not candidates:
            messagebox.showwarning("No candidates selected", "Select one or more candidate rows.", parent=self)
            return
        self.parent.add_join_rules(candidates)

    def add_all(self):
        if not self.candidates:
            messagebox.showwarning("No candidates", "Refresh candidates first.", parent=self)
            return
        self.parent.add_join_rules(self.candidates)
