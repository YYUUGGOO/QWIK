"""Result windows: frequency, collocates, keyword comparison and code frequency."""

import csv
import tkinter as tk
from collections import Counter, defaultdict
from tkinter import filedialog, messagebox, ttk
from qwik import coding as qcoding
from qwik import theme as qtheme


class FrequencyWindow(tk.Toplevel):
    def __init__(self, parent, title, rows):
        super().__init__(parent)
        self.title(f"Term frequency - {title}")
        self.rows = rows
        qtheme.dialog_size(self, 520, 760, 420, 360)
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Label(self, text=title, style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")

        tree = qtheme.table(
            self, ("rank", "term", "frequency", "df"),
            headings={"rank": "#", "term": "Term", "frequency": "Frequency", "df": "DF (cases)"},
            widths={"rank": 50, "term": 300, "frequency": 120, "df": 90},
        )
        self.tree = tree
        tree.column("rank", anchor=tk.CENTER)
        tree.column("frequency", anchor=tk.E)
        tree.column("df", anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, row in enumerate(self.rows, start=1):
            term, frequency = row[0], row[1]
            df = row[2] if len(row) > 2 else ""
            tree.insert("", tk.END, values=(rank, term, frequency, df))
        qtheme.restripe(tree)

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(
            title="Save term frequency CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["rank", "term", "frequency", "df_cases"])
            for rank, row in enumerate(self.rows, start=1):
                writer.writerow([rank, row[0], row[1], row[2] if len(row) > 2 else ""])


class CollocateWindow(tk.Toplevel):
    def __init__(self, parent, term, target_count, rows):
        super().__init__(parent)
        self.title(f"Collocates - {term}")
        self.rows = rows
        qtheme.dialog_size(self, 620, 760, 420, 360)
        self._build_ui(term, target_count)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, term, target_count):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Label(self, text=f"{term}: {target_count} hits", style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")
        tree = qtheme.table(self, ("rank", "term", "frequency"),
                            headings={"rank": "#", "term": "Collocate", "frequency": "Frequency"},
                            widths={"rank": 50, "term": 360, "frequency": 120})
        tree.column("rank", anchor=tk.CENTER)
        tree.column("frequency", anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, (term, frequency) in enumerate(self.rows, start=1):
            tree.insert("", tk.END, values=(rank, term, frequency))
        qtheme.restripe(tree)


class KeywordComparisonWindow(tk.Toplevel):
    def __init__(self, parent, title, rows):
        super().__init__(parent)
        self.title(f"Subcorpus keywords - {title}")
        self.rows = rows
        qtheme.dialog_size(self, 780, 760, 560, 360)
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Label(self, text=title, style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")
        ttk.Label(self, text="Log likelihood: how strongly a word stands out in this scope against the rest (higher = more distinctive). Ratio: its relative frequency in the scope divided by that in the rest.",
                  style="Hint.TLabel", wraplength=720, padding=(qtheme.SP_MD, 0)).pack(anchor="w")
        columns = ("rank", "term", "focus", "reference", "ll", "ratio")
        tree = qtheme.table(
            self, columns,
            headings={"rank": "#", "term": "Keyword", "focus": "Focus", "reference": "Reference",
                      "ll": "Log likelihood", "ratio": "Ratio"},
            widths={"rank": 50, "term": 260, "focus": 90, "reference": 90, "ll": 120, "ratio": 90},
        )
        tree.column("rank", anchor=tk.CENTER)
        for column in ("focus", "reference", "ll", "ratio"):
            tree.column(column, anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, (term, focus, reference, score, ratio) in enumerate(self.rows, start=1):
            tree.insert("", tk.END, values=(rank, term, focus, reference, f"{score:.3f}", f"{ratio:.3f}"))
        qtheme.restripe(tree)


class CodeFrequencyWindow(tk.Toplevel):
    def __init__(self, parent, title, table, code_names, codebook_format=None):
        super().__init__(parent)
        self.title(f"Code frequency - {title}")
        qtheme.dialog_size(self, 900, 760, 640, 420)
        self.table = table
        self.code_names = list(code_names)
        self.codebook_format = codebook_format or qcoding.LIST_FORMAT
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    @property
    def is_list(self):
        return self.codebook_format == qcoding.LIST_FORMAT

    def _percent(self, count):
        return f"{self.table.percent(count):.2f}%"

    def _percent_number(self, count):
        return f"{self.table.percent(count):.2f}"

    def _sorted_codes(self):
        """Codes in codebook order (the order of the codebook file or project)."""
        return list(self.code_names)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export per document CSV…", command=self.export_per_document_csv).pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Export totals CSV…", command=self.export_totals_csv).pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        toolbar = ttk.Frame(self, padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=title, style="Heading.TLabel").pack(side=tk.LEFT)
        ttk.Label(toolbar, text=f"N = {self.table.total_units}", style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        note = getattr(self.table, "note", "")
        if note:
            ttk.Label(toolbar, text=note, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=qtheme.SP_MD)

        totals_frame = ttk.Frame(notebook)
        docs_frame = ttk.Frame(notebook)
        notebook.add(totals_frame, text="Units by code")
        notebook.add(docs_frame, text="Per document")

        columns = ("code", "units", "percent", "hits") if self.is_list else ("code", "units", "percent")
        headings = {"code": "Code", "units": "Units", "percent": "Percent", "hits": "Hits"}
        widths = {"code": 380, "units": 110, "percent": 110, "hits": 110}
        self.total_tree = qtheme.table(totals_frame, columns, headings=headings, widths=widths, height=12)
        for column in columns:
            self.total_tree.column(column, anchor=tk.W if column == "code" else tk.E)
        self.total_tree.container.pack(fill=tk.BOTH, expand=True)
        for code in self._sorted_codes():
            values = [code, self.table.unit_counts[code], self._percent(self.table.unit_counts[code])]
            if self.is_list:
                values.append(self.table.hit_counts[code])
            self.total_tree.insert("", tk.END, values=values)
        no_code_values = ["#no code", self.table.no_code_units, self._percent(self.table.no_code_units)]
        if self.is_list:
            no_code_values.append("")
        self.total_tree.insert("", tk.END, values=no_code_values)
        total_values = ["N of units", self.table.total_units, self._percent(self.table.total_units)]
        if self.is_list:
            total_values.append("")
        self.total_tree.insert("", tk.END, values=total_values)
        qtheme.restripe(self.total_tree)

        doc_columns = ["document"] + self.code_names
        doc_headings = {"document": "Document"}
        doc_headings.update({code: code for code in self.code_names})
        doc_widths = {"document": 280}
        doc_widths.update({code: 110 for code in self.code_names})
        self.doc_tree = qtheme.table(docs_frame, doc_columns, headings=doc_headings, widths=doc_widths, height=12)
        self.doc_tree.column("document", anchor=tk.W)
        for code in self.code_names:
            self.doc_tree.column(code, anchor=tk.E)
        self.doc_tree.container.pack(fill=tk.BOTH, expand=True)

        for document in sorted(self.table.document_units):
            counts = self._document_counts(document)
            self.doc_tree.insert("", tk.END, values=[document] + [counts[code] for code in self.code_names])
        qtheme.restripe(self.doc_tree)

    def _document_counts(self, document):
        source = self.table.document_hits if self.is_list else self.table.document_units
        return source.get(document, Counter())

    def export_totals_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save code totals CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            header = ["code", "units", "percent"] + (["total_hits"] if self.is_list else [])
            writer.writerow(header)
            for code in self._sorted_codes():
                row = [code, self.table.unit_counts[code], self._percent_number(self.table.unit_counts[code])]
                if self.is_list:
                    row.append(self.table.hit_counts[code])
                writer.writerow(row)
            row = ["#no code", self.table.no_code_units, self._percent_number(self.table.no_code_units)]
            writer.writerow(row + ([""] if self.is_list else []))
            row = ["N of units", self.table.total_units, self._percent_number(self.table.total_units)]
            writer.writerow(row + ([""] if self.is_list else []))

    def export_per_document_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save per-document code CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["document"] + self.code_names)
            for document in sorted(self.table.document_units):
                counts = self._document_counts(document)
                writer.writerow([document] + [counts[code] for code in self.code_names])
