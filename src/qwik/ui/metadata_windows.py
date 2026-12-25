"""Metadata and Crossref windows."""

import csv
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme


class MetadataWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Metadata management")
        qtheme.dialog_size(self, 900, 760, 700, 420)
        self.rows = []
        self.selected_key = None
        self._build_ui()
        self.refresh()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        table_frame = ttk.Frame(main)
        main.add(table_frame, weight=3)

        columns = ("filename", "date", "title", "author", "pages", "body")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        self.tree.heading("filename", text="Filename")
        self.tree.heading("date", text="Date")
        self.tree.heading("title", text="Publication name")
        self.tree.heading("author", text="Author")
        self.tree.heading("pages", text="Indexed pages")
        self.tree.heading("body", text="Body")
        self.tree.column("filename", width=170, anchor=tk.W)
        self.tree.column("date", width=80, anchor=tk.W)
        self.tree.column("title", width=180, anchor=tk.W)
        self.tree.column("author", width=140, anchor=tk.W)
        self.tree.column("pages", width=90, anchor=tk.E)
        self.tree.column("body", width=240, anchor=tk.W)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        qtheme.fit_column_minimums(self.tree)

        scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=x_scroll.set)
        qtheme.fit_column_minimums(self.tree)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        edit_frame = ttk.Frame(main, padding=10)
        main.add(edit_frame, weight=2)
        qtheme.split_panes(main, 0.6)

        ttk.Label(edit_frame, text="Publication name").pack(anchor=tk.W)
        self.title_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.title_var).pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Author").pack(anchor=tk.W)
        self.author_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.author_var).pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Date").pack(anchor=tk.W)
        self.date_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.date_var, state="readonly").pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Body preview").pack(anchor=tk.W)
        self.body_text = tk.Text(edit_frame, height=8, width=34, wrap=tk.WORD, **qtheme.TEXT_OPTIONS)
        self.body_text.pack(fill=tk.X, pady=(4, 12))

        actions = ttk.Frame(edit_frame)
        actions.pack(fill=tk.X)
        ttk.Button(actions, text="Apply to document", style="Primary.TButton", command=self.apply_metadata).pack(side=tk.LEFT)
        ttk.Button(actions, text="Refresh", command=self.refresh).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))

        self.status_var = tk.StringVar(value="")
        status_label = ttk.Label(edit_frame, textvariable=self.status_var, wraplength=320)
        status_label.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        qtheme.follow_width(status_label, edit_frame)

    def refresh(self):
        self.rows = self.parent.document_metadata_rows()
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(self.rows):
            self.tree.insert(
                "",
                tk.END,
                iid=str(index),
                values=(row["filename"], row["date"], row["title"], row["author"], row["pages"], row["body_preview"]),
            )

    def on_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        row = self.rows[int(selection[0])]
        self.selected_key = row["metadata_key"]
        self.title_var.set(row["title"])
        self.author_var.set(row["author"])
        self.date_var.set(row["date"])
        self.body_text.delete("1.0", tk.END)
        self.body_text.insert("1.0", row["body_preview"])
        self.status_var.set(row["filename"])

    def apply_metadata(self):
        if not self.selected_key:
            messagebox.showwarning("No document selected", "Select a document first.", parent=self)
            return
        updated = self.parent.set_document_metadata(
            self.selected_key,
            self.title_var.get(),
            self.author_var.get(),
        )
        self.refresh()
        self.status_var.set(f"Updated {updated} indexed pages.")


class CrossrefWindow(tk.Toplevel):
    def __init__(self, parent, totals, per_document, examples):
        super().__init__(parent)
        self.title("Crossref")
        qtheme.dialog_size(self, 1000, 760, 800, 420)
        self.totals = totals
        self.per_document = per_document
        self.examples = examples
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        toolbar = ttk.Frame(self, padding=qtheme.SP_MD)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Citation name frequencies from reference sections", style="Heading.TLabel").pack(side=tk.LEFT)

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        totals_frame = ttk.Frame(notebook)
        docs_frame = ttk.Frame(notebook)
        examples_frame = ttk.Frame(notebook)
        notebook.add(totals_frame, text="Totals")
        notebook.add(docs_frame, text="Per Document")
        notebook.add(examples_frame, text="Examples")

        self.total_tree = ttk.Treeview(totals_frame, columns=("name", "frequency"), show="headings")
        self.total_tree.heading("name", text="Name")
        self.total_tree.heading("frequency", text="Frequency")
        self.total_tree.column("name", width=360, anchor=tk.W)
        self.total_tree.column("frequency", width=120, anchor=tk.E)
        qtheme.fit_column_minimums(self.total_tree)
        self.total_tree.pack(fill=tk.BOTH, expand=True)
        for name, count in self.totals.most_common():
            self.total_tree.insert("", tk.END, values=(name, count))

        doc_columns = ("document", "name", "frequency")
        self.doc_tree = ttk.Treeview(docs_frame, columns=doc_columns, show="headings")
        self.doc_tree.heading("document", text="Document")
        self.doc_tree.heading("name", text="Name")
        self.doc_tree.heading("frequency", text="Frequency")
        self.doc_tree.column("document", width=360, anchor=tk.W)
        self.doc_tree.column("name", width=260, anchor=tk.W)
        self.doc_tree.column("frequency", width=100, anchor=tk.E)
        qtheme.fit_column_minimums(self.doc_tree)
        self.doc_tree.pack(fill=tk.BOTH, expand=True)
        for document in sorted(self.per_document):
            for name, count in self.per_document[document].most_common():
                self.doc_tree.insert("", tk.END, values=(document, name, count))

        example_columns = ("name", "example")
        self.example_tree = ttk.Treeview(examples_frame, columns=example_columns, show="headings")
        self.example_tree.heading("name", text="Name")
        self.example_tree.heading("example", text="Reference snippet")
        self.example_tree.column("name", width=220, anchor=tk.W)
        self.example_tree.column("example", width=700, anchor=tk.W)
        qtheme.fit_column_minimums(self.example_tree)
        self.example_tree.pack(fill=tk.BOTH, expand=True)
        for name in sorted(self.examples):
            for example in self.examples[name]:
                self.example_tree.insert("", tk.END, values=(name, example))

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save Crossref CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["section", "document", "name", "frequency", "example"])
            for name, count in self.totals.most_common():
                writer.writerow(["total", "", name, count, ""])
            for document in sorted(self.per_document):
                for name, count in self.per_document[document].most_common():
                    writer.writerow(["document", document, name, count, ""])
            for name in sorted(self.examples):
                for example in self.examples[name]:
                    writer.writerow(["example", "", name, "", example])
