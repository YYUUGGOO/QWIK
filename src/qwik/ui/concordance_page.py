"""Concordance page of the main window: search, result table and export."""

import copy
import csv
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import coding as qcoding
from qwik import theme as qtheme

from qwik.engine.codes import _rules_japanese, coding_units, search_code_kwic, search_rule_kwic
from qwik.engine.concordance import search_kwic, sentence_kwic, sorted_page_search, token_kwic
from qwik.engine.records import ANALYSIS_UNIT_TYPES, LOGGER
from qwik.engine.sources import units_for_analysis
from qwik.ui.viewers import open_file_with_system_viewer, PDFPageViewer, TextSourceViewer


class ConcordancePageMixin:
    """Concordance page methods of the main window."""

    def _build_concordance_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Concordance (KWIC)",
            "Every hit of the search term with its left and right context. Double-click a row to open its PDF.",
        )

        search_row = ttk.Frame(page)
        search_row.pack(fill=tk.X)
        ttk.Label(search_row, text="Search", style="Heading.TLabel").pack(side=tk.LEFT)
        self.term_entry = ttk.Entry(search_row, textvariable=self.term_var, width=40)
        self.term_entry.pack(side=tk.LEFT, padx=(qtheme.SP_SM, qtheme.SP_SM), fill=tk.X, expand=True)
        self.term_entry.bind("<Return>", lambda _event: self.run_search())
        search_button = ttk.Button(search_row, text="Search", style="Primary.TButton", command=self.run_search)
        search_button.pack(side=tk.LEFT)
        notes = self._note_row(page)
        self._gate("search", search_button, "search", "Search the indexed text.", "Search: index sources first.", note_parent=notes)

        options = ttk.Frame(page)
        options.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        ttk.Label(options, text="Match").pack(side=tk.LEFT)
        ttk.Combobox(
            options, textvariable=self.kwic_mode_var, values=["Literal", "Regex", "Normalized", "Lemma"],
            state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG))
        context_group = ttk.Frame(options)
        context_group.pack(side=tk.LEFT, padx=(0, qtheme.SP_LG))
        ttk.Label(context_group, text="Context").pack(side=tk.LEFT)
        ttk.Spinbox(context_group, from_=20, to=300, increment=10, textvariable=self.context_var, width=5).pack(
            side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_XS)
        )
        ttk.Combobox(
            context_group, textvariable=self.context_mode_var, values=["Characters", "Tokens", "Sentence"],
            state="readonly", width=10,
        ).pack(side=tk.LEFT)
        ttk.Label(options, text="Unit").pack(side=tk.LEFT)
        ttk.Combobox(
            options, textvariable=self.analysis_unit_var, values=ANALYSIS_UNIT_TYPES, state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))
        options_more = ttk.Frame(page)
        options_more.pack(fill=tk.X, pady=(0, qtheme.SP_SM))
        ttk.Checkbutton(options_more, text="Exclude references", variable=self.exclude_references_var).pack(side=tk.LEFT)
        ttk.Button(options_more, text="More settings…", command=self.show_kwic_settings).pack(side=tk.LEFT, padx=(qtheme.SP_LG, 0))

        columns = ("code", "title", "author", "page", "left", "keyword", "right")
        self.tree = qtheme.table(
            page,
            columns,
            headings={
                "code": "Code", "title": "Title", "author": "Author", "page": "Page",
                "left": "Left context", "keyword": "Keyword", "right": "Right context",
            },
            widths={
                "code": 150, "title": 240, "author": 160, "page": 60,
                "left": 360, "keyword": 120, "right": 360,
            },
            height=9,
        )
        self.tree.container.pack(fill=tk.BOTH, expand=True)
        self.tree.column("page", anchor=tk.CENTER)
        self.tree.column("left", anchor=tk.E)
        self.tree.column("keyword", anchor=tk.CENTER)
        self.configure_result_columns(show_code=False)
        self.tree.bind("<Double-1>", self.open_selected_pdf)
        self.tree.bind("<Button-2>", self.show_result_context_menu)
        self.tree.bind("<Button-3>", self.show_result_context_menu)
        self.result_menu = tk.Menu(self, tearoff=False)
        self.result_menu.add_command(label="Copy Cell", command=self.copy_context_cell)
        self.result_menu.add_command(label="Copy Title", command=lambda: self.copy_context_field("title"))
        self.result_menu.add_command(label="Copy Author", command=lambda: self.copy_context_field("author"))
        self.result_menu.add_command(label="Copy Filename", command=lambda: self.copy_context_field("filename"))
        self.result_menu.add_separator()
        self.result_menu.add_command(label="Open in PDF viewer", command=self.open_selected_in_system_pdf_viewer)

        pager = ttk.Frame(page)
        pager.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        previous_button = ttk.Button(pager, text="Previous 100", command=self.previous_results_page)
        previous_button.pack(side=tk.LEFT)
        next_button = ttk.Button(pager, text="Next 100", command=self.next_results_page)
        next_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Label(pager, textvariable=self.results_page_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        export_button = ttk.Button(pager, text="Export CSV…", command=self.export_csv)
        export_button.pack(side=tk.RIGHT)
        notes = self._note_row(page)
        self._gate("previous", previous_button, "prev", "Show the previous 100 hits.", "Previous: this is the first page.", note_parent=notes)
        self._gate("next", next_button, "next", "Show the next 100 hits.", "Next: no more hits.", note_parent=notes)
        self._gate("export", export_button, "results", "Save the hits as a CSV file.", "Export: no results to export.", note_parent=notes)
        return page

    def configure_result_columns(self, show_code=False):
        display_columns = ("title", "author", "page", "left", "keyword", "right")
        if show_code:
            display_columns = ("code",) + display_columns
        self.tree.configure(displaycolumns=display_columns)

    def run_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching.")
            return

        term = self.term_var.get().strip()
        if not term:
            messagebox.showwarning("No search term", "Enter a search term.")
            return

        self.show_page("concordance")
        self.results_page = 0
        self.current_search = {"mode": "kwic", "term": term}
        self.start_search_thread("kwic", term=term)

    def start_search_thread(self, mode, **kwargs):
        if self.searching:
            messagebox.showinfo("Searching", "A search is already running.")
            return
        self.searching = True
        self.start_busy()
        self.status_var.set("Searching...")
        kwargs = self.search_kwargs(kwargs)
        thread = threading.Thread(target=self._search_worker, args=(mode, kwargs), daemon=True)
        thread.start()

    def search_kwargs(self, kwargs, offset=None, limit=None):
        kwargs["context_chars"] = max(1, int(self.context_var.get()))
        kwargs["exclude_references"] = self.exclude_references_var.get()
        kwargs["offset"] = self.results_page * self.results_page_size if offset is None else offset
        kwargs["limit"] = self.results_page_size if limit is None else limit
        kwargs["kwic_mode"] = self.kwic_mode_var.get()
        kwargs["context_mode"] = self.context_mode_var.get()
        kwargs["analysis_unit"] = self.analysis_unit_var.get()
        kwargs["kwic_target"] = self.kwic_target_var.get()
        kwargs["kwic_match_mode"] = self.kwic_match_mode_var.get()
        kwargs["kwic_sort"] = self.kwic_sort_var.get()
        kwargs["kwic_pos_filter"] = self.kwic_pos_filter
        kwargs["variant_dictionary"] = self.variant_dictionary
        kwargs["join_rules"] = list(self.join_rules)
        kwargs["codes"] = {name: list(terms) for name, terms in self.codes.items()}
        kwargs["codebook_format"] = self.codebook_format
        kwargs["exclude_words"] = copy.deepcopy(self.exclude_words)
        kwargs["japanese"] = _rules_japanese()
        return kwargs

    def _search_worker(self, mode, kwargs):
        started = time.perf_counter()
        LOGGER.info("Starting search mode=%s offset=%s limit=%s", mode, kwargs.get("offset"), kwargs.get("limit"))
        try:
            rows, has_more, label = self.perform_search(mode, kwargs)
            LOGGER.info(
                "Finished search mode=%s rows=%d has_more=%s elapsed=%.3fs",
                mode,
                len(rows),
                has_more,
                time.perf_counter() - started,
            )
            self.events.put(("search_done", rows, label, mode, kwargs["offset"], kwargs["limit"], has_more, None))
        except Exception as exc:
            LOGGER.exception("Search failed mode=%s after %.3fs", mode, time.perf_counter() - started)
            self.events.put(("search_done", [], "", mode, kwargs.get("offset", 0), kwargs.get("limit", 0), False, exc))

    def perform_search(self, mode, kwargs):
        context_chars = kwargs["context_chars"]
        search_pages = units_for_analysis(self.pages, kwargs.get("analysis_unit", "Page"))
        if kwargs.get("context_mode") == "Paragraph":
            search_pages = units_for_analysis(search_pages, "Paragraph")
        elif kwargs.get("context_mode") == "Selected unit":
            context_chars = 100000
        if mode == "kwic":
            token_target = {
                "surface": "surface",
                "lemma": "lemma",
                "normalized": "normalized",
                "POS": "pos",
                "conjugation type": "conj_type",
                "conjugation form": "conj_form",
            }.get(kwargs["kwic_target"], "normalized")
            token_mode = {
                "literal": "Partial match",
                "regex": "Regex",
                "complete match": "Complete match",
                "partial match": "Partial match",
                "forward match": "Forward match",
                "backward match": "Backward match",
            }.get(kwargs["kwic_match_mode"], "Complete match")
            if kwargs["kwic_target"] != "raw text" or kwargs["context_mode"] == "Tokens" or kwargs["kwic_mode"] == "Lemma":
                rows, has_more = token_kwic(
                    search_pages,
                    kwargs["term"],
                    context_tokens=context_chars,
                    offset=kwargs["offset"],
                    limit=kwargs["limit"],
                    variant_dictionary=kwargs["variant_dictionary"],
                    target=token_target,
                    mode=token_mode if kwargs["kwic_match_mode"] != "literal" else "Complete match",
                    pos_filter=kwargs["kwic_pos_filter"],
                    sort_key=kwargs["kwic_sort"],
                    exclude_references=kwargs["exclude_references"],
                )
            elif kwargs["context_mode"] == "Sentence":
                rows, has_more = sorted_page_search(
                    kwargs,
                    lambda offset, limit: sentence_kwic(
                        search_pages,
                        kwargs["term"],
                        regex=kwargs["kwic_mode"] == "Regex",
                        normalized=kwargs["kwic_mode"] == "Normalized",
                        offset=offset,
                        limit=limit,
                        variant_dictionary=kwargs["variant_dictionary"],
                        exclude_references=kwargs["exclude_references"],
                    ),
                )
            else:
                rows, has_more = sorted_page_search(
                    kwargs,
                    lambda offset, limit: search_kwic(
                        search_pages,
                        kwargs["term"],
                        context_chars,
                        kwargs["exclude_references"],
                        offset=offset,
                        limit=limit,
                        regex=kwargs["kwic_mode"] == "Regex",
                        normalized=kwargs["kwic_mode"] == "Normalized",
                        variant_dictionary=kwargs["variant_dictionary"],
                        match_mode=kwargs["kwic_match_mode"],
                    ),
                )
            return rows, has_more, repr(kwargs["term"])
        code_name = kwargs["code_name"]
        # Snapshot taken on the main thread by search_kwargs; direct callers fall back to the current state.
        codes = kwargs.get("codes", self.codes)
        codebook_format = kwargs.get("codebook_format", self.codebook_format)
        if codebook_format == qcoding.RULES_FORMAT:
            rule_units = units_for_analysis(self.pages, kwargs.get("analysis_unit", "Page"))
            compiled = qcoding.compile_codebook(codes, japanese=kwargs.get("japanese", False))
            rows, has_more = sorted_page_search(
                kwargs,
                lambda offset, limit: search_rule_kwic(
                    rule_units,
                    compiled,
                    code_name,
                    context_chars,
                    kwargs["exclude_references"],
                    kwargs.get("join_rules", []),
                    offset=offset,
                    limit=limit,
                    paragraph_context=kwargs.get("context_mode") == "Paragraph",
                    exclude_words=kwargs.get("exclude_words"),
                ),
            )
            label = f"code {code_name!r}"
            note_units = coding_units(
                rule_units,
                kwargs["exclude_references"],
                kwargs.get("join_rules", []),
                exclude_words=kwargs.get("exclude_words"),
            )
            note = qcoding.unusable_word_message(
                qcoding.unusable_rule_words(compiled, note_units, code_names=[code_name])
            )
            return rows, has_more, f"{label}. {note}" if note else label
        rows, has_more = sorted_page_search(
            kwargs,
            lambda offset, limit: search_code_kwic(
                search_pages,
                code_name,
                codes[code_name],
                context_chars,
                kwargs["exclude_references"],
                offset=offset,
                limit=limit,
            ),
        )
        return rows, has_more, f"code {code_name!r}"

    def _render_results(self):
        self._clear_results()
        self.configure_result_columns(show_code=any(row.get("code") for row in self.results))
        start = self.results_page * self.results_page_size
        end = start + len(self.results)
        for index, row in enumerate(self.results):
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(
                    row.get("code", ""),
                    row.get("title", row.get("pdf", "")),
                    row.get("author", ""),
                    row["page"],
                    row["left"],
                    row["keyword"],
                    row["right"],
                ),
            )
            self.tree_result_indexes[item_id] = index
        if self.results:
            more = "+" if self.results_has_more else ""
            self.results_page_var.set(f"Showing {start + 1}-{end}{more} KWIC rows")
        else:
            self.results_page_var.set("No KWIC results.")

    def previous_results_page(self):
        if self.results_page <= 0 or not self.current_search:
            return
        self.results_page -= 1
        self.start_search_thread(**self.current_search)

    def next_results_page(self):
        if not self.results_has_more or not self.current_search:
            return
        self.results_page += 1
        self.start_search_thread(**self.current_search)

    def _clear_results(self):
        self.tree_result_indexes = {}
        for item in self.tree.get_children():
            self.tree.delete(item)

    def open_selected_pdf(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return

        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return

        row = self.results[index]
        source_path = Path(row["path"])
        if source_path.suffix.casefold() != ".pdf":
            TextSourceViewer(self, row)
            return
        PDFPageViewer(self, Path(row["path"]), row["page"], row["keyword"])

    def show_result_context_menu(self, event):
        item_id = self.tree.identify_row(event.y)
        if not item_id:
            return
        self.tree.selection_set(item_id)
        index = self.tree_result_indexes.get(item_id)
        if index is None:
            return
        row = self.results[index]
        column_id = self.tree.identify_column(event.x)
        self.context_cell_value = self.context_value_for_column(row, column_id)
        is_pdf = Path(row["path"]).suffix.casefold() == ".pdf"
        self.result_menu.entryconfigure("Copy Cell", state=tk.NORMAL if self.context_cell_value else tk.DISABLED)
        self.result_menu.entryconfigure("Open in PDF viewer", state=tk.NORMAL if is_pdf else tk.DISABLED)
        self.result_menu.tk_popup(event.x_root, event.y_root)

    def context_value_for_column(self, row, column_id):
        display_columns = self.tree["displaycolumns"]
        if display_columns == "#all":
            visible_columns = self.tree["columns"]
        else:
            visible_columns = display_columns
        try:
            column_index = int(column_id.lstrip("#")) - 1
            column_name = visible_columns[column_index]
        except Exception:
            return ""
        if column_name == "title":
            return row.get("title", row.get("pdf", ""))
        if column_name == "author":
            return row.get("author", "")
        if column_name == "page":
            return str(row.get("page", ""))
        return str(row.get(column_name, ""))

    def copy_to_clipboard(self, value):
        self.clipboard_clear()
        self.clipboard_append(value)
        self.status_var.set("Copied to clipboard.")

    def copy_context_cell(self):
        if self.context_cell_value:
            self.copy_to_clipboard(self.context_cell_value)

    def copy_context_field(self, field):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return
        row = self.results[index]
        if field == "filename":
            value = Path(row["path"]).name
        elif field == "title":
            value = row.get("title", row.get("pdf", ""))
        else:
            value = row.get(field, "")
        if value:
            self.copy_to_clipboard(str(value))

    def open_selected_in_system_pdf_viewer(self):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return
        row = self.results[index]
        path = Path(row["path"])
        if path.suffix.casefold() != ".pdf":
            messagebox.showwarning("Not a PDF", "This result does not come from a PDF file.")
            return
        try:
            open_file_with_system_viewer(path)
        except Exception as exc:
            messagebox.showerror("Open PDF failed", str(exc))

    def export_csv(self):
        if not self.results:
            messagebox.showwarning("No results", "Run a KWIC search before exporting.")
            return

        output_path = filedialog.asksaveasfilename(
            title="Save KWIC CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        selection = self.tree.selection()
        rows = self.results
        if selection and messagebox.askyesno("Export selected rows", "Export only selected KWIC rows?"):
            indexes = [self.tree_result_indexes[item] for item in selection if item in self.tree_result_indexes]
            rows = [self.results[index] for index in indexes]
        elif self.current_search and messagebox.askyesno("Export all results", "Export all matching KWIC rows instead of the current page?"):
            mode = self.current_search["mode"]
            base = {key: value for key, value in self.current_search.items() if key != "mode"}
            rows, _has_more, _label = self.perform_search(mode, self.search_kwargs(base, offset=0, limit=None))

        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=[
                    "code",
                    "search_term",
                    "title",
                    "author",
                    "filename",
                    "path",
                    "page",
                    "unit_id",
                    "unit_type",
                    "heading_path",
                    "left",
                    "L5",
                    "L4",
                    "L3",
                    "L2",
                    "L1",
                    "keyword",
                    "R1",
                    "R2",
                    "R3",
                    "R4",
                    "R5",
                    "right",
                ],
            )
            writer.writeheader()
            for row in rows:
                left_tokens = row.get("left_tokens", [])
                right_tokens = row.get("right_tokens", [])
                writer.writerow(
                    {
                        "code": row.get("code", ""),
                        "search_term": row.get("search_term", row.get("keyword", "")),
                        "title": row.get("title", row.get("pdf", "")),
                        "author": row.get("author", ""),
                        "filename": Path(row["path"]).name,
                        "path": row["path"],
                        "page": row["page"],
                        "unit_id": row.get("unit_id", ""),
                        "unit_type": row.get("unit_type", ""),
                        "heading_path": row.get("heading_path", ""),
                        "left": row["left"],
                        "L5": left_tokens[-5] if len(left_tokens) >= 5 else "",
                        "L4": left_tokens[-4] if len(left_tokens) >= 4 else "",
                        "L3": left_tokens[-3] if len(left_tokens) >= 3 else "",
                        "L2": left_tokens[-2] if len(left_tokens) >= 2 else "",
                        "L1": left_tokens[-1] if len(left_tokens) >= 1 else "",
                        "keyword": row["keyword"],
                        "R1": right_tokens[0] if len(right_tokens) >= 1 else "",
                        "R2": right_tokens[1] if len(right_tokens) >= 2 else "",
                        "R3": right_tokens[2] if len(right_tokens) >= 3 else "",
                        "R4": right_tokens[3] if len(right_tokens) >= 4 else "",
                        "R5": right_tokens[4] if len(right_tokens) >= 5 else "",
                        "right": row["right"],
                    }
                )

        self.status_var.set(f"Exported: {output_path}")

    def selected_pdf_path(self):
        selection = self.source_tree.selection()
        if not selection:
            return None
        selected = self.source_item_paths.get(selection[0])
        if selected is None:
            return None
        selected = Path(selected)
        for path in self.pdf_paths:
            if path.resolve() == selected:
                return path
        return selected

    def selected_document_id(self):
        selection = self.source_tree.selection()
        if not selection:
            return None
        return self.source_item_documents.get(selection[0])
