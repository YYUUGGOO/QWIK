"""Sources page of the main window: indexing, sources, bibliography and metadata."""

import threading
import time
import tkinter as tk
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme

from qwik.engine.bibliography import match_bib_titles_to_pages, read_bibtex_path
from qwik.engine.concordance import extract_citation_name_frequencies
from qwik.engine.records import DEFAULT_TXT_PARSE_SETTINGS, LOGGER, normalize_text
from qwik.engine.sources import decode_text_file, extract_pdf_pages_job, extract_text_corpus_pages_job, legacy_document_id, normalize_txt_parse_settings
from qwik.ui.metadata_windows import CrossrefWindow, MetadataWindow
from qwik.ui.settings_windows import TXTImportSettingsWindow


class SourcesPageMixin:
    """Sources page methods of the main window."""

    def _build_sources_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Sources",
            "Add PDFs, a text corpus or a folder, then index them. Search, words and analyses use the indexed text.",
        )
        actions = ttk.Frame(page)
        actions.pack(fill=tk.X, pady=(0, qtheme.SP_SM))
        self.index_button = ttk.Button(actions, text="Index sources", command=self.index_pdfs)
        self.index_button.pack(side=tk.LEFT)
        notes = self._note_row(page)
        notes.pack_configure(pady=(0, qtheme.SP_SM))
        self._gate(
            "index", self.index_button, "sources",
            "Read the sources and build the index.", "Index: add sources first.", note_parent=notes,
        )
        add_button = self._add_menu_button(
            actions, "Add…", [("PDFs…", self.add_pdfs), ("Text corpus…", self.add_txt_corpus), ("Folder…", self.add_folder)]
        )
        add_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        remove_button = ttk.Button(actions, text="Remove all", command=self.request_remove_all)
        remove_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate(
            "remove", remove_button, "sources",
            "Remove all sources and the index.", "Remove all: no sources to remove.", note_parent=notes,
        )

        self.source_tree = qtheme.table(
            page,
            ("filename", "date", "title", "author", "type", "units", "body", "path"),
            headings={
                "filename": "Filename", "date": "Date", "title": "Title", "author": "Author",
                "type": "Type", "units": "Units", "body": "Body", "path": "Path",
            },
            widths={
                "filename": 180, "date": 90, "title": 300, "author": 160, "type": 70,
                "units": 70, "body": 320, "path": 420,
            },
            height=8,
            text_columns=("filename", "title", "author", "body", "path"),
            numeric=("units",),
        )
        self._path_tip = qtheme.tooltip(self.source_tree, "")
        self.source_tree.bind("<Motion>", self._update_path_tip, add="+")
        self.source_tree.container.pack(fill=tk.BOTH, expand=True)
        self.source_hint = ttk.Frame(self.source_tree.container, style="Card.TFrame", padding=qtheme.SP_LG)
        ttk.Label(
            self.source_hint, text="No sources yet. Add PDFs, a text corpus or a folder.", style="CardHeading.TLabel"
        ).pack()
        self._add_menu_button(
            self.source_hint, "Add sources…",
            [("PDFs…", self.add_pdfs), ("Text corpus…", self.add_txt_corpus), ("Folder…", self.add_folder)],
        ).pack(pady=(qtheme.SP_SM, 0))

        biblio = qtheme.section(page, "Bibliography", hint="Match BibTeX entries and metadata to the documents.")
        biblio.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(biblio.body, style="CardBody.TFrame")
        row.pack(fill=tk.X)
        biblio_notes = self._note_row(biblio.body, card=True)
        ttk.Button(row, text="Load BibTeX…", command=self.load_bibtex).pack(side=tk.LEFT)
        metadata_button = ttk.Button(row, text="Metadata…", command=self.open_metadata_manager)
        metadata_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("metadata", metadata_button, "pages", "Edit title and author per document.", "Metadata: index sources first.", note_parent=biblio_notes)
        crossref_button = ttk.Button(row, text="Crossref…", command=self.show_crossref)
        crossref_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("crossref", crossref_button, "pages", "Look up citations in Crossref.", "Crossref: index sources first.", note_parent=biblio_notes)
        ttk.Label(row, textvariable=self.bib_status_var, style="CardStatus.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        return page

    def _update_path_tip(self, event):
        """The full path of the row under the pointer, in the path column's tooltip."""
        tree = self.source_tree
        item = tree.identify_row(event.y)
        is_path = tree.identify_column(event.x) == f"#{len(tree['columns'])}"
        full = self.source_item_paths.get(item, "") if item and is_path else ""
        self._path_tip.set_text(full)

    def request_remove_all(self):
        count = len(self.pdf_paths)
        if not count:
            return
        if messagebox.askyesno(
            "Remove all sources?",
            f"Remove the {count} sources and the index? Sources are not deleted from disk, "
            "but they must be added again.",
            default=messagebox.NO,
            icon=messagebox.WARNING,
            parent=self,
        ):
            self.clear_index()

    def add_pdfs(self):
        files = filedialog.askopenfilenames(
            title="Select PDF files",
        )
        self._add_paths(Path(file) for file in files)

    def add_txt_corpus(self):
        files = filedialog.askopenfilenames(
            title="Select XML-like TXT corpus files",
        )
        paths = [Path(file) for file in files]
        if paths:
            TXTImportSettingsWindow(self, paths)

    def add_folder(self):
        folder = filedialog.askdirectory(title="Select folder containing PDFs or TXT corpora")
        if folder:
            paths = []
            seen = set()
            for path in Path(folder).rglob("*"):
                if not path.is_file() or path.suffix.casefold() not in {".pdf", ".txt"}:
                    continue
                resolved = str(path.resolve()).casefold()
                if resolved not in seen:
                    seen.add(resolved)
                    paths.append(path)
            self._add_paths(sorted(paths, key=lambda path: str(path).casefold()))

    def add_txt_paths_with_settings(self, paths, settings):
        normalized = normalize_txt_parse_settings(settings)
        for path in paths:
            self.txt_parse_settings[str(Path(path).resolve())] = normalized
        self._add_paths(paths)

    def _add_paths(self, paths):
        existing = {str(path.resolve()).casefold() for path in self.pdf_paths}
        added = 0

        for path in paths:
            path = Path(path)
            if path.suffix.casefold() not in {".pdf", ".txt"} or not path.is_file():
                continue
            resolved = path.resolve()
            resolved_key = str(resolved).casefold()
            if resolved_key in existing:
                continue
            self.pdf_paths.append(path)
            self.missing_paths = [missing for missing in self.missing_paths if str(missing.resolve()).casefold() != resolved_key]
            existing.add(resolved_key)
            added += 1

        self.refresh_source_view()
        self.status_var.set(f"Sources selected: {len(self.pdf_paths)} ({added} added)")
        self.refresh_action_states()

    def refresh_source_view(self):
        if not hasattr(self, "source_tree"):
            return
        selected_path = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        for item in self.source_tree.get_children():
            self.source_tree.delete(item)
        self.source_item_paths = {}
        self.source_item_documents = {}
        for index, row in enumerate(self.document_metadata_rows()):
            item_id = str(index)
            self.source_item_paths[item_id] = row["path"]
            self.source_item_documents[item_id] = row["document_id"]
            self.source_tree.insert(
                "",
                tk.END,
                iid=item_id,
                values=(
                    row["filename"],
                    row["date"],
                    row["title"],
                    row["author"],
                    row["source_type"],
                    row["pages"],
                    row["body_preview"],
                    qtheme.shorten_path(row["path"]),
                ),
            )
            if selected_document_id and row["document_id"] == selected_document_id:
                self.source_tree.selection_set(item_id)
                self.source_tree.focus(item_id)
            elif not selected_document_id and selected_path is not None and row["path"] == str(selected_path.resolve()):
                self.source_tree.selection_set(item_id)
                self.source_tree.focus(item_id)

    def clear_index(self):
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation += 1
        self.pages = []
        self.results = []
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.refresh_source_view()
        self._clear_results()
        self.status_var.set("Cleared.")
        self.refresh_action_states()

    def index_pdfs(self):
        if self.indexing:
            messagebox.showinfo("Indexing", "Indexing is already running.")
            return
        if not self.pdf_paths:
            messagebox.showwarning("No sources", "Add PDF files, TXT corpus files, or a folder first.")
            return

        self.indexing = True
        self.start_busy()
        self.status_var.set("Indexing sources...")
        thread = threading.Thread(
            target=self._index_worker,
            args=(list(self.pdf_paths), dict(self.txt_parse_settings), self.project_generation),
            daemon=True,
        )
        thread.start()

    def _index_worker(self, pdf_paths, txt_parse_settings, generation):
        started = time.perf_counter()
        pages = []
        errors = []

        worker_count = min(4, len(pdf_paths))
        futures = {}
        encoding_notes = []
        LOGGER.info("Starting indexing sources=%d process_workers=%d", len(pdf_paths), worker_count)

        try:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                for path in pdf_paths:
                    LOGGER.debug("Submitting source for indexing path=%s", path)
                    if path.suffix.casefold() == ".txt":
                        settings = txt_parse_settings.get(str(path.resolve()), DEFAULT_TXT_PARSE_SETTINGS)
                        future = executor.submit(extract_text_corpus_pages_job, str(path), settings)
                    else:
                        future = executor.submit(extract_pdf_pages_job, str(path))
                    futures[future] = path

                for index, future in enumerate(as_completed(futures), start=1):
                    path = futures[future]
                    self.events.put(("status", f"Indexed {index}/{len(pdf_paths)}: {path.name}"))
                    try:
                        pdf_pages = future.result()
                        if not pdf_pages and path.suffix.casefold() == ".pdf":
                            errors.append(f"{path.name}: no extractable text found; PDF may be image-only or scanned.")
                        elif not pdf_pages:
                            errors.append(f"{path.name}: no XML-like H1-H5 documents found.")
                        pages.extend(pdf_pages)
                        if path.suffix.casefold() == ".txt":
                            label = decode_text_file(path)[1]
                            if label != "UTF-8":
                                encoding_notes.append(f"{path.name} ({label})")
                    except Exception as exc:
                        LOGGER.exception("Indexing failed path=%s", path)
                        errors.append(f"{path.name}: {exc}")
        except BrokenProcessPool as exc:
            LOGGER.exception("Indexing process pool failed")
            errors.append(f"PDF parsing process failed: {exc}")

        LOGGER.info(
            "Finished indexing sources=%d text_units=%d errors=%d elapsed=%.3fs",
            len(pdf_paths),
            len(pages),
            len(errors),
            time.perf_counter() - started,
        )
        self.events.put(("indexed", pages, errors, generation, encoding_notes))

    def load_bibtex(self):
        bibtex_path = filedialog.askopenfilename(title="Load BibTeX file")
        if not bibtex_path:
            folder = filedialog.askdirectory(title="Or select a BibTeX folder")
            bibtex_path = folder
        if not bibtex_path:
            return
        self.start_busy()
        self.status_var.set("Loading BibTeX...")
        thread = threading.Thread(
            target=self._bibtex_worker,
            args=(Path(bibtex_path), list(self.pages), self.project_generation),
            daemon=True,
        )
        thread.start()

    def _bibtex_worker(self, path, pages, generation):
        try:
            entries = read_bibtex_path(path)
            matches = match_bib_titles_to_pages(pages, entries) if pages else {}
            self.events.put(("bibtex_done", path, entries, matches, None, generation))
        except Exception as exc:
            self.events.put(("bibtex_done", path, [], {}, exc, generation))

    def load_bibtex_from_path(self, path, show_errors=True):
        try:
            entries = read_bibtex_path(path)
        except Exception as exc:
            if show_errors:
                messagebox.showerror("Load BibTeX failed", str(exc))
            return
        self.bibtex_path = path
        self.bib_entries = entries
        self.apply_bib_matches()
        self.bib_status_var.set(f"{len(entries)} BibTeX entries loaded from {path.name}")

    def apply_bib_matches(self):
        if not self.pages or not self.bib_entries:
            self.bib_matches = {}
            return
        self.bib_matches = match_bib_titles_to_pages(self.pages, self.bib_entries)
        self._assign_bib_matches()
        if self.bib_entries:
            self.bib_status_var.set(f"{len(self.bib_matches)} PDFs matched to BibTeX titles")
        self.refresh_source_view()

    def _assign_bib_matches(self):
        for page in self.pages:
            if page.source_type == "txt":
                continue
            entry = self.bib_matches.get(str(page.path.resolve()))
            page.title = entry.title if entry else ""
            page.author = entry.author if entry else ""
            page.pdf = entry.title if entry else page.path.name

    def set_document_metadata(self, pdf_path, title, author):
        raw_key = str(pdf_path)
        resolved = str(Path(raw_key).resolve()) if Path(raw_key).exists() else raw_key
        title = normalize_text(title)
        author = normalize_text(author)
        self.metadata_overrides[resolved] = {"title": title, "author": author}
        updated = 0
        display_name = raw_key
        for page in self.pages:
            if str(page.path.resolve()) != resolved and getattr(page, "document_id", "") != resolved:
                continue
            display_name = page.path.name
            page.title = title
            page.author = author
            page.pdf = title or page.path.name
            updated += 1
        if updated:
            self._render_results()
            self.refresh_source_view()
            self.status_var.set(f"Updated metadata for {display_name}.")
        else:
            self.refresh_source_view()
            self.status_var.set(f"Saved metadata for {raw_key}; it will apply after indexing.")
        return updated

    def _metadata_override_for(self, document_id, path):
        for key in (document_id, legacy_document_id(document_id), str(Path(path).resolve())):
            metadata = self.metadata_overrides.get(key)
            if metadata:
                return metadata
        return {}

    def apply_metadata_overrides(self):
        for page in self.pages:
            metadata = self._metadata_override_for(getattr(page, "document_id", ""), page.path)
            if not metadata:
                continue
            page.title = metadata.get("title", "")
            page.author = metadata.get("author", "")
            page.pdf = page.title or page.path.name
        self.refresh_source_view()

    def document_metadata_rows(self):
        pages_by_document = defaultdict(list)
        for page in self.pages:
            pages_by_document[getattr(page, "document_id", str(page.path.resolve()))].append(page)
        rows = []
        seen_documents = set()
        seen_source_paths = set()
        for document_id, doc_pages in pages_by_document.items():
            first_page = sorted(doc_pages, key=lambda item: (str(item.path), item.page or 0, getattr(item, "unit_index", 0)))[0]
            key = document_id
            seen_documents.add(key)
            seen_source_paths.add(str(first_page.path.resolve()))
            metadata = self._metadata_override_for(document_id, first_page.path)
            body = normalize_text(" ".join(page.text for page in sorted(doc_pages, key=lambda item: getattr(item, "unit_index", item.page or 0))))
            rows.append(
                {
                    "path": str(first_page.path.resolve()),
                    "metadata_key": key,
                    "document_id": document_id,
                    "filename": first_page.path.name,
                    "date": getattr(first_page, "document_date", "") or first_page.h1,
                    "title": metadata.get("title", first_page.title),
                    "author": metadata.get("author", first_page.author),
                    "source_type": first_page.source_type,
                    "pages": len(doc_pages),
                    "body_preview": body[:240],
                }
            )
        for path in self.pdf_paths:
            key = str(path.resolve())
            if key in seen_source_paths:
                continue
            doc_pages = []
            first_page = doc_pages[0] if doc_pages else None
            metadata = self._metadata_override_for(key, path)
            source_type = first_page.source_type if first_page else path.suffix.casefold().lstrip(".")
            rows.append(
                {
                    "path": key,
                    "metadata_key": key,
                    "document_id": key,
                    "filename": path.name,
                    "date": "",
                    "title": metadata.get("title", first_page.title if first_page else ""),
                    "author": metadata.get("author", first_page.author if first_page else ""),
                    "source_type": source_type,
                    "pages": len(doc_pages),
                    "body_preview": "",
                }
            )
        return sorted(rows, key=lambda row: (row["filename"], row["date"], row["title"]))

    def open_metadata_manager(self):
        if not self.pdf_paths:
            messagebox.showwarning("No sources", "Add PDF or TXT sources first.")
            return
        MetadataWindow(self)

    def show_crossref(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before reading references.")
            return
        totals, per_document, examples = extract_citation_name_frequencies(self.pages)
        CrossrefWindow(self, totals, per_document, examples)
        self.status_var.set(f"Crossref extracted {len(totals)} cited names.")
