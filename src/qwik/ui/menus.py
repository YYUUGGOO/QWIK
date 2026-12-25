"""Menu bar, keyboard shortcuts and About for the main window."""

import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from qwik.ui.common import APP_VERSION, MAIN_PAGES


class MenusMixin:
    """Menu and shortcut methods of the main window."""

    def _add_menu_button(self, parent, text, commands):
        """A menu button whose menu holds (label, command) pairs."""
        button = ttk.Menubutton(parent, text=text, style="Button.TMenubutton")
        menu = tk.Menu(button, tearoff=False)
        for label, command in commands:
            menu.add_command(label=label, command=command)
        button["menu"] = menu
        return button

    def _build_menus(self):
        mod = "Command" if sys.platform == "darwin" else "Control"
        mod_label = "Cmd" if sys.platform == "darwin" else "Ctrl"
        menubar = tk.Menu(self, tearoff=False)
        self.config(menu=menubar)
        self._menu_bar = menubar

        def add_menu(label):
            menu = tk.Menu(menubar, tearoff=False)
            menubar.add_cascade(label=label, menu=menu)
            return menu

        def gated(menu, label, command, need, accelerator=None):
            menu.add_command(label=label, command=command, accelerator=accelerator or "")
            self._gated_menu_items.append((menu, label, need))

        file_menu = add_menu("File")
        file_menu.add_command(label="New project", command=self.request_new_project, accelerator=f"{mod_label}+N")
        file_menu.add_command(label="Open project…", command=self.request_open_project, accelerator=f"{mod_label}+O")
        file_menu.add_command(label="Save project", command=self.save_project, accelerator=f"{mod_label}+S")
        file_menu.add_separator()
        if sys.platform == "darwin":
            self.createcommand("tk::mac::Quit", self.request_quit)
        else:
            file_menu.add_command(label="Quit", command=self.request_quit, accelerator=f"{mod_label}+Q")

        corpus_menu = add_menu("Corpus")
        corpus_menu.add_command(label="Add PDFs…", command=self.add_pdfs)
        corpus_menu.add_command(label="Add text corpus…", command=self.add_txt_corpus)
        corpus_menu.add_command(label="Add folder…", command=self.add_folder)
        corpus_menu.add_separator()
        gated(corpus_menu, "Index sources", self.index_pdfs, "sources")
        gated(corpus_menu, "Remove all sources", self.request_remove_all, "sources")
        corpus_menu.add_separator()
        gated(corpus_menu, "Load codebook…", self.load_codes, "always")
        corpus_menu.add_command(label="Load BibTeX…", command=self.load_bibtex)
        gated(corpus_menu, "Metadata…", self.open_metadata_manager, "pages")
        gated(corpus_menu, "Crossref…", self.show_crossref, "pages")

        words_menu = add_menu("Words")
        words_menu.add_command(label="Load join words…", command=self.load_join_words)
        words_menu.add_command(label="Load exclude words…", command=self.load_exclude_words)
        words_menu.add_command(label="Load variants…", command=self.load_variants)
        words_menu.add_separator()
        gated(words_menu, "Run pre-processing", self.run_preprocessing, "pages")
        gated(words_menu, "Find compounds…", self.show_compound_candidates, "pages")
        gated(words_menu, "Search words…", self.show_vocabulary_search, "pages")
        words_menu.add_separator()
        words_menu.add_command(label="Stanford POS models…", command=self.open_stanford_model_manager)

        analysis_menu = add_menu("Analysis")
        gated(analysis_menu, "Term frequency…", self.show_term_frequency, "pages")
        gated(analysis_menu, "Co-occurrence network (QWIK)…", self.show_qwik_cooccurrence, "pages")
        analysis_menu.add_command(
            label="Co-occurrence network (KH Coder compatible)…", command=self.show_cooccurrence_network
        )
        gated(analysis_menu, "Collocates…", self.show_collocates, "pages_term")
        gated(analysis_menu, "Subcorpus keywords…", self.show_subcorpus_keywords, "pages")
        gated(analysis_menu, "Analysis dashboard…", self.show_analysis_dashboard, "pages")
        analysis_menu.add_separator()
        gated(analysis_menu, "Code frequency…", self.show_code_frequency, "codes")

        view_menu = add_menu("View")
        for index, (key, label) in enumerate(MAIN_PAGES, start=1):
            view_menu.add_command(
                label=f"{label}",
                command=lambda page_key=key: self.show_page(page_key),
                accelerator=f"{mod_label}+{index}",
            )
        view_menu.add_separator()
        view_menu.add_command(label="Go to search", command=self.go_to_search, accelerator=f"{mod_label}+F")

        help_menu = add_menu("Help")
        help_menu.add_command(label="About QWIK", command=self.show_about)
        if sys.platform == "darwin":
            self.createcommand("tk::mac::ShowAboutDialog", self.show_about)

    def _build_shortcuts(self):
        """Shortcuts are bound once, on the main window. Digits and F use Cmd/Ctrl so typing is never taken."""
        mod = "Command" if sys.platform == "darwin" else "Control"
        self.bind(f"<{mod}-n>", lambda _e: self.request_new_project())
        self.bind(f"<{mod}-o>", lambda _e: self.request_open_project())
        self.bind(f"<{mod}-s>", lambda _e: self.save_project())
        self.bind(f"<{mod}-f>", lambda _e: self.go_to_search())
        for index, (key, _label) in enumerate(MAIN_PAGES, start=1):
            self.bind(f"<{mod}-Key-{index}>", lambda _e, page_key=key: self.show_page(page_key))
        if sys.platform != "darwin":
            self.bind(f"<{mod}-q>", lambda _e: self.request_quit())
        self.protocol("WM_DELETE_WINDOW", self.request_quit)

    def go_to_search(self):
        self.show_page("concordance")
        entry = self.__dict__.get("term_entry")
        if entry is not None:
            entry.focus_set()
            entry.selection_range(0, tk.END)

    def show_about(self):
        messagebox.showinfo(
            "About QWIK",
            f"QWIK {APP_VERSION}\nCorpus analysis for Japanese texts.\n\nLicense: GPL-3.0-or-later",
            parent=self,
        )
