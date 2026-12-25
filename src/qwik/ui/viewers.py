"""Text and PDF page viewers, PDF highlight rendering, Ollama translation and system viewer."""

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import fitz  # PyMuPDF
from qwik import theme as qtheme

from qwik.engine.records import normalize_text


class TextSourceViewer(tk.Toplevel):
    def __init__(self, parent, row):
        super().__init__(parent)
        self.title(f"{row.get('title', Path(row['path']).name)} - text")
        qtheme.dialog_size(self, 1000, 760, 700, 400)
        self.row = row
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=f"{self.row.get('title', '')}  |  unit {self.row.get('page', '')}  |  {self.row.get('keyword', '')}",
        ).pack(side=tk.LEFT)

        text = tk.Text(self, wrap=tk.WORD, **qtheme.TEXT_OPTIONS)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        content = f"{self.row.get('left', '')} {self.row.get('keyword', '')} {self.row.get('right', '')}".strip()
        text.insert("1.0", content)
        keyword = self.row.get("keyword", "")
        if keyword:
            start = "1.0"
            while True:
                pos = text.search(keyword, start, tk.END)
                if not pos:
                    break
                end = f"{pos}+{len(keyword)}c"
                text.tag_add("keyword", pos, end)
                start = end
            text.tag_configure("keyword", background="#ffe66d")
        text.configure(state=tk.DISABLED)


class PDFPageViewer(tk.Toplevel):
    def __init__(self, parent, pdf_path, page_number, keyword):
        super().__init__(parent)
        self.pdf_path = pdf_path
        self.page_number = page_number
        self.keyword = keyword
        self.zoom = 1.5
        self.photo = None
        self.page_count = self.get_page_count()
        self.translation_queue = queue.Queue()

        self.title(f"{pdf_path.name} - page {page_number} - {keyword}")
        qtheme.dialog_size(self, 1400, 860, 900, 480)
        self._build_ui()
        self.render_page()
        self.after(100, self.process_translation_queue)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="Previous", command=self.previous_page).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Next", command=self.next_page).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Button(toolbar, text="-", width=3, command=self.zoom_out).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="+", width=3, command=self.zoom_in).pack(side=tk.LEFT, padx=(4, 10))
        self.page_label_var = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.page_label_var).pack(side=tk.LEFT)

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        pdf_frame = ttk.Frame(main)
        main.add(pdf_frame, weight=3)

        self.canvas = tk.Canvas(pdf_frame, background="#f2f2f2", highlightthickness=0, borderwidth=0)
        y_scroll = ttk.Scrollbar(pdf_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        x_scroll = ttk.Scrollbar(pdf_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        pdf_frame.rowconfigure(0, weight=1)
        pdf_frame.columnconfigure(0, weight=1)

        text_frame = ttk.Frame(main)
        main.add(text_frame, weight=2)
        qtheme.split_panes(main, 0.6)
        text_toolbar = ttk.Frame(text_frame)
        text_toolbar.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Label(text_toolbar, text="Selectable page text").pack(side=tk.LEFT)
        ttk.Button(text_toolbar, text="Translate selection", command=self.translate_selection).pack(side=tk.RIGHT)
        self.text = tk.Text(text_frame, height=12, width=40, wrap=tk.WORD, undo=False, **qtheme.TEXT_OPTIONS)
        text_scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        self.text.configure(yscrollcommand=text_scroll.set)
        self.text.pack(fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 4))
        text_scroll.place(in_=self.text, relx=1.0, rely=0, relheight=1.0, anchor=tk.NE)

        ttk.Label(text_frame, text="Translation").pack(anchor=tk.W, padx=8)
        self.translation_text = tk.Text(text_frame, wrap=tk.WORD, height=5, width=40, **qtheme.TEXT_OPTIONS)
        translation_scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.translation_text.yview)
        self.translation_text.configure(yscrollcommand=translation_scroll.set)
        self.translation_text.pack(fill=tk.BOTH, expand=False, padx=(8, 0), pady=(0, 8))
        translation_scroll.place(in_=self.translation_text, relx=1.0, rely=0, relheight=1.0, anchor=tk.NE)

    def get_page_count(self):
        try:
            with fitz.open(self.pdf_path) as doc:
                return len(doc)
        except Exception:
            return max(1, self.page_number)

    def zoom_in(self):
        self.zoom = min(4.0, self.zoom + 0.25)
        self.render_page()

    def zoom_out(self):
        self.zoom = max(0.5, self.zoom - 0.25)
        self.render_page()

    def previous_page(self):
        if self.page_number <= 1:
            return
        self.page_number -= 1
        self.render_page()

    def next_page(self):
        if self.page_number >= self.page_count:
            return
        self.page_number += 1
        self.render_page()

    def render_page(self):
        try:
            image_bytes, highlight_count, page_text = render_pdf_page_with_highlights(
                self.pdf_path,
                self.page_number,
                self.keyword,
                self.zoom,
            )
        except Exception as exc:
            messagebox.showerror("PDF viewer error", str(exc), parent=self)
            return

        encoded = base64.b64encode(image_bytes).decode("ascii")
        self.photo = tk.PhotoImage(master=self, data=encoded)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, self.photo.width(), self.photo.height()))
        self.page_label_var.set(f"{self.pdf_path.name}  |  page {self.page_number}/{self.page_count}  |  {self.keyword}")
        self.title(f"{self.pdf_path.name} - page {self.page_number}/{self.page_count} - {self.keyword}")
        self.render_selectable_text(page_text)

        if highlight_count == 0:
            self.canvas.create_text(
                20,
                20,
                anchor=tk.NW,
                text="No PDF text-position highlight found on this page.",
                fill="#a00000",
                font=("TkDefaultFont", 14, "bold"),
            )

    def render_selectable_text(self, page_text):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", page_text or "")
        self.text.tag_delete("keyword")
        keyword = normalize_text(self.keyword)
        if keyword:
            start = "1.0"
            while True:
                pos = self.text.search(keyword, start, tk.END, nocase=True)
                if not pos:
                    break
                end = f"{pos}+{len(keyword)}c"
                self.text.tag_add("keyword", pos, end)
                start = end
            self.text.tag_configure("keyword", background="#ffe66d")
        self.text.configure(state=tk.NORMAL)

    def translate_selection(self):
        try:
            selected = self.text.get(tk.SEL_FIRST, tk.SEL_LAST).strip()
        except tk.TclError:
            messagebox.showwarning("No selection", "Select text in the page text pane first.", parent=self)
            return
        if not selected:
            messagebox.showwarning("No selection", "Select text in the page text pane first.", parent=self)
            return

        self.translation_text.configure(state=tk.NORMAL)
        self.translation_text.delete("1.0", tk.END)
        self.translation_text.insert("1.0", "Translating with Ollama qwen2.5:14b...")
        self.translation_text.configure(state=tk.DISABLED)
        thread = threading.Thread(target=self.translate_with_ollama_worker, args=(selected,), daemon=True)
        thread.start()

    def translate_with_ollama_worker(self, selected):
        try:
            translation = translate_with_ollama(selected)
            self.translation_queue.put(("ok", translation))
        except Exception as exc:
            self.translation_queue.put(("error", str(exc)))

    def process_translation_queue(self):
        try:
            while True:
                status, payload = self.translation_queue.get_nowait()
                self.translation_text.configure(state=tk.NORMAL)
                self.translation_text.delete("1.0", tk.END)
                if status == "ok":
                    self.translation_text.insert("1.0", payload)
                else:
                    self.translation_text.insert("1.0", f"Translation failed: {payload}")
                self.translation_text.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self.process_translation_queue)


def render_pdf_page_with_highlights(pdf_path, page_number, keyword, zoom):
    keyword = normalize_text(keyword)
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_number - 1)
        page_text = page.get_text()
        quads = page.search_for(keyword, quads=True)

        if not quads:
            quads = page.search_for(keyword, quads=True, flags=fitz.TEXT_DEHYPHENATE)

        for quad in quads:
            annot = page.add_highlight_annot(quad)
            annot.set_colors(stroke=(1, 0.85, 0.05))
            annot.set_info({"title": "KWIC", "subject": keyword, "content": keyword})
            annot.update()

        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, annots=True)
        return pixmap.tobytes("png"), len(quads), page_text


def translate_with_ollama(text, model="qwen2.5:14b"):
    prompt = (
        "Translate the following text into clear English. Preserve names, dates, and technical terms where useful. "
        "Return only the translation.\n\n"
        f"{text}"
    )
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not reach local Ollama at http://127.0.0.1:11434.") from exc
    translation = data.get("response", "").strip()
    if not translation:
        raise RuntimeError("Ollama returned an empty translation.")
    return translation


def open_file_with_system_viewer(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])
