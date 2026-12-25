"""Analysis dashboard window."""

import math
import re
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme

from qwik.engine.concordance import term_collocates
from qwik.engine.frequency import document_term_matrix, grouped_documents, pos_profiles, script_profiles, similarity_points, term_frequencies, timeline_counts
from qwik.engine.tokens import page_tokens, POS_CATEGORIES


class AnalysisDashboardWindow(tk.Toplevel):
    PALETTE = list(qtheme.CATEGORICAL)

    def __init__(self, parent, pages, term, join_rules, excluded_words, pos_filter):
        super().__init__(parent)
        self.title("Analysis dashboard")
        qtheme.dialog_size(self, 1240, 840, 700, 420)
        self.pages = pages
        self.term = term
        self.join_rules = join_rules
        self.excluded_words = excluded_words
        self.pos_filter = pos_filter
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def set_canvas_scrollregion(self, canvas, width, height):
        canvas.configure(scrollregion=(0, 0, max(width, canvas.winfo_width()), max(height, canvas.winfo_height())))

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_SM, pady=qtheme.SP_SM)
        self.add_overview_tab(notebook)
        self.add_term_frequency_tab(notebook)
        self.add_kwic_heatmap_tab(notebook)
        self.add_collocate_tab(notebook)
        self.add_script_profile_tab(notebook)
        self.add_pos_profile_tab(notebook)
        self.add_ego_network_tab(notebook)
        self.add_document_term_tab(notebook)
        self.add_timeline_tab(notebook)
        self.add_similarity_tab(notebook)

    def canvas_tab(self, notebook, title):
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title)
        canvas = tk.Canvas(frame, background=qtheme.SURFACE, highlightthickness=0, borderwidth=0)
        y_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
        x_scroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=canvas.xview)
        canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set, scrollregion=(0, 0, 1200, 800))
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        canvas.bind("<MouseWheel>", lambda event, item=canvas: item.yview_scroll(int(-1 * (event.delta / 120)), "units"))
        canvas.bind("<Shift-MouseWheel>", lambda event, item=canvas: item.xview_scroll(int(-1 * (event.delta / 120)), "units"))
        return frame, canvas

    def add_overview_tab(self, notebook):
        outer = ttk.Frame(notebook)
        notebook.add(outer, text="Overview")
        canvas = tk.Canvas(outer, background=qtheme.SURFACE, highlightthickness=0, borderwidth=0)
        y_scroll = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        x_scroll = ttk.Scrollbar(outer, orient=tk.HORIZONTAL, command=canvas.xview)
        frame = ttk.Frame(canvas, padding=12, style="CardBody.TFrame")
        window_id = canvas.create_window((0, 0), window=frame, anchor=tk.NW)
        canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        frame.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window_id, width=max(event.width, 900)))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"))
        canvas.bind("<Shift-MouseWheel>", lambda event: canvas.xview_scroll(int(-1 * (event.delta / 120)), "units"))
        docs = grouped_documents(self.pages)
        token_total = 0
        for page in self.pages:
            token_total += len(page_tokens(page, self.join_rules, self.excluded_words, self.pos_filter))
        rows = [
            ("Documents", len(docs)),
            ("Text units/pages", len(self.pages)),
            ("Tokens", token_total),
            ("Current term", self.term or "(none)"),
            ("Tokenizer POS filter", ", ".join(self.pos_filter or [])),
        ]
        for index, (label, value) in enumerate(rows):
            ttk.Label(frame, text=label, style="CardHeading.TLabel").grid(row=index, column=0, sticky=tk.W, pady=6)
            ttk.Label(frame, text=str(value), style="Card.TLabel", wraplength=720).grid(
                row=index, column=1, sticky=tk.W, pady=6, padx=(12, 0))

    def add_term_frequency_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Term Frequency")
        rows = term_frequencies(self.pages, 30, self.join_rules, self.excluded_words, self.pos_filter)
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, "Top Terms"))

    def add_kwic_heatmap_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "KWIC Heatmap")
        data = self.kwic_heatmap_data()
        canvas.after(100, lambda: self.draw_heatmap(canvas, data, "Document Positions"))

    def add_collocate_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Collocates")
        if not self.term:
            canvas.after(100, lambda: canvas.create_text(20, 20, anchor=tk.NW, text="Enter a search term to show collocates."))
            return
        _count, rows = term_collocates(self.pages, self.term, window=8, limit=25, pos_filter=self.pos_filter, excluded_words=self.excluded_words)
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, f"Collocates for {self.term}"))

    def add_script_profile_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Scripts")
        rows = script_profiles(self.pages)
        canvas.after(100, lambda: self.draw_stacked_bars(canvas, rows, ["Kanji", "Hiragana", "Katakana", "Latin", "Number", "Other"], "Script Profile"))

    def add_pos_profile_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "POS")
        rows = pos_profiles(self.pages, self.join_rules, self.excluded_words)
        canvas.after(100, lambda: self.draw_stacked_bars(canvas, rows, POS_CATEGORIES, "POS Distribution"))

    def add_ego_network_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Ego Network")
        if not self.term:
            canvas.after(100, lambda: canvas.create_text(20, 20, anchor=tk.NW, text="Enter a search term to show ego network."))
            return
        _count, collocates = term_collocates(self.pages, self.term, window=8, limit=20, pos_filter=self.pos_filter, excluded_words=self.excluded_words)
        canvas.after(100, lambda: self.draw_ego_network(canvas, self.term, collocates))

    def add_document_term_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Doc-Term Heatmap")
        terms, doc_counts = document_term_matrix(self.pages, 25, self.pos_filter, self.excluded_words)
        canvas.after(100, lambda: self.draw_doc_term_heatmap(canvas, terms, doc_counts))

    def add_timeline_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Timeline")
        rows = timeline_counts(self.pages, self.term or None)
        label = f"Timeline for {self.term}" if self.term else "Documents by Year"
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, label))

    def add_similarity_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Similarity Map")
        points = similarity_points(self.pages, 50, self.pos_filter, self.excluded_words)
        canvas.after(100, lambda: self.draw_similarity_map(canvas, points))

    def draw_bar_chart(self, canvas, rows, title):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 700)
        height = max(canvas.winfo_height(), 90 + max(len(rows), 1) * 34)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        if not rows:
            canvas.create_text(20, 55, anchor=tk.NW, text="No data.")
            return
        max_value = max(value for _label, value in rows) or 1
        top = 60
        bar_height = max(12, min(24, (height - top - 20) / len(rows) - 4))
        label_width = 220
        for index, (label, value) in enumerate(rows):
            y = top + index * (bar_height + 4)
            bar_width = (width - label_width - 80) * (value / max_value)
            canvas.create_text(10, y + bar_height / 2, anchor=tk.W, text=str(label)[:34])
            canvas.create_rectangle(label_width, y, label_width + bar_width, y + bar_height, fill="#4e79a7", outline="")
            canvas.create_text(label_width + bar_width + 6, y + bar_height / 2, anchor=tk.W, text=str(value))

    def draw_heatmap(self, canvas, data, title):
        canvas.delete("all")
        cell = 24
        width = max(canvas.winfo_width(), 260 + 10 * cell)
        height = max(canvas.winfo_height(), 90 + max(len(data), 1) * cell)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        if not data:
            canvas.create_text(20, 55, anchor=tk.NW, text="No current search term or no matches.")
            return
        x0, y0 = 220, 60
        max_value = max(max(row) for _title, row in data) or 1
        for col in range(10):
            canvas.create_text(x0 + col * cell + cell / 2, y0 - 12, text=str(col + 1))
        for row_index, (title, row) in enumerate(data):
            y = y0 + row_index * cell
            canvas.create_text(10, y + cell / 2, anchor=tk.W, text=title[:32])
            for col, value in enumerate(row):
                intensity = int(255 - 180 * (value / max_value))
                color = f"#{intensity:02x}{intensity:02x}ff"
                canvas.create_rectangle(x0 + col * cell, y, x0 + (col + 1) * cell, y + cell, fill=color, outline="#dddddd")

    def draw_stacked_bars(self, canvas, rows, categories, title):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 800)
        height = max(canvas.winfo_height(), 90 + min(len(rows), 30) * 30)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        y = 60
        for row_index, (doc_title, counts) in enumerate(rows[:30]):
            total = sum(counts.values()) or 1
            x = 220
            canvas.create_text(10, y + 10, anchor=tk.W, text=doc_title[:32])
            for index, category in enumerate(categories):
                value = counts.get(category, 0)
                if not value:
                    continue
                w = (width - 280) * (value / total)
                canvas.create_rectangle(x, y, x + w, y + 20, fill=self.PALETTE[index % len(self.PALETTE)], outline="")
                x += w
            y += 26

    def draw_ego_network(self, canvas, term, collocates):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 900)
        height = max(canvas.winfo_height(), 700)
        self.set_canvas_scrollregion(canvas, width, height)
        cx, cy = width / 2, height / 2
        canvas.create_oval(cx - 36, cy - 36, cx + 36, cy + 36, fill="#4e79a7", outline="#333333")
        canvas.create_text(cx, cy, text=term, fill="white")
        max_count = max((count for _word, count in collocates), default=1)
        radius = min(width, height) * 0.36
        for index, (word, count) in enumerate(collocates):
            angle = 2 * math.pi * index / max(len(collocates), 1)
            x, y = cx + math.cos(angle) * radius, cy + math.sin(angle) * radius
            canvas.create_line(cx, cy, x, y, fill="#9ab")
            size = 10 + 20 * (count / max_count)
            canvas.create_oval(x - size, y - size, x + size, y + size, fill="#f28e2b", outline="#333333")
            canvas.create_text(x, y + size + 12, text=word)

    def draw_doc_term_heatmap(self, canvas, terms, doc_counts):
        data = []
        for title, counts in doc_counts[:35]:
            data.append((title, [counts[term] for term in terms[:20]]))
        self.draw_heatmap(canvas, data, "Document-Term Heatmap")

    def draw_similarity_map(self, canvas, points):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 1000)
        height = max(canvas.winfo_height(), 700)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text="Similarity Map", font=("TkDefaultFont", 14, "bold"))
        if not points:
            canvas.create_text(20, 55, anchor=tk.NW, text="No data.")
            return
        for title, x_norm, y_norm in points:
            x = 80 + x_norm * (width - 160)
            y = 70 + y_norm * (height - 140)
            canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#59a14f", outline="#333333")
            canvas.create_text(x + 10, y, anchor=tk.W, text=title[:28])

    def kwic_heatmap_data(self):
        if not self.term:
            return []
        pattern = re.compile(re.escape(self.term), re.IGNORECASE)
        rows = []
        for doc in grouped_documents(self.pages):
            text = doc["text"]
            if not text:
                continue
            buckets = [0] * 10
            for match in pattern.finditer(text):
                bucket = min(9, int((match.start() / max(len(text), 1)) * 10))
                buckets[bucket] += 1
            if any(buckets):
                rows.append((doc["title"], buckets))
        return rows[:35]
