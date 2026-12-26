"""KH Coder compatible network window."""

import math
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import numpy as np
from qwik import theme as qtheme
from qwik.engine import api as qapi
from qwik.engine import khplot as qkhplot

from qwik.engine.khunits import KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, kh_edge_examples, kh_initial_colour, kh_unit_examples
from qwik.engine.records import CooccurrenceEdge, LOGGER
from qwik.ui.common import _discard_kh_window
from qwik.ui.network_window import CooccurrenceWindow, EdgeExamplesWindow, NodeExamplesWindow


class KHNetworkWindow(CooccurrenceWindow):
    """Result of the KH Coder-compatible network, drawn as KH Coder's ggplot2 picture (network.txt).

    Layout and the label step are computed once in the worker thread; the picture is redrawn on the
    canvas in KH Coder's pixel space (width 4/3 of the plot size) and scaled evenly to the window."""

    # Word labels: 4 * font_size * .pt, times dpi / 72, times 1.28. The factor is measured on the
    # reference picture (沖縄: 34 px of ink, 36 px advance); the source of it is not in the R code we have.
    # Coefficient labels (3.5 * .pt) already match the reference without it.
    NODE_LABEL_FACTOR = qkhplot.NODE_LABEL_FACTOR

    def __init__(self, parent, title, pages, result):
        self.kh = result
        self.kh_units = result.get("units", [])
        self.kh_pos_cache = {}
        self.kh_color_cache = {}
        self.kh_labels = {}
        self.kh_nodes_drawn = {}
        net = result["net"]
        names = result["names"]
        matrix = result["matrix"]
        settings = result["settings"]
        self.kh_settings = settings

        method_label = settings["method"]
        edges = []
        for vertex_i, vertex_j, weight in net.vertex_edges:
            row_i, row_j = net.nodes[vertex_i], net.nodes[vertex_j]
            pair = int(np.count_nonzero((matrix[row_i] > 0) & (matrix[row_j] > 0)))
            edges.append(CooccurrenceEdge(names[row_i], names[row_j], float(weight), pair, method_label))
        frequencies = {names[row]: freq for row, freq in enumerate(net.frequencies)}
        metadata = {
            "metric": method_label,
            "unit": settings["unit"],
            "unit_count": len(self.kh_units) or result.get("unit_count", 0),
            "candidate_count": len(names),
            "display_terms": [names[net.nodes[v]] for v in range(len(net.nodes))],
        }
        min_score = min((edge.score for edge in edges), default=0.0)
        super().__init__(
            parent, title, pages, edges, frequencies, metadata, min_score,
            mst_highlight=settings["mst_highlight"], mst_only=False, small_nodes=settings["smaller_nodes"],
        )
        self.kh_show_coef = tk.BooleanVar(value=settings["show_coef"])
        self.kh_darker = tk.BooleanVar(value=settings["darker_lines"])
        self.kh_bubble = tk.BooleanVar(value=settings["bubble"])
        self.kh_smaller = tk.BooleanVar(value=settings["smaller_nodes"])
        self.kh_gray = tk.BooleanVar(value=settings["grayscale"])
        self.kh_mst = tk.BooleanVar(value=settings["mst_highlight"])
        self.kh_avoid = tk.BooleanVar(value=settings.get("avoid_overlap", True))
        self.kh_color = tk.StringVar(value=kh_initial_colour(settings))
        self._drop_base_mst_checkbox()
        self._build_kh_controls()
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        if result.get("note"):
            self.status_note = result["note"]
            LOGGER.warning("KH network: %s", result["note"])

    def close_window(self):
        self._discard()

    # ------------------------------------------------------------- toolbar
    def _drop_base_mst_checkbox(self):
        for widget in self.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.Checkbutton) and str(child.cget("text")) == "Minimum spanning tree only":
                    child.destroy()

    def _build_kh_controls(self):
        main = [child for child in self.winfo_children() if isinstance(child, ttk.PanedWindow)][0]
        info_bar = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, 0))
        info_bar.pack(fill=tk.X, before=main)
        self.kh_info_label = ttk.Label(info_bar, text=self._info_line(), style="Muted.TLabel", justify=tk.LEFT)
        self.kh_info_label.pack(side=tk.LEFT, fill=tk.X)
        qtheme.follow_width(self.kh_info_label, info_bar, inset=2 * qtheme.SP_SM)
        bar = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, qtheme.SP_XS))
        bar.pack(fill=tk.X, before=main)
        ttk.Label(bar, text="Colour:").pack(side=tk.LEFT, padx=(0, qtheme.SP_XS))
        values = list(KH_COMMUNITY_CODES) + list(KH_CENTRALITY_CODES) + ["None"]
        if self.kh_settings.get("correlation", "None") != "None":
            values.insert(0, "Correlation")
        if self.kh.get("variables"):
            values = ["color", "grayscale"]
            self.kh_color.set("color")
        box = ttk.Combobox(bar, textvariable=self.kh_color, values=values, state="readonly", width=24)
        box.pack(side=tk.LEFT)
        box.bind("<<ComboboxSelected>>", lambda _e: self.draw_network())
        checks = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, qtheme.SP_XS))
        checks.pack(fill=tk.X, before=main)
        for index, (text, var) in enumerate((("Show coef.", self.kh_show_coef), ("Darker lines", self.kh_darker),
                          ("Bubble plot", self.kh_bubble), ("Smaller nodes", self.kh_smaller),
                          ("Grayscale", self.kh_gray), ("MST", self.kh_mst), ("Avoid overlap", self.kh_avoid))):
            ttk.Checkbutton(checks, text=text, variable=var, command=self._on_option_changed).grid(
                row=index // 4, column=index % 4, sticky=tk.W, padx=(0, qtheme.SP_MD), pady=qtheme.SP_XS)

    def _info_line(self):
        """KH Coder's information line (engine/api.network_info_line)."""
        return qapi.network_info_line(self.kh)

    def _uses_kh_file(self):
        return self.kh_settings.get("split_source") == "kh"

    def show_node_examples(self, term):
        if not self._uses_kh_file():
            return super().show_node_examples(term)
        NodeExamplesWindow(self, term, kh_unit_examples(self.kh_units, term))

    def show_selected_edge_examples(self, _event=None):
        if not self._uses_kh_file():
            return super().show_selected_edge_examples(_event)
        selection = self.tree.selection()
        if not selection:
            return
        index = self.edge_item_ids.get(selection[0])
        if index is None:
            return
        edge = self.edges[index]
        EdgeExamplesWindow(self, edge, kh_edge_examples(self.kh_units, edge.left, edge.right))

    def _on_option_changed(self):
        self.kh_info_label.configure(text=self._info_line())
        self.draw_network()

    # ------------------------------------------------------------- data
    def _vertex_names(self):
        net = self.kh["net"]
        return [self.kh["names"][net.nodes[v]] for v in range(len(net.nodes))]

    def _plot_size(self):
        return int(self.kh_settings.get("plot_size", 640))

    def _plot_size(self):
        return int(self.kh_settings.get("plot_size", 640))

    # ------------------------------------------------------------- drawing
    def _picture_options(self):
        """The tick boxes and the colour choice, as the picture reads them (engine/khplot.py)."""
        return qkhplot.PictureOptions(
            choice=self.kh_color.get(), show_coef=bool(self.kh_show_coef.get()), darker=bool(self.kh_darker.get()),
            bubble=bool(self.kh_bubble.get()), small=bool(self.kh_smaller.get()), grey=bool(self.kh_gray.get()),
            mst_line=bool(self.kh_mst.get()), avoid_overlap=bool(self.kh_avoid.get()),
            font_family=self._font_family(),
        )

    def _measure_text(self, text, font):
        """(width, line height) of a text in a Tk font, for the picture's label boxes."""
        import tkinter.font as tkfont

        measure = tkfont.Font(root=self, font=font)
        return measure.measure(text), measure.metrics("linespace")

    @staticmethod
    def _font_family():
        import tkinter.font as tkfont

        available = set(tkfont.families())
        for family in ("Meiryo UI", "Yu Gothic UI", "Hiragino Sans", "Noto Sans CJK JP", "MS Gothic"):
            if family in available:
                return family
        return "TkDefaultFont"

    def draw_network(self, size=None):
        """Redraw the picture. ``size`` (width, height in pixels) overrides the canvas size, for tests.
        The drawing itself is engine/khplot.py, the same code that writes the image files."""
        canvas = self.canvas
        canvas.delete("all")
        if size is None:
            cw, ch = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 300)
        else:
            cw, ch = size
        notes, warnings = [], []
        options = self._picture_options()
        data = qkhplot.prepare_picture(self.kh, options, self.kh_pos_cache, self.kh_color_cache, notes, warnings)
        for note in notes:
            self.status_note = note
        for title, text in warnings:
            messagebox.showwarning(title, text, parent=self)
        drawn = qkhplot.draw_picture(canvas, data, options, cw, ch, self._measure_text)
        self.kh_labels = drawn.labels
        self.kh_nodes_drawn = drawn.nodes

    def _discard(self):
        """Close on the main thread and free the Tk variables now (see _discard_kh_window)."""
        _discard_kh_window(self, "_draw_after_id")

    def _on_canvas_click(self, event):
        best, best_dist = None, None
        for index, (x, y, radius) in self.kh_nodes_drawn.items():
            dist = math.hypot(event.x - x, event.y - y)
            if dist <= max(radius, 8) and (best_dist is None or dist < best_dist):
                best, best_dist = index, dist
        if best is not None:
            name = self._vertex_names()[best]
            self.show_node_examples(name)

    def visible_edges(self):
        return self.edges
