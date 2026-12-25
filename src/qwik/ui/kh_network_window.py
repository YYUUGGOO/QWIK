"""KH Coder compatible network window."""

import math
import tkinter as tk
from collections import Counter, defaultdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import numpy as np
from qwik import theme as qtheme
from qwik import khdraw as qkhdraw
from qwik import khlabels as qkhlabels
from qwik import khnet as qkhnet

from qwik.engine.khunits import _format_break, centrality_palette_for, KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, kh_edge_examples, kh_initial_colour, kh_numeric_variable, KH_PANEL_MARGINS_K, kh_unit_examples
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
    NODE_LABEL_FACTOR = 1.28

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
        net = self.kh["net"]
        shown_nodes, shown_edges = len(net.nodes), len(net.vertex_edges)
        # KH Coder: graph.density of the drawn graph (edges / possible pairs of its vertices)
        density = 2.0 * shown_edges / (shown_nodes * (shown_nodes - 1)) if shown_nodes > 1 else 0.0
        line = qkhdraw.info_line(
            shown_nodes, net.total_nodes, shown_edges, net.total_edges, density, net.threshold,
        )
        if self.kh_settings.get("split_source") == "kh":
            line = f"Words: KH Coder word splitting: {Path(self.kh_settings.get('morph_path') or '').name}. {line}"
        return line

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

    def _community_members(self, code):
        if code not in self.kh_color_cache:
            try:
                members = qkhnet.communities(self.kh["net"], code)
            except Exception as exc:  # shown, not silent
                LOGGER.exception("KH network communities failed")
                self.status_note = f"Communities failed: {exc}"
                members = [1] * len(self._vertex_names())
            self.kh_color_cache[code] = members
        return self.kh_color_cache[code]

    def _centrality(self, code):
        key = ("centrality", code)
        if key not in self.kh_color_cache:
            self.kh_color_cache[key] = [float(v) for v in qkhnet.centrality(self.kh["net"], code)]
        return self.kh_color_cache[key]

    def _positions(self):
        """Node positions 0..1 per axis, after the label step when Avoid overlap is on."""
        key = ("positions", bool(self.kh_avoid.get()))
        if key not in self.kh_pos_cache:
            self.kh_pos_cache[key] = qkhlabels.final_positions(
                self.kh["layout"], self._vertex_names(), self._plot_size(),
                avoid_overlap=bool(self.kh_avoid.get()),
            )
        return self.kh_pos_cache[key]

    def _correlations(self):
        """KH Coder's correlation (network.txt p4): Pearson of the edge's co-presence, and of each word's
        presence, with the variable; clamped to the limits; NaN where the R code gives NA."""
        choice = self.kh_settings.get("correlation", "None")
        if choice == "None":
            return None
        values = kh_numeric_variable(self.kh_units, choice)
        if values is None:
            messagebox.showwarning(
                "Correlation",
                f"{choice} is not numeric in every unit: choose Position or numeric headings.",
                parent=self,
            )
            return None
        y = [float(v) for v in values]
        matrix = self.kh["matrix"]
        net = self.kh["net"]
        present = matrix > 0
        edge_pos = []
        for vertex_i, vertex_j, _weight in net.vertex_edges:
            both = present[net.nodes[vertex_i]] & present[net.nodes[vertex_j]]
            edge_pos.append(qkhdraw.pearson([float(v) for v in both], y))
        if edge_pos and all(math.isnan(v) for v in edge_pos):
            edge_pos = [0.0 for _ in edge_pos]
        low = float(self.kh_settings.get("cor_var_min", -1))
        high = float(self.kh_settings.get("cor_var_max", 1))
        edge_pos = [qkhdraw.clamp_correlation(v, low, high) if not math.isnan(v) else v for v in edge_pos]
        finite = [v for v in edge_pos if not math.isnan(v)]
        lo_e, hi_e = (min(finite), max(finite)) if finite else (0.0, 0.0)
        node_pos = []
        for row in net.nodes:
            value = qkhdraw.pearson([float(v) for v in present[row]], y)
            if not math.isnan(value):
                value = min(hi_e, max(lo_e, value))
            node_pos.append(value)
        return node_pos, edge_pos, (lo_e, hi_e)

    # ------------------------------------------------------------- drawing
    def _node_colour(self, v, members, counts, levels, centrality, cor, degree, mode, grey):
        """(fill colour, or None for no-fill) of one word, as the ggplot2 colour scales give it."""
        if mode in KH_COMMUNITY_CODES:
            if counts[members[v]] <= 1:
                return "#FFFFFF"
            palette = qkhdraw.community_grey(levels) if grey else qkhdraw.community_palette(levels)
            return palette.get(members[v], "#FFFFFF")
        if mode in KH_CENTRALITY_CODES and centrality is not None:
            low, high = min(centrality), max(centrality)
            if grey:
                palette = [qkhdraw.grey(1 - 0.6 * i / 99) for i in range(100)]
            else:
                palette = qkhdraw.centrality_palette()
            return qkhdraw.palette_colour(palette, centrality[v], low, high)
        if mode == "Correlation" and cor is not None:
            node_value = cor[0][v]
            if math.isnan(node_value):
                return "#7F7F7F"
            lo_e, hi_e = cor[2]
            if grey:
                palette = [qkhdraw.grey(1 - i / 99) for i in range(100)]
            else:
                palette = qkhdraw.correlation_palette()
            return qkhdraw.palette_colour(palette, node_value, lo_e, hi_e)
        if mode in ("color", "grayscale") and self.kh.get("variables"):
            top = max(degree) + 1 if max(degree) else 1
            index = min(4, degree[v] * 5 // top)
            return qkhdraw.DEGREE_BASE[index]
        return "#FFFFFF"

    def draw_network(self, size=None):
        """Redraw the picture. ``size`` (width, height in pixels) overrides the canvas size, for tests."""
        canvas = self.canvas
        canvas.delete("all")
        self.kh_labels = {}
        self.kh_nodes_drawn = {}
        if size is None:
            cw, ch = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 300)
        else:
            cw, ch = size
        geo = qkhlabels.plot_geometry(self._plot_size())
        k, dpi = geo["k"], geo["dpi"]
        W, H = geo["width"], geo["height"]
        scale = min(cw / W, ch / H)
        off_x, off_y = (cw - W * scale) / 2, (ch - H * scale) / 2

        def canvas_xy(px, py):
            return off_x + px * scale, off_y + py * scale

        # 1.13 x 1.08 units (network.txt p4: xlim -0.065..1.065, ylim -0.04..1.04) at a fixed scale,
        # in the 78 % panel left of the legend. The margins are calibrated to the reference picture
        # a saved KH Coder network picture (node centres within 1 px); see KH_PANEL_MARGINS_K.
        legend_w = 0.22 * W
        panel_w = W - legend_w
        left_k, top_k, bottom_k = KH_PANEL_MARGINS_K
        unit = min((H - (top_k + bottom_k) * k) / 1.08, (panel_w - left_k * k) / 1.13)

        def pic(pos):
            return left_k * k + (pos[0] + 0.065) * unit, top_k * k + (1.04 - pos[1]) * unit

        net = self.kh["net"]
        names = self._vertex_names()
        n = len(names)
        positions = self._positions()
        coords = [pic(positions[v]) for v in range(n)]
        mode = self.kh_color.get()
        if self.kh.get("variables"):
            mode = "color"
        grey = bool(self.kh_gray.get())
        community = KH_COMMUNITY_CODES.get(mode)
        members = self._community_members(community) if community else [1] * n
        counts = Counter(members)
        levels = sorted({m for m in members if counts[m] > 1})
        centrality = self._centrality(KH_CENTRALITY_CODES[mode]) if mode in KH_CENTRALITY_CODES else None
        correlation = self._correlations() if mode == "Correlation" else None
        variable_flags = [names[v].startswith("<>") for v in range(n)]
        degree = [0] * n
        for vi, vj, _w in net.vertex_edges:
            degree[vi] += 1
            degree[vj] += 1
        if "mst" not in self.kh_pos_cache:
            try:
                self.kh_pos_cache["mst"] = list(qkhnet.mst_flags(net))
            except Exception as exc:
                LOGGER.exception("KH network MST failed")
                self.kh_pos_cache["mst"] = [False] * len(net.vertex_edges)
                self.status_note = f"MST failed: {exc}"
        mst = self.kh_pos_cache["mst"]
        edge_pct = self.kh_settings.get("edge_line_percent", 100) / 100.0
        node_pct = self.kh_settings.get("node_line_percent", 100) / 100.0
        transparent = bool(self.kh_settings.get("transparent", True))

        # word sizes (ggplot2 scale_size_area)
        small = bool(self.kh_smaller.get())
        bubble = bool(self.kh_bubble.get())
        bubble_pct = self.kh_settings.get("bubble_percent", 100)
        frequencies = [float(net.frequencies[net.nodes[v]]) for v in range(n)]
        word_ids = [v for v in range(n) if not variable_flags[v]]
        word_sizes = qkhdraw.word_sizes(
            [frequencies[v] for v in word_ids], bubble=bubble, bubble_percent=bubble_pct, small=small,
        )
        sizes = {v: word_sizes[i] for i, v in enumerate(word_ids)}
        vv = 6.2 if small else 20.0
        fmax = max((frequencies[v] for v in word_ids), default=0.0)

        # edges (geom_edges), in KH Coder's order: MST highlight, else darker lines, else colour
        weights = [w for _vi, _vj, w in net.vertex_edges] or [1.0]
        wmin, wmax = min(weights), max(weights)
        edge_colour = "#ADADAD" if small else "#8C8C8C"
        if mode == "None":
            edge_colour = "#666666"
        corr_edges = correlation[1] if correlation else None
        def edge_px(size):
            # ggplot2 size (mm) of a line in picture pixels, scaled to the window
            return size * qkhdraw.PT * (dpi / 96.0) * edge_pct * scale

        base_width = edge_px(0.4)
        for index, (vi, vj, weight) in enumerate(net.vertex_edges):
            x1, y1 = canvas_xy(*coords[vi])
            x2, y2 = canvas_xy(*coords[vj])
            frac = (weight - wmin) / (wmax - wmin) if wmax > wmin else 1.0
            width = base_width
            colour = edge_colour
            if corr_edges is not None:
                width = edge_px(0.6)
                value = corr_edges[index]
                if math.isnan(value):
                    colour = "#7F7F7F"
                else:
                    lo_e, hi_e = correlation[2]
                    palette = [qkhdraw.grey(1 - i / 99) for i in range(100)] if grey else qkhdraw.correlation_palette()
                    colour = qkhdraw.palette_colour(palette, value, lo_e, hi_e)
                if grey:
                    canvas.create_line(x1, y1, x2, y2, fill="#000000", width=max(0.5, edge_px(1.5)))
                    width = edge_px(1.0)
            elif self.kh_mst.get() and index < len(mst):
                colour = qkhdraw.blend("#1A1A1A", 1.0 if mst[index] else 0.3)
            elif self.kh_darker.get():
                colour = qkhdraw.blend("#1A1A1A", 0.2 + 0.8 * frac)
            dash = ()
            if community and members[vi] != members[vj]:
                dash = (max(1, round(2 * scale)), max(1, round(3 * scale)))
            canvas.create_line(x1, y1, x2, y2, fill=colour, width=max(0.5, width), dash=dash)

        # nodes: full disc (alpha 0.62), inner disc (size * 0.41, alpha 0.85), border (stroke 0.5)
        alpha_full = 0.62 if transparent else 1.0
        border_colour = "#333333" if transparent else "#666666"
        if mode == "None" or (correlation is not None and grey):
            border_colour = "#000000"
        border_width = max(0.5, 0.5 * node_pct * qkhdraw.STROKE_PX * (dpi / 96.0) * scale)
        if transparent:
            border_colour = qkhdraw.blend(border_colour, alpha_full)
        cor_nodes = correlation[0] if correlation else None
        for v in range(n):
            x, y = canvas_xy(*coords[v])
            if variable_flags[v]:
                diam = qkhdraw.node_diameter_px(vv, 0.5, k) * scale
                side = 0.886227 * diam / 2
                fill = qkhdraw.blend("#FB8072", 0.8)
                canvas.create_rectangle(x - side, y - side, x + side, y + side, fill=fill, outline="#7F7F7F")
                self.kh_nodes_drawn[v] = (x, y, side)
                self._label(v, names[v], x, y, side, small)
                continue
            fill_colour = self._node_colour(v, members, counts, levels, centrality,
                                            (cor_nodes, correlation[1], correlation[2]) if correlation else None,
                                            degree, mode, grey)
            size = sizes[v]
            diam = qkhdraw.node_diameter_px(size, 0.5, k) * scale
            radius = diam / 2
            full = qkhdraw.blend(fill_colour, alpha_full) if fill_colour != "#FFFFFF" else "#FFFFFF"
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=full, outline="")
            if fill_colour != "#FFFFFF":
                core_r = qkhdraw.node_diameter_px(qkhdraw.core_size(size), 0.5, k) * scale / 2
                core = qkhdraw.blend(fill_colour, 0.85, base=full)
                canvas.create_oval(x - core_r, y - core_r, x + core_r, y + core_r, fill=core, outline="")
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, outline=border_colour,
                               width=border_width, fill="")
            self.kh_nodes_drawn[v] = (x, y, radius)
            self._label(v, names[v], x, y, radius, small)

        self._draw_node_labels(scale, unit, k, small)
        if self.kh_show_coef.get():
            self._draw_coefficients(net, coords, canvas_xy, scale, k)
        word_freqs = [frequencies[v] for v in word_ids]
        legend_args = (W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, counts, levels,
                       centrality, correlation, word_freqs, bubble, wmin, wmax, grey)
        # long lists (many subgraphs) are squeezed so the legend stays inside the picture
        natural = self._draw_legends(*legend_args, dry=True)
        available = 0.96 * H
        squeeze = min(1.0, available / natural) if natural > 0 else 1.0
        self._draw_legends(*legend_args, squeeze=squeeze)

    # label and text helpers ---------------------------------------------
    @staticmethod
    def _font_family():
        import tkinter.font as tkfont

        available = set(tkfont.families())
        for family in ("Meiryo UI", "Yu Gothic UI", "Hiragino Sans", "Noto Sans CJK JP", "MS Gothic"):
            if family in available:
                return family
        return "TkDefaultFont"

    def _font(self, px_em, bold=False):
        """Tk font of a pixel em size (negative sizes are pixels)."""
        size = max(6, int(round(px_em)))
        return (self._font_family(), -size, "bold" if bold else "normal")

    def _label(self, index, text, x, y, radius, small):
        self.kh_labels[index] = {"text": text.replace("<>", "", 1) if text.startswith("<>") else text,
                                 "x": x, "y": y, "radius": radius, "small": small}

    def _draw_node_labels(self, scale, unit, k, small):
        font_percent = self.kh_settings.get("font_percent", 100) / 100.0
        em = 4 * font_percent * qkhdraw.PT * k * self.NODE_LABEL_FACTOR * scale
        font = self._font(em, bool(self.kh_settings.get("bold")))
        grey_box = bool(self.kh_gray.get()) and not small and self.kh_color.get() in (
            set(KH_COMMUNITY_CODES) | {"Correlation"})
        for index in sorted(self.kh_labels):
            item = self.kh_labels[index]
            # ggplot centres the glyph box on the node; Tk centres the line box, which sits about
            # 0.2 em lower for CJK text (measured against the reference picture)
            lift = 0.2 * em
            if item["small"]:
                x = item["x"] + 0.015 * unit * scale
                y = item["y"] - 0.01875 * unit * scale - lift
                anchor = "w"
            else:
                x, y, anchor = item["x"], item["y"] - lift, "center"
            if grey_box:
                import tkinter.font as tkfont

                measure = tkfont.Font(root=self, font=font)
                w, h = measure.measure(item["text"]), measure.metrics("linespace")
                self.canvas.create_rectangle(x - w / 2 - 2, y - h / 2, x + w / 2 + 2, y + h / 2,
                                             fill="#FFFFFF", outline="")
            self.canvas.create_text(x, y, text=item["text"], anchor=anchor, font=font, fill="#000000")

    def _draw_coefficients(self, net, coords, canvas_xy, scale, k):
        em = 3.5 * qkhdraw.PT * k * scale
        font = self._font(em)
        for vi, vj, weight in net.vertex_edges:
            x1, y1 = canvas_xy(*coords[vi])
            x2, y2 = canvas_xy(*coords[vj])
            self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=qkhdraw.coefficient_text(weight),
                                    fill="#000080", font=font)

    # legends (ggplot2 guides, right 22 %) -------------------------------
    def _draw_legends(self, W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, counts, levels,
                      centrality, correlation, frequencies, bubble, wmin, wmax, grey, squeeze=1.0, dry=False):
        """Legends in KH Coder's order. ``dry`` returns the total height; ``squeeze`` shrinks rows and gaps
        so that a long list (many subgraphs) still fits the picture."""
        canvas = self.canvas
        title_px = 11 * k
        text_px = 11 * k
        blocks = []   # (height in picture px, draw function(top_y_picture))
        x_left = panel_w + 0.09 * legend_w
        col_gap = 0.052 * W

        def text(x, y, value, px, bold=False):
            canvas.create_text(off_x + x * scale, off_y + y * scale, text=value, anchor="w",
                               font=self._font(px * scale, bold), fill="#000000")

        row_h = 23 * k / 1.25 * squeeze
        if mode in KH_COMMUNITY_CODES and levels:
            palette = qkhdraw.community_grey(levels) if grey else qkhdraw.community_palette(levels)
            rows = (len(levels) + 1) // 2
            height = title_px * 1.4 + rows * row_h + 6 * k

            def draw_subgraph(top, palette=palette):
                text(x_left, top, "Subgraph:", title_px, bold=True)
                for index, number in enumerate(levels):
                    column, row = index // rows, index % rows
                    kx = x_left + column * col_gap
                    ky = top + title_px * 1.4 + row * row_h
                    side = 11.2 * k
                    canvas.create_rectangle(off_x + kx * scale, off_y + ky * scale,
                                            off_x + (kx + side) * scale, off_y + (ky + side) * scale,
                                            fill=palette[number], outline="#000000")
                    text(kx + side + 5 * k, ky, f"{number:02d}", text_px)
            blocks.append((height, draw_subgraph))
        if mode in KH_CENTRALITY_CODES and centrality:
            low, high = min(centrality), max(centrality)
            blocks.append(self._colour_block("Centrality:", centrality_palette_for(grey), low, high, title_px,
                                             text, k, x_left, scale, off_x, off_y, squeeze))
        if correlation is not None:
            lo_e, hi_e = correlation[2]
            palette = [qkhdraw.grey(1 - i / 99) for i in range(100)] if grey else qkhdraw.correlation_palette()
            blocks.append(self._colour_block("Correlation:", palette, lo_e, hi_e, title_px, text, k, x_left,
                                             scale, off_x, off_y, squeeze))
        if self.kh_darker.get():
            breaks = qkhdraw.legend_breaks(wmin, wmax)
            height = title_px * 1.4 + len(breaks) * row_h

            def draw_coefficient(top, breaks=breaks):
                text(x_left, top, "Coefficient:", title_px, bold=True)
                for index, value in enumerate(breaks):
                    ky = top + title_px * 1.4 + index * row_h
                    alpha = 0.2 + 0.8 * ((value - wmin) / (wmax - wmin) if wmax > wmin else 1.0)
                    colour = qkhdraw.blend("#1A1A1A", alpha)
                    canvas.create_line(off_x + x_left * scale, off_y + (ky + 6 * k) * scale,
                                       off_x + (x_left + 30 * k) * scale, off_y + (ky + 6 * k) * scale,
                                       fill=colour, width=max(0.5, 1.5 * scale))
                    text(x_left + 36 * k, ky, _format_break(value, breaks), text_px)
            blocks.append((height, draw_coefficient))
        elif self.kh_mst.get():
            height = title_px * 1.4 + 2 * row_h

            def draw_edge(top):
                text(x_left, top, "Edge:", title_px, bold=True)
                for index, (label, alpha) in enumerate((("MST", 1.0), ("non-MST", 0.3))):
                    ky = top + title_px * 1.4 + index * row_h
                    canvas.create_line(off_x + x_left * scale, off_y + (ky + 6 * k) * scale,
                                       off_x + (x_left + 30 * k) * scale, off_y + (ky + 6 * k) * scale,
                                       fill=qkhdraw.blend("#1A1A1A", alpha), width=max(0.5, 1.5 * scale))
                    text(x_left + 36 * k, ky, label, text_px)
            blocks.append((height, draw_edge))
        fmax = max(frequencies, default=0.0)
        if bubble and fmax > 0:
            breaks = qkhdraw.legend_breaks(min(frequencies), fmax)
            max_size = 30.0 * self.kh_settings.get("bubble_percent", 100) / 100.0
            diameters = [qkhdraw.node_diameter_px(max_size * math.sqrt(b / fmax), 0.5, k) * squeeze for b in breaks]
            heights = [max(row_h, d + 6 * k) for d in diameters]
            height = title_px * 1.4 + sum(heights)

            def draw_frequency(top, breaks=breaks, diameters=diameters, heights=heights):
                text(x_left, top, "Frequency:", title_px, bold=True)
                ky = top + title_px * 1.4
                for value, diam, h in zip(breaks, diameters, heights):
                    cx, cy = x_left + diam / 2, ky + h / 2
                    r = diam / 2
                    canvas.create_oval(off_x + (cx - r) * scale, off_y + (cy - r) * scale,
                                       off_x + (cx + r) * scale, off_y + (cy + r) * scale,
                                       outline="#000000", width=max(0.5, 0.886 * scale))
                    text(x_left + diam + 8 * k, cy - text_px / 2, _format_break(value, breaks), text_px)
                    ky += h
            blocks.append((height, draw_frequency))
        gap = 14 * k * squeeze
        total = sum(h for h, _f in blocks) + gap * max(0, len(blocks) - 1)
        if dry:
            return total
        top = (H - total) / 2
        for height, draw in blocks:
            draw(top)
            top += height + gap
        return total

    def _colour_block(self, title, palette, low, high, title_px, text, k, x_left, scale, off_x, off_y, squeeze=1.0):
        """Vertical colour bar with labels at the breaks inside the range."""
        bar_h = 5 * 16 * k * squeeze
        height = title_px * 1.4 + bar_h + 6 * k
        breaks = qkhdraw.legend_breaks(low, high)

        def draw(top):
            text(x_left, top, title, title_px, bold=True)
            y0 = top + title_px * 1.4
            bar_w = 18 * k
            steps = len(palette)
            for index, colour in enumerate(palette):
                y_a = y0 + bar_h * (steps - 1 - index) / steps
                y_b = y0 + bar_h * (steps - index) / steps
                canvas = self.canvas
                canvas.create_rectangle(off_x + x_left * scale, off_y + y_a * scale,
                                        off_x + (x_left + bar_w) * scale, off_y + (y_b + 0.5) * scale,
                                        fill=colour, outline=colour)
            for value in breaks:
                if high > low:
                    frac = (value - low) / (high - low)
                else:
                    frac = 0.5
                yy = y0 + bar_h * (1 - frac)
                text(x_left + bar_w + 4 * k, yy - title_px / 2, _format_break(value, breaks), title_px)

        return height, draw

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
