"""QWIK co-occurrence network window and its example windows."""

import csv
import html
import json
import math
import queue
import re
import threading
import time
import tkinter as tk
from collections import Counter, defaultdict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from qwik import theme as qtheme

from qwik.engine.concordance import result_document_author, result_document_title
from qwik.engine.cooccurrence import cooccurrence_edge_examples
from qwik.engine.records import LOGGER


try:
    import networkx as nx
except ImportError:
    nx = None


class CooccurrenceWindow(tk.Toplevel):
    PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc949", "#9c755f"]

    def __init__(
        self,
        parent,
        title,
        pages,
        edges,
        node_weights,
        metadata,
        min_score,
        color_mode="Modularity communities",
        edge_width=False,
        edge_labels=False,
        mst_highlight=True,
        mst_only=False,
        small_nodes=False,
    ):
        super().__init__(parent)
        self.title(f"{metadata['metric']} co-occurrence - {title}")
        qtheme.dialog_size(self, 1240, 860, 800, 480)
        self.pages = pages
        self.edges = edges
        self.node_weights = node_weights
        self.metadata = metadata
        self.min_score = min_score
        self.color_mode = color_mode
        self.edge_width = edge_width
        self.edge_labels = edge_labels
        self.mst_highlight = mst_highlight
        self.small_nodes = small_nodes
        self.edge_item_ids = {}
        self.mst_only_var = tk.BooleanVar(value=mst_only)
        self.node_item_ids = {}
        self._draw_queue = queue.Queue()
        self._draw_pending = False
        self._draw_generation = 0
        self._draw_dirty = False
        self._build_ui(title)

    def close_window(self):
        """Esc, Close and the window's close button. Subclasses override this for their own cleanup."""
        self.destroy()


    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.close_window).pack(side=tk.RIGHT)
        export_button = qtheme.menubutton_with_commands(
            footer, "Export…",
            [("CSV…", self.export_csv), ("HTML…", self.export_html),
             ("Pajek…", self.export_pajek), ("GraphML…", self.export_graphml)],
        )
        export_button.pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        qtheme.bind_keys(self, self.close_window)

        toolbar = ttk.Frame(self, padding=qtheme.SP_SM)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=(
                f"{title} - {self.metadata['metric']} >= {self.min_score:.2f}; "
                f"{self.metadata['unit']} units: {self.metadata['unit_count']}; "
                f"{self.metadata.get('candidate_count', len(self.node_weights))} terms"
            ),
            style="Heading.TLabel",
        ).pack(side=tk.LEFT)
        ttk.Checkbutton(
            toolbar,
            text="Minimum spanning tree only",
            variable=self.mst_only_var,
            command=self.refresh_edge_view,
        ).pack(side=tk.RIGHT)

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_SM, pady=(0, qtheme.SP_SM))

        # The plot gets about 68 % of the width; the table takes the rest. The sash can still be moved.
        canvas_frame = ttk.Frame(main, style="Card.TFrame", padding=1)
        main.add(canvas_frame, weight=7)
        self.canvas = tk.Canvas(canvas_frame, background="white", highlightthickness=0, borderwidth=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw_network())

        table_frame = ttk.Frame(main)
        main.add(table_frame, weight=3)
        qtheme.split_panes(main, 0.68)

        columns = ("term_a", "term_b", "score", "cooccurrences")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        self.tree.heading("term_a", text="Term A")
        self.tree.heading("term_b", text="Term B")
        self.tree.heading("score", text=self.metadata["metric"])
        self.tree.heading("cooccurrences", text="Co-units")
        self.tree.column("term_a", width=150, minwidth=90, anchor=tk.W)
        self.tree.column("term_b", width=150, minwidth=90, anchor=tk.W)
        self.tree.column("score", width=90, minwidth=70, anchor=tk.E)
        self.tree.column("cooccurrences", width=90, minwidth=70, anchor=tk.E)
        self.tree.bind("<Double-1>", self.show_selected_edge_examples)

        scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        qtheme.fit_column_minimums(self.tree)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.refresh_edge_table()

        self.after(100, self.draw_network)
        self.after(100, self._process_draw_events)

    def mst_edges(self, edges=None):
        edges = list(self.edges if edges is None else edges)
        if len(edges) <= 1:
            return edges
        if nx is not None:
            graph = nx.Graph()
            for edge in edges:
                graph.add_edge(
                    edge.left,
                    edge.right,
                    distance=(max(item.score for item in edges) - edge.score) + 0.000001,
                    score=edge.score,
                )
            tree = nx.minimum_spanning_tree(graph, weight="distance")
            keep = {tuple(sorted((left, right))) for left, right in tree.edges()}
            return [edge for edge in edges if tuple(sorted((edge.left, edge.right))) in keep]

        parent = {}

        def find(node):
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        kept = []
        for edge in sorted(edges, key=lambda item: item.score, reverse=True):
            left_root = find(edge.left)
            right_root = find(edge.right)
            if left_root == right_root:
                continue
            parent[right_root] = left_root
            kept.append(edge)
        return kept

    def visible_edges(self):
        if not self.mst_only_var.get():
            return self.edges
        return self.mst_edges(self.edges)

    def refresh_edge_table(self):
        self.edge_item_ids = {}
        for item in self.tree.get_children():
            self.tree.delete(item)
        edge_indexes = {id(edge): index for index, edge in enumerate(self.edges)}
        for edge in self.visible_edges():
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(edge.left, edge.right, f"{edge.score:.3f}", edge.count),
            )
            self.edge_item_ids[item_id] = edge_indexes[id(edge)]

    def refresh_edge_view(self):
        self.refresh_edge_table()
        self.draw_network()

    def graph(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        graph = nx.Graph() if nx is not None else defaultdict(set)
        if nx is not None:
            for node, weight in self.node_weights.items():
                graph.add_node(node, weight=weight)
            for edge in edges:
                graph.add_edge(
                    edge.left,
                    edge.right,
                    weight=edge.score,
                    count=edge.count,
                    distance=1.0 / max(edge.score, 0.000001),
                )
            return graph

        graph = defaultdict(set)
        for edge in edges:
            graph[edge.left].add(edge.right)
            graph[edge.right].add(edge.left)
        return graph

    def visible_nodes(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        connected = {term for edge in edges for term in (edge.left, edge.right)}
        ordered = self.metadata.get("display_terms") or self.metadata.get("candidate_terms") or list(self.node_weights)
        if self.small_nodes:
            return [term for term in ordered if term in self.node_weights][:120]
        return [term for term in ordered if term in connected][:120]

    @staticmethod
    def _blend_color(value, low="#f5f5f5", high="#7f0000"):
        value = max(0.0, min(1.0, value))
        low_rgb = tuple(int(low[index : index + 2], 16) for index in (1, 3, 5))
        high_rgb = tuple(int(high[index : index + 2], 16) for index in (1, 3, 5))
        rgb = tuple(round(a + (b - a) * value) for a, b in zip(low_rgb, high_rgb))
        return "#%02x%02x%02x" % rgb

    _network_note = ""

    def _note_network_fallback(self, message):
        # Runs in worker threads as well: only log and store the text, no Tk calls.
        LOGGER.warning("Network colours or layout: %s", message)
        self._network_note = message

    def community_memberships(self, nodes, edges):
        graph = self.graph(edges)
        if nx is None:
            self._note_network_fallback("networkx is not installed; showing connected groups instead")
            groups = []
            unseen = set(nodes)
            while unseen:
                start = unseen.pop()
                group = {start}
                stack = [start]
                while stack:
                    current = stack.pop()
                    neighbours = graph[current] if isinstance(graph, defaultdict) else graph.neighbors(current)
                    for neighbour in neighbours:
                        if neighbour in unseen:
                            unseen.remove(neighbour)
                            group.add(neighbour)
                            stack.append(neighbour)
                groups.append(group)
            return groups

        mode = self.color_mode
        try:
            if mode == "Random-walk communities":
                return list(nx.algorithms.community.asyn_lpa_communities(graph, weight="weight", seed=42))
            if mode == "Betweenness communities":
                generator = nx.algorithms.community.girvan_newman(graph)
                return [set(group) for group in next(generator)]
            return [set(group) for group in nx.algorithms.community.greedy_modularity_communities(graph, weight="weight")]
        except Exception as exc:
            self._note_network_fallback(f"community detection failed ({exc}); showing connected groups instead")
            return [set(group) for group in nx.connected_components(graph)]

    def node_colors(self, nodes, edges):
        if self.color_mode == "None":
            return {node: "#bdbdbd" for node in nodes}
        centrality_modes = {
            "Betweenness centrality": "betweenness",
            "Degree centrality": "degree",
            "Eigenvector centrality": "eigenvector",
        }
        if self.color_mode in centrality_modes and nx is None:
            self._note_network_fallback("networkx is not installed; centrality colours are unavailable")
        if self.color_mode in centrality_modes and nx is not None:
            graph = self.graph(edges)
            try:
                if centrality_modes[self.color_mode] == "betweenness":
                    values = nx.betweenness_centrality(graph, weight="distance", normalized=True)
                elif centrality_modes[self.color_mode] == "degree":
                    values = dict(graph.degree(weight=None))
                else:
                    values = nx.eigenvector_centrality(graph, weight="weight", max_iter=1000)
                maximum = max((values.get(node, 0.0) for node in nodes), default=0.0)
                return {
                    node: self._blend_color(values.get(node, 0.0) / maximum if maximum else 0.0)
                    for node in nodes
                }
            except Exception as exc:
                self._note_network_fallback(f"centrality colours failed ({exc}); nodes shown without them")

        colors = {}
        if self.color_mode in {"Modularity communities", "Random-walk communities", "Betweenness communities"}:
            for index, community in enumerate(self.community_memberships(nodes, edges)):
                color = self.PALETTE[index % len(self.PALETTE)]
                for node in community:
                    colors[node] = color
        return {node: colors.get(node, "#bdbdbd") for node in nodes}

    def layout_positions(self, nodes, edges, width, height):
        if nx is not None and edges:
            graph = self.graph(edges)
            try:
                graph = graph.subgraph(nodes).copy()
                k = max(0.35, 1.8 / math.sqrt(max(len(nodes), 1)))
                raw_positions = nx.spring_layout(
                    graph,
                    weight="weight",
                    seed=42,
                    iterations=220,
                    k=k,
                    scale=2.4,
                )
                xs = [pos[0] for pos in raw_positions.values()]
                ys = [pos[1] for pos in raw_positions.values()]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                pad = 130
                positions = {}
                for node in nodes:
                    x, y = raw_positions[node]
                    x_norm = 0.5 if max_x == min_x else (x - min_x) / (max_x - min_x)
                    y_norm = 0.5 if max_y == min_y else (y - min_y) / (max_y - min_y)
                    positions[node] = (pad + x_norm * (width - 2 * pad), pad + y_norm * (height - 2 * pad))
                return self.relax_positions(positions, width, height, pad)
            except Exception as exc:
                self._note_network_fallback(f"layout with networkx failed ({exc}); using a circular layout")

        if nx is None and edges:
            self._note_network_fallback("networkx is not installed; using a circular layout")
        center_x = width / 2
        center_y = height / 2
        radius = min(width, height) * 0.38
        positions = {
            node: (
                center_x + math.cos((2 * math.pi * index) / max(len(nodes), 1)) * radius,
                center_y + math.sin((2 * math.pi * index) / max(len(nodes), 1)) * radius,
            )
            for index, node in enumerate(nodes)
        }
        return self.relax_positions(positions, width, height, 90)

    def relax_positions(self, positions, width, height, pad):
        if len(positions) < 2:
            return positions
        positions = dict(positions)
        nodes = list(positions)
        min_distances = {node: 42 + min(90, len(node) * 4) for node in nodes}
        for _iteration in range(80):
            moved = False
            for index, left in enumerate(nodes):
                x1, y1 = positions[left]
                for right in nodes[index + 1 :]:
                    x2, y2 = positions[right]
                    dx = x2 - x1
                    dy = y2 - y1
                    distance = math.hypot(dx, dy) or 0.01
                    required = (min_distances[left] + min_distances[right]) * 0.42
                    if distance >= required:
                        continue
                    push = (required - distance) / 2
                    ux = dx / distance
                    uy = dy / distance
                    x1 -= ux * push
                    y1 -= uy * push
                    x2 += ux * push
                    y2 += uy * push
                    positions[left] = (min(max(x1, pad), width - pad), min(max(y1, pad), height - pad))
                    positions[right] = (min(max(x2, pad), width - pad), min(max(y2, pad), height - pad))
                    moved = True
            if not moved:
                break
        return positions

    def draw_network(self):
        """Schedule expensive graph layout work away from Tk's main thread."""
        edges = list(self.visible_edges())
        if not edges:
            self._draw_generation += 1
            self._draw_pending = False
            self._draw_dirty = False
            self._render_network(None)
            return
        if self._draw_pending:
            self._draw_dirty = True
            return

        width = max(self.canvas.winfo_width(), 600)
        height = max(self.canvas.winfo_height(), 500)
        nodes = self.visible_nodes(edges)
        self._draw_generation += 1
        generation = self._draw_generation
        self._draw_pending = True
        threading.Thread(
            target=self._prepare_network_draw,
            args=(generation, edges, nodes, width, height),
            daemon=True,
            name="network-layout-worker",
        ).start()

    def _prepare_network_draw(self, generation, edges, nodes, width, height):
        started = time.perf_counter()
        self._network_note = ""
        try:
            node_colors = self.node_colors(nodes, edges)
            positions = self.layout_positions(nodes, edges, width, height)
            mst = {tuple(sorted((edge.left, edge.right))) for edge in self.mst_edges(self.edges)}
            community_by_node = {}
            if self.color_mode in {
                "Modularity communities",
                "Random-walk communities",
                "Betweenness communities",
            }:
                for index, group in enumerate(self.community_memberships(nodes, edges)):
                    for node in group:
                        community_by_node[node] = index
            self._draw_queue.put(
                (
                    "ready",
                    generation,
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                    width,
                    height,
                    None,
                )
            )
            LOGGER.debug(
                "Prepared co-occurrence graph layout nodes=%d edges=%d elapsed=%.3fs",
                len(nodes),
                len(edges),
                time.perf_counter() - started,
            )
        except Exception as exc:
            LOGGER.exception("Network graph layout failed after %.3fs", time.perf_counter() - started)
            self._draw_queue.put(("ready", generation, None, None, None, None, None, None, 0, 0, exc))

    def _process_draw_events(self):
        try:
            while True:
                event = self._draw_queue.get_nowait()
                if event[0] != "ready":
                    continue
                (
                    _event_name,
                    generation,
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                    width,
                    height,
                    error,
                ) = event
                if generation != self._draw_generation:
                    continue
                self._draw_pending = False
                if error:
                    self._render_network(None)
                    self.canvas.create_text(20, 20, anchor=tk.NW, text=f"Network layout failed: {error}")
                    continue
                self._render_network(
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                )
                if self._draw_dirty:
                    self._draw_dirty = False
                    self.draw_network()
        except queue.Empty:
            pass
        if self.winfo_exists():
            self._draw_after_id = self.after(100, self._process_draw_events)

    def _render_network(
        self,
        edges,
        nodes=None,
        node_colors=None,
        positions=None,
        mst=None,
        community_by_node=None,
    ):
        self.canvas.delete("all")
        self.node_item_ids = {}
        if self._network_note:
            canvas_height = max(self.canvas.winfo_height(), 500)
            self.canvas.create_text(
                12, canvas_height - 12, anchor=tk.SW, text=self._network_note, fill="#7f0000"
            )
        if not edges:
            self.canvas.create_text(20, 20, anchor=tk.NW, text="No co-occurrences found.")
            return

        nodes = nodes or self.visible_nodes(edges)
        node_colors = node_colors or self.node_colors(nodes, edges)
        positions = positions or self.layout_positions(nodes, edges, max(self.canvas.winfo_width(), 600), max(self.canvas.winfo_height(), 500))

        visible = set(nodes)
        max_score = max((edge.score for edge in edges), default=1)
        min_score = min((edge.score for edge in edges), default=0)
        mst = mst or {tuple(sorted((edge.left, edge.right))) for edge in self.mst_edges(self.edges)}
        community_by_node = community_by_node or {}
        for edge in edges:
            if edge.left not in visible or edge.right not in visible:
                continue
            x1, y1 = positions[edge.left]
            x2, y2 = positions[edge.right]
            if max_score == min_score:
                edge_strength = 1
            else:
                edge_strength = (edge.score - min_score) / (max_score - min_score)
            is_mst = tuple(sorted((edge.left, edge.right))) in mst
            width_px = (1.5 + edge_strength * 5) if self.edge_width else 1.5
            if self.mst_highlight and is_mst:
                width_px += 2
            fill = "#333333" if self.mst_highlight and is_mst else ("#4b647f" if edge_strength > 0.7 else "#93a9bf")
            dash = None
            if community_by_node:
                left_group = community_by_node.get(edge.left)
                right_group = community_by_node.get(edge.right)
                if left_group != right_group:
                    dash = (4, 4)
            self.canvas.create_line(x1, y1, x2, y2, fill=fill, width=width_px, dash=dash)
            if self.edge_labels:
                label_id = self.canvas.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    text=f"{edge.score:.3f}",
                    fill="#333333",
                    font=("TkDefaultFont", 8),
                )
                bbox = self.canvas.bbox(label_id)
                if bbox:
                    rect_id = self.canvas.create_rectangle(
                        bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                        fill="white", outline="",
                    )
                    self.canvas.tag_lower(rect_id, label_id)

        max_weight = max(self.node_weights.values(), default=1)
        for node in nodes:
            x, y = positions[node]
            node_radius = 6 if self.small_nodes else 6 + (self.node_weights[node] / max_weight) * 13
            oval_id = self.canvas.create_oval(
                x - node_radius,
                y - node_radius,
                x + node_radius,
                y + node_radius,
                fill=node_colors.get(node, "#ffffff"),
                outline="#333333",
                width=2,
            )
            self.node_item_ids[oval_id] = node
            self.canvas.tag_bind(oval_id, "<Double-1>", lambda _event, term=node: self.show_node_examples(term))
            label_y = y + node_radius + 14
            label_id = self.canvas.create_text(x, label_y, text=node, fill="#222222", font=("TkDefaultFont", 10))
            bbox = self.canvas.bbox(label_id)
            if bbox:
                rect_id = self.canvas.create_rectangle(
                    bbox[0] - 3,
                    bbox[1] - 2,
                    bbox[2] + 3,
                    bbox[3] + 2,
                    fill="white",
                    outline="#dddddd",
                )
                self.canvas.tag_lower(rect_id, label_id)

    def show_node_examples(self, term):
        examples = []
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        for page in self.pages:
            match = pattern.search(page.text)
            if not match:
                continue
            start = max(0, match.start() - 120)
            end = min(len(page.text), match.end() + 120)
            examples.append(
                {
                    "title": result_document_title(page),
                    "author": result_document_author(page),
                    "page": page.page,
                    "snippet": page.text[start:end].strip(),
                }
            )
            if len(examples) >= 25:
                break
        NodeExamplesWindow(self, term, examples)

    def show_selected_edge_examples(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.edge_item_ids.get(selection[0])
        if index is None:
            return
        edge = self.edges[index]
        examples = cooccurrence_edge_examples(self.pages, edge.left, edge.right)
        EdgeExamplesWindow(self, edge, examples)

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(
            title="Save co-occurrence CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow([
                "term_a", "term_b", "metric", "score", "cooccurring_units",
                "term_a_frequency", "term_b_frequency", "term_a_unit_frequency",
                "term_b_unit_frequency", "unit", "unit_count",
            ])
            for edge in self.visible_edges():
                writer.writerow(
                    [
                        edge.left,
                        edge.right,
                        edge.metric,
                        f"{edge.score:.6f}",
                        edge.count,
                        self.metadata.get("term_frequencies", {}).get(edge.left, self.node_weights.get(edge.left, 0)),
                        self.metadata.get("term_frequencies", {}).get(edge.right, self.node_weights.get(edge.right, 0)),
                        self.metadata.get("unit_frequencies", {}).get(edge.left, 0),
                        self.metadata.get("unit_frequencies", {}).get(edge.right, 0),
                        self.metadata["unit"],
                        self.metadata["unit_count"],
                    ]
                )

    def _export_nodes(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        connected = {term for edge in edges for term in (edge.left, edge.right)}
        if self.small_nodes:
            nodes = [term for term in self.metadata.get("display_terms", self.metadata.get("candidate_terms", [])) if term in self.node_weights]
        else:
            nodes = [term for term in self.metadata.get("display_terms", self.metadata.get("candidate_terms", [])) if term in connected]
        return nodes or sorted(connected)

    def export_pajek(self):
        output_path = filedialog.asksaveasfilename(title="Save Pajek network", defaultextension=".net")
        if not output_path:
            return
        edges = self.visible_edges()
        nodes = self._export_nodes(edges)
        node_ids = {node: index for index, node in enumerate(nodes, start=1)}
        with open(output_path, "w", encoding="utf-8") as out:
            out.write(f"*Vertices {len(nodes)}\n")
            for node, node_id in node_ids.items():
                label = node.replace('"', "'")
                out.write(f'{node_id} "{label}"\n')
            out.write("*Edges\n")
            for edge in edges:
                if edge.left in node_ids and edge.right in node_ids:
                    out.write(f"{node_ids[edge.left]} {node_ids[edge.right]} {edge.score:.8f}\n")

    def export_html(self):
        output_path = filedialog.asksaveasfilename(title="Save interactive HTML network", defaultextension=".html")
        if not output_path:
            return
        edges = self.visible_edges()
        nodes = self._export_nodes(edges)
        node_ids = {node: index for index, node in enumerate(nodes)}
        payload = {
            "nodes": [
                {"id": index, "name": node, "frequency": self.node_weights.get(node, 0)}
                for node, index in node_ids.items()
            ],
            "links": [
                {"source": node_ids[edge.left], "target": node_ids[edge.right], "score": edge.score}
                for edge in edges if edge.left in node_ids and edge.right in node_ids
            ],
            "metric": self.metadata["metric"],
        }
        data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
        html_document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Co-occurrence network</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;background:#fff;color:#222}}#meta{{padding:12px;border-bottom:1px solid #ddd}}svg{{width:100vw;height:calc(100vh - 52px);display:block}}line{{stroke:#a0a0a0}}circle{{stroke:#333;stroke-width:1.5;fill:#4e79a7}}text{{font-size:12px;pointer-events:none}}.tip{{position:fixed;background:#222;color:#fff;padding:5px 8px;border-radius:3px;display:none}}</style>
</head><body><div id="meta">{html.escape(self.metadata["metric"])} co-occurrence network · drag nodes · hover for frequency</div><svg id="network"></svg><div class="tip" id="tip"></div>
<script>
const data={data}; const svg=document.querySelector('#network'), tip=document.querySelector('#tip');
const W=()=>svg.clientWidth, H=()=>svg.clientHeight;
const nodes=data.nodes.map((n,i)=>({{...n,x:W()/2+Math.cos(i*6.283/Math.max(data.nodes.length,1))*Math.min(W(),H())*.3,y:H()/2+Math.sin(i*6.283/Math.max(data.nodes.length,1))*Math.min(W(),H())*.3}}));
const byId=new Map(nodes.map(n=>[n.id,n])); const links=data.links.map(l=>({{...l,a:byId.get(l.source),b:byId.get(l.target)}}));
const linkLayer=document.createElementNS('http://www.w3.org/2000/svg','g'), nodeLayer=document.createElementNS('http://www.w3.org/2000/svg','g'); svg.append(linkLayer,nodeLayer);
for(const l of links){{const e=document.createElementNS('http://www.w3.org/2000/svg','line');e.style.strokeWidth=String(1+Math.min(5,l.score*5));linkLayer.append(e);l.el=e;}}
for(const n of nodes){{const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('r',String(6+Math.sqrt(n.frequency||1)));c.addEventListener('pointerdown',ev=>drag(ev,n));c.addEventListener('pointerenter',()=>{{tip.textContent=n.name+' · frequency '+n.frequency;tip.style.display='block';}});c.addEventListener('pointermove',ev=>{{tip.style.left=(ev.clientX+10)+'px';tip.style.top=(ev.clientY+10)+'px';}});c.addEventListener('pointerleave',()=>tip.style.display='none');nodeLayer.append(c);n.el=c;const t=document.createElementNS('http://www.w3.org/2000/svg','text');t.textContent=n.name;nodeLayer.append(t);n.label=t;}}
function draw(){{for(const l of links){{l.el.setAttribute('x1',l.a.x);l.el.setAttribute('y1',l.a.y);l.el.setAttribute('x2',l.b.x);l.el.setAttribute('y2',l.b.y);}}for(const n of nodes){{n.el.setAttribute('cx',n.x);n.el.setAttribute('cy',n.y);n.label.setAttribute('x',n.x+9);n.label.setAttribute('y',n.y+4);}}}}function drag(ev,n){{ev.preventDefault();const move=e=>{{n.x=e.clientX;n.y=e.clientY-52;draw();}};const up=()=>{{window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',up);}};window.addEventListener('pointermove',move);window.addEventListener('pointerup',up);}}window.addEventListener('resize',draw);draw();
</script></body></html>'''
        Path(output_path).write_text(html_document, encoding="utf-8")

    def export_graphml(self):
        output_path = filedialog.asksaveasfilename(title="Save GraphML", defaultextension=".graphml")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8") as out:
            edges = self.visible_edges()
            visible_nodes = self._export_nodes(edges)
            node_ids = {node: f"n{index}" for index, node in enumerate(visible_nodes)}
            out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            out.write('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
            out.write('  <key id="label" for="node" attr.name="label" attr.type="string"/>\n')
            out.write('  <key id="weight" for="node" attr.name="weight" attr.type="int"/>\n')
            out.write('  <key id="unit_frequency" for="node" attr.name="unit_frequency" attr.type="int"/>\n')
            out.write('  <key id="score" for="edge" attr.name="score" attr.type="double"/>\n')
            out.write('  <key id="count" for="edge" attr.name="count" attr.type="int"/>\n')
            out.write('  <key id="metric" for="edge" attr.name="metric" attr.type="string"/>\n')
            out.write('  <graph edgedefault="undirected">\n')
            for node, node_id in node_ids.items():
                weight = self.node_weights[node]
                unit_frequency = self.metadata.get("unit_frequencies", {}).get(node, 0)
                out.write(
                    f'    <node id="{node_id}"><data key="label">{html.escape(node)}</data>'
                    f'<data key="weight">{weight}</data><data key="unit_frequency">{unit_frequency}</data></node>\n'
                )
            for index, edge in enumerate(edges):
                if edge.left not in node_ids or edge.right not in node_ids:
                    continue
                out.write(
                    f'    <edge id="e{index}" source="{node_ids[edge.left]}" '
                    f'target="{node_ids[edge.right]}">'
                    f'<data key="score">{edge.score:.8f}</data>'
                    f'<data key="count">{edge.count}</data>'
                    f'<data key="metric">{html.escape(edge.metric)}</data>'
                    "</edge>\n"
                )
            out.write("  </graph>\n</graphml>\n")


class NodeExamplesWindow(tk.Toplevel):
    def __init__(self, parent, term, examples):
        super().__init__(parent)
        self.title(f"Node examples - {term}")
        qtheme.dialog_size(self, 1000, 760, 700, 320)
        qtheme.bind_keys(self, self.destroy)
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=f"Examples for {term}").pack(side=tk.LEFT)
        columns = ("title", "author", "page", "snippet")
        tree = ttk.Treeview(self, columns=columns, show="headings")
        for column, label in zip(columns, ("Title", "Author", "Page", "Snippet")):
            tree.heading(column, text=label)
        tree.column("title", width=220, anchor=tk.W)
        tree.column("author", width=160, anchor=tk.W)
        tree.column("page", width=60, anchor=tk.E)
        tree.column("snippet", width=540, anchor=tk.W)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        qtheme.fit_column_minimums(tree)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        if not examples:
            tree.insert("", tk.END, values=("", "", "", "No raw-text examples found for this term."))
        for row in examples:
            tree.insert("", tk.END, values=(row["title"], row["author"], row["page"], row["snippet"]))


class EdgeExamplesWindow(tk.Toplevel):
    def __init__(self, parent, edge, examples):
        super().__init__(parent)
        self.title(f"Edge examples - {edge.left} / {edge.right}")
        qtheme.dialog_size(self, 1000, 760, 700, 320)
        self.edge = edge
        self.examples = examples
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=f"{self.edge.left} / {self.edge.right} - {self.edge.metric}: {self.edge.score:.3f}",
        ).pack(side=tk.LEFT)

        columns = ("title", "author", "page", "snippet")
        tree = ttk.Treeview(self, columns=columns, show="headings")
        tree.heading("title", text="Title")
        tree.heading("author", text="Author")
        tree.heading("page", text="Page")
        tree.heading("snippet", text="Snippet")
        tree.column("title", width=220, anchor=tk.W)
        tree.column("author", width=160, anchor=tk.W)
        tree.column("page", width=60, anchor=tk.E)
        tree.column("snippet", width=540, anchor=tk.W)

        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        qtheme.fit_column_minimums(tree)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))

        if not self.examples:
            tree.insert("", tk.END, values=("", "", "", "No raw-text examples found for this pair."))
            return
        for row in self.examples:
            tree.insert(
                "",
                tk.END,
                values=(row["title"], row["author"], row["page"], row["snippet"]),
            )
