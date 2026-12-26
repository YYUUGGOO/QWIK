"""KH Coder's network picture (network.txt, ggplot2), drawn on any canvas-like object.

The canvas needs ``create_line``, ``create_oval``, ``create_rectangle`` and ``create_text`` with Tk's option
names (fill, outline, width, dash, font, anchor, text). ``measure(text, font)`` returns ``(width, line height)``
in the same units as the font. Nothing here imports Tk: the Tk window, the image writer (engine/khimage.py)
and the tests all call the same functions, so the picture is one implementation.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from qwik import khdraw as qkhdraw
from qwik import khlabels as qkhlabels
from qwik import khnet as qkhnet
from qwik.engine.khunits import (
    _format_break, centrality_palette_for, KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, kh_numeric_variable,
    KH_PANEL_MARGINS_K,
)
from qwik.engine.records import LOGGER

# Word labels: 4 * font_size * .pt, times dpi / 72, times 1.28. The factor is measured on the
# reference picture (沖縄: 34 px of ink, 36 px advance); the source of it is not in the R code we have.
# Coefficient labels (3.5 * .pt) already match the reference without it.
NODE_LABEL_FACTOR = 1.28

Font = tuple
Measure = Callable[[str, Font], tuple]


def font_tuple(family: str, px_em: float, bold: bool = False) -> Font:
    """Font of a pixel em size (negative sizes are pixels, as Tk reads them)."""
    size = max(6, int(round(px_em)))
    return (family, -size, "bold" if bold else "normal")


@dataclass
class PictureOptions:
    """What the reader ticked or chose in the window; the rest comes from the result's settings."""
    choice: str = "None"            # the colour box as shown ("Subgraph: modularity", "Correlation", "color", ...)
    show_coef: bool = False
    darker: bool = False            # Darker lines
    bubble: bool = False
    small: bool = False             # Smaller nodes
    grey: bool = False              # Grayscale
    mst_line: bool = False          # MST
    avoid_overlap: bool = True
    font_family: str = "TkDefaultFont"


@dataclass
class PictureData:
    """Everything the picture needs that is not a tick box: the layout, colours and edge flags."""
    names: list
    net: Any
    settings: dict
    plot_size: int
    positions: list
    mode: str                        # effective colour mode ("color" for a result with variables)
    variables: bool
    members: list
    counts: Counter
    levels: list
    centrality: Optional[list]
    correlation: Optional[tuple]     # (node values, edge values, (low, high)) or None
    mst: list
    degree: list
    frequencies: list


def prepare_picture(result: dict, options: PictureOptions, positions_cache: dict, colour_cache: dict,
                    notes: list, warnings: list) -> PictureData:
    """The picture's inputs. Caches are the window's dicts (layout and MST in ``positions_cache``; communities
    and centrality in ``colour_cache``). Notes are messages for the status line; warnings are (title, text)."""
    net = result["net"]
    settings = result["settings"]
    names = [result["names"][net.nodes[v]] for v in range(len(net.nodes))]
    plot_size = int(settings.get("plot_size", 640))
    n = len(names)
    variables = bool(result.get("variables"))
    mode = options.choice
    if variables:
        mode = "color"
    positions = _positions(result, names, plot_size, options, positions_cache)
    community = KH_COMMUNITY_CODES.get(mode)
    members = _community_members(net, community, colour_cache, names, notes) if community else [1] * n
    counts = Counter(members)
    levels = sorted({m for m in members if counts[m] > 1})
    centrality = _centrality(net, KH_CENTRALITY_CODES[mode], colour_cache) if mode in KH_CENTRALITY_CODES else None
    correlation = _correlations(result, mode, warnings) if mode == "Correlation" else None
    degree = [0] * n
    for vi, vj, _w in net.vertex_edges:
        degree[vi] += 1
        degree[vj] += 1
    if "mst" not in positions_cache:
        try:
            positions_cache["mst"] = list(qkhnet.mst_flags(net))
        except Exception as exc:
            LOGGER.exception("KH network MST failed")
            positions_cache["mst"] = [False] * len(net.vertex_edges)
            notes.append(f"MST failed: {exc}")
    frequencies = [float(net.frequencies[net.nodes[v]]) for v in range(n)]
    return PictureData(
        names=names, net=net, settings=settings, plot_size=plot_size, positions=positions, mode=mode,
        variables=variables, members=members, counts=counts, levels=levels, centrality=centrality,
        correlation=correlation, mst=positions_cache["mst"], degree=degree, frequencies=frequencies,
    )


def _positions(result, names, plot_size, options, cache):
    """Node positions 0..1 per axis, after the label step when Avoid overlap is on."""
    key = ("positions", bool(options.avoid_overlap))
    if key not in cache:
        cache[key] = qkhlabels.final_positions(
            result["layout"], names, plot_size, avoid_overlap=bool(options.avoid_overlap),
        )
    return cache[key]


def _community_members(net, code, cache, names, notes):
    if code not in cache:
        try:
            members = qkhnet.communities(net, code)
        except Exception as exc:  # shown, not silent
            LOGGER.exception("KH network communities failed")
            notes.append(f"Communities failed: {exc}")
            members = [1] * len(names)
        cache[code] = members
    return cache[code]


def _centrality(net, code, cache):
    key = ("centrality", code)
    if key not in cache:
        cache[key] = [float(v) for v in qkhnet.centrality(net, code)]
    return cache[key]


def _correlations(result, mode, warnings):
    """KH Coder's correlation (network.txt p4): Pearson of the edge's co-presence, and of each word's
    presence, with the variable; clamped to the limits; NaN where the R code gives NA."""
    settings = result["settings"]
    choice = settings.get("correlation", "None")
    if choice == "None":
        return None
    units = result.get("units", [])
    values = kh_numeric_variable(units, choice)
    if values is None:
        warnings.append(("Correlation",
                         f"{choice} is not numeric in every unit: choose Position or numeric headings."))
        return None
    y = [float(v) for v in values]
    matrix = result["matrix"]
    net = result["net"]
    present = matrix > 0
    edge_pos = []
    for vertex_i, vertex_j, _weight in net.vertex_edges:
        both = present[net.nodes[vertex_i]] & present[net.nodes[vertex_j]]
        edge_pos.append(qkhdraw.pearson([float(v) for v in both], y))
    if edge_pos and all(math.isnan(v) for v in edge_pos):
        edge_pos = [0.0 for _ in edge_pos]
    low = float(settings.get("cor_var_min", -1))
    high = float(settings.get("cor_var_max", 1))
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


def _node_colour(v, data, centrality, cor, mode, grey):
    """(fill colour, or None for no-fill) of one word, as the ggplot2 colour scales give it."""
    members, counts, levels = data.members, data.counts, data.levels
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
    if mode in ("color", "grayscale") and data.variables:
        degree = data.degree
        top = max(degree) + 1 if max(degree) else 1
        index = min(4, degree[v] * 5 // top)
        return qkhdraw.DEGREE_BASE[index]
    return "#FFFFFF"


@dataclass
class DrawResult:
    labels: dict = field(default_factory=dict)   # word index -> {text, x, y, radius, small}
    nodes: dict = field(default_factory=dict)    # word index -> (x, y, radius) on the canvas, for clicks


def draw_picture(canvas, data: PictureData, options: PictureOptions, cw: float, ch: float,
                 measure: Measure) -> DrawResult:
    """Draw the picture into a canvas of cw x ch pixels (the picture is scaled evenly to fit and centred).
    The caller clears the canvas first."""
    settings = data.settings
    k_dpi = qkhlabels.plot_geometry(data.plot_size)
    k, dpi = k_dpi["k"], k_dpi["dpi"]
    W, H = k_dpi["width"], k_dpi["height"]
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

    net = data.net
    names = data.names
    n = len(names)
    coords = [pic(data.positions[v]) for v in range(n)]
    mode = data.mode
    grey = bool(options.grey)
    community = KH_COMMUNITY_CODES.get(mode)
    members = data.members
    centrality = data.centrality
    correlation = data.correlation
    variable_flags = [names[v].startswith("<>") for v in range(n)]
    mst = data.mst
    edge_pct = settings.get("edge_line_percent", 100) / 100.0
    node_pct = settings.get("node_line_percent", 100) / 100.0
    transparent = bool(settings.get("transparent", True))
    labels: dict = {}
    nodes_drawn: dict = {}
    small = bool(options.small)
    bubble = bool(options.bubble)
    bubble_pct = settings.get("bubble_percent", 100)
    frequencies = data.frequencies
    # word sizes (ggplot2 scale_size_area)
    word_ids = [v for v in range(n) if not variable_flags[v]]
    word_sizes = qkhdraw.word_sizes(
        [frequencies[v] for v in word_ids], bubble=bubble, bubble_percent=bubble_pct, small=small,
    )
    sizes = {v: word_sizes[i] for i, v in enumerate(word_ids)}
    vv = 6.2 if small else 20.0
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

    def label(index, text, x, y, radius, is_small):
        labels[index] = {"text": text.replace("<>", "", 1) if text.startswith("<>") else text,
                         "x": x, "y": y, "radius": radius, "small": is_small}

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
        elif options.mst_line and index < len(mst):
            colour = qkhdraw.blend("#1A1A1A", 1.0 if mst[index] else 0.3)
        elif options.darker:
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
            nodes_drawn[v] = (x, y, side)
            label(v, names[v], x, y, side, small)
            continue
        fill_colour = _node_colour(v, data, centrality, (cor_nodes, correlation[1], correlation[2]) if correlation else None,
                                   mode, grey)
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
        nodes_drawn[v] = (x, y, radius)
        label(v, names[v], x, y, radius, small)

    _draw_node_labels(canvas, labels, settings, options, measure, scale, unit, k, small)
    if options.show_coef:
        _draw_coefficients(canvas, net, coords, canvas_xy, scale, k, options.font_family)
    word_freqs = [frequencies[v] for v in word_ids]
    legend_args = (canvas, W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, data.counts, data.levels,
                   centrality, correlation, word_freqs, bubble, wmin, wmax, grey, data, options, settings)
    # long lists (many subgraphs) are squeezed so the legend stays inside the picture
    natural = _draw_legends(*legend_args, dry=True)
    available = 0.96 * H
    squeeze = min(1.0, available / natural) if natural > 0 else 1.0
    _draw_legends(*legend_args, squeeze=squeeze)
    return DrawResult(labels=labels, nodes=nodes_drawn)


def _draw_node_labels(canvas, labels, settings, options, measure, scale, unit, k, small_flag):
    font_percent = settings.get("font_percent", 100) / 100.0
    em = 4 * font_percent * qkhdraw.PT * k * NODE_LABEL_FACTOR * scale
    font = font_tuple(options.font_family, em, bool(settings.get("bold")))
    grey_box = bool(options.grey) and not small_flag and options.choice in (
        set(KH_COMMUNITY_CODES) | {"Correlation"})
    for index in sorted(labels):
        item = labels[index]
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
            w, h = measure(item["text"], font)
            canvas.create_rectangle(x - w / 2 - 2, y - h / 2, x + w / 2 + 2, y + h / 2,
                                    fill="#FFFFFF", outline="")
        canvas.create_text(x, y, text=item["text"], anchor=anchor, font=font, fill="#000000")


def _draw_coefficients(canvas, net, coords, canvas_xy, scale, k, family):
    em = 3.5 * qkhdraw.PT * k * scale
    font = font_tuple(family, em)
    for vi, vj, weight in net.vertex_edges:
        x1, y1 = canvas_xy(*coords[vi])
        x2, y2 = canvas_xy(*coords[vj])
        canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=qkhdraw.coefficient_text(weight),
                           fill="#000080", font=font)


def _draw_legends(canvas, W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, counts, levels,
                  centrality, correlation, frequencies, bubble, wmin, wmax, grey, data, options, settings,
                  squeeze=1.0, dry=False):
    """Legends in KH Coder's order. ``dry`` returns the total height; ``squeeze`` shrinks rows and gaps
    so that a long list (many subgraphs) still fits the picture."""
    family = options.font_family
    title_px = 11 * k
    text_px = 11 * k
    blocks = []   # (height in picture px, draw function(top_y_picture))
    x_left = panel_w + 0.09 * legend_w
    col_gap = 0.052 * W

    def text(x, y, value, px, bold=False):
        canvas.create_text(off_x + x * scale, off_y + y * scale, text=value, anchor="w",
                           font=font_tuple(family, px * scale, bold), fill="#000000")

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
        blocks.append(_colour_block(canvas, "Centrality:", centrality_palette_for(grey), low, high, title_px,
                                    text, k, x_left, scale, off_x, off_y, squeeze))
    if correlation is not None:
        lo_e, hi_e = correlation[2]
        palette = [qkhdraw.grey(1 - i / 99) for i in range(100)] if grey else qkhdraw.correlation_palette()
        blocks.append(_colour_block(canvas, "Correlation:", palette, lo_e, hi_e, title_px, text, k, x_left,
                                    scale, off_x, off_y, squeeze))
    if options.darker:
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
    elif options.mst_line:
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
        max_size = 30.0 * settings.get("bubble_percent", 100) / 100.0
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


def _colour_block(canvas, title, palette, low, high, title_px, text, k, x_left, scale, off_x, off_y, squeeze=1.0):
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
