# SPDX-License-Identifier: GPL-3.0-or-later
#
# Derived from KH Coder (Koichi Higuchi), network.txt (ggplot2 2.1.0 drawing code)
# and plotR/network.pm (information line). Pure Python, no Tk.
#
# Sizes, colours, legend breaks and the information line of the co-occurrence
# network picture, computed the way KH Coder's R code does them.
"""Drawing rules of KH Coder's co-occurrence network picture."""

from __future__ import annotations

import colorsys
import math
from typing import Iterable, Sequence

# ggplot2 unit conversions: .pt = 72.27 / 25.4 (mm -> pt)
PT = 2.845276
STROKE_PX = 1.889763          # ggplot2 stroke unit in points (.stroke / 2 scaled)

# Palettes (RColorBrewer 1.1 / ggsci d3 category20 / grDevices hcl)
SET3 = ["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462",
        "#B3DE69", "#FCCDE5", "#D9D9D9", "#BC80BD", "#CCEBC5", "#FFED6F"]
D3_CATEGORY20 = ["#1F77B4", "#AEC7E8", "#FF7F0E", "#FFBB78", "#2CA02C", "#98DF8A", "#D62728", "#FF9896",
                 "#9467BD", "#C5B0D5", "#8C564B", "#C49C94", "#E377C2", "#F7B6D2", "#7F7F7F", "#C7C7C7",
                 "#BCBD22", "#DBDB8D", "#17BECF", "#9EDAE5"]
SPECTRAL8 = ["#D53E4F", "#F46D43", "#FDAE61", "#FEE08B", "#E6F598", "#ABDDA4", "#66C2A5", "#3288BD"]
YLGNBU8 = ["#FFFFD9", "#EDF8B1", "#C7E9B4", "#7FCDBB", "#41B6C4", "#1D91C0", "#225EA8", "#0C2C84"]
RDYLBU9 = ["#D73027", "#F46D43", "#FDAE61", "#FEE090", "#FFFFBF", "#E0F3F8", "#ABD9E9", "#74ADD1", "#4575B4"]

# brewer.pal(8,"YlGnBu")[1:6] (R, 1-based): the centrality palette of plotR's default config
CENTRALITY_BASE = YLGNBU8[0:6]
# brewer.pal(8,"Spectral")[4:8]: colours of the two-mode degree
DEGREE_BASE = SPECTRAL8[3:8]
# rev(brewer.pal(9,"RdYlBu")): correlation palette, blue (-1) to red (+1)
CORRELATION_BASE = list(reversed(RDYLBU9))

GREY_TEXT = "#333333"


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def rgb_to_hex(rgb: Iterable[float]) -> str:
    return "#" + "".join("%02X" % max(0, min(255, int(round(v * 255)))) for v in rgb)


def blend(color: str, alpha: float, base: str = "#FFFFFF") -> str:
    """Colour drawn with ``alpha`` over ``base`` (Tk has no alpha)."""
    a, b = hex_to_rgb(color), hex_to_rgb(base)
    return rgb_to_hex(alpha * x + (1 - alpha) * y for x, y in zip(a, b))


def grey(level: float) -> str:
    """gray(level) of R, level in 0..1."""
    return rgb_to_hex((level, level, level))


def ramp(colors: Sequence[str], steps: int) -> list[str]:
    """colorRampPalette(colors)(steps): linear interpolation in RGB."""
    if steps == 1:
        return [colors[0]]
    rgbs = [hex_to_rgb(c) for c in colors]
    out = []
    for step in range(steps):
        position = step * (len(rgbs) - 1) / (steps - 1)
        low = min(int(math.floor(position)), len(rgbs) - 2)
        frac = position - low
        a, b = rgbs[low], rgbs[low + 1]
        out.append(rgb_to_hex(x + (y - x) * frac for x, y in zip(a, b)))
    return out


def palette_colour(palette: Sequence[str], value: float, low: float, high: float) -> str:
    """ggplot2 continuous scale: rescale to 0..1 over the limits, pick the palette slot."""
    if high > low:
        t = (value - low) / (high - low)
    else:
        t = 0.5
    t = max(0.0, min(1.0, t))
    index = int(round(t * (len(palette) - 1)))
    return palette[index]


def centrality_palette() -> list[str]:
    return ramp(CENTRALITY_BASE, 99)


def correlation_palette() -> list[str]:
    return ramp(CORRELATION_BASE, 100)


# ------------------------------------------------------------------ hcl (grDevices)

_WHITE_Y, _WHITE_U, _WHITE_V = 100.000, 0.1978398, 0.4683363


def hcl(hue: float, chroma: float, lum: float) -> str:
    """grDevices::hcl(h, c, l) as a hex colour (polar CIE-LUV to sRGB, D65 white)."""
    h = math.radians(hue)
    big_u = chroma * math.cos(h)
    big_v = chroma * math.sin(h)
    if lum <= 0:
        return "#000000"
    if lum > 7.999592:
        y = _WHITE_Y * ((lum + 16) / 116) ** 3
    else:
        y = _WHITE_Y * lum / 903.3
    u = big_u / (13 * lum) + _WHITE_U
    v = big_v / (13 * lum) + _WHITE_V
    x = 9.0 * y * u / (4 * v)
    z = -x / 3 - 5 * y + 3 * y / v
    x, y, z = x / _WHITE_Y, y / _WHITE_Y, z / _WHITE_Y
    channels = (
        3.240479 * x - 1.537150 * y - 0.498535 * z,
        -0.969256 * x + 1.875992 * y + 0.041556 * z,
        0.055648 * x - 0.204043 * y + 1.057311 * z,
    )
    out = []
    for value in channels:
        value = max(0.0, min(1.0, value))
        value = 1.055 * value ** (1 / 2.4) - 0.055 if value > 0.00304 else 12.92 * value
        out.append(max(0.0, min(1.0, value)))
    return rgb_to_hex(out)


def hue_palette(count: int, chroma: float = 50, lum: float = 85, start: float = 15) -> list[str]:
    """scales::hue_pal(h = c(0, 360) + 15, c, l)(count)."""
    if count < 1:
        return []
    low, high = start, start + 360
    if (high - low) % 360 < 1:
        high -= 360 / count
    if count == 1:
        hues = [low]
    else:
        hues = [low + (high - low) * i / (count - 1) for i in range(count)]
    return [hcl(hue % 360, chroma, lum) for hue in hues]


def community_palette(levels: Sequence[int]) -> dict[int, str]:
    """Colour per subgraph number (levels are the subgraphs with more than one word, sorted)."""
    count = len(levels)
    if count <= 12:
        colours = [SET3[i % len(SET3)] for i in range(count)]
    elif count <= 20:
        colours = [blend(c, 0.5) for c in D3_CATEGORY20[:count]]
    else:
        colours = hue_palette(count)
    return dict(zip(sorted(levels), colours))


def community_grey(levels: Sequence[int]) -> dict[int, str]:
    """scale_fill_grey: grey_pal(0.2, 0.8)(n) per level."""
    count = len(levels)
    if count == 1:
        values = [0.2]
    else:
        values = [0.2 + 0.6 * i / (count - 1) for i in range(count)]
    return {number: grey(value) for number, value in zip(sorted(levels), values)}


# ------------------------------------------------------------------ sizes

def node_diameter_px(size: float, stroke: float, k: float) -> float:
    """geom_point diameter (shape 16/22) in picture pixels: 0.75 * (size*.pt + stroke*.stroke/2) * k."""
    return 0.75 * (size * PT + STROKE_PX * stroke) * k


def word_sizes(frequencies: Sequence[float], *, bubble: bool, bubble_percent: float, small: bool) -> list[float]:
    """ggplot2 scale_size_area sizes: max_size * sqrt(f / max f). Constant when bubble is off."""
    max_size = (6.2 if small else 20.0) if not bubble else 30.0 * bubble_percent / 100.0
    if not bubble:
        return [max_size] * len(frequencies)
    top = max(frequencies) if frequencies else 0.0
    if top <= 0:
        return [max_size] * len(frequencies)
    return [max_size * math.sqrt(max(0.0, f) / top) for f in frequencies]


CORE_AREA = 0.41   # the inner disc is sized from size*0.41 before the area scale


def core_size(size: float) -> float:
    return size * math.sqrt(CORE_AREA)


# ------------------------------------------------------------------ legend breaks: labeling::extended

def extended(dmin: float, dmax: float, m: int = 5, Q=(1, 5, 2, 2.5, 4, 3), only_loose=False,
             w=(0.25, 0.2, 0.5, 0.05)) -> list[float]:
    """Talbot, Lin and Hanrahan's extended breaks, as labeling::extended (R)."""
    eps = 2.220446049250313e-16 * 100
    if dmin > dmax:
        dmin, dmax = dmax, dmin
    if dmax - dmin < eps:
        return [dmin + i * (dmax - dmin) / max(1, m - 1) for i in range(m)]
    n = len(Q)
    best = {"score": -2.0, "lmin": None, "lmax": None, "lstep": None}

    def simplicity(q, j, lmin, lmax, lstep):
        i = Q.index(q) + 1
        remainder = lmin % lstep
        v = 1.0 if ((remainder < eps or lstep - remainder < eps) and lmin <= 0 and lmax >= 0) else 0.0
        return 1 - (i - 1) / (n - 1) - j + v

    def simplicity_max(q, j):
        return 1 - (Q.index(q)) / (n - 1) - j + 1

    def coverage(lmin, lmax):
        rng = dmax - dmin
        return 1 - 0.5 * ((dmax - lmax) ** 2 + (dmin - lmin) ** 2) / ((0.1 * rng) ** 2)

    def coverage_max(span):
        rng = dmax - dmin
        if span > rng:
            half = (span - rng) / 2
            return 1 - 0.5 * (half ** 2 + half ** 2) / ((0.1 * rng) ** 2)
        return 1.0

    def density(k, lmin, lmax):
        r = (k - 1) / (lmax - lmin)
        rt = (m - 1) / (max(lmax, dmax) - min(dmin, lmin))
        return 2 - max(r / rt, rt / r)

    def density_max(k):
        return 2 - (k - 1) / (m - 1) if k >= m else 1.0

    j = 1.0
    while True:
        stop_j = False
        for q in Q:
            sm = simplicity_max(q, j)
            if w[0] * sm + w[1] + w[2] + w[3] < best["score"]:
                stop_j = True
                break
            k = 2
            while True:
                dm = density_max(k)
                if w[0] * sm + w[1] + w[2] * dm + w[3] < best["score"]:
                    break
                delta = (dmax - dmin) / (k + 1) / j / q
                z = math.ceil(math.log10(delta))
                while True:
                    step = j * q * 10 ** z
                    cm = coverage_max(step * (k - 1))
                    if w[0] * sm + w[1] * cm + w[2] * dm + w[3] < best["score"]:
                        break
                    min_start = math.floor(dmax / step) * j - (k - 1) * j
                    max_start = math.ceil(dmin / step) * j
                    if min_start > max_start:
                        z += 1
                        continue
                    for start in range(int(min_start), int(max_start) + 1):
                        lmin = start * (step / j)
                        lmax = lmin + step * (k - 1)
                        lstep = step
                        s = simplicity(q, j, lmin, lmax, lstep)
                        c = coverage(lmin, lmax)
                        g = density(k, lmin, lmax)
                        score = w[0] * s + w[1] * c + w[2] * g + w[3] * 1.0
                        if score > best["score"] and (not only_loose or (lmin <= dmin and lmax >= dmax)):
                            best = {"score": score, "lmin": lmin, "lmax": lmax, "lstep": lstep}
                    z += 1
                k += 1
        if stop_j:
            break
        j += 1
        if j > 1000:
            break
    if best["lmin"] is None:
        return []
    count = int(round((best["lmax"] - best["lmin"]) / best["lstep"])) + 1
    return [round(best["lmin"] + i * best["lstep"], 12) for i in range(count)]


def legend_breaks(low: float, high: float) -> list[float]:
    """Breaks inside the data range, as ggplot2 shows them."""
    return [b for b in extended(low, high, 5) if low <= b <= high]


# ------------------------------------------------------------------ information line (plotR/network.pm)

def r_round3(value: float) -> float:
    return round(float(value), 3)


def r_number_text(value: float) -> str:
    """substr(paste(round(v, 3)), 2, 5): R's text without the leading zero, at most four characters."""
    rounded = r_round3(value)
    if rounded == int(rounded):
        text = str(int(rounded))
    else:
        text = ("%.3f" % rounded).rstrip("0")
    return text[1:5]


def info_line(nodes: int, total_nodes: int, edges: int, total_edges: int, density: float,
              threshold: float) -> str:
    """'Nodes N (M), Edges E (T), Density .x, Min. Coef. .y' as KH Coder's long information line."""
    if r_round3(threshold) == 0:
        threshold_text = "0"
    else:
        threshold_text = r_number_text(threshold)
    return (
        f"Nodes {nodes} ({total_nodes}), Edges {edges} ({total_edges}), "
        f"Density {r_number_text(density)}, Min. Coef. {threshold_text}"
    )


def coefficient_text(weight: float) -> str:
    """Edge label: below one, two decimals without the zero; otherwise one decimal (my_n_form)."""
    if weight < 1:
        return ("%.2f" % weight)[1:]
    return "%.1f" % weight


# ------------------------------------------------------------------ correlation (network.txt p4)

def clamp_correlation(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    """cor(x, y, method = "pearson"); NaN when either side has no variance (R gives NA)."""
    n = len(x)
    if n < 2 or n != len(y):
        return float("nan")
    mx = sum(x) / n
    my = sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
