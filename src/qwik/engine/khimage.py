"""KH Coder's network picture as an image file: PNG, PDF or SVG, drawn by engine/khplot.py.

PyMuPDF (already a dependency) draws the same canvas calls as the Tk window does. Japanese text uses PyMuPDF's
built-in CJK font "japan"; ASCII runs use the proportional built-in Helvetica "helv". Nothing here imports Tk.
"""

from __future__ import annotations

from pathlib import Path

from qwik.engine import khplot as qkhplot
from qwik.engine.khunits import KH_NETWORK_UNIT_TYPES  # noqa: F401  (kept for callers that check units)

try:  # PyMuPDF >= 1.24 ships as pymupdf; older installs as fitz
    import pymupdf as fitz
except ImportError:  # pragma: no cover - depends on the installed version
    import fitz

CJK_FONT = "japan"
LATIN_FONT = "helv"   # proportional Helvetica for ASCII; "japan" would space each Latin letter as a full-width cell
FORMATS = ("png", "pdf", "svg")


def _runs(text):
    """Split a text into (font, part) runs: ASCII in LATIN_FONT, everything else in CJK_FONT."""
    runs = []
    for ch in str(text):
        font = LATIN_FONT if ord(ch) < 0x80 else CJK_FONT
        if runs and runs[-1][0] == font:
            runs[-1][1].append(ch)
        else:
            runs.append((font, [ch]))
    return [(font, "".join(chars)) for font, chars in runs]


def _text_width(text, size):
    return sum(fitz.get_text_length(part, fontname=font, fontsize=size) for font, part in _runs(text))


def _rgb(colour):
    if not colour:
        return None
    value = colour.lstrip("#")
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


class PdfCanvas:
    """The four canvas calls of khplot, on one PyMuPDF page (coordinates in points = pixels)."""

    def __init__(self, page):
        self.page = page

    def create_line(self, x1, y1, x2, y2, fill="#000000", width=1.0, dash=()):
        dashes = None
        if dash:
            dashes = "[" + " ".join(str(d) for d in dash) + "] 0"
        self.page.draw_line(fitz.Point(x1, y1), fitz.Point(x2, y2), color=_rgb(fill) or (0, 0, 0),
                            width=float(width), dashes=dashes)

    def create_oval(self, x1, y1, x2, y2, fill="", outline="", width=1.0):
        self.page.draw_oval(fitz.Rect(x1, y1, x2, y2), color=_rgb(outline), fill=_rgb(fill),
                            width=float(width) if outline else 0)

    def create_rectangle(self, x1, y1, x2, y2, fill="", outline="", width=1.0):
        self.page.draw_rect(fitz.Rect(x1, y1, x2, y2), color=_rgb(outline), fill=_rgb(fill),
                            width=float(width) if outline else 0)

    def create_text(self, x, y, text="", anchor="w", font=None, fill="#000000"):
        size = abs(float(font[1])) if font and len(font) > 1 else 12.0
        if anchor == "center":
            x -= _text_width(text, size) / 2
        # Tk centres the line box on y; the baseline sits about 0.35 em below that centre
        baseline = y + 0.35 * size
        colour = _rgb(fill) or (0, 0, 0)
        for run_font, part in _runs(text):
            point = fitz.Point(x, baseline)
            self.page.insert_text(point, part, fontname=run_font, fontsize=size, color=colour)
            x += fitz.get_text_length(part, fontname=run_font, fontsize=size)


def measure_text(text, font):
    """(width, line height) of a text in PyMuPDF's CJK font, for the picture's label boxes."""
    size = abs(float(font[1])) if font and len(font) > 1 else 12.0
    return _text_width(text, size), size * 1.2


def _picture_size(plot_size):
    geo = qkhplot.qkhlabels.plot_geometry(int(plot_size))
    return geo["width"], geo["height"]


def render(result, options, width=0):
    """A PyMuPDF document of the picture, ``width`` px wide (default: the picture's own width)."""
    settings = result["settings"]
    W, H = _picture_size(settings.get("plot_size", 640))
    cw = int(width) if width else W
    ch = round(cw * H / W)
    doc = fitz.open()
    page = doc.new_page(width=cw, height=ch)
    canvas = PdfCanvas(page)
    data = qkhplot.prepare_picture(result, options, {}, {}, [], [])
    qkhplot.draw_picture(canvas, data, options, cw, ch, measure_text)
    return doc


def picture_bytes(result, options, *, width=0, fmt="png"):
    """The picture as bytes: png, pdf or svg."""
    kind = fmt.casefold()
    if kind not in FORMATS:
        raise ValueError(f"image format must be one of: {', '.join(FORMATS)}")
    doc = render(result, options, width)
    try:
        page = doc[0]
        if kind == "png":
            return page.get_pixmap(alpha=False).tobytes("png")
        if kind == "pdf":
            return doc.tobytes()
        return page.get_svg_image(text_as_path=False).encode("utf-8")
    finally:
        doc.close()


def write_picture(result, options, path, *, width=0, fmt=None):
    """Write the picture to ``path``. The format is ``fmt`` or the file extension: png, pdf or svg."""
    target = Path(path)
    kind = (fmt or target.suffix.lstrip(".")).casefold()
    target.write_bytes(picture_bytes(result, options, width=width, fmt=kind))
    return target
