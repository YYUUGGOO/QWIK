"""KH Coder's drawing rules: word layout (label step), sizes, colours, legend breaks, information line.

No display is needed for the pure rules. The Tk test at the end is skipped when Tk cannot start."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pytest

from qwik import khdraw, khlabels

FIXTURE = Path(__file__).parent / "fixtures" / "kh_wordlayout_gold.json"


# ------------------------------------------------------------ label step (wordlayout)

def test_label_step_reproduces_the_32_saved_positions():
    """A saved KH Coder network: the overlap step moves 32 of 32 nodes to the saved positions."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf8"))
    words = fixture["words"]
    layout = np.column_stack([fixture["x"], fixture["y"]])
    got = khlabels.final_positions(layout, words, plot_size=fixture["plot_size"], avoid_overlap=True)
    expected = np.column_stack([fixture["expected_x"], fixture["expected_y"]])
    assert np.max(np.abs(got - expected)) < 1e-6
    assert len(words) == 32


def test_label_step_is_off_without_avoid_overlap():
    layout = np.array([[0.0, 0.0], [2.0, 1.0], [1.0, 4.0]])
    got = khlabels.final_positions(layout, ["甲", "乙", "丙"], avoid_overlap=False)
    assert np.allclose(got[:, 0], [0.0, 1.0, 0.5])
    assert np.allclose(got[:, 1], [0.0, 0.25, 1.0])


def test_plot_geometry_for_the_reference_size():
    geo = khlabels.plot_geometry(800)
    assert (geo["dpi"], geo["width"], geo["height"]) == (90, 1066, 800)
    assert geo["region_width"] == pytest.approx(976)
    assert geo["region_height"] == pytest.approx(710)
    assert geo["em"] == pytest.approx(19.2)
    assert khlabels.plot_geometry(640)["dpi"] == 72


def test_label_box_uses_meiryo_advances_and_tail_height():
    em = 19.2
    width, height = khlabels.text_size_px("沖縄", em)
    assert width == 2 * math.ceil(2048 / 2048 * em) == 40
    assert height == 15
    # characters outside the table count as one em
    assert khlabels.text_size_px("\U0001F600", em)[0] == 20


def test_label_step_is_fast_for_a_hundred_words():
    rng = random.Random(3)
    words = [f"語{i:03d}" for i in range(100)]
    layout = np.array([[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in words])
    started = time.perf_counter()
    got = khlabels.final_positions(layout, words, plot_size=640, avoid_overlap=True)
    assert time.perf_counter() - started < 1.0
    assert got.min() >= 0 and got.max() <= 1


def test_start_angles_come_from_the_r_stream():
    from qwik import khnet

    angles = khlabels.start_angles(4)
    assert np.allclose(angles, khnet.r_runif(100, 4) * 2 * math.pi)


# ------------------------------------------------------------ sizes

def test_node_diameter_matches_the_reference_circle():
    # 沖縄 is the largest word of the reference (size 30 at 100 % bubble, dpi 90): about 82 px
    diameter = khdraw.node_diameter_px(30.0, 0.5, 90 / 72)
    assert 80 <= diameter <= 83


def test_core_disc_radius_factor_is_sqrt_041():
    assert khdraw.core_size(20.0) == pytest.approx(20.0 * math.sqrt(0.41))


def test_word_sizes_follow_scale_size_area():
    sizes = khdraw.word_sizes([100.0, 25.0], bubble=True, bubble_percent=100, small=False)
    assert sizes[0] == pytest.approx(30.0)
    assert sizes[1] == pytest.approx(15.0)     # sqrt(25/100) * 30
    flat = khdraw.word_sizes([100.0, 25.0], bubble=False, bubble_percent=100, small=False)
    assert flat == [20.0, 20.0]
    small = khdraw.word_sizes([100.0], bubble=False, bubble_percent=100, small=True)
    assert small == [6.2]


# ------------------------------------------------------------ legend breaks (labeling::extended)

@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (254, 4945, [1000, 2000, 3000, 4000]),
        (0.344, 0.57, [0.35, 0.40, 0.45, 0.50, 0.55]),
        (0, 10, [0, 2.5, 5, 7.5, 10]),
        (0.3, 0.6, [0.3, 0.4, 0.5, 0.6]),
    ],
)
def test_legend_breaks_match_labeling_extended(low, high, expected):
    got = khdraw.legend_breaks(low, high)
    assert got == pytest.approx(expected)


def test_extended_breaks_for_the_axis_range_match_r():
    assert khdraw.extended(1, 1000, 5) == pytest.approx([0, 250, 500, 750, 1000])


# ------------------------------------------------------------ colours

def test_hcl_palette_matches_grdevices():
    assert khdraw.hue_palette(3) == ["#FFC2BE", "#9CE5AC", "#BFD4FF"]


def test_community_colours_follow_the_three_palette_rules():
    small = khdraw.community_palette([1, 2, 3])
    assert [small[n] for n in (1, 2, 3)] == khdraw.SET3[:3]
    middle = khdraw.community_palette(list(range(1, 14)))          # 13 subgraphs: d3 category20 tints
    assert middle[1] == khdraw.blend(khdraw.D3_CATEGORY20[0], 0.5)
    large = khdraw.community_palette(list(range(1, 22)))           # 21 subgraphs: hue palette
    assert large[1] == khdraw.hue_palette(21)[0]


def test_community_greys_run_from_0_2_to_0_8():
    greys = khdraw.community_grey([1, 2, 3])
    assert greys[1] == khdraw.grey(0.2)
    assert greys[3] == khdraw.grey(0.8)


def test_centrality_and_correlation_palettes():
    palette = khdraw.centrality_palette()
    assert len(palette) == 99
    assert palette[0] == khdraw.YLGNBU8[0]
    assert palette[-1] == khdraw.YLGNBU8[5]          # brewer.pal(8, "YlGnBu")[1:6] ends at the sixth colour
    correlation = khdraw.correlation_palette()
    assert len(correlation) == 100
    assert correlation[0] == "#4575B4" and correlation[-1] == "#D73027"


def test_default_colour_mode_is_modularity():
    import kwic_pdf_gui as g

    assert g.KH_NETWORK_DEFAULTS["color_mode"] == "Subgraph: modularity"


def test_blend_is_linear_over_white():
    assert khdraw.blend("#000000", 0.5) == "#808080"
    assert khdraw.blend("#000000", 1.0) == "#000000"


# ------------------------------------------------------------ text

def test_information_line_as_kh_coder_prints_it():
    text = khdraw.info_line(32, 74, 30, 2701, 2 * 30 / (32 * 31), 0.34427113401035198)
    assert text == "Nodes 32 (74), Edges 30 (2701), Density .06, Min. Coef. .344"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.784, ".784"), (1.0, ""), (0.0, ""), (0.5, ".5"), (0.0605, ".06")],
)
def test_r_number_text_drops_the_leading_zero(value, expected):
    assert khdraw.r_number_text(value) == expected


def test_threshold_zero_is_written_as_zero():
    assert khdraw.info_line(3, 3, 2, 3, 0.67, 0.0).endswith("Min. Coef. 0")


def test_edge_labels_drop_the_zero_below_one():
    assert khdraw.coefficient_text(0.4) == ".40"
    assert khdraw.coefficient_text(1.25) == "1.2"


# ------------------------------------------------------------ correlation

def test_pearson_is_nan_without_variance_and_clamps():
    assert math.isnan(khdraw.pearson([1, 1, 1, 1], [1, 2, 3, 4]))
    assert khdraw.pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert khdraw.clamp_correlation(1.5, -1, 1) == 1


# ------------------------------------------------------------ Tk picture (skipped without a display)

def _tk_root():
    import tkinter as tk

    try:
        root = tk.Tk()
    except Exception:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    root.withdraw()
    return root


def test_picture_draws_with_the_node_centres_of_the_layout():
    import tkinter as tk  # noqa: F401

    from qwik import khnet
    import kwic_pdf_gui as g

    names = ["甲", "乙", "丙", "丁"]
    matrix = np.array([[1, 1, 0, 1], [1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 1, 1]], dtype=float)
    net = khnet.build_network(matrix, names, method="binary", edges=6, threshold=None)
    layout = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    settings = dict(g.KH_NETWORK_DEFAULTS, method="Jaccard", plot_size=800, color_mode="Subgraph: modularity")
    result = {"net": net, "names": names, "matrix": matrix, "layout": layout, "units": [],
              "variables": False, "settings": settings, "note": ""}
    root = _tk_root()
    try:
        window = g.KHNetworkWindow(root, "test", [], result)
        window.withdraw()
        window.draw_network(size=(1066, 800))
        assert len(window.kh_nodes_drawn) == len(net.nodes)
        assert window._info_line().startswith("Nodes ")
    finally:
        root.destroy()


def test_legend_stays_inside_the_picture_with_many_subgraphs():
    """30 subgraphs (one pair of words each): the subgraph legend is squeezed to fit the picture."""
    import tkinter as tk  # noqa: F401

    from qwik import khnet
    import kwic_pdf_gui as g

    words = [f"語{i:02d}" for i in range(60)]
    matrix = np.zeros((60, 30))
    for doc in range(30):
        matrix[2 * doc, doc] = 1
        matrix[2 * doc + 1, doc] = 1
    net = khnet.build_network(matrix, words, doc_lengths=[2] * 30, method="binary", edges=60, mst_only=True)
    layout = np.asarray(khnet.layout(net), dtype=float)
    settings = dict(g.KH_NETWORK_DEFAULTS, method="Jaccard", plot_size=800, color_mode="Subgraph: modularity")
    result = {"net": net, "names": words, "matrix": matrix, "layout": layout, "units": [], "variables": False,
              "settings": settings, "note": ""}
    root = _tk_root()
    try:
        window = g.KHNetworkWindow(root, "many", [], result)
        window.withdraw()
        canvas = tk.Canvas(root, width=1066, height=800)
        window.canvas = canvas
        window.draw_network(size=(1066, 800))
        legend = [canvas.bbox(item) for item in canvas.find_all()]
        legend = [box for box in legend if box and box[0] > 0.78 * 1066]
        assert legend, "the legend was not drawn"
        assert max(box[3] for box in legend) <= 800
        assert max(box[2] for box in legend) <= 1066
    finally:
        root.destroy()
