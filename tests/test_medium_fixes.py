"""Regression tests for the medium-severity fixes: variant counting, global sorting,
adjacency-aware joins, document dates, TXT encodings, network colour fallbacks,
co-occurrence memory, foreign SQLite files and the Stanford reply framing."""

import random
import socket
import sqlite3
import threading
import time
import tracemalloc
import types
import queue
from collections import Counter
from pathlib import Path

try:
    import networkx
except ImportError:  # pragma: no cover - the optional dependency is missing
    networkx = None
import pytest

import kwic_pdf_gui as gui
from qwik_patch import patch_global
from kwic_pdf_gui import KWICApp
from qwik import tokenization
from qwik.tokenization import StanfordPOSTagger


def record(surface, normalized=None, pos="Noun", pos_raw="名詞"):
    return {
        "surface": surface,
        "lemma": surface,
        "normalized": normalized if normalized is not None else surface.casefold(),
        "pos_raw": pos_raw,
        "pos_kh": pos,
        "conj_type": "",
        "conj_form": "",
    }


def make_page(path, raw, *, unit_type="Page", page=1, records=None, document_date="", headings=None):
    text = gui.normalize_text(raw)
    unit = gui.make_text_unit(
        path,
        "pdf" if str(path).endswith(".pdf") else "txt",
        unit_type,
        page,
        text,
        page=page,
        headings=headings or {},
        title="Medium fixes source",
        document_date=document_date,
        reference_start=None,
    )
    if records is not None:
        unit._token_records = records
        unit.tokens = [item["normalized"] for item in records]
        unit.token_pos = [(item["normalized"], item["pos_kh"]) for item in records]
    return unit


# ------------------------------------------------------------ 1. variants counted once


def test_overlapping_variants_hit_each_position_once(tmp_path):
    page = make_page(tmp_path / "a.pdf", "沖縄県は広い。沖縄の海。")
    rows, _ = gui.search_kwic(
        [page], "沖縄", 5, variant_dictionary={"沖縄": ["沖縄", "沖縄県"]}
    )
    assert [row["keyword"] for row in rows] == ["沖縄県", "沖縄"]


def test_case_only_variants_hit_each_occurrence_once(tmp_path):
    page = make_page(tmp_path / "a.pdf", "Alpha and alpha and ALPHA.")
    rows, _ = gui.search_kwic(
        [page], "alpha", 5, variant_dictionary={"alpha": ["Alpha", "alpha", "ALPHA"]}
    )
    assert len(rows) == 3


def test_code_kwic_count_matches_code_frequencies_and_keeps_repeats(tmp_path):
    page = make_page(tmp_path / "a.pdf", "沖縄県の沖縄。Alpha alpha. 沖縄県!")
    terms = ["沖縄", "沖縄県", "alpha"]
    rows, has_more = gui.search_code_kwic([page], "C", terms, 5)
    totals, _per_document = gui.code_frequencies([page], {"C": terms})
    assert has_more is False
    assert len(rows) == totals["C"] == 5
    assert all(row["code"] == "C" for row in rows)
    # Each hit is counted once, in document order; repeated contexts are kept.
    assert [row["keyword"] for row in rows] == ["沖縄県", "沖縄", "Alpha", "alpha", "沖縄県"]
    assert [row["search_term"] for row in rows] == ["沖縄県", "沖縄", "alpha", "alpha", "沖縄県"]


def test_expand_variants_finds_case_insensitive_key():
    assert gui.expand_variants("ALPHA", {"alpha": ["alpha", "a"]}) == ["ALPHA", "alpha", "a"]
    assert gui.expand_variants("beta", {"alpha": ["alpha", "a"]}) == ["beta"]


# ------------------------------------------------------------ 2. global sorting


def run_search(app, mode, kwargs):
    rows, has_more, _label = KWICApp.perform_search(app, mode, kwargs)
    return rows, has_more


def _stub_app(pages, codes=None):
    return types.SimpleNamespace(pages=pages, codes=codes or {}, codebook_format="list")


def _search_settings(**overrides):
    settings = {
        "term": "alpha",
        "context_chars": 30,
        "analysis_unit": "Page",
        "context_mode": "Characters",
        "kwic_target": "raw text",
        "kwic_mode": "Literal",
        "kwic_match_mode": "literal",
        "kwic_sort": "L1",
        "kwic_pos_filter": None,
        "variant_dictionary": {},
        "offset": 0,
        "limit": None,
        "exclude_references": False,
        "code_name": "",
    }
    settings.update(overrides)
    return settings


def _many_hit_pages(tmp_path):
    words = [f"{chr(ord('a') + (index * 7) % 26)}{index}" for index in range(70)]
    first = " ".join(f"{word} alpha tail{index}." for index, word in enumerate(words))
    second = " ".join(f"{word} alpha end{index}." for index, word in enumerate(reversed(words)))
    return [
        make_page(tmp_path / "one.pdf", first, page=1),
        make_page(tmp_path / "two.pdf", second, page=1),
    ]


def test_raw_text_global_sort_pages_over_all_results(tmp_path):
    pages = _many_hit_pages(tmp_path)
    app = _stub_app(pages)
    full, has_more_full = run_search(app, "kwic", _search_settings(limit=None))
    assert has_more_full is False
    assert len(full) == 140
    keys = [row["left"].split()[-1].casefold() for row in full]
    assert keys == sorted(keys)

    first, has_more_first = run_search(app, "kwic", _search_settings(offset=0, limit=50))
    second, has_more_second = run_search(app, "kwic", _search_settings(offset=50, limit=50))
    third, has_more_third = run_search(app, "kwic", _search_settings(offset=100, limit=50))
    assert has_more_first and has_more_second and not has_more_third
    paged = first + second + third
    assert [(r["path"], r["left"]) for r in paged] == [(r["path"], r["left"]) for r in full]


def test_sentence_global_sort_uses_right_tokens_of_the_sentence(tmp_path):
    sentences = " ".join(f"{chr(ord('z') - index % 25)}{index} alpha end{index}." for index in range(120))
    app = _stub_app([make_page(tmp_path / "s.pdf", sentences)])
    settings = _search_settings(context_mode="Sentence", kwic_sort="R1")
    full, _ = run_search(app, "kwic", dict(settings, limit=None))
    keys = [row["right"].split()[0].casefold() for row in full]
    assert keys == sorted(keys)
    page_one, has_more = run_search(app, "kwic", dict(settings, offset=0, limit=40))
    assert has_more is True
    assert [row["right"] for row in page_one] == [row["right"] for row in full[:40]]


def test_code_search_sorts_all_hits_before_paging(tmp_path):
    pages = _many_hit_pages(tmp_path)
    app = _stub_app(pages, codes={"C": ["alpha"]})
    settings = _search_settings(code_name="C", kwic_sort="L1")
    full, _ = run_search(app, "code", dict(settings, limit=None))
    assert len(full) == 140
    keys = [row["left"].split()[-1].casefold() for row in full]
    assert keys == sorted(keys)
    page, has_more = run_search(app, "code", dict(settings, offset=60, limit=30))
    assert has_more is True
    assert [row["left"] for row in page] == [row["left"] for row in full[60:90]]


def test_raw_text_sort_derives_tokens_from_context_text():
    rows = [
        {"left": "zeta beta", "keyword": "k", "right": "", "left_tokens": [], "right_tokens": []},
        {"left": "alpha gamma", "keyword": "k", "right": "", "left_tokens": [], "right_tokens": []},
    ]
    ordered = gui.sort_kwic_rows(rows, "L1")
    assert [row["left"] for row in ordered] == ["zeta beta", "alpha gamma"]
    rows_r = [
        {"left": "", "keyword": "k", "right": "Beta one", "left_tokens": [], "right_tokens": []},
        {"left": "", "keyword": "k", "right": "alpha two", "left_tokens": [], "right_tokens": []},
    ]
    assert [row["right"] for row in gui.sort_kwic_rows(rows_r, "R1")] == ["alpha two", "Beta one"]


def test_page_of_rows_returns_one_slice_of_the_sorted_whole():
    rows = [{"keyword": word, "left": "", "right": "", "left_tokens": [], "right_tokens": []} for word in "dbca"]
    page, has_more = gui.page_of_rows(rows, "keyword", offset=1, limit=2)
    assert [row["keyword"] for row in page] == ["b", "c"]
    assert has_more is True
    page, has_more = gui.page_of_rows(rows, "keyword", offset=2, limit=2)
    assert [row["keyword"] for row in page] == ["c", "d"]
    assert has_more is False


# ------------------------------------------------------------ 3. adjacency-aware joins


JOIN_RULE = [(("琉球", "歴史"), "琉球歴史")]


def test_join_does_not_bridge_a_dropped_particle_under_noun_filter(tmp_path):
    page = make_page(
        tmp_path / "j.pdf",
        "琉球の歴史を学ぶ。",
        records=[
            record("琉球", pos="Noun"),
            record("の", pos="Particle"),
            record("歴史", pos="Noun"),
            record("を", pos="Particle"),
            record("学ぶ", pos="Verb"),
        ],
    )
    pairs = gui.joined_token_pairs(page, JOIN_RULE, {"Noun"})
    assert [token for token, _pos in pairs] == ["琉球", "歴史"]
    assert gui.page_tokens(page, join_rules=JOIN_RULE, pos_filter={"Noun"}) == ["琉球", "歴史"]


def test_join_applies_to_neighbouring_words(tmp_path):
    page = make_page(
        tmp_path / "j.pdf",
        "琉球歴史を学ぶ。",
        records=[record("琉球", pos="Noun"), record("歴史", pos="Noun"), record("を", pos="Particle")],
    )
    assert gui.page_tokens(page, join_rules=JOIN_RULE, pos_filter={"Noun"}) == ["琉球歴史"]


def test_join_does_not_cross_punctuation(tmp_path):
    page = make_page(
        tmp_path / "j.pdf",
        "琉球、歴史",
        records=[record("琉球", pos="Noun"), record("歴史", pos="Noun")],
    )
    assert gui.page_tokens(page, join_rules=JOIN_RULE, pos_filter={"Noun"}) == ["琉球", "歴史"]


def test_join_keeps_joined_token_when_any_part_passes_and_takes_first_passing_pos(tmp_path):
    page = make_page(
        tmp_path / "j.pdf",
        "琉球歴史",
        records=[record("琉球", pos="Particle"), record("歴史", pos="Noun")],
    )
    assert gui.joined_token_pairs(page, JOIN_RULE, {"Noun"}) == [("琉球歴史", "Noun")]


def test_pos_profiles_count_joined_tokens_only_for_neighbours(tmp_path):
    adjacent = make_page(
        tmp_path / "a.pdf",
        "琉球歴史",
        records=[record("琉球", pos="Noun"), record("歴史", pos="Noun")],
    )
    gapped = make_page(
        tmp_path / "b.pdf",
        "琉球の歴史",
        records=[record("琉球", pos="Noun"), record("の", pos="Particle"), record("歴史", pos="Noun")],
    )
    rows = gui.pos_profiles([adjacent, gapped], JOIN_RULE)
    assert sorted(sorted(counts.items()) for _title, counts in rows) == [
        [("Noun", 1)],
        [("Noun", 2), ("Particle", 1)],
    ]


def test_compound_candidates_count_only_neighbouring_pairs(tmp_path):
    neighbours = [
        make_page(tmp_path / f"n{index}.pdf", "琉球歴史", records=[record("琉球", pos="Noun"), record("歴史", pos="Noun")])
        for index in range(2)
    ]
    gapped = [
        make_page(
            tmp_path / f"g{index}.pdf",
            "琉球の歴史",
            records=[record("琉球", pos="Noun"), record("の", pos="Particle"), record("歴史", pos="Noun")],
        )
        for index in range(2)
    ]
    pos = ["Noun"]
    found = gui.compound_candidates(neighbours + gapped, limit=10, min_count=2, pos_filter=pos)
    assert [(candidate.parts, candidate.count) for candidate in found] == [(("琉球", "歴史"), 2)]
    only_gapped = gui.compound_candidates(gapped, limit=10, min_count=1, pos_filter=pos)
    assert only_gapped == []


# ------------------------------------------------------------ 4. document dates for the timeline


def test_document_year_reads_document_date_first():
    assert gui.document_year({"title": "Report 1999", "text": "", "date": "2025"}) == "2025"
    assert gui.document_year({"title": "t", "text": "", "date": "2025-01-02"}) == "2025"
    assert gui.document_year({"title": "t", "text": "", "date": "2025年"}) == "2025"
    assert gui.document_year({"title": "t", "text": "", "date": "20250102"}) == "2025"
    assert gui.document_year({"title": "Report 2001", "text": "", "date": ""}) == "2001"
    assert gui.document_year({"title": "t", "text": "", "date": ""}) == "Unknown"


def test_timeline_uses_document_date_from_pages(tmp_path):
    pages = [
        make_page(tmp_path / "a.pdf", "alpha beta", document_date="20250102"),
        make_page(tmp_path / "b.pdf", "alpha gamma", document_date="2019-05-01"),
    ]
    assert gui.timeline_counts(pages) == [("2019", 1), ("2025", 1)]
    assert all(doc["date"] for doc in gui.grouped_documents(pages))


# ------------------------------------------------------------ 5. TXT encodings


JP_TEXT = (
    "<H1>2020</H1>\r\n<H2>題名</H2>\r\n"
    "琉球の歴史について、写真を見ながら話します。沖縄県は美しい。\r\n"
    "次の段落です。\r\n"
)
JP_EXPECTED = JP_TEXT.replace("\r\n", "\n")


@pytest.mark.parametrize(
    ("encoding_name", "data", "label"),
    [
        ("utf-8", JP_TEXT.encode("utf-8"), "UTF-8"),
        ("utf-8-bom", b"\xef\xbb\xbf" + JP_TEXT.encode("utf-8"), "UTF-8"),
        ("utf-16", JP_TEXT.encode("utf-16"), "UTF-16"),
        ("shift-jis", JP_TEXT.encode("cp932"), "Shift-JIS"),
        ("euc-jp", JP_TEXT.encode("euc_jp"), "EUC-JP"),
    ],
)
def test_encoding_round_trip(tmp_path, encoding_name, data, label):
    path = tmp_path / f"{encoding_name}.txt"
    path.write_bytes(data)
    text, detected = gui.decode_text_file(path)
    assert detected == label
    assert text == JP_EXPECTED


def test_french_cp1252_is_not_read_as_japanese(tmp_path):
    french = "Une école déjà ouverte; l'élève à côté est très heureux d'être là.\n"
    path = tmp_path / "fr.txt"
    path.write_bytes(french.encode("cp1252"))
    text, detected = gui.decode_text_file(path)
    assert detected == "Windows-1252"
    assert text == french

    short = tmp_path / "short.txt"
    short.write_bytes("école déjà".encode("cp1252"))
    assert gui.decode_text_file(short) == ("école déjà", "Windows-1252")


def test_damaged_utf8_is_read_with_a_damaged_label(tmp_path):
    body = ("琉球の歴史について写真を見ながら話します。" * 40).encode("utf-8")
    path = tmp_path / "damaged.txt"
    path.write_bytes(body[:300] + b"\xff" + body[300:])
    text, detected = gui.decode_text_file(path)
    assert detected == "UTF-8 (damaged)"
    assert "琉球の歴史" in text


def test_gb18030_chinese_is_detected(tmp_path):
    path = tmp_path / "zh.txt"
    path.write_bytes(("中文文本的内容很长，我们在这里讨论一些问题和观点。这是测试。" * 2).encode("gb18030"))
    text, detected = gui.decode_text_file(path)
    assert detected == "GB18030"
    assert text.startswith("中文文本")


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
def test_bomless_utf16_is_refused_even_though_it_is_valid_utf8(tmp_path, codec):
    path = tmp_path / "hello.txt"
    path.write_bytes("hello world".encode(codec))
    with pytest.raises(ValueError, match="Could not recognise the text encoding of hello.txt"):
        gui.decode_text_file(path)


def test_nul_bytes_after_utf8_bom_are_refused(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf" + "hello world".encode("utf-16-le"))
    with pytest.raises(ValueError):
        gui.decode_text_file(path)


def test_undecodable_file_raises_value_error(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_bytes(bytes([0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0xFF, 0xFE, 0x80]))
    with pytest.raises(ValueError, match="Could not recognise the text encoding of bad.txt"):
        gui.decode_text_file(path)
    nul = tmp_path / "nul.txt"
    nul.write_bytes(b"\xff\x00\x81\x00\xfe\x00")
    with pytest.raises(ValueError):
        gui.decode_text_file(nul)


def test_shift_jis_file_builds_heading_units(tmp_path):
    path = tmp_path / "sj.txt"
    path.write_bytes(JP_TEXT.encode("cp932"))
    units = gui.build_heading_units(path)
    assert [unit.unit_type for unit in units] == ["H2"]
    assert "琉球の歴史" in units[0].text


def test_text_before_first_heading_is_kept_as_its_own_unit(tmp_path):
    path = tmp_path / "lead.txt"
    path.write_text("前置きの文章です。\n\n<H1>2020</H1>\n<H2>題名A</H2>\n本文A。\n", encoding="utf-8")
    units = gui.build_heading_units(path)
    assert [unit.unit_type for unit in units] == ["Text", "H2"]
    lead = units[0]
    assert lead.text == "前置きの文章です。"
    assert lead.title == "lead.txt"
    assert lead.h1 == "" and lead.h2 == ""
    assert lead.document_id == gui.source_document_id(path)
    assert lead.page == 1 and lead.unit_index == 1
    assert (lead.char_start, lead.char_end) == (0, path.read_text(encoding="utf-8").index("<H1>"))
    assert units[1].unit_index == 2
    samples = gui.txt_corpus_samples(path, None, limit=5)
    assert samples[0] == {"date": "", "title": "lead.txt", "body": "前置きの文章です。"}


def test_heading_less_file_is_one_text_unit(tmp_path):
    path = tmp_path / "plain.txt"
    path.write_text("Only plain text.\r\nSecond line.", encoding="utf-8")
    units = gui.build_heading_units(path)
    assert [(unit.unit_type, unit.text) for unit in units] == [("Text", "Only plain text. Second line.")]
    document = gui.build_units_for_source(path, "Document")[0]
    assert document.text == "Only plain text. Second line."
    assert gui.units_for_analysis(units, "H1") == units


def test_markup_only_leading_text_is_skipped(tmp_path):
    path = tmp_path / "markup.txt"
    path.write_text("<b></b>\n<H1>2020</H1>\n<H2>T</H2>\nbody text", encoding="utf-8")
    assert [unit.unit_type for unit in gui.build_heading_units(path)] == ["H2"]


# ------------------------------------------------------------ 6. network colours


def _fake_window(color_mode, edges, nodes_weights=None):
    """A Tk-free stand-in that reuses the real CooccurrenceWindow methods."""
    names = [
        "graph", "community_memberships", "node_colors", "layout_positions", "relax_positions",
        "_note_network_fallback", "_prepare_network_draw", "visible_edges", "mst_edges",
    ]
    namespace = {}
    for name in names:
        namespace[name] = vars(gui.CooccurrenceWindow)[name]
    namespace["_blend_color"] = vars(gui.CooccurrenceWindow)["_blend_color"]
    namespace["PALETTE"] = gui.CooccurrenceWindow.PALETTE
    namespace["_network_note"] = ""
    namespace["color_mode"] = color_mode
    namespace["edges"] = edges
    namespace["node_weights"] = nodes_weights or {}
    namespace["_draw_queue"] = queue.Queue()
    namespace["visible_edges"] = lambda self, edges=None: list(self.edges)
    namespace["mst_edges"] = lambda self, edges=None: []
    return type("FakeCooccurrenceWindow", (), namespace)()


def _two_clusters():
    edges = [
        gui.CooccurrenceEdge("a", "b", 0.9, 3, "Jaccard"),
        gui.CooccurrenceEdge("b", "c", 0.8, 3, "Jaccard"),
        gui.CooccurrenceEdge("a", "c", 0.7, 2, "Jaccard"),
        gui.CooccurrenceEdge("x", "y", 0.9, 3, "Jaccard"),
        gui.CooccurrenceEdge("y", "z", 0.8, 3, "Jaccard"),
        gui.CooccurrenceEdge("x", "z", 0.7, 2, "Jaccard"),
    ]
    nodes = ["a", "b", "c", "x", "y", "z"]
    weights = {node: 1 for node in nodes}
    return nodes, edges, weights


def test_community_mode_colours_separate_groups_without_note():
    nodes, edges, weights = _two_clusters()
    window = _fake_window("Modularity communities", edges, weights)
    colors = window.node_colors(nodes, edges)
    assert colors["a"] == colors["b"] == colors["c"]
    assert colors["x"] == colors["y"] == colors["z"]
    assert colors["a"] != colors["x"]
    assert window._network_note == ""


def test_centrality_mode_colours_nodes_without_note():
    nodes, edges, weights = _two_clusters()
    window = _fake_window("Degree centrality", edges, weights)
    colors = window.node_colors(nodes, edges)
    assert all(color != "#bdbdbd" for color in colors.values())
    assert window._network_note == ""


def test_community_fallback_without_networkx_records_note(monkeypatch, caplog):
    nodes, edges, weights = _two_clusters()
    patch_global(monkeypatch, "nx", None)
    window = _fake_window("Modularity communities", edges, weights)
    with caplog.at_level("WARNING"):
        colors = window.node_colors(nodes, edges)
    assert "showing connected groups instead" in window._network_note
    assert any("showing connected groups instead" in record.getMessage() for record in caplog.records)
    assert colors["a"] == colors["c"]


def test_centrality_without_networkx_records_note(monkeypatch):
    nodes, edges, weights = _two_clusters()
    patch_global(monkeypatch, "nx", None)
    window = _fake_window("Betweenness centrality", edges, weights)
    colors = window.node_colors(nodes, edges)
    assert "networkx is not installed" in window._network_note
    assert set(colors.values()) == {"#bdbdbd"}


def test_networkx_failure_in_community_detection_records_note(monkeypatch):
    nodes, edges, weights = _two_clusters()
    if networkx is None:
        pytest.skip("networkx is not installed")

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(networkx.algorithms.community, "greedy_modularity_communities", boom)
    window = _fake_window("Modularity communities", edges, weights)
    colors = window.node_colors(nodes, edges)
    assert "community detection failed" in window._network_note
    assert "showing connected groups instead" in window._network_note
    assert colors["a"] == colors["b"]


def test_layout_without_networkx_records_note(monkeypatch):
    nodes, edges, weights = _two_clusters()
    patch_global(monkeypatch, "nx", None)
    window = _fake_window("None", edges, weights)
    positions = window.layout_positions(nodes, edges, 800, 600)
    assert set(positions) == set(nodes)
    assert "circular layout" in window._network_note


def test_prepare_network_draw_resets_the_note():
    nodes, edges, weights = _two_clusters()
    window = _fake_window("Modularity communities", edges, weights)
    window._network_note = "stale message"
    window._prepare_network_draw(1, edges, nodes, 800, 600)
    assert window._network_note == ""
    kind, generation, *_rest = window._draw_queue.get_nowait()
    assert (kind, generation) == ("ready", 1)


# ------------------------------------------------------------ 7. co-occurrence memory and results


def _random_pages(tmp_path, seed, units=25, tokens_per_unit=15, vocabulary=30):
    rng = random.Random(seed)
    pages = []
    for index in range(units):
        words = [f"w{rng.randrange(vocabulary):02d}" for _ in range(tokens_per_unit)]
        pages.append(
            make_page(
                tmp_path / f"u{index}.pdf",
                " ".join(words),
                records=[record(word) for word in words],
            )
        )
    return pages


@pytest.mark.parametrize("metric", ["Jaccard", "Euclid"])
def test_cooccurrence_matches_brute_force_pair_count(tmp_path, metric):
    pages = _random_pages(tmp_path, seed=7)
    token_lists = [gui.page_tokens(page) for page in pages]
    unit_count = len(token_lists)
    unit_sets = [set(tokens) for tokens in token_lists]
    counts = [Counter(tokens) for tokens in token_lists]
    document_frequency = Counter(term for units in unit_sets for term in units)
    terms = sorted(document_frequency)
    expected = {}
    for left_index, left in enumerate(terms):
        for right in terms[left_index + 1 :]:
            pair_count = sum(1 for units in unit_sets if left in units and right in units)
            if pair_count == 0:
                continue
            if metric == "Euclid":
                score = gui.euclidean_similarity(
                    [item.get(left, 0) for item in counts], [item.get(right, 0) for item in counts]
                )
            else:
                score = gui.score_cooccurrence(
                    metric, pair_count, document_frequency[left], document_frequency[right], unit_count
                )
            expected[(left, right)] = (score, pair_count)

    edges, _weights, _metadata = gui.cooccurrence_network(
        pages,
        top_terms=1000,
        top_edges=10**9,
        min_score=0.0,
        min_term_count=1,
        max_term_percent=100.0,
        min_cooccurrences=1,
        metric=metric,
        unit="Page",
    )
    actual = {(edge.left, edge.right): (edge.score, edge.count) for edge in edges}
    assert set(actual) == set(expected)
    for key, (score, count) in expected.items():
        assert actual[key][1] == count
        assert actual[key][0] == pytest.approx(score)


def test_cooccurrence_single_unit_with_1000_terms_stays_under_16_mb(tmp_path):
    # Measured in a scratch run at 1,000 distinct terms: the old all-pairs Counter peaked
    # at 48.7 MB, the bisect-based code at 2.7 MB. The limit is 100 MB scaled by pairs
    # ((1000/2500)^2 * 100 MB, about 16 MB).
    words = [f"t{index:04d}" for index in range(1000)]
    unit = make_page(tmp_path / "big.pdf", " ".join(words), records=[record(word) for word in words])
    tracemalloc.start()
    try:
        edges, _weights, _metadata = gui.cooccurrence_network(
            [unit],
            top_terms=50,
            top_edges=100,
            min_score=0.0,
            min_term_count=1,
            max_term_percent=100.0,
            min_cooccurrences=1,
            metric="Jaccard",
            unit="Page",
        )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(edges) == 100
    assert peak < 16 * 1024 * 1024


# ------------------------------------------------------------ 8. foreign SQLite files


def _foreign_sqlite(path):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE other (x TEXT)")
        conn.execute("INSERT INTO other VALUES ('keep me')")
    return path


def test_opening_a_foreign_sqlite_file_fails_without_changing_it(tmp_path):
    path = _foreign_sqlite(tmp_path / "foreign.sqlite")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="This file is not a QWIK project."):
        gui.load_project_db(path)
    assert path.read_bytes() == before


def test_saving_over_a_foreign_sqlite_file_fails_without_changing_it(tmp_path):
    path = _foreign_sqlite(tmp_path / "foreign.sqlite")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="is not a QWIK project; choose another file name."):
        gui.save_project_db(path, {"pages": [], "tokenizer_engine": "fugashi"})
    assert path.read_bytes() == before


def test_non_sqlite_file_is_rejected_without_changes(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("just some notes, not a database\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="This file is not a QWIK project."):
        gui.load_project_db(path)
    with pytest.raises(ValueError, match="is not a QWIK project"):
        gui.save_project_db(path, {"pages": [], "tokenizer_engine": "fugashi"})
    assert path.read_bytes() == before


def test_missing_project_path_is_not_created(tmp_path):
    path = tmp_path / "missing.kwicdb"
    with pytest.raises(FileNotFoundError):
        gui.load_project_db(path)
    assert not path.exists()


def test_existing_valid_project_still_opens(tmp_path):
    path = tmp_path / "project.kwicdb"
    gui.save_project_db(path, {"pages": [], "tokenizer_engine": "fugashi", "search_term": "alpha"})
    assert gui.is_project_db(path) is True
    loaded = gui.load_project_db(path)
    assert "pdf_paths" in loaded
    # Saving over our own project is still allowed.
    gui.save_project_db(path, {"pages": [], "tokenizer_engine": "fugashi", "search_term": "beta"})


# ------------------------------------------------------------ 9. Stanford reply framing


class _FakeProcess:
    def poll(self):
        return None


def _stanford_tagger(port):
    tagger = StanfordPOSTagger.__new__(StanfordPOSTagger)
    tagger.language = "en"
    tagger._lock = threading.Lock()
    tagger._port = port
    tagger._process = _FakeProcess()
    return tagger


def _tag_reply(line):
    return " ".join(f"{word}_NN" for word in line.split()) + "\n"


def _start_server(handler):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    port = listener.getsockname()[1]
    stop = threading.Event()

    def accept_loop():
        listener.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _addr = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=accept_loop, daemon=True)
    thread.start()

    def shutdown():
        stop.set()
        listener.close()
        thread.join(timeout=2)

    return port, shutdown


def _send_split_reply(conn, reply):
    data = reply.encode("utf-8")
    half = len(data) // 2
    conn.sendall(data[:half])
    time.sleep(0.12)
    conn.sendall(data[half:])


def _read_to_eof(conn):
    chunks = bytearray()
    while True:
        chunk = conn.recv(4096)
        if not chunk:
            return bytes(chunks)
        chunks.extend(chunk)


def _read_line(conn):
    data = bytearray()
    while b"\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def _one_line_server(received):
    """Variant one: reads one line, replies in two halves, then closes."""

    def handler(conn):
        try:
            data = _read_line(conn)
            line = data.decode("utf-8").split("\n", 1)[0]
            received.append(line)
            _send_split_reply(conn, _tag_reply(line))
        finally:
            conn.close()

    return handler


def _looping_server(received):
    """Variant two: reads lines until its input ends, answering each in two halves."""

    def handler(conn):
        try:
            data = _read_to_eof(conn).decode("utf-8")
            for line in [item for item in data.split("\n") if item]:
                received.append(line)
                _send_split_reply(conn, _tag_reply(line))
        finally:
            conn.close()

    return handler


@pytest.mark.parametrize("make_handler", [_one_line_server, _looping_server])
def test_stanford_reply_split_by_pause_is_read_whole(make_handler):
    received = []
    port, shutdown = _start_server(make_handler(received))
    try:
        tagger = _stanford_tagger(port)
        tokens = tagger.tokenize("alpha beta\ngamma")
    finally:
        shutdown()
    assert [token.surface for token in tokens] == ["alpha", "beta", "gamma"]
    assert received == ["alpha beta gamma"]


@pytest.mark.parametrize("make_handler", [_one_line_server, _looping_server])
def test_consecutive_stanford_requests_do_not_mix(make_handler):
    received = []
    port, shutdown = _start_server(make_handler(received))
    try:
        tagger = _stanford_tagger(port)
        first = tagger.tokenize("alpha beta")
        second = tagger.tokenize("gamma delta epsilon")
    finally:
        shutdown()
    assert [token.surface for token in first] == ["alpha", "beta"]
    assert [token.surface for token in second] == ["gamma", "delta", "epsilon"]


def test_empty_stanford_reply_raises_runtime_error():
    def handler(conn):
        try:
            _read_to_eof(conn)
        finally:
            conn.close()

    port, shutdown = _start_server(handler)
    try:
        tagger = _stanford_tagger(port)
        with pytest.raises(RuntimeError, match="stopped responding"):
            tagger.tokenize("alpha beta")
    finally:
        shutdown()


def test_index_worker_reports_only_non_utf8_txt_files(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    patch_global(monkeypatch, "ProcessPoolExecutor", ThreadPoolExecutor)
    shift_jis = tmp_path / "sj.txt"
    shift_jis.write_bytes("<H1>2020</H1>\n<H2>題名</H2>\n琉球の歴史について話します。\n".encode("cp932"))
    utf8 = tmp_path / "u8.txt"
    utf8.write_text("<H1>2021</H1>\n<H2>Title</H2>\nPlain body text here.\n", encoding="utf-8")
    stub = types.SimpleNamespace(events=queue.Queue())
    KWICApp._index_worker(stub, [shift_jis, utf8], {}, 7)
    events = []
    while not stub.events.empty():
        events.append(stub.events.get_nowait())
    indexed = [event for event in events if event[0] == "indexed"]
    assert len(indexed) == 1
    kind, pages, errors, generation, notes = indexed[0]
    assert generation == 7
    assert errors == []
    assert notes == ["sj.txt (Shift-JIS)"]
    assert {page.path.name for page in pages} == {"sj.txt", "u8.txt"}


def test_blank_text_is_not_sent_to_stanford():
    tagger = _stanford_tagger(1)
    assert tagger.tokenize("  \n\t ") == ()
