import sqlite3

import fitz

import kwic_pdf_gui as gui
from qwik_patch import patch_global
from pdf_processor import KeywordSearcher, PDFProcessor


def make_unit(tmp_path, text, *, unit_type="Page", reference_start=None, headings=None):
    unit = gui.make_text_unit(
        tmp_path / "synthetic.pdf",
        "pdf",
        unit_type,
        1,
        text,
        page=1,
        headings=headings or {},
        title="Synthetic source",
        author="Test Author",
        reference_start=reference_start,
    )
    unit._token_records = [
        {
            "surface": surface,
            "lemma": lemma,
            "normalized": normalized,
            "pos_raw": pos_raw,
            "pos_kh": pos,
            "conj_type": "",
            "conj_form": "",
        }
        for surface, lemma, normalized, pos_raw, pos in [
            ("Alpha", "Alpha", "alpha", "名詞", "Noun"),
            ("沖縄", "沖縄", "沖縄", "名詞", "Noun"),
            ("Beta", "Beta", "beta", "名詞", "Noun"),
            ("沖縄", "沖縄", "沖縄", "名詞", "Noun"),
        ]
    ]
    unit.tokens = [record["normalized"] for record in unit._token_records]
    unit.token_pos = [(record["normalized"], record["pos_kh"]) for record in unit._token_records]
    return unit


def test_nfkc_and_ascii_matching_are_distinct():
    assert gui.normalize_text("ＡＢＣ　沖縄\n語") == "ABC 沖縄 語"
    assert gui.match_query("ABC", "abc", "Complete match")
    assert not gui.match_query("沖縄", "おきなわ", "Complete match")
    assert gui.match_query("沖縄語", "沖縄", "Forward match")


def test_stanford_model_mapping_and_supported_languages():
    assert gui.STANFORD_MODEL_FILES["en"] == "models/english-left3words-distsim.tagger"
    assert gui.STANFORD_MODEL_FILES["ar"] == "models/arabic.tagger"
    assert gui.STANFORD_MODEL_FILES["zh"] == "models/chinese-distsim.tagger"
    assert gui.stanford_model_status("ja") == "Unsupported"


def test_ipadic_base_forms_and_default_content_eligibility(monkeypatch, tmp_path):
    class FakeToken:
        def __init__(self, surface, feature):
            self.surface = surface
            self.feature = feature

    # IPADIC's GenericTagger layout is POS1..4, conjugation type/form, base
    # form, reading and pronunciation.  These examples used to become `なっ`,
    # `さん`, and other noisy network nodes.
    tokens = [
        FakeToken("なっ", ("動詞", "自立", "*", "*", "五段・ラ行", "連用タ接続", "なる", "ナッ", "ナッ")),
        FakeToken("さん", ("名詞", "接尾", "人名", "*", "*", "*", "さん", "サン", "サン")),
        FakeToken("写真", ("名詞", "一般", "*", "*", "*", "*", "写真", "シャシン", "シャシン")),
        FakeToken("を", ("助詞", "格助詞", "一般", "*", "*", "*", "を", "ヲ", "ヲ")),
        FakeToken("する", ("動詞", "自立", "*", "*", "サ変・スル", "基本形", "する", "スル", "スル")),
    ]
    patch_global(monkeypatch, "get_fugashi_tagger", lambda: lambda _text: tokens)
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")

    records = gui.tokenize_text_records("ignored")
    assert records[0]["lemma"] == "なる"
    assert records[0]["normalized"] == "なる"
    assert records[1]["pos_raw"] == "名詞,接尾,人名"
    assert records[1]["pos2"] == "接尾"
    assert not records[0]["default_content"]
    assert not records[1]["default_content"]
    assert records[2]["default_content"]
    assert gui.keep_token("を") and gui.keep_token("する")

    page = make_unit(tmp_path, "ignored")
    page._token_records = records
    page.tokens = [record["normalized"] for record in records]
    page.token_pos = [(record["normalized"], record["pos_kh"]) for record in records]
    assert gui.page_tokens(page, pos_filter=gui.DEFAULT_COOCCURRENCE_POS) == ["写真"]
    assert gui.page_tokens(page, pos_filter=gui.POS_CATEGORIES) == ["なる", "さん", "写真", "を", "する"]


def test_heading_units_preserve_heading_context_and_exclude_references(tmp_path):
    source = tmp_path / "corpus.txt"
    source.write_text(
        "<H1>2024</H1>\n<H2>本文</H2>沖縄の研究。\n"
        "<H2>参考文献</H2>沖縄の引用。\n",
        encoding="utf-8",
    )

    units = gui.build_heading_units(source)

    assert [unit.unit_type for unit in units] == ["H2", "H2"]
    assert units[0].h1 == "2024"
    assert units[0].document_title == "本文"
    assert units[0].text == "沖縄の研究。"
    assert units[1].text == "沖縄の引用。"

    page = make_unit(tmp_path, "本文 沖縄。参考文献 沖縄。", reference_start=6)
    included, _ = gui.search_kwic([page], "沖縄", context_chars=20, exclude_references=False)
    excluded, _ = gui.search_kwic([page], "沖縄", context_chars=20, exclude_references=True)
    assert len(included) == 2
    assert len(excluded) == 1


def test_keyword_searcher_nfkc_english_casefold_and_japanese_case_sensitivity():
    chunks = [{"text": "ＦＯＯ foo 沖縄 沖縄", "start_char": 10, "page_start": 2, "page_end": 2}]
    matches = KeywordSearcher(["ＦＯＯ", "沖縄"]).search(chunks)

    assert [(match["keyword"], match["absolute_position"]) for match in matches] == [
        ("FOO", 10),
        ("FOO", 14),
        ("沖縄", 18),
        ("沖縄", 21),
    ]
    assert all(match["page_start"] == 2 for match in matches)


def test_token_kwic_uses_injected_records_and_supports_variants(tmp_path):
    page = make_unit(tmp_path, "Alpha 沖縄 Beta 沖縄")
    rows, has_more = gui.token_kwic(
        [page],
        "Okinawa",
        context_tokens=1,
        variant_dictionary={"Okinawa": ["沖縄"]},
        target="normalized",
    )

    assert not has_more
    assert [row["keyword"] for row in rows] == ["沖縄", "沖縄"]
    assert rows[0]["left"] == "alpha"
    assert rows[0]["right"] == "beta"


def test_khcoder_style_cooccurrence_metrics_and_frequency_filters(tmp_path):
    units = []
    for index, words in enumerate(
        (("alpha", "beta"), ("alpha", "gamma"), ("alpha", "beta", "gamma")),
        start=1,
    ):
        unit = gui.make_text_unit(
            tmp_path / "network.pdf", "pdf", "Page", index, " ".join(words), page=index
        )
        unit._token_records = [
            {
                "surface": word,
                "lemma": word,
                "normalized": word,
                "pos_raw": "Noun",
                "pos_kh": "Noun",
                "conj_type": "",
                "conj_form": "",
            }
            for word in words
        ]
        unit.tokens = list(words)
        unit.token_pos = [(word, "Noun") for word in words]
        units.append(unit)

    edges, weights, metadata = gui.cooccurrence_network(
        units,
        top_terms=10,
        top_edges=10,
        min_score=0,
        min_term_count=1,
        min_cooccurrences=1,
        metric="Simpson",
        unit="Page",
        pos_filter=["Noun"],
        max_term_percent=100,
    )
    pair = next(edge for edge in edges if {edge.left, edge.right} == {"alpha", "beta"})
    assert pair.score == 1.0
    assert pair.count == 2
    assert weights["alpha"] == 3
    assert metadata["unit_frequencies"]["beta"] == 2

    filtered, _, _ = gui.cooccurrence_network(
        units,
        top_terms=10,
        top_edges=10,
        min_score=0,
        min_term_count=3,
        min_cooccurrences=1,
        metric="Jaccard",
        unit="Page",
        pos_filter=["Noun"],
        max_term_percent=100,
    )
    assert filtered == []


def test_cooccurrence_preserves_term_frequency_but_uses_binary_unit_presence(tmp_path, monkeypatch):
    page = gui.make_text_unit(tmp_path / "repeated.pdf", "pdf", "Page", 1, "alpha alpha beta", page=1)
    patch_global(monkeypatch, "page_tokens", lambda *_args, **_kwargs: ["alpha", "alpha", "beta"])

    edges, weights, metadata = gui.cooccurrence_network(
        [page],
        top_terms=10,
        top_edges=10,
        min_score=0,
        min_term_count=1,
        min_cooccurrences=1,
        metric="Jaccard",
        unit="Page",
        max_term_percent=100,
    )

    pair = next(edge for edge in edges if {edge.left, edge.right} == {"alpha", "beta"})
    assert pair.count == 1
    assert pair.score == 1.0
    assert weights["alpha"] == 2
    assert metadata["term_frequencies"]["alpha"] == 2
    assert metadata["unit_frequencies"]["alpha"] == 1


def test_cooccurrence_defaults_to_sentence_units_and_page_remains_available(tmp_path, monkeypatch):
    page = gui.make_text_unit(
        tmp_path / "sentences.pdf", "pdf", "Page", 1, "alpha beta. alpha gamma.", page=1
    )

    def tokens_for_unit(unit, *_args, **_kwargs):
        if unit.unit_type == "Page":
            return ["alpha", "beta", "alpha", "gamma"]
        return ["alpha", "beta"] if "beta" in unit.text else ["alpha", "gamma"]

    patch_global(monkeypatch, "page_tokens", tokens_for_unit)
    options = {
        "top_terms": 10,
        "top_edges": 10,
        "min_score": 0,
        "min_term_count": 1,
        "min_cooccurrences": 1,
        "metric": "Jaccard",
        "max_term_percent": 100,
    }

    sentence_edges, _, sentence_metadata = gui.cooccurrence_network([page], **options)
    page_edges, _, page_metadata = gui.cooccurrence_network([page], unit="Page", **options)
    sentence_pairs = {frozenset((edge.left, edge.right)) for edge in sentence_edges}
    page_pairs = {frozenset((edge.left, edge.right)) for edge in page_edges}

    assert sentence_metadata["unit"] == "Sentence"
    assert sentence_metadata["unit_count"] == 2
    assert frozenset(("beta", "gamma")) not in sentence_pairs
    assert page_metadata["unit_count"] == 1
    assert frozenset(("beta", "gamma")) in page_pairs


def test_top_terms_limits_display_without_preemptively_dropping_candidates(tmp_path):
    units = []
    for index, words in enumerate((("alpha", "beta"), ("alpha", "gamma")), start=1):
        unit = gui.make_text_unit(tmp_path / "ranked.pdf", "pdf", "Page", index, " ".join(words), page=index)
        unit._token_records = [
            {
                "surface": word,
                "lemma": word,
                "normalized": word,
                "pos_raw": "名詞,一般",
                "pos_kh": "Noun",
                "pos1": "名詞",
                "pos2": "一般",
                "pos3": "",
                "pos4": "",
                "script": "other",
                "default_content": True,
                "conj_type": "",
                "conj_form": "",
            }
            for word in words
        ]
        unit.tokens = list(words)
        unit.token_pos = [(word, "Noun") for word in words]
        units.append(unit)

    _edges, _weights, metadata = gui.cooccurrence_network(
        units,
        top_terms=1,
        top_edges=10,
        min_score=0,
        min_term_count=1,
        min_cooccurrences=1,
        unit="Page",
        pos_filter=["Noun"],
        max_term_percent=100,
    )
    assert metadata["candidate_count"] == 3
    assert len(metadata["display_terms"]) == 1


def test_codebook_and_bibtex_parsing(tmp_path):
    assert gui.parse_codebook("# location\n沖縄, 琉球\n* language\nJapanese\n") == {
        "location": ["沖縄", "琉球"],
        "language": ["Japanese"],
    }

    bib = tmp_path / "references.bib"
    bib.write_text(
        "@article{demo, title = {A {Study} of Okinawa}, author = {Doe, Jane}, year = {2024}, file = {demo.pdf}}",
        encoding="utf-8",
    )
    entries = gui.parse_bibtex_file(bib)
    assert len(entries) == 1
    assert entries[0].key == "demo"
    assert entries[0].title == "A Study of Okinawa"
    assert entries[0].author == "Doe, Jane"
    assert entries[0].year == "2024"
    assert gui.bib_filename_hints(entries[0]) == {"demo"}


def test_project_database_round_trip(tmp_path):
    page = make_unit(tmp_path, "Alpha 沖縄 Beta 沖縄", headings={"1": "2024", "2": "Demo"})
    entry = gui.BibEntry("demo", "Demo title", author="Doe", year="2024", source="refs.bib", fields={"file": "demo.pdf"})
    data = {
        "pdf_paths": [str(tmp_path / "synthetic.pdf")],
        "search_term": "沖縄",
        "context_chars": 42,
        "exclude_references": True,
        "variant_dictionary": {"沖縄": ["おきなわ"]},
        "codes": {"location": ["沖縄"]},
        "bib_entries": [entry],
        "metadata": {str(page.path): {"title": "Demo", "author": "Doe"}},
        "pages": [page],
    }
    db_path = tmp_path / "project.qwik"

    gui.save_project_db(db_path, data)
    loaded = gui.load_project_db(db_path)

    assert loaded["pdf_paths"] == data["pdf_paths"]
    assert loaded["search_term"] == "沖縄"
    assert loaded["context_chars"] == 42
    assert loaded["exclude_references"] is True
    assert loaded["variant_dictionary"] == {"沖縄": ["おきなわ"]}
    assert loaded["codes"] == {"location": ["沖縄"]}
    assert loaded["bib_entries"][0] == entry
    assert len(loaded["pages"]) == 1
    assert loaded["pages"][0].text == page.text
    assert loaded["pages"][0].h1 == "2024"
    assert loaded["pages"][0].tokens == page.tokens


def test_project_database_invalidates_tokens_when_tokenization_contract_changes(tmp_path):
    page = make_unit(tmp_path, "Alpha 沖縄")
    db_path = tmp_path / "project.qwik"
    gui.save_project_db(
        db_path,
        {"pages": [page], "tokenizer_engine": "fugashi"},
    )
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE settings SET value = ? WHERE key = 'tokenizer_signature'",
            ("legacy-signature",),
        )
        connection.commit()

    loaded = gui.load_project_db(db_path)
    assert loaded["pages"][0].tokens is None
    assert loaded["pages"][0].token_pos is None


def test_pdf_extraction_normalizes_text_and_maps_pages(tmp_path):
    pdf_path = tmp_path / "tiny.pdf"
    with fitz.open() as doc:
        # The built-in PDF font is not Unicode-complete on every platform;
        # keep this fixture font-independent while testing normalization and
        # page-offset mapping.
        for text in ("ABC  Okinawa", "Second page  Okinawa"):
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(pdf_path)

    extracted, page_map = PDFProcessor.extract_text_from_pdf(str(pdf_path))

    assert "ABC Okinawa" in extracted
    assert "Second page Okinawa" in extracted
    assert len(page_map) == 2
    assert PDFProcessor.page_for_offset(page_map[0][0], page_map) == 1
    assert PDFProcessor.page_for_offset(page_map[1][0], page_map) == 2
