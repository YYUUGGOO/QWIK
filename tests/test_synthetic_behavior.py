import fitz

import kwic_pdf_gui as gui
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
    assert gui.bib_filename_hints(entries[0]) == ["demo.pdf", "demo"]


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
