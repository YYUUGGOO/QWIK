"""Regression tests for result accuracy: case folding, Chinese segmentation,
reference exclusion, BibTeX file matching, paragraph units and unit identity."""

import types
from pathlib import Path

import fitz

import kwic_pdf_gui as gui
from qwik_patch import patch_global
from kwic_pdf_gui import KWICApp
from qwik.tokenization import _pretokenize_text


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


def make_page(path, raw, *, unit_type="Page", page=1, records=None, headings=None, reference=True):
    text = gui.normalize_text(raw)
    unit = gui.make_text_unit(
        path,
        "pdf" if str(path).endswith(".pdf") else "txt",
        unit_type,
        page,
        text,
        page=page,
        headings=headings or {},
        title="Result accuracy source",
        reference_start=gui.find_reference_start(raw, text) if reference else None,
    )
    if records is not None:
        unit._token_records = records
        unit.tokens = [item["normalized"] for item in records]
        unit.token_pos = [(item["normalized"], item["pos_kh"]) for item in records]
    return unit


def tokens_for(text):
    """Simple whitespace tokenizer that produces token records for a unit."""
    return [record(word.strip(".,")) for word in text.split() if word.strip(".,")]


# ---------------------------------------------------------------- case folding

def test_case_insensitive_matching_for_non_ascii_text(tmp_path):
    path = tmp_path / "a.pdf"
    page = make_page(
        path,
        "École et école. ÉCOLE finale.",
        records=[record("École"), record("et"), record("école"), record("ÉCOLE")],
    )
    rows, _ = gui.search_kwic([page], "école", 5)
    assert [row["keyword"] for row in rows] == ["École", "école", "ÉCOLE"]

    rows, _ = gui.token_kwic([page], "école", mode="Complete match")
    assert len(rows) == 3

    sentences, _ = gui.sentence_kwic([page], "école")
    assert len(sentences) == 2  # "École et école." and "ÉCOLE finale."

    target_count, _collocates = gui.term_collocates([page], "ÉCOLE", window=2)
    assert target_count == 3


def test_complete_match_does_not_match_inside_longer_word(tmp_path):
    path = tmp_path / "b.pdf"
    page = make_page(path, "été étés", records=[record("été"), record("étés")])
    rows, _ = gui.search_kwic([page], "Été", 5, match_mode="complete match")
    assert [row["keyword"] for row in rows] == ["été"]
    rows, _ = gui.token_kwic([page], "Été", mode="Complete match")
    assert [row["keyword"] for row in rows] == ["été"]


def test_regex_token_queries_are_not_casefolded(tmp_path):
    path = tmp_path / "c.pdf"
    page = make_page(path, "École Test", records=[record("École"), record("Test")])
    rows, _ = gui.token_kwic([page], r"\S+", mode="Regex")
    assert len(rows) == 2


def test_excluded_words_and_regex_are_case_insensitive_for_non_ascii(tmp_path):
    path = tmp_path / "d.pdf"
    page = make_page(path, "École école Test", records=[record("École"), record("école"), record("Test")])
    rows = gui.frequency_rows([page], 10, excluded_words=gui.parse_wordlist("École"))
    assert [lemma for lemma, _tf, _df in rows] == ["test"]
    assert gui.page_tokens(page, excluded_words=gui.parse_wordlist("/^École$/")) == ["test"]


def test_join_rules_match_case_insensitively_for_non_ascii_tokens():
    rules = gui.parse_join_rules("ÉcoleNormale = École, Normale")
    assert gui.apply_join_rules(["école", "normale", "x"], rules) == ["ÉcoleNormale", "x"]
    pairs = [("école", "N"), ("normale", "N")]
    assert gui.apply_join_rules_with_pos(pairs, rules) == [("ÉcoleNormale", "N")]


def test_script_category_counts_accented_latin_as_latin():
    assert gui.script_category("É") == "Latin"
    assert gui.script_category("é") == "Latin"
    assert gui.script_category("沖") == "Kanji"


def test_is_unspaced_script_detects_non_space_delimited_scripts():
    assert gui.is_unspaced_script("沖縄")
    assert gui.is_unspaced_script("ありがとう")
    assert gui.is_unspaced_script("ภาษา")
    assert not gui.is_unspaced_script("École")
    assert not gui.is_unspaced_script("hello world")


def test_compound_helpers_respect_script_spacing():
    assert not gui.likely_compound_parts("hello", "world")
    assert gui.likely_compound_parts("沖縄", "大学")
    assert gui.join_compound_parts("沖縄", "大学") == "沖縄大学"
    assert gui.join_compound_parts("hello", "world") == "hello world"


# ---------------------------------------------------------- Chinese segmentation

def test_chinese_pretokenizer_segments_han_and_keeps_latin_and_punctuation_whole():
    result = _pretokenize_text("École, 我们在北京大学学习。", "zh").split(" ")
    assert "École" in result
    assert "," in result
    assert "北京大学" in result
    assert "北" not in result


def test_non_chinese_pretokenizer_is_unchanged():
    assert _pretokenize_text("École, test.", "fr") == "École , test ."


# ------------------------------------------------------------ reference exclusion

def test_find_reference_start_uses_heading_line_not_body_word():
    raw = "The references are at the end.\nReferences\nSmith"
    normalized = gui.normalize_text(raw)
    assert gui.find_reference_start(raw, normalized) == normalized.index("References")
    assert gui.find_reference_start("Only body text", "Only body text") is None


def test_reference_exclusion_for_kwic_units_and_following_pages(tmp_path):
    source_a = tmp_path / "a.pdf"
    source_b = tmp_path / "b.pdf"
    raw_one = "Alpha word here.\nReferences\nSmith word"
    raw_two = "Beta word again.\nSmith word"
    one = make_page(source_a, raw_one, page=1, records=[record("Alpha"), record("word"), record("here"), record("References"), record("Smith"), record("word")])
    two = make_page(source_a, raw_two, page=2, records=[record("Beta"), record("word")], reference=False)
    other = make_page(source_b, "Word in other file.", page=1, records=[record("Word")], reference=False)
    pages = [one, two, other]
    assert one.reference_start == gui.normalize_text(raw_one).index("References")

    rows, _ = gui.search_kwic(pages, "word", 20, exclude_references=True)
    assert len(rows) == 2
    assert all("Smith" not in row["right"] for row in rows)

    token_rows, _ = gui.token_kwic(pages, "word", mode="Complete match", exclude_references=True)
    assert len(token_rows) == 2  # only the pre-reference "word" of a.pdf and the word in b.pdf

    sentence_rows, _ = gui.sentence_kwic(pages, "word", exclude_references=True)
    assert len(sentence_rows) == 2
    assert all("Smith" not in row["right"] for row in sentence_rows)

    all_rows, _ = gui.token_kwic(pages, "word", mode="Complete match")
    assert len(all_rows) == 4


def test_reference_exclusion_propagates_to_sentence_paragraph_and_document_units(tmp_path):
    source = make_page(tmp_path / "a.pdf", "Alpha word here.\nReferences\nSmith word", records=[])
    sentences = gui.build_sentence_units(source)
    paragraphs = gui.build_paragraph_units(source)
    document = gui.build_document_unit([source])

    sentence_hits = [unit for unit in sentences if "Smith" in unit.text and unit.reference_start is None]
    assert not sentence_hits
    for unit in sentences + paragraphs + [document]:
        ref = unit.reference_start
        if ref is not None:
            assert 0 <= ref <= len(unit.text)
    kept = [unit.text for unit in paragraphs if unit.reference_start is not None]
    assert kept and all(unit.text[: unit.reference_start].strip() == "Alpha word here." for unit in paragraphs if unit.reference_start)
    assert document.reference_start == gui.normalize_text("Alpha word here.\nReferences\nSmith word").index("References")
    assert document.text[: document.reference_start].strip() == "Alpha word here."


def test_document_reference_offset_accounts_for_skipped_units_and_separators(tmp_path):
    empty = make_page(tmp_path / "a.pdf", "", page=1, reference=False)
    first = make_page(tmp_path / "a.pdf", "Body one.", page=2, reference=False)
    second = make_page(tmp_path / "a.pdf", "References\nSmith", page=3)
    document = gui.build_document_unit([empty, first, second])
    assert document.text == "Body one. References Smith"
    assert document.reference_start == len("Body one. ")


# ----------------------------------------------------------------- BibTeX paths

def test_windows_bibtex_file_field_survives_parsing_and_matches(tmp_path):
    raw = (
        "@article{smith2020,\n"
        "  title = {A Study of Okinawa},\n"
        "  file = {C\\:\\\\Users\\\\x\\\\Smith 2020.pdf:PDF}\n"
        "}"
    )
    entry = gui.parse_bib_entry(raw, tmp_path / "refs.bib")
    assert entry is not None
    assert entry.fields["file"] == "C\\:\\\\Users\\\\x\\\\Smith 2020.pdf:PDF"
    assert "smith 2020" in gui.bib_filename_hints(entry)
    assert gui.match_bib_entry_to_document(entry, Path("/data/Smith 2020.pdf"), "") == 100


def test_bibtex_filename_hint_formats():
    cases = {
        "Smith 2020.pdf": {"smith 2020"},
        ":/home/x/Smith 2020.pdf:PDF": {"smith 2020"},
        "Smith, J. 2020.pdf:files/12/Smith, J. 2020.pdf:application/pdf": {"smith, j. 2020"},
        "a.pdf, b.pdf": {"a", "b"},
    }
    for value, expected in cases.items():
        entry = gui.BibEntry("k", "A title", fields={"file": value})
        assert gui.bib_filename_hints(entry) == expected, value

    url_entry = gui.BibEntry("k", "A title", fields={"url": "https://x.org/p/Smith%202020.pdf"})
    assert gui.bib_filename_hints(url_entry) == {"smith 2020"}


def test_bibtex_match_requires_exact_stem_and_rejects_other_documents():
    entry = gui.BibEntry("k", "A study", fields={"file": "Smith 2020.pdf"})
    assert gui.match_bib_entry_to_document(entry, Path("/x/Jones 2020.pdf"), "") == 0
    assert gui.match_bib_entry_to_document(entry, Path("/x/Smith 2020 copy.pdf"), "") == 0
    assert gui.match_bib_entry_to_document(entry, Path("/x/SMITH 2020.pdf"), "") == 100


# -------------------------------------------------------------- paragraph units

def test_paragraphs_from_generated_pdf_with_wrapping_lines(tmp_path):
    path = tmp_path / "wrapped.pdf"
    first = (
        "This is the first paragraph, which wraps across several lines because it is "
        "long enough to need wrapping inside a narrow text box on the page."
    )
    second = (
        "The second paragraph starts far below and also wraps across several lines "
        "so that the extractor has to rejoin the wrapped text correctly."
    )
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 300, 300), first, fontsize=11, fontname="helv")
    page.insert_textbox(fitz.Rect(50, 340, 300, 600), second, fontsize=11, fontname="helv")
    doc.save(path)
    doc.close()

    units = gui.build_units_for_source(path, "Paragraph")
    assert [unit.text for unit in units] == [gui.normalize_text(first), gui.normalize_text(second)]
    page_unit = gui.build_units_for_source(path, "Page")[0]
    assert page_unit.paragraph_starts is not None
    assert page_unit.paragraph_starts[0] == 0
    assert page_unit.text == gui.normalize_text(first + " " + second)
    assert page_unit.paragraph_starts[1] == len(gui.normalize_text(first)) + 1


def test_paragraphs_from_txt_use_blank_lines(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text(
        "<H1>2024</H1>\n<H2>Title</H2>\n<H3>Heading</H3>\n"
        "First paragraph line one\ncontinues here.\n\nSecond paragraph starts here.\n",
        encoding="utf-8",
    )
    units = gui.build_units_for_source(path, "Paragraph")
    assert [unit.text for unit in units] == [
        "First paragraph line one continues here.",
        "Second paragraph starts here.",
    ]
    heading = gui.build_heading_units(path)[0]
    assert heading.paragraph_starts == [0, len("First paragraph line one continues here.") + 1]


def test_paragraph_starts_round_trip_and_missing_column_still_opens(tmp_path):
    path = tmp_path / "wrapped.txt"
    path.write_text("<H1>2024</H1>\n<H2>Title</H2>\nAlpha beta.\n\nGamma delta.\n", encoding="utf-8")
    heading = gui.build_heading_units(path)[0]
    db_path = tmp_path / "project.qwik"
    gui.save_project_db(db_path, {"pages": [heading], "tokenizer_engine": "fugashi"})
    loaded = gui.load_project_db(db_path)
    assert loaded["pages"][0].paragraph_starts == heading.paragraph_starts

    import sqlite3

    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE text_units DROP COLUMN paragraph_starts")
    reopened = gui.load_project_db(db_path)
    assert reopened["pages"][0].paragraph_starts is None
    assert reopened["pages"][0].text == heading.text


# ---------------------------------------------------------- ids and frequencies

def test_derived_unit_ids_are_unique_across_pages_and_document_frequency_is_correct(tmp_path):
    path = tmp_path / "a.pdf"
    page_one = make_page(path, "Alpha beta.", page=1, reference=False)
    page_two = make_page(path, "Alpha delta.", page=2, reference=False)
    paragraphs = gui.build_paragraph_units(page_one) + gui.build_paragraph_units(page_two)
    sentences = gui.build_sentence_units(page_one) + gui.build_sentence_units(page_two)
    for unit in paragraphs + sentences:
        unit._token_records = tokens_for(unit.text)
    assert len({unit.unit_id for unit in paragraphs}) == len(paragraphs) == 2
    assert len({unit.unit_id for unit in sentences}) == len(sentences) == 2
    assert paragraphs[0].unit_id == f"{page_one.unit_id}:paragraph:1"
    entries = {entry.lemma: entry for entry in gui.vocabulary_entries(paragraphs)}
    assert entries["alpha"].df == 2
    assert entries["alpha"].tf == 2


# ------------------------------------------------------- perform_search wiring

def test_perform_search_passes_exclude_references_to_token_and_sentence_context(monkeypatch, tmp_path):
    calls = {}

    def spy(name):
        def fake(*args, **kwargs):
            calls[name] = kwargs.get("exclude_references")
            return [], False
        return fake

    patch_global(monkeypatch, "token_kwic", spy("token"))
    patch_global(monkeypatch, "sentence_kwic", spy("sentence"))
    stub = types.SimpleNamespace(pages=[make_page(tmp_path / "a.pdf", "Alpha", reference=False)])
    base = {
        "term": "alpha",
        "context_chars": 10,
        "analysis_unit": "Page",
        "context_mode": "Tokens",
        "kwic_target": "normalized",
        "kwic_mode": "Normalized",
        "kwic_match_mode": "literal",
        "kwic_sort": "document order",
        "kwic_pos_filter": None,
        "variant_dictionary": {},
        "offset": 0,
        "limit": None,
        "exclude_references": True,
        "code_name": "",
    }
    KWICApp.perform_search(stub, "kwic", dict(base))
    assert calls["token"] is True

    sentence_kwargs = dict(base, context_mode="Sentence", kwic_target="raw text", kwic_mode="Literal")
    KWICApp.perform_search(stub, "kwic", sentence_kwargs)
    assert calls["sentence"] is True


def test_double_spaced_pdf_blocks_merge_only_when_sentence_continues():
    blocks = ["The sentence is split", "across two blocks.", "New paragraph here", "Starts with a capital."]
    assert gui.merge_pdf_block_parts(blocks) == [
        "The sentence is split across two blocks.",
        "New paragraph here",
        "Starts with a capital.",
    ]
    assert gui.merge_pdf_block_parts(["Ends with a question?", "lowercase after it"]) == [
        "Ends with a question?",
        "lowercase after it",
    ]


def test_fugashi_records_fold_non_ascii_normalized_forms(monkeypatch):
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    records = gui.tokenize_text_records("École école")
    assert records, "the real fugashi tagger should return tokens"
    assert any(record["surface"] == "École" for record in records)
    assert all(record["normalized"] == "école" for record in records)


def test_loaded_project_tokens_are_folded_for_older_saves(tmp_path):
    path = tmp_path / "older.pdf"
    page = make_page(
        path,
        "École école",
        page=1,
        reference=False,
        records=[record("École", normalized="École"), record("école", normalized="école")],
    )
    db_path = tmp_path / "older.qwik"
    gui.save_project_db(db_path, {"pages": [page], "tokenizer_engine": "fugashi"})

    loaded = gui.load_project_db(db_path)["pages"][0]
    assert loaded.tokens == ["école", "école"]
    assert [item["normalized"] for item in gui.unit_token_records(loaded)] == ["école", "école"]
    rows, _ = gui.token_kwic([loaded], "École", mode="Complete match")
    assert len(rows) == 2


# ------------------------------------------------- case and proper-noun counting

def test_case_variants_count_together_in_frequency_rows(tmp_path):
    path = tmp_path / "the.pdf"
    first = make_page(path, "The the", page=1, reference=False, records=[record("The"), record("the")])
    second = make_page(path, "THE", page=2, reference=False, records=[record("THE")])
    for mode in ("Term frequency", "Document/unit frequency"):
        assert gui.frequency_rows([first, second], 10, mode=mode) == [("the", 3, 2)]


def test_proper_noun_and_noun_forms_merge_in_frequency_but_not_by_pos(tmp_path):
    path = tmp_path / "model.pdf"
    page = make_page(
        path,
        "Model model",
        page=1,
        reference=False,
        records=[record("Model", pos="Proper noun"), record("model", pos="Noun")],
    )
    for mode in ("Term frequency", "Document/unit frequency"):
        assert gui.frequency_rows([page], 10, mode=mode) == [("model", 2, 1)]

    entries = gui.vocabulary_entries([page])
    assert sorted((entry.lemma, entry.pos_kh) for entry in entries) == [
        ("model", "Noun"),
        ("model", "Proper noun"),
    ]
    assert sorted(gui.frequency_rows([page], 10, mode="By POS")) == [("Noun", 1, ""), ("Proper noun", 1, "")]


def test_japanese_proper_and_common_nouns_stay_separate(tmp_path):
    path = tmp_path / "okinawa.pdf"
    page = make_page(
        path,
        "沖縄 沖縄",
        page=1,
        reference=False,
        records=[record("沖縄", pos="Noun"), record("沖縄", pos="Proper noun")],
    )
    rows = gui.frequency_rows([page], 10)
    assert rows == [("沖縄", 1, 1), ("沖縄", 1, 1)]
    assert len(gui.vocabulary_entries([page], merge_proper_nouns=True)) == 2


def test_surfaces_keep_original_forms_and_statistics_count_one_type(tmp_path):
    path = tmp_path / "ecole.pdf"
    page = make_page(path, "École école", page=1, reference=False, records=[record("École"), record("école")])
    entries = gui.vocabulary_entries([page])
    assert len(entries) == 1
    assert entries[0].lemma == "école"
    assert set(entries[0].surfaces) == {"École", "école"}
    stats = gui.vocabulary_statistics([page])
    assert stats["analyzed_types"] == 1
    assert stats["analyzed_tokens"] == 2
