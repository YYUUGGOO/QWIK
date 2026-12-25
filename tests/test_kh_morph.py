"""KH Coder's own word splitting (config/khcN/khcN_ch.txt) read by qwik.khmorph.

All files here are synthetic: they are written by the tests, with made-up words."""

from __future__ import annotations

import pytest

from qwik import coding as qcoding
from qwik import khmorph as km


def _rows(*lines):
    """Token rows: surface, reading, base form, POS (tab-separated), each text line ended by EOS."""
    return "\n".join(lines) + "\n"


SAMPLE = _rows(
    "<H1>\t<H1>\t<H1>\tタグ\t\t",
    "りんご\tりんご\tりんご\t名詞-一般\t\t",
    "</H1>\t</H1>\t</H1>\tタグ\t\t",
    "EOS",
    "みかん\tみかん\tみかん\t名詞-一般\t\t",
    "。\t。\t。\t記号-句点\t\t",
    "ばなな\tばなな\tばなな\t名詞-一般\t\t",
    "。\t。\t。\t記号-句点\t\t",
    "EOS",
    "<H2>\t<H2>\t<H2>\tタグ\t\t",
    "<東京都>\tとうきょうと\t<東京都>\tタグ\t\t",
    "。\t。\t。\t記号-句点\t\t",
    "</H2>\t</H2>\t</H2>\tタグ\t\t",
    "EOS",
    "ぶどう\tぶどう\tぶどう\t名詞-一般\t\t",
    "。\t。\t。\t記号-句点\t\t",
    "EOS",
)


def _write(tmp_path, data: bytes, name="synthetic_ch.txt"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _surfaces(morph):
    return [token[1] for line in morph.lines for token in line]


# ------------------------------------------------------------------ reading and encodings

def test_reads_utf8_with_bom_and_crlf(tmp_path):
    data = b"\xef\xbb\xbf" + SAMPLE.replace("\n", "\r\n").encode("utf-8")
    morph = km.read_kh_morph(_write(tmp_path, data))
    assert morph.encoding == "UTF-8"
    assert morph.bad_lines == 0
    assert "りんご" in _surfaces(morph)


def test_reads_cp932_and_euc_jp_to_the_same_tokens(tmp_path):
    utf8 = km.read_kh_morph(_write(tmp_path, SAMPLE.encode("utf-8"), "a_ch.txt"))
    sjis = km.read_kh_morph(_write(tmp_path, SAMPLE.encode("cp932"), "b_ch.txt"))
    euc = km.read_kh_morph(_write(tmp_path, SAMPLE.encode("euc_jp"), "c_ch.txt"))
    assert sjis.encoding == "Shift-JIS (cp932)"
    assert euc.encoding == "EUC-JP"
    assert sjis.lines == utf8.lines == euc.lines


def test_split_only_at_newlines_not_at_nel_or_line_separator(tmp_path):
    text = _rows("a\u0085b\tab\tab\t名詞-一般\t\t", "EOS", "c\u2028d\tcd\tcd\t名詞-一般\t\t", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    assert _surfaces(morph) == ["a\u0085b", "c\u2028d"]
    assert len(morph.lines) == 2


def test_names_are_not_normalised(tmp_path):
    text = _rows("ＡＢ\tab\tＡＢ\t名詞-固有名詞-地域-一般\t\t", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    assert _surfaces(morph) == ["ＡＢ"]


def test_not_a_kh_file_is_a_clear_error(tmp_path):
    with pytest.raises(km.MorphFileError) as info:
        km.read_kh_morph(_write(tmp_path, "just a sentence without columns\n".encode("utf-8")))
    assert str(info.value) == km.NOT_A_KH_FILE


def test_empty_file_is_a_clear_error(tmp_path):
    with pytest.raises(km.MorphFileError) as info:
        km.read_kh_morph(_write(tmp_path, b"  \n"))
    assert str(info.value) == km.NOT_A_KH_FILE


def test_undecodable_bytes_are_a_clear_error(tmp_path):
    with pytest.raises(km.MorphFileError, match="not UTF-8, Shift-JIS"):
        km.read_kh_morph(_write(tmp_path, b"\x81\x20\xff\xfe\x00\x80\t\t\t\t\n"))


def test_short_lines_are_counted_not_fatal(tmp_path):
    text = _rows("りんご\tりんご\tりんご\t名詞-一般\t\t", "broken\tonly-two-columns", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    assert morph.bad_lines == 1
    assert _surfaces(morph) == ["りんご"]


def test_cache_follows_size_and_modification_time(tmp_path):
    path = _write(tmp_path, SAMPLE.encode("utf-8"))
    first = km.read_kh_morph(path)
    assert km.read_kh_morph(path) is first
    path.write_bytes((SAMPLE + _rows("すいか\tすいか\tすいか\t名詞-一般\t\t", "EOS")).encode("utf-8"))
    changed = km.read_kh_morph(path)
    assert changed is not first
    assert "すいか" in _surfaces(changed)


# ------------------------------------------------------------------ tokens

def test_headings_are_structure_and_forced_words_lose_one_pair_of_brackets(tmp_path):
    morph = km.read_kh_morph(_write(tmp_path, SAMPLE.encode("utf-8")))
    kinds = [token[0] for line in morph.lines for token in line]
    assert km.HEADING_OPEN in kinds and km.HEADING_CLOSE in kinds
    forced = [token for line in morph.lines for token in line if token[0] == km.FORCED]
    assert [token[1] for token in forced] == ["東京都"]


def test_lowercase_heading_tags_count_and_levels_are_kept(tmp_path):
    text = _rows("<h4>\t<h4>\t<h4>\tタグ\t\t", "りんご\tりんご\tりんご\t名詞-一般\t\t", "</h4>\t</h4>\t</h4>\tタグ\t\t", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    opens = [token for line in morph.lines for token in line if token[0] == km.HEADING_OPEN]
    assert opens[0][4] == 4


def test_empty_base_form_is_the_surface_and_unknown_is_mecab_unknown(tmp_path):
    text = _rows(
        "ねこ\t\t\t名詞-一般\t\t",
        "ミケ\tミケ\tミケ\tUNKNOWN\t\t",
        "EOS",
    )
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    cat, unknown = morph.lines[0]
    assert cat[2] == "ねこ"
    assert unknown[3] == "未知語"
    record = km._record(unknown[0], unknown[1], unknown[2], unknown[3], False)
    assert qcoding.kh_pos(record) == "未知語"   # KH Coder's fix_michigo: a letter or kana makes it 未知語
    symbol = km._record(km.WORD, "・", "・", "未知語", False)
    assert qcoding.kh_pos(symbol) == "その他"


# ------------------------------------------------------------------ units

def _units(tmp_path, unit, excluded=None, text=SAMPLE):
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8"), f"{unit}_ch.txt"))
    return km.units(morph, unit, excluded)


def _texts(units):
    return [unit.text for unit in units]


def test_sentences_end_at_maru_except_inside_a_heading(tmp_path):
    texts = _texts(_units(tmp_path, "Sentence"))
    assert texts == ["りんご", "みかん。", "ばなな。", "東京都。", "ぶどう。"]


def test_paragraphs_are_lines_and_never_headings(tmp_path):
    # KH Coder's dan table: a heading (and the text after </Hn> on its line) has dan 0 and is in no paragraph
    assert _texts(_units(tmp_path, "Paragraph")) == ["みかん。ばなな。", "ぶどう。"]


def test_text_after_a_heading_on_its_line_is_in_no_paragraph(tmp_path):
    text = _rows("<H1>\t<H1>\t<H1>\tタグ\t\t", "見出し\t見出し\t見出し\t名詞-一般\t\t",
                 "</H1>\t</H1>\t</H1>\tタグ\t\t", "同じ行\t同じ行\t同じ行\t名詞-一般\t\t", "EOS",
                 "次の行\t次の行\t次の行\t名詞-一般\t\t", "EOS")
    assert _texts(_units(tmp_path, "Paragraph", text=text)) == ["次の行"]
    # KH Coder starts a new sentence at a line break or 。, not at a heading: the heading's sentence goes on
    assert _texts(_units(tmp_path, "Sentence", text=text)) == ["見出し同じ行", "次の行"]


def test_an_empty_heading_is_an_empty_unit_with_its_higher_headings(tmp_path):
    text = _rows("<H2>\t<H2>\t<H2>\tタグ\t\t", "節\t節\t節\t名詞-一般\t\t", "EOS",
                 "<H3>\t<H3>\t<H3>\tタグ\t\t", "</H3>\t</H3>\t</H3>\tタグ\t\t", "EOS")
    units = _units(tmp_path, "H3", text=text)
    assert _texts(units) == [""]
    assert units[0].variables["Heading1"] == ""
    assert units[0].variables["Heading2"] == "節"
    assert units[0].variables["Heading3"] == ""
    assert units[0].records == []
    # an empty unit next to a full one is still counted, and the table can be built
    from qwik import khwords as kw
    assert [u.text for u in _units(tmp_path, "H2", text=text)] == ["節"]
    kw.build_word_table(units, kw.default_pos_names(), 1, None, 1, None)


def test_exclude_list_matches_the_base_form_not_the_surface(tmp_path):
    text = _rows("行っ\t行っ\t行く\t動詞-自立\t\t", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    by_base = km.units(morph, "Page", lambda form: form == "行く")
    assert [r["coding_excluded"] for r in by_base[0].records] == [True]
    by_surface = km.units(morph, "Page", lambda form: form == "行っ")
    assert [r["coding_excluded"] for r in by_surface[0].records] == [False]


def test_exclude_comparison_is_nfkc_and_casefolded_but_names_are_kept(tmp_path):
    text = _rows("ＡＢ\tab\tＡＢ\t名詞-固有名詞-地域-一般\t\t", "EOS")
    morph = km.read_kh_morph(_write(tmp_path, text.encode("utf-8")))
    units = km.units(morph, "Page", lambda form: form == "ab")
    assert units[0].records[0]["surface"] == "ＡＢ"
    assert units[0].records[0]["coding_excluded"] is True

def test_hn_units_hold_their_heading_and_everything_to_the_next_same_or_higher_heading(tmp_path):
    assert _texts(_units(tmp_path, "H2")) == ["東京都。ぶどう。"]   # heading words, then the text to the end
    assert _texts(_units(tmp_path, "H1")) == ["りんご" + "みかん。ばなな。東京都。ぶどう。"]
    assert _texts(_units(tmp_path, "H3")) == []                    # no H3 in this file: no H3 unit


def test_text_outside_any_hn_is_in_no_hn_unit(tmp_path):
    text = _rows("りんご\tりんご\tりんご\t名詞-一般\t\t", "EOS", "<H2>\t<H2>\t<H2>\tタグ\t\t",
                 "みかん\tみかん\tみかん\t名詞-一般\t\t", "</H2>\t</H2>\t</H2>\tタグ\t\t", "EOS")
    units = _units(tmp_path, "H2", text=text)
    assert _texts(units) == ["みかん"]


def test_deeper_headings_stay_in_the_unit_of_their_parent(tmp_path):
    text = _rows(
        "<H2>\t<H2>\t<H2>\tタグ\t\t", "A節\tA\tA\t名詞-一般\t\t", "</H2>\t</H2>\t</H2>\tタグ\t\t", "EOS",
        "<H3>\t<H3>\t<H3>\tタグ\t\t", "B項\tB\tB\t名詞-一般\t\t", "</H3>\t</H3>\t</H3>\tタグ\t\t", "EOS",
        "<H4>\t<H4>\t<H4>\tタグ\t\t", "C小項\tC\tC\t名詞-一般\t\t", "</H4>\t</H4>\t</H4>\tタグ\t\t", "EOS",
        "<H2>\t<H2>\t<H2>\tタグ\t\t", "D節\tD\tD\t名詞-一般\t\t", "</H2>\t</H2>\t</H2>\tタグ\t\t", "EOS",
    )
    # the H3 and H4 headings are lower than H2: they stay in the H2 unit
    assert _texts(_units(tmp_path, "H2", text=text)) == ["A節B項C小項", "D節"]
    # an H4 heading is lower than H3, so it stays in the H3 unit; a new H2 ends it
    assert _texts(_units(tmp_path, "H3", text=text)) == ["B項C小項"]


def test_heading_variables_and_numbers(tmp_path):
    units = _units(tmp_path, "Sentence")
    variables = {unit.variables["Heading1"] for unit in units}
    assert "りんご" in variables
    assert all(unit.number == index for index, unit in enumerate(units, start=1))


def test_page_and_document_are_the_whole_file(tmp_path):
    for unit in ("Page", "Document"):
        units = _units(tmp_path, unit)
        assert len(units) == 1
        assert units[0].text.startswith("りんご")


def test_exclude_list_marks_words_and_unit_text_keeps_them(tmp_path):
    units = _units(tmp_path, "Page", excluded=lambda surface: surface == "みかん")
    flags = [record["coding_excluded"] for record in units[0].records if record["surface"] == "みかん"]
    assert flags == [True]
    assert "みかん" in units[0].text


def test_units_hold_the_word_table_fields(tmp_path):
    units = _units(tmp_path, "Page")
    forced = [record for record in units[0].records if record["coding_joined"]]
    assert forced and forced[0]["pos1"] == "タグ" and forced[0]["coding_use"]
    word = next(record for record in units[0].records if record["surface"] == "りんご")
    assert word["pos_raw"] == "名詞,一般" and word["pos1"] == "名詞" and word["pos2"] == "一般"


def test_unknown_unit_type_is_refused(tmp_path):
    morph = km.read_kh_morph(_write(tmp_path, SAMPLE.encode("utf-8")))
    with pytest.raises(ValueError):
        km.units(morph, "Chapter")
