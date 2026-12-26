"""The API against what the window computes, on a small Japanese synthetic corpus.

The window's actions call the same engine functions (qwik.engine.*), and the API answers through them too; these
tests check the counts against plain Python counts of the text and the window's own rules (codebook format
detection, default parts of speech). Nothing here starts Tk."""

from __future__ import annotations

from pathlib import Path

import pytest

TEXT = (
    "<H1>第1章</H1>\n"
    "<H2>記事1</H2>\n"
    "海を見て島の人が歌う。沖縄県の海は広い。\n"
    "母は海へ行った。\n"
    "<H2>記事2</H2>\n"
    "月が出た。島の夜は静かだ。\n"
    "島の人は海で働く。\n"
)

LIST_CODEBOOK = "# 場所\n海, 島\n"
RULES_CODEBOOK = "＊場所\n海 or 島\n"


@pytest.fixture()
def corpus(tmp_path):
    from qwik.engine.api import Corpus

    path = tmp_path / "sample.txt"
    path.write_text(TEXT, encoding="utf-8")
    return Corpus.from_files([path], unit="Page")


def test_literal_and_regex_concordance_match_plain_counts(corpus):
    assert len(corpus.concordance("海", mode="literal", limit=50)["rows"]) == TEXT.count("海") == 4
    assert len(corpus.concordance("海|島", mode="regex", limit=50)["rows"]) == TEXT.count("海") + TEXT.count("島") == 7


def test_default_part_of_speech_drops_particles_and_all_keeps_them(corpus):
    default = corpus.word_frequency(top=500)
    everything = corpus.word_frequency(top=500, pos="all")
    default_words = {row["word"] for row in default["rows"]}
    all_words = {row["word"] for row in everything["rows"]}
    assert default["pos_source"] == "default" and "は" not in default_words and "の" not in default_words
    assert everything["pos_source"] == "all" and {"は", "の"} <= all_words
    assert "海" in default_words and "島" in default_words


def test_given_part_of_speech_names_are_checked(corpus):
    with pytest.raises(ValueError, match="unknown part of speech 'Verbs'"):
        corpus.word_frequency(pos=["Verbs"])
    assert corpus.word_frequency(pos=["Noun"])["pos_source"] == "given"
    assert corpus.collocates("海", pos="default")["pos_source"] == "default"


def test_codebook_format_is_detected_like_the_window(corpus):
    from qwik import coding as qcoding

    for text, expected in ((LIST_CODEBOOK, qcoding.LIST_FORMAT), (RULES_CODEBOOK, qcoding.RULES_FORMAT)):
        assert qcoding.parse_codebook_file(text).format == expected  # the window's rule
        result = corpus.code_frequency(codebook=text)  # no format given: detected
        assert result["codebook_format"] == expected
        assert {row["code"] for row in result["rows"]} == {"場所"}
    # rules format: the code matches the units with 海 or 島; the list format gives the same units here
    rules = corpus.code_frequency(codebook=RULES_CODEBOOK)
    lists = corpus.code_frequency(codebook=LIST_CODEBOOK)
    assert rules["rows"][0]["units"] == lists["rows"][0]["units"] > 0
    # a forced format is used as given
    assert corpus.code_frequency(codebook=RULES_CODEBOOK, codebook_format="rules")["codebook_format"] == "rules"


def test_codebook_read_from_a_file_path(tmp_path, corpus):
    path = tmp_path / "codes_rules.txt"
    path.write_text(RULES_CODEBOOK, encoding="utf-8")
    result = corpus.code_frequency(codebook=str(path))
    assert result["codebook_format"] == "rules" and result["rows"][0]["hits"] > 0


def test_code_concordance_hits_equal_the_plain_count(corpus):
    rows = corpus.code_concordance("場所", codebook=LIST_CODEBOOK, limit=50)["rows"]
    assert len(rows) == TEXT.count("海") + TEXT.count("島")


def test_kh_network_refuses_unknown_option_names(corpus):
    with pytest.raises(ValueError, match="edgez"):
        corpus.kh_network(edgez=3)


def test_mcp_argument_check_names_the_wrong_argument():
    from qwik.mcp_server import check_arguments

    schema = {"type": "object", "properties": {"edges": {"type": "integer", "minimum": 1, "maximum": 500},
                                               "method": {"type": "string", "enum": ["Jaccard", "Dice"]}},
              "required": ["method"]}
    assert "edgez" in check_arguments({"edgez": 3, "method": "Dice"}, schema, "net")
    assert "valid arguments: edges, method" in check_arguments({"edgez": 3, "method": "Dice"}, schema, "net")
    assert "must be integer" in check_arguments({"edges": "3", "method": "Dice"}, schema, "net")
    assert "at most 500" in check_arguments({"edges": 999, "method": "Dice"}, schema, "net")
    assert "must be one of" in check_arguments({"method": "Cosine"}, schema, "net")
    assert "missing required argument 'method'" in check_arguments({}, schema, "net")
    assert check_arguments({"edges": 3, "method": "Dice"}, schema, "net") is None


# ---------------------------------------------------------------- concordance: the window's settings

TEXT2 = (
    "<H1>第1章</H1>\n"
    "<H2>記事B</H2>\n"
    "鳥が海を見た。\n"
    "<H2>記事A</H2>\n"
    "猫は海へ行った。海は青い。\n"
    "<H2>記事C</H2>\n"
    "犬と海で遊ぶ。島の人が来た。\n"
)
MODE_KWIC = {"literal": "Literal", "regex": "Regex", "normalized": "Normalized", "lemma": "Lemma"}
UNIT_KWIC = {"characters": "Characters", "tokens": "Tokens", "sentence": "Sentence"}


@pytest.fixture()
def corpus2(tmp_path):
    from qwik.engine.api import Corpus

    path = tmp_path / "sample2.txt"
    path.write_text(TEXT2, encoding="utf-8")
    return Corpus.from_files([path], unit="Page")


def window_rows(corpus, mode, unit, term, sort="document order", offset=0, limit=100, context=8):
    """Rows of the window's search: the window's default settings (concordance_page.search_kwargs) through
    run_kwic, then the same row mapping the API uses."""
    from qwik.engine import api

    kwargs = dict(
        term=term, kwic_mode=MODE_KWIC[mode], context_mode=UNIT_KWIC[unit], analysis_unit="Page",
        kwic_target="raw text", kwic_match_mode="literal", kwic_sort=sort, kwic_pos_filter=list(api.POS_CATEGORIES),
        variant_dictionary={}, join_rules=[], exclude_words=[], exclude_references=False,
        context_chars=context, offset=offset, limit=limit, japanese=api._rules_japanese(),
    )
    rows, has_more, _label = api.run_kwic(corpus.pages, "kwic", kwargs, codes={}, codebook_format="list")
    return [api._passage_row(row) for row in rows], has_more


def projection(rows):
    return [(r["document"], r["left"], r["term"], r["right"]) for r in rows]


@pytest.mark.parametrize("mode", ["literal", "regex", "normalized", "lemma"])
@pytest.mark.parametrize("unit", ["characters", "tokens", "sentence"])
def test_api_concordance_equals_the_window_defaults(corpus2, mode, unit):
    term = "海|島" if mode == "regex" else "海"
    window, window_more = window_rows(corpus2, mode, unit, term)
    api_result = corpus2.concordance(term, mode=mode, context=8, context_unit=unit, limit=100)
    assert projection(api_result["rows"]) == projection(window)
    assert api_result["has_more"] == window_more


def test_regex_with_token_context_keeps_the_regex_under_the_default_match_mode(corpus2):
    # the window's default match mode is "literal"; a Regex search with Tokens context must still be a regex
    window, _ = window_rows(corpus2, "regex", "tokens", "海|人")
    api_rows = corpus2.concordance("海|人", mode="regex", context=8, context_unit="tokens", limit=100)["rows"]
    assert window, "the window finds hits for 海|人 with Tokens context"
    assert projection(api_rows) == projection(window)


def test_normalized_mode_uses_the_original_text_as_context(corpus2):
    api_rows = corpus2.concordance("海", mode="normalized", context=8, context_unit="characters", limit=100)["rows"]
    raw = corpus2.concordance("海", mode="literal", context=8, context_unit="characters", limit=100)["rows"]
    assert projection(api_rows) == projection(raw)  # raw text target: the context is the original text


@pytest.mark.parametrize("sort", ["title", "author", "keyword", "L1", "L2", "R1", "R2", "R3"])
def test_each_sort_key_changes_the_order_and_sorts_all_hits(corpus2, sort):
    # author and keyword cannot reorder this text (no author; every hit is 海): they must still match the window
    document = corpus2.concordance("海", context=8, limit=100)["rows"]
    sorted_rows = corpus2.concordance("海", context=8, sort=sort, limit=100)["rows"]
    window, _ = window_rows(corpus2, "literal", "characters", "海", sort=sort)
    assert projection(sorted_rows) == projection(window)
    assert len(sorted_rows) == len(document) >= 4
    if sort not in ("author", "keyword"):
        assert projection(sorted_rows) != projection(document), f"sort {sort} changes nothing on this text"


def test_sorting_happens_before_paging(corpus2):
    full = corpus2.concordance("海", context=8, sort="R1", limit=100)["rows"]
    page = corpus2.concordance("海", context=8, sort="R1", offset=2, limit=2)
    assert projection(page["rows"]) == projection(full[2:4])
    assert page["has_more"] == (len(full) > 4)


def test_unknown_sort_keys_are_refused_but_a_saved_odd_one_searches_in_document_order(corpus2):
    from qwik.engine.api import SORT_KEYS
    from qwik.engine.concordance import sort_kwic_rows

    assert "left context" not in SORT_KEYS and "term" not in SORT_KEYS
    with pytest.raises(ValueError, match="unknown sort key 'left context'"):
        sort_kwic_rows([{"left": "a"}], "left context")
    with pytest.raises(ValueError, match="sort must be one of"):
        corpus2.concordance("海", sort="left context")
    odd, _ = window_rows(corpus2, "literal", "characters", "海", sort="left context")  # saved, not offered
    document, _ = window_rows(corpus2, "literal", "characters", "海")
    assert projection(odd) == projection(document)


def test_target_and_match_arguments_are_checked_and_applied(corpus2):
    with pytest.raises(ValueError, match="target must be one of"):
        corpus2.concordance("海", target="kanji")
    with pytest.raises(ValueError, match="match must be one of"):
        corpus2.concordance("海", match="fuzzy")
    assert corpus2.concordance("海", target="lemma", match="complete match", limit=100)["rows"]


def test_kh_coder_concordance_sorts_and_refuses_what_it_does_not_support(tmp_path):
    from qwik.engine.api import Corpus

    kh = tmp_path / "khc_ch.txt"
    # surface, reading, base form, POS, conjugation type, form; one EOS per text line
    rows = [
        ("鳥", "トリ"), ("が", "ガ"), ("海", "ウミ"), ("を", "ヲ"), ("見る", "ミル"), ("EOS", ""),
        ("猫", "ネコ"), ("は", "ハ"), ("海", "ウミ"), ("へ", "ヘ"), ("行く", "イク"), ("EOS", ""),
    ]
    lines = []
    for surface, reading in rows:
        if surface == "EOS":
            lines.append("EOS")
        else:
            pos = "助詞" if surface in ("が", "は", "を", "へ") else "名詞"
            lines.append(f"{surface}\t{reading}\t{surface}\t{pos}\t*\t*")
    kh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    corpus = Corpus.from_kh_coder(kh, unit="Paragraph")
    document = corpus.concordance("海", limit=50)["rows"]
    assert len(document) == 2
    by_left = corpus.concordance("海", sort="L1", limit=50)["rows"]
    assert projection(by_left) == projection(sorted(document, key=lambda r: r["left"][-1:].casefold()))
    with pytest.raises(ValueError, match="context in characters only"):
        corpus.concordance("海", context_unit="tokens")
    with pytest.raises(ValueError, match="not available for KH Coder"):
        corpus.concordance("海", sort="title")
