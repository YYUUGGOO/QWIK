"""KH Coder's TF is genkei.num: the word's count in the whole text, headings included, whatever the unit is.
DF, the matrix and the document lengths still come from the units. Synthetic data only."""

from __future__ import annotations

import pathlib

import pytest

import kwic_pdf_gui as g
from qwik_patch import patch_global
from qwik import khmorph as km
from qwik import khwords as kw


def _rows(*lines):
    return "\n".join(lines) + "\n"


def _word(surface, pos="名詞-一般"):
    return f"{surface}\t{surface}\t{surface}\t{pos}\t\t"


TAG_OPEN = "<{0}>\t<{0}>\t<{0}>\tタグ\t\t"
TAG_CLOSE = "</{0}>\t</{0}>\t</{0}>\tタグ\t\t"


def _morph(tmp_path, text, name="corpus_ch.txt"):
    path = tmp_path / name
    path.write_bytes(text.encode("utf-8"))
    return km.read_kh_morph(path)


def _units_with_corpus(morph, unit):
    test = g._exclusion_test(None)
    return km.units(morph, unit, test), kw.count_words(km.units(morph, "Document", test))


# a word only in an H1 heading (twice) and once in a paragraph; another word twice in the paragraph
HEADING_TWICE = _rows(
    TAG_OPEN.format("H1"), _word("林檎"), _word("林檎"), TAG_CLOSE.format("H1"), "EOS",
    _word("蜜柑"), _word("林檎"), "EOS",
    _word("蜜柑"), "EOS",
    _word("芭蕉"), "EOS",
)


def test_corpus_counts_headings_and_min_tf_uses_them(tmp_path):
    morph = _morph(tmp_path, HEADING_TWICE)
    units, corpus = _units_with_corpus(morph, "Paragraph")
    assert corpus[("林檎", "名詞")] == 3            # two in the heading, one in a paragraph
    plain = kw.build_word_table(units, ["名詞"], 2, None, 1, None)
    assert "林檎" not in plain.names                # the units alone see one paragraph
    with_corpus = kw.build_word_table(units, ["名詞"], 2, None, 1, None, corpus_tf=corpus)
    assert "林檎" in with_corpus.names
    assert with_corpus.df[with_corpus.names.index("林檎")] == 1   # DF still counts the units only
    assert with_corpus.tf[with_corpus.names.index("林檎")] == 3


def test_a_word_needs_df_in_the_units(tmp_path):
    morph = _morph(tmp_path, HEADING_TWICE)
    units, corpus = _units_with_corpus(morph, "Paragraph")
    table = kw.build_word_table(units, ["名詞"], 1, None, 2, None, corpus_tf=corpus)
    assert "林檎" not in table.names                # three uses, but only one paragraph
    assert kw.build_word_table(units, ["名詞"], 1, None, 0, None, corpus_tf=corpus).names


def test_sort_order_follows_the_whole_text_count(tmp_path):
    morph = _morph(tmp_path, HEADING_TWICE)
    units, corpus = _units_with_corpus(morph, "Paragraph")
    without = kw.build_word_table(units, ["名詞"], 1, None, 1, None)
    assert without.names == ["蜜柑", "芭蕉", "林檎"]    # 蜜柑 has two paragraph uses, the others one
    with_corpus = kw.build_word_table(units, ["名詞"], 1, None, 1, None, corpus_tf=corpus)
    assert with_corpus.names == ["林檎", "蜜柑", "芭蕉"]  # 林檎 three, 蜜柑 two, 芭蕉 one


def test_max_tf_uses_the_whole_text_count(tmp_path):
    morph = _morph(tmp_path, HEADING_TWICE)
    units, corpus = _units_with_corpus(morph, "Paragraph")
    assert "林檎" in kw.build_word_table(units, ["名詞"], 1, 2, 1, None).names
    assert "林檎" not in kw.build_word_table(units, ["名詞"], 1, 2, 1, None, corpus_tf=corpus).names


def test_variables_mode_counts_the_units_dropped_for_a_missing_variable(tmp_path):
    # 林檎 is outside every H2 (its Heading2 is missing) twice and inside an H2 once
    text = _rows(TAG_OPEN.format("H1"), _word("見出し語"), TAG_CLOSE.format("H1"), "EOS",
                 _word("林檎"), _word("林檎"), "EOS",
                 TAG_OPEN.format("H2"), _word("節"), TAG_CLOSE.format("H2"), "EOS",
                 _word("林檎"), "EOS")
    morph = _morph(tmp_path, text)
    units = km.units(morph, "Sentence", g._exclusion_test(None))
    corpus = kw.count_words(km.units(morph, "Document", g._exclusion_test(None)))
    kept = kw.drop_missing_units(units, "Heading2")   # variables mode drops the units without Heading2
    assert all(u.variables["Heading2"] for u in kept)
    table = kw.build_word_table(kept, ["名詞"], 3, None, 1, None, corpus_tf=corpus)
    assert "林檎" in table.names                       # three uses in the whole text
    assert "林檎" not in kw.build_word_table(kept, ["名詞"], 3, None, 1, None).names


def test_file_source_gives_the_whole_text_counts(tmp_path, monkeypatch):
    morph = _morph(tmp_path, HEADING_TWICE, "file_ch.txt")
    path = pathlib.Path(morph.path)
    units, corpus = g.kh_word_source(True, "Paragraph", None, path=str(path))
    assert corpus[("林檎", "名詞")] == 3
    assert [u.text for u in units] == [u.text for u in km.units(morph, "Paragraph", g._exclusion_test(None))]


def test_mecab_source_counts_headings_once_each(tmp_path, monkeypatch):
    """The MeCab path: each text once, the heading and the body, tokenised with the usual cache."""
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")
    words = ["林檎", "蜜柑"]

    def record(word):
        return {"surface": word, "normalized": word, "lemma": word, "pos_raw": "名詞,一般",
                "pos1": "名詞", "pos2": "一般", "pos3": "", "conj_type": "", "conj_form": ""}

    patch_global(monkeypatch, "tokenize_text_records", lambda text: [record(w) for w in words if w in text])
    path = tmp_path / "mecab_ch.txt"
    path.write_text("<H2>林檎</H2>\n林檎蜜柑\n", encoding="utf-8")
    pages = g.build_heading_units(path)
    units, corpus = g.kh_word_source(False, "Paragraph", None, pages=pages, join_rules=[], apply_unknown=None)
    assert corpus[("林檎", "名詞")] == 2             # the heading and the body line
    table = kw.build_word_table(units, ["名詞"], 2, None, 1, None, corpus_tf=corpus)
    assert "林檎" in table.names
    assert "林檎" not in kw.build_word_table(units, ["名詞"], 2, None, 1, None).names
