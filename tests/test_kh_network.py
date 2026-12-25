"""Tests for the KH Coder-compatible word table and network settings (no display needed)."""

from __future__ import annotations

import numpy as np
import pytest

from qwik import khwords
from qwik.coding import CodingUnit, kh_pos


def _ja(surface, lemma=None, pos1="名詞", pos2="一般", pos3="*", excluded=False):
    return {
        "surface": surface,
        "lemma": lemma or surface,
        "pos1": pos1,
        "pos2": pos2,
        "pos3": pos3,
        "pos_raw": "",
        "coding_excluded": excluded,
    }


def _unit(number, records, variables=None, text=None):
    text = text if text is not None else "".join(r["surface"] for r in records)
    spans = []
    position = 0
    for record in records:
        start = text.index(record["surface"], position)
        spans.append((start, start + len(record["surface"])))
        position = start + len(record["surface"])
    return CodingUnit(number=number, text=text, records=records, spans=spans, variables=dict(variables or {}))


def _en(surface, pos1="NN"):
    return {"surface": surface, "lemma": surface, "pos1": pos1, "pos2": "", "pos3": "", "pos_raw": "NN"}


# ---------------------------------------------------------------- word table


def test_kh_pos_defaults_are_the_kh_coder_ones():
    on = khwords.default_pos_names()
    assert "名詞" in on and "動詞" in on and "タグ" in on and "名詞C" in on
    for off in ("名詞B", "動詞B", "形容詞B", "副詞B", "否定助動詞", "形容詞（非自立）", "その他", "代名詞"):
        assert off not in on
    assert khwords.default_pos_names(khwords.KH_POS_ORDER_EN) == ["Noun", "ProperNoun", "Foreign", "TAG", "PRP", "Adj", "Adv", "Verb", "W"]


def test_words_are_selected_by_pos_and_frequency_and_ordered():
    units = [
        _unit(1, [_ja("子猫"), _ja("子猫"), _ja("子犬"), _ja("走る", pos1="動詞", pos2="自立")]),
        _unit(2, [_ja("子猫"), _ja("小鳥"), _ja("行く", pos1="動詞", pos2="自立")]),
    ]
    table = khwords.build_word_table(units, khwords.default_pos_names(), min_tf=1)
    # POS id first (名詞 before 動詞), then TF descending, then name.
    assert table.names == ["子猫", "子犬", "小鳥", "行く", "走る"]
    assert table.tf.tolist() == [3, 1, 1, 1, 1]
    assert table.df.tolist() == [2, 1, 1, 1, 1]
    assert table.matrix.shape == (5, 2)
    assert table.matrix[0].tolist() == [2, 1]
    assert table.unit_numbers == [1, 2]


def test_min_max_tf_and_df_filters():
    units = [
        _unit(1, [_ja("aa"), _ja("aa"), _ja("aa"), _ja("bb"), _ja("cc")]),
        _unit(2, [_ja("aa"), _ja("bb")]),
        _unit(3, [_ja("bb"), _ja("dd")]),
    ]
    pos = ["名詞"]
    table = khwords.build_word_table(units, pos, min_tf=2, max_tf=4)
    assert table.names == ["aa", "bb"]  # aa TF 4, bb TF 4 (max 4 keeps both)
    table = khwords.build_word_table(units, pos, min_tf=1, max_tf=0, min_df=2, max_df=0)
    assert table.names == ["aa", "bb"]  # cc and dd appear in one unit only
    table = khwords.build_word_table(units, pos, min_tf=1, max_df=1)
    assert table.names == ["cc", "dd"]


def test_same_name_with_two_pos_gets_pos_suffix():
    units = [
        _unit(1, [_ja("売る", pos1="名詞", pos2="一般"), _ja("売る", pos1="動詞", pos2="自立")]),
    ]
    table = khwords.build_word_table(units, ["名詞", "動詞"], min_tf=1)
    assert table.names == ["売る [名詞]", "売る [動詞]"]


def test_ignored_words_are_not_selected_and_not_counted_in_doc_lengths():
    units = [
        _unit(1, [_ja("子猫"), _ja("の", pos1="助詞", pos2="格助詞", excluded=True), _ja("。", pos1="記号", pos2="句点")]),
        _unit(2, [_ja("子猫", excluded=True), _ja("子犬")]),
    ]
    table = khwords.build_word_table(units, ["名詞", "記号", "助詞"], min_tf=1)
    assert sorted(table.names) == ["子犬", "子猫"]
    assert table.doc_lengths.tolist() == [2, 1]  # 猫 and 。 in unit 1; the excluded 猫 in unit 2 not counted
    assert table.ignored["の"] == 1
    assert table.ignored["子猫"] == 1
    assert "の" not in table.names


def test_punctuation_and_other_tokens_count_in_doc_length():
    units = [_unit(1, [_ja("子猫"), _ja("！", pos1="記号", pos2="一般"), _ja("ね", pos1="助詞", pos2="終助詞")])]
    table = khwords.build_word_table(units, ["名詞"], min_tf=1)
    assert table.doc_lengths.tolist() == [3]


def test_units_without_tokens_are_dropped():
    units = [_unit(1, []), _unit(2, [_ja("子猫")])]
    table = khwords.build_word_table(units, ["名詞"], min_tf=1)
    assert table.unit_numbers == [2]
    assert table.matrix.shape == (1, 1)


def test_japanese_order_uses_euc_jp_bytes_then_code_points():
    units = [_unit(1, [_ja("愛情"), _ja("アア"), _ja("𠀀𠀀")])]
    table = khwords.build_word_table(units, ["名詞"], min_tf=1)
    # EUC-JP bytes: katakana (A5..) < kanji (B0..); the name that does not encode falls back to code points, last.
    assert table.names == ["アア", "愛情", "𠀀𠀀"]


def test_english_words_use_kh_pos_names():
    units = [_unit(1, [_en("cats"), _en("run", pos1="VBZ"), _en("the", pos1="DT")])]
    assert kh_pos(_en("cats")) == "Noun"
    table = khwords.build_word_table(units, khwords.default_pos_names(khwords.KH_POS_ORDER_EN), min_tf=1)
    assert table.names == ["cats", "run"]
    assert table.pos[0] == "Noun"


# ------------------------------------------------------------- default TF cut


def test_default_min_tf_stops_near_target():
    # 200 words with TF 1..200 each once: 75 most frequent words need TF >= 126.
    freqs = list(range(1, 201))
    cut = khwords.default_min_tf(freqs, target=75)
    count = sum(1 for value in freqs if value >= cut)
    assert count >= int(75 * 0.55)
    assert cut >= 2


def test_default_min_tf_minimum_is_two_and_targets_differ():
    assert khwords.default_min_tf([1, 1, 1]) == 2
    assert khwords.default_min_tf([]) == 2
    many = [v for v in range(1, 400) for _ in range(2)]
    assert khwords.default_min_tf(many, japanese=False) >= 2
    assert khwords.default_min_tf(many, japanese=True) >= 2


# ------------------------------------------------------------ variable rows


def test_variable_rows_drop_missing_values_from_the_whole_table():
    units = [
        _unit(1, [_ja("子猫")], {"Title": "A"}),
        _unit(2, [_ja("子犬")], {"Title": "."}),
        _unit(3, [_ja("小鳥")], {"Title": "欠損値"}),
        _unit(4, [_ja("川魚")], {"Title": "Missing"}),
        _unit(5, [_ja("毛虫")], {"Title": ""}),
        _unit(6, [_ja("子牛")], {"Title": "B"}),
    ]
    rows = khwords.variable_rows(units, "Title")
    assert rows.names == ["<>A", "<>B"]
    assert rows.matrix.tolist() == [[1, 0], [0, 1]]
    assert [unit.number for unit in rows.units] == [1, 6]
    table = khwords.build_word_table(rows.units, ["名詞"], min_tf=1)
    assert table.unit_numbers == [1, 6]
    assert "子犬" not in table.names


def test_variable_values_sorted_by_code_point():
    units = [_unit(1, [_ja("aa")], {"Date": "2020"}), _unit(2, [_ja("bb")], {"Date": "1999"})]
    assert khwords.variable_rows(units, "Date").names == ["<>1999", "<>2020"]


def test_numeric_heading_check():
    assert khwords.is_numeric_heading(" 12 ")
    assert khwords.is_numeric_heading("3.5")
    assert not khwords.is_numeric_heading("first")


# ----------------------------------------------------------------- settings


def test_settings_defaults_and_empty_limits():
    settings = khwords.kh_network_settings(
        {"min_tf": "2", "max_tf": "", "min_df": "1", "max_df": "", "edges": "60", "threshold": ""}
    )
    assert settings["min_tf"] == 2
    assert settings["max_tf"] is None
    assert settings["max_df"] is None
    assert settings["threshold"] is None
    assert settings["edges"] == 60
    assert settings["plot_size"] == 640


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"min_tf": "x"}, "Min. TF"),
        ({"min_tf": "1.5"}, "whole number"),
        ({"min_tf": "0"}, "at least 1"),
        ({"min_tf": "5", "max_tf": "3"}, "Max. TF must not be smaller"),
        ({"threshold": "1.5"}, "at most 1"),
        ({"threshold": "nan"}, "finite"),
        ({"min_df": "2", "max_df": "1"}, "Max. DF must not be smaller"),
        ({"edges": ""}, "enter a number"),
    ],
)
def test_settings_validation_messages(raw, message):
    with pytest.raises(khwords.NetworkSettingsError) as info:
        khwords.kh_network_settings(raw)
    assert message in str(info.value)


def test_word_count_checks():
    assert khwords.check_word_count(2) == "Please select at least 3 words."
    assert khwords.check_word_count(3) is None
    assert khwords.check_word_count(300) is None
    assert "301 words" in khwords.check_word_count(301)


# ------------------------------------------------------ end to end (khnet)


def test_end_to_end_word_table_to_network():
    from qwik import khnet

    units = [
        _unit(1, [_ja("子猫"), _ja("子犬"), _ja("小鳥")]),
        _unit(2, [_ja("子猫"), _ja("子犬"), _ja("川魚")]),
        _unit(3, [_ja("小鳥"), _ja("川魚"), _ja("毛虫")]),
        _unit(4, [_ja("子猫"), _ja("毛虫"), _ja("子犬")]),
    ]
    table = khwords.build_word_table(units, khwords.default_pos_names(), min_tf=1)
    assert len(table.names) == 5
    network = khnet.build_network(
        table.matrix.astype(float), table.names, doc_lengths=table.doc_lengths, edges=60
    )
    assert network.total_nodes == 5
    assert network.total_edges == len(network.edges) > 0
    for left, right, weight in network.edges:
        assert 0 <= left < 5 and 0 <= right < 5 and left != right
        assert 0 <= weight <= 1


def test_no_edges_raises_kh_message():
    from qwik import khnet

    units = [_unit(1, [_ja("子猫")]), _unit(2, [_ja("子犬")])]
    table = khwords.build_word_table(units, khwords.default_pos_names(), min_tf=1)
    with pytest.raises(khnet.NoEdgesError) as info:
        khnet.build_network(table.matrix.astype(float), table.names, doc_lengths=table.doc_lengths)
    assert str(info.value) == "No edges to draw!"


# ------------------------------------------------------- unknown words (A2, A5)


def test_fix_michigo_and_long_vowel_mark():
    from qwik.coding import fix_michigo, kh_pos, _is_hiragana

    assert fix_michigo("ウチナーグチ") == "未知語"
    assert fix_michigo("ー") == "その他"
    assert fix_michigo("【") == "その他"
    assert fix_michigo("ＡＩ") == "未知語"  # full-width Latin counts as a letter
    assert fix_michigo("漢") == "未知語"
    assert not _is_hiragana("ー")
    rec = {"surface": "らーめん", "lemma": "らーめん", "pos1": "名詞", "pos2": "一般", "pos3": "", "pos_raw": ""}
    assert kh_pos(rec) == "名詞"


def test_unknown_words_from_the_ipadic_tagger_only_for_the_network():
    pytest.importorskip("fugashi")
    ipadic = pytest.importorskip("ipadic")
    from fugashi import GenericTagger
    from qwik import coding as qcoding

    checker = khwords.make_unknown_checker(GenericTagger(ipadic.MECAB_ARGS))
    assert checker("ウチナーグチ") is True
    assert checker("ー") is True
    assert checker("【") is False
    assert checker("猫") is False

    rec = _ja("ウチナーグチ", pos1="名詞", pos2="固有名詞")
    rec["pos3"] = "組織"
    original = _unit(1, [rec])
    changed = khwords.apply_unknown_words([original], checker)[0]
    assert qcoding.kh_pos(changed.records[0]) == "未知語"
    assert qcoding.kh_pos(original.records[0]) == "組織名"  # original unit untouched
    joined = dict(rec, coding_joined=True)
    kept = khwords.apply_unknown_words([_unit(1, [joined])], checker)[0]
    assert kept.records[0]["pos1"] == "名詞"
    table = khwords.build_word_table([changed], ["未知語"], min_tf=1)
    assert table.names == ["ウチナーグチ"] and table.pos == ["未知語"]


# ---------------------------------------------------- KH network units (section 2)


TXT_SAMPLE = (
    "<H1>第一章</H1>\n"
    "<H2>節A</H2>\n"
    "子猫が走る。川魚を食べる！\n"
    "<H3>小節1</H3>\n"
    "子犬が寝る。\n"
    "<H3>小節2</H3>\n"
    "小鳥が歌う。\n"
    "<H2>節B</H2>\n"
    "毛虫が動く。\n"
)


@pytest.fixture()
def txt_pages(tmp_path):
    gui = pytest.importorskip("kwic_pdf_gui")
    path = tmp_path / "sample.txt"
    path.write_text(TXT_SAMPLE, encoding="utf-8")
    pages = gui.build_heading_units(path)
    return gui, pages


def _texts(units):
    return [unit.text.replace("\n", "|") for unit in units]


def test_h_units_count_their_own_heading_once(txt_pages):
    gui, pages = txt_pages
    h3 = gui.kh_network_units(pages, "H3")
    assert _texts(h3) == ["小節1|子犬が寝る。", "小節2|小鳥が歌う。"]
    # H1/H2 headings are not part of any H3 unit
    assert all("第一章" not in unit.text and "節A" not in unit.text for unit in h3)
    h2 = gui.kh_network_units(pages, "H2")
    # The H2 unit holds its heading, its body and the deeper headings and bodies of its section, once each.
    assert h2[0].text.split("\n")[0] == "節A"
    assert h2[0].text.count("節A") == 1
    assert "子犬が寝る。" in h2[0].text and "小鳥が歌う。" in h2[0].text
    assert [unit.text.split("\n")[0] for unit in h2] == ["節A", "節B"]


def test_h1_unit_gets_headings_even_without_its_own_page(txt_pages):
    gui, pages = txt_pages
    h1 = gui.kh_network_units(pages, "H1")
    assert len(h1) == 1
    assert h1[0].text.split("\n")[0] == "第一章"
    assert h1[0].variables["Heading1"] == "第一章"


def test_sentence_units_split_only_after_kuten_and_keep_headings_separate(txt_pages):
    gui, pages = txt_pages
    sentences = [unit.text for unit in gui.kh_network_units(pages, "Sentence")]
    assert "第一章" in sentences and "節A" in sentences and "小節1" in sentences
    assert "子猫が走る。" in sentences
    # ！ (normalised to !) does not split: the sentence after 。 holds it
    assert "川魚を食べる!" in sentences
    assert "子猫が走る。川魚を食べる!" not in sentences


def test_paragraph_units_are_lines_and_never_headings(txt_pages):
    # KH Coder: a heading has dan 0, so it is in no Paragraph unit (only the body lines are)
    gui, pages = txt_pages
    paragraphs = [unit.text for unit in gui.kh_network_units(pages, "Paragraph")]
    assert paragraphs == ["子猫が走る。川魚を食べる!", "子犬が寝る。", "小鳥が歌う。", "毛虫が動く。"]
    sentences = [unit.text for unit in gui.kh_network_units(pages, "Sentence")]
    assert "小節2" in sentences and "節B" in sentences  # Sentence keeps headings as their own units


def test_page_and_document_units(txt_pages):
    gui, pages = txt_pages
    documents = gui.kh_network_units(pages, "Document")
    assert len(documents) == 1  # one source file is one document
    assert "子猫が走る。" in documents[0].text and "小鳥が歌う。" in documents[0].text
    assert documents[0].text.count("節A") == 1
    assert len(gui.kh_network_units(pages, "Page")) >= 3


def test_exclude_words_and_default_unit(txt_pages):
    gui, pages = txt_pages
    units = gui.kh_network_units(pages, "H3", exclude_words=["子犬"])
    flagged = [r for unit in units for r in unit.records if r.get("coding_excluded")]
    assert any(r["surface"] == "子犬" for r in flagged)
    assert gui.kh_default_unit(pages) == "H3"
    assert gui.kh_default_unit([]) == "Paragraph"


def test_japanese_units_tokenised_per_unit_feed_the_word_table(txt_pages):
    gui, pages = txt_pages
    units = gui.kh_network_units(pages, "H2")
    table = khwords.build_word_table(units, khwords.default_pos_names(), min_tf=1)
    assert table.matrix.shape[1] == len(units)
    assert "子猫" in table.names or "子犬" in table.names


def test_variables_with_missing_values_are_dropped_from_the_whole_table(txt_pages):
    gui, pages = txt_pages
    units = gui.kh_network_units(pages, "H3")
    units[0].variables["Date"] = "."
    kept = khwords.drop_missing_units(units, "Date")
    assert [unit.number for unit in kept] == [unit.number for unit in units[1:]]
