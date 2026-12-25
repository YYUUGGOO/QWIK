"""KH Coder's forced words in the co-occurrence network: join rules whose joined text is their parts written
together are cut out of the text before tokenising (longest first, left to right)."""

from __future__ import annotations

import pytest

import kwic_pdf_gui as g
from qwik_patch import patch_global


@pytest.fixture
def japanese(monkeypatch):
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "fugashi")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")


def test_a_rule_whose_joined_text_is_its_parts_is_a_forced_word(japanese):
    assert g._kh_is_forced_rule((("沖縄", "県"), "沖縄県"))
    # the joined text differs from its parts: an ordinary join rule
    assert not g._kh_is_forced_rule((("子ども", "たち"), "子どもたち!"))


def test_english_rules_keep_the_old_join(monkeypatch):
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "stanford")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "en")
    assert not g._kh_is_forced_rule((("new", "york"), "newyork"))


def test_forced_words_are_longest_first_and_nfkc_normalised(japanese):
    rules = [(("沖縄", "県"), "沖縄県"), (("沖縄", "県", "立"), "沖縄県立"), (("米", "軍"), "米軍")]
    assert g.kh_forced_words(rules) == ["沖縄県立", "沖縄県", "米軍"]
    full_width = [(("ＡＢ", "県"), "ＡＢ県")]          # NFKC: ＡＢ県 becomes AB県
    assert g.kh_forced_words(full_width) == ["AB県"]


def test_a_longer_forced_word_is_found_inside_a_longer_text(japanese, monkeypatch):
    patch_global(monkeypatch, "tokenize_text_records", lambda text: [
        {"surface": part, "normalized": part, "lemma": part, "pos_raw": "名詞,一般"} for part in [text]
    ])
    records = g._kh_tokenise_forced("沖縄県立図書館と沖縄県", ["沖縄県"])
    forced = [r["surface"] for r in records if r.get("_kh_forced")]
    assert forced == ["沖縄県", "沖縄県"]
    pieces = [r["surface"] for r in records if not r.get("_kh_forced")]
    assert pieces == ["立図書館と"]
