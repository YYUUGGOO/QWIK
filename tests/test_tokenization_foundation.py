from pathlib import Path

import pytest

from qwik.models import HeadingPath, Source, TextUnit, Token
from qwik.tokenization import (
    FugashiTokenizer,
    TokenizerRegistry,
    keep_token,
    normalize_pos,
    normalize_text,
    normalize_token,
    token_records,
)


def test_canonical_models_coerce_nested_sequences_and_remain_frozen():
    token = Token(0, "ＡＢＣ", "ＡＢＣ", "abc", "名詞", "Noun")
    unit = TextUnit("u", "d", "Page", 1, "ABC", Path("a.pdf"), "a.pdf", "pdf", tokens=[token], heading_path=HeadingPath(["h1"]))
    assert unit.tokens == (token,)
    assert unit.heading_path.levels == ("h1",)
    with pytest.raises(AttributeError):
        token.surface = "changed"


def test_source_defaults_its_display_name():
    assert Source("s", Path("corpus.txt"), "txt").source_name == "corpus.txt"


def test_tokenizer_registry_is_named_and_protocol_friendly():
    class FakeTokenizer:
        def tokenize(self, text):
            return ()

    registry = TokenizerRegistry()
    registry.register("fake", FakeTokenizer)
    assert registry.names() == ("fake",)
    assert registry.create("FAKE").tokenize("text") == ()
    with pytest.raises(ValueError):
        registry.register("fake", lambda: lambda text: ())


def test_token_normalization_helpers_and_legacy_boundary():
    assert normalize_text(" ＡＢＣ\n沖縄 ") == "ABC 沖縄"
    assert normalize_token("ABC") == "abc"
    assert normalize_pos("名詞", "固有名詞") == "Proper noun"
    assert keep_token("沖縄")
    assert not keep_token("1")
    token = Token(3, "surface", "lemma", "normalized", "raw", "Noun", "type", "form")
    assert token_records([token])[0]["pos_kh"] == "Noun"


def test_fugashi_tokenizer_uses_ipadic_and_preserves_morphology():
    tokenizer = FugashiTokenizer()
    tokens = tokenizer.tokenize("沖縄の言語を研究した。")

    assert [token.surface for token in tokens[:3]] == ["沖縄", "の", "言語"]
    assert tokens[0].lemma == "沖縄"
    assert tokens[0].pos == "Proper noun"
    assert tokens[0].pos_raw == "名詞,固有名詞,地域,一般"
    assert next(token for token in tokens if token.surface == "し").lemma == "する"
    assert [token.position for token in tokens] == list(range(len(tokens)))
