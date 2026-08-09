"""Pure token contracts and optional morphological tokenizer adapters.

The GUI historically represented tokens as mutable dictionaries.  The core
uses :class:`~qwik.models.Token` instead; adapters in this module translate
third-party tokenizer objects into that stable representation without making
the core depend on a particular engine.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from typing import Any, Protocol, runtime_checkable

from .models import Token


class Tokenizer(Protocol):
    """Structural contract implemented by every tokenizer engine."""

    def tokenize(self, text: str) -> tuple[Token, ...]: ...


TokenizerFactory = Callable[[], Tokenizer]


class TokenizerRegistry:
    """Named tokenizer factories with deterministic replacement semantics."""

    def __init__(self) -> None:
        self._factories: dict[str, TokenizerFactory] = {}

    def register(self, name: str, factory: TokenizerFactory, *, replace: bool = False) -> None:
        key = _validate_name(name)
        if key in self._factories and not replace:
            raise ValueError(f"tokenizer already registered: {name}")
        self._factories[key] = factory

    def unregister(self, name: str) -> None:
        self._factories.pop(_validate_name(name), None)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def create(self, name: str) -> Tokenizer:
        key = _validate_name(name)
        try:
            return self._factories[key]()
        except KeyError as exc:
            raise KeyError(f"unknown tokenizer: {name}") from exc


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("tokenizer name must be a non-empty string")
    return name.strip().casefold()


def normalize_text(text: str) -> str:
    """Apply the same NFKC and whitespace normalization used by QWIK."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def normalize_token(lemma: str) -> str:
    value = normalize_text(lemma)
    return value.casefold() if is_ascii(value) else value


def is_ascii(text: str) -> bool:
    return all(ord(char) < 128 for char in text)


def normalize_pos(pos1: Any, pos2: Any = "") -> str:
    pos1, pos2 = str(pos1), str(pos2)
    categories = {
        "PROPN": "Proper noun", "NOUN": "Noun", "名詞": "Noun",
        "VERB": "Verb", "動詞": "Verb", "ADJ": "Adjective", "形容詞": "Adjective", "形状詞": "Adjective",
        "ADV": "Adverb", "副詞": "Adverb", "連体詞": "Adnominal",
        "CCONJ": "Conjunction", "SCONJ": "Conjunction", "接続詞": "Conjunction",
        "INTJ": "Interjection", "感動詞": "Interjection", "接頭辞": "Prefix", "接尾辞": "Suffix",
        "ADP": "Particle", "PART": "Particle", "助詞": "Particle", "AUX": "Auxiliary", "助動詞": "Auxiliary",
    }
    if pos1 in {"PROPN"} or (pos1 in {"名詞", "NOUN"} and pos2 in {"固有名詞", "Proper noun", "PROPN"}):
        return "Proper noun"
    return categories.get(pos1, "Other")


def keep_token(token: str, *, minimum_length: int = 2, stopwords: frozenset[str] = frozenset()) -> bool:
    value = normalize_text(token)
    return bool(value) and len(value) >= minimum_length and value.casefold() not in stopwords and not re.fullmatch(r"[\W_]+|\d+", value)


def token_records(tokens: Iterable[Token]) -> tuple[dict[str, Any], ...]:
    """Return legacy-shaped records for adapters at an integration boundary."""
    return tuple({"surface": t.surface, "lemma": t.lemma, "normalized": t.normalized,
                  "pos_raw": t.pos_raw, "pos_kh": t.pos, "conj_type": t.conjugation_type,
                  "conj_form": t.conjugation_form} for t in tokens)


@runtime_checkable
class TokenizerCallable(Protocol):
    def __call__(self, text: str) -> tuple[Token, ...]: ...


DEFAULT_TOKENIZERS = TokenizerRegistry()
