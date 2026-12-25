# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from KH Coder, Copyright (C) 2001- 樋口耕一 (Koichi Higuchi), https://github.com/ko-ichi-h/khcoder,
# GPL version 2 or later; translated to Python and modified for QWIK, 2026.
# Sources: kh_lib/kh_cod/a_code.pm, kh_cod/a_code/atom/*.pm, kh_lib/mysql_a_word.pm, kh_lib/kh_project.pm.

"""KH Coder-compatible coding rules.

This module is pure Python: no Tk, no GUI imports, no persistence.  It parses
codebooks (the "rules" format with ``*Name`` headers, and QWIK's existing
"list" format), compiles the condition language and evaluates it against
``CodingUnit`` objects that the GUI builds from tokenised text.
"""

from __future__ import annotations

import bisect
import dataclasses
import re
import threading
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache


LIST_FORMAT = "list"
RULES_FORMAT = "rules"

DEFAULT_NEAR_DISTANCE = 10
VARIABLE_NAMES = ("Heading1", "Heading2", "Heading3", "Heading4", "Heading5", "Title", "Author", "Date", "Filename")
_VARIABLE_ALIASES = {name.casefold(): name for name in VARIABLE_NAMES}
_VARIABLE_ALIASES.update({f"見出し{level}": f"Heading{level}" for level in range(1, 6)})

_KEYWORD_OPS = {"and": "&", "or": "|", "not": "not"}
_SIMPLE_OPS = {"|", "&", "!", "+", "-", "*", "/", ">", "<", ">=", "<=", "=="}
_STOP_VALUE_OPS = {"|", "&", "!", "(", ")"}
_RULE_OPERATOR_TOKENS = {
    "|", "&", "!", "|!", "&!", "+", "-", "*", "/", ">", "<", ">=", "<=", "==", "(", ")",
    "and", "or", "not", "no.", "lw", "lc",
}
_FULLWIDTH_FOR_HALF = {
    "｜": "|", "＆": "&", "！": "!", "（": "(", "）": ")", "＋": "+", "＞": ">", "＜": "<", "＝": "=",
}
_FULLWIDTH_OPERATORS = set("｜＆！＋＞＜＝")
_FULLWIDTH_PARENS = set("（）")
_MARKER_RE = re.compile(r"(-->|->|=>)")
_NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")
_NEAR_OPTION_RE = re.compile(r"([bd]?)(\d*)")
_NOTATION_WORD_PAIR_RE = re.compile(r"[^+\s]+\+[^+\s]+")
_QUOTED_STRING_NOTATION_RE = re.compile(r"(?:^|\s)['‘][^'’\s][^'’]*['’]")


class CodingRuleError(ValueError):
    """A codebook or condition cannot be read or compiled."""


# --------------------------------------------------------------------- text helpers


def _nfkc(text):
    return unicodedata.normalize("NFKC", str(text))


def normalize_rule_text(text):
    """Same normalisation as the GUI's ``normalize_text`` (NFKC, collapsed whitespace)."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t\r\f\v\u3000]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def _fold(text):
    return _nfkc(text).casefold()


def collapse_rule_whitespace(text):
    """Collapse whitespace runs to one space, except inside quotes."""
    out = []
    quote_close = None
    pending_space = False
    for char in str(text):
        if quote_close is not None:
            out.append(char)
            if char == quote_close:
                quote_close = None
            continue
        if char.isspace():
            pending_space = True
            continue
        if pending_space and out:
            out.append(" ")
        pending_space = False
        out.append(char)
        if char == '"':
            quote_close = '"'
        elif char == "'":
            quote_close = "'"
        elif char == "‘":
            quote_close = "’"
    return "".join(out)


_WEAK_NOTATION = {"and", "or", "not", "-", "/"}


def _notation_kinds(text):
    kinds = set()
    for token in text.split():
        folded = token.casefold()
        if folded in _RULE_OPERATOR_TOKENS:
            kinds.add(folded)
        elif "-->" in token or "->" in token or "=>" in token:
            kinds.add("marker")
        elif token.startswith(("<>", "<*", "<＊")) or folded.startswith(("near(", "seq(")):
            kinds.add("special")
        elif _NOTATION_WORD_PAIR_RE.fullmatch(token):
            kinds.add("phrase")
    if _QUOTED_STRING_NOTATION_RE.search(text):
        kinds.add("string")
    return kinds


def _is_header(stripped):
    """A code header line: ``*name`` or the full-width ``＊name``."""
    return stripped.startswith(("*", "＊"))


def has_rule_notation(text):
    """True when ``text`` contains KH Coder rule notation (see README "Coding rules").

    A line with a comma whose only notation is and/or/not or a lone - or / is a
    word list (``rock and roll, jazz``), not a rule.
    """
    text = str(text)
    kinds = _notation_kinds(text)
    if not kinds:
        return False
    if "," in text and kinds <= _WEAK_NOTATION:
        return False
    return True


def condition_has_alternative(condition, word):
    """True when ``word`` is already a top-level ``|`` alternative of ``condition``."""
    target = parse_condition(quote_rule_word(word))

    def alternatives(node):
        if isinstance(node, BinNode) and node.op == "|":
            return alternatives(node.left) + alternatives(node.right)
        return [node]

    return any(item == target for item in alternatives(parse_condition(condition)))


def quote_rule_word(word):
    """Return ``word`` as one operand of the condition language (quoted when needed)."""
    word = str(word)
    folded = word.casefold()
    needs_quotes = (
        not word.strip()
        or any(char.isspace() for char in word)
        or folded in _KEYWORD_OPS
        or folded in {"no.", "lw", "lc"}
        or _NUMBER_RE.fullmatch(word) is not None
        or re.search(r"[\"'‘’()+<>=|&!*/｜＆！＋＞＜＝（）]", word) is not None
        or any(marker in word for marker in ("-->", "->", "=>"))
        or word.startswith("-")
    )
    if needs_quotes:
        return '"' + word.replace('"', '""') + '"'
    return word


# --------------------------------------------------------------------- codebook files


@dataclass(frozen=True)
class Codebook:
    format: str
    codes: dict


def parse_list_codebook(text):
    """QWIK's word-list format: ``# name`` or ``* name`` headers, comma-separated terms."""
    codes = {}
    current_code = None

    for line_number, raw_line in enumerate(str(text).splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("#") or _is_header(line):
            current_code = line[1:].strip()
            if not current_code:
                raise ValueError(f"Empty code name on line {line_number}")
            codes.setdefault(current_code, [])
            continue

        if current_code is None:
            raise ValueError(f"Terms before first #codename on line {line_number}")

        terms = [term.strip() for term in line.split(",") if term.strip()]
        codes[current_code].extend(terms)

    return {code: list(dict.fromkeys(terms)) for code, terms in codes.items() if terms}


def detect_codebook_format(text):
    """"list" without a ``*`` line; otherwise "rules" unless the file looks like a word list."""
    lines = str(text).splitlines()
    if not any(_is_header(line.strip()) for line in lines):
        return LIST_FORMAT
    conditions = [
        line.strip()
        for line in lines
        if line.strip() and not line.strip().startswith("#") and not _is_header(line.strip())
    ]
    if any(has_rule_notation(line) for line in conditions):
        return RULES_FORMAT
    has_comma = any("," in line for line in conditions)
    lines_per_code = Counter()
    header_count = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _is_header(stripped):
            # Each header starts a new code, even when two headers have the same text.
            header_count += 1
            lines_per_code[header_count] += 0
            continue
        lines_per_code[header_count] += 1
    multi_line = any(count > 1 for count in lines_per_code.values())
    return LIST_FORMAT if has_comma or multi_line else RULES_FORMAT


def parse_rules_codebook(text):
    """Parse the KH Coder "rules" format into ``{name: [condition]}``."""
    headers = {}
    lines_by_code = {}
    current = None
    for line_number, raw_line in enumerate(str(text).splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if _is_header(stripped):
            name = collapse_rule_whitespace(stripped[1:]).strip()
            if not name:
                raise CodingRuleError(f"Line {line_number}: empty code name after '*'")
            if name in headers:
                raise CodingRuleError(
                    f"Line {line_number}: duplicate code name {name!r} (first defined on line {headers[name]})"
                )
            headers[name] = line_number
            lines_by_code[name] = []
            current = name
            continue
        if current is None:
            raise CodingRuleError(f"Line {line_number}: condition before the first '*code name' line")
        lines_by_code[current].append(stripped)

    codes = {}
    for name, condition_lines in lines_by_code.items():
        if not condition_lines:
            raise CodingRuleError(f"Line {headers[name]}, code {name!r}: no condition")
        condition = collapse_rule_whitespace(" ".join(condition_lines)).strip()
        try:
            parse_condition(condition)
        except CodingRuleError as exc:
            raise CodingRuleError(f"Line {headers[name]}, code {name!r}: {exc}") from None
        codes[name] = [condition]
    return codes


def parse_codebook_file(text):
    """Read a codebook file's text. Syntax of rule conditions is checked; references are checked by compile."""
    if detect_codebook_format(text) == LIST_FORMAT:
        return Codebook(LIST_FORMAT, parse_list_codebook(text))
    return Codebook(RULES_FORMAT, parse_rules_codebook(text))


# --------------------------------------------------------------------- POS names


_KH_TABLE_NAMES = (
    "地名", "人名", "組織名", "固有名詞", "サ変名詞", "形容動詞", "ナイ形容", "名詞B", "名詞C",
    "否定助動詞", "名詞", "副詞可能", "未知語", "感動詞", "動詞B", "動詞", "形容詞（非自立）",
    "形容詞B", "形容詞", "副詞B", "副詞", "その他", "タグ",
    "ProperNoun", "Noun", "Foreign", "PRP", "Adj", "Adv", "Verb", "W", "OTHER",
)
# KH Coder's table (manual, tables A.1 and A.2): every POS that is not in the table is その他, and words
# with その他 are not used in conditions (kh_project.pm default). Joined words are タグ.
_KH_UNUSED_POS = {"その他", "OTHER", "代名詞"}
_IPADIC_POS1 = {
    "名詞", "動詞", "形容詞", "副詞", "連体詞", "接続詞", "助詞", "助動詞", "感動詞", "接頭詞",
    "記号", "フィラー", "未知語",
}
_KH_NAMES_NFKC = {_nfkc(name) for name in _KH_TABLE_NAMES}
_ENGLISH_POS_PREFIXES = (
    ("NNP", "ProperNoun"), ("NN", "Noun"), ("FW", "Foreign"), ("PRP", "PRP"),
    ("JJ", "Adj"), ("RB", "Adv"), ("VB", "Verb"), ("W", "W"),
)
_PENN_TAG_RE = re.compile(r"[A-Z$]+")


def _is_hiragana(text):
    # U+30FC (ー) is neither Hiragana nor Katakana for KH Coder's Perl code.
    return bool(text) and all("\u3040" <= char <= "\u309f" for char in text)


_MICHIGO_LETTER_RE = re.compile(
    r"[A-Za-z\uff21-\uff3a\uff41-\uff5a"           # Latin, full-width Latin
    r"\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"  # Han (々, 〇 included)
    r"\u3041-\u3096\u309d-\u309f"                   # Hiragana
    r"\u30a1-\u30fa\u30fd-\u30ff\u31f0-\u31ff\uff66-\uff9f]"  # Katakana (not ー)
)


def fix_michigo(lemma):
    """KH Coder's fix_michigo: an unknown word with no letter, kana or kanji is その他."""
    return "未知語" if _MICHIGO_LETTER_RE.search(lemma or "") else "その他"


def kh_pos(record):
    """KH Coder-style POS name of a token record (first matching row wins)."""
    if record.get("coding_joined"):
        # English joined words are TAG (KH id 11), Japanese ones タグ.
        pos1_text = str(record.get("pos1") or "")
        if (pos1_text and pos1_text.isascii()) or _is_penn_tag(record.get("pos_raw")):
            return "TAG"
        return "タグ"
    pos1 = str(record.get("pos1") or "")
    pos2 = str(record.get("pos2") or "")
    pos3 = str(record.get("pos3") or "")
    lemma = str(record.get("lemma") or record.get("surface") or "")

    if pos1 and pos1.isascii():
        for prefix, name in _ENGLISH_POS_PREFIXES:
            if pos1.startswith(prefix):
                return name

    if _is_penn_tag(record.get("pos_raw")):
        return "OTHER"
    if pos1 == "名詞" and pos2 == "代名詞":
        return "代名詞"
    if pos1 == "名詞" and pos2 == "固有名詞" and pos3 == "地域":
        return "地名"
    if pos1 == "名詞" and pos2 == "固有名詞" and pos3 == "人名":
        return "人名"
    if pos1 == "名詞" and pos2 == "固有名詞" and pos3 == "組織":
        return "組織名"
    if pos1 == "名詞" and pos2 == "固有名詞":
        return "固有名詞"
    if pos1 == "名詞" and pos2 == "サ変接続":
        return "サ変名詞"
    if pos1 == "名詞" and pos2 == "形容動詞語幹":
        return "形容動詞"
    if pos1 == "名詞" and pos2 == "ナイ形容詞語幹":
        return "ナイ形容"
    if pos1 == "名詞" and pos2 == "一般" and _is_hiragana(lemma):
        return "名詞B"
    if pos1 == "名詞" and pos2 == "一般" and len(lemma) == 1:
        return "名詞C"
    if pos1 == "助動詞" and lemma in {"ない", "まい", "ぬ", "ん"}:
        return "否定助動詞"
    if pos1 == "名詞" and pos2 == "一般":
        return "名詞"
    if pos1 == "名詞" and pos2 == "副詞可能":
        return "副詞可能"
    if pos1 == "未知語":
        return fix_michigo(lemma)
    if pos1 in {"感動詞", "フィラー"}:
        return "感動詞"
    if pos1 == "動詞" and pos2 == "自立" and _is_hiragana(lemma):
        return "動詞B"
    if pos1 == "動詞" and pos2 == "自立":
        return "動詞"
    if pos1 == "形容詞" and pos2 == "非自立":
        return "形容詞（非自立）"
    if pos1 == "形容詞" and _is_hiragana(lemma):
        return "形容詞B"
    if pos1 == "形容詞":
        return "形容詞"
    if pos1 == "副詞" and _is_hiragana(lemma):
        return "副詞B"
    if pos1 == "副詞":
        return "副詞"
    return "その他"


def _is_penn_tag(raw):
    return bool(_PENN_TAG_RE.fullmatch(str(raw or "").split(",")[0].strip()))


def _kh_pos_applies(record):
    """POS rules apply to IPADIC and Penn-tagged records; other taggers (jieba) have no KH table."""
    return str(record.get("pos1") or "") in _IPADIC_POS1 or _is_penn_tag(record.get("pos_raw"))


def pos_usable(record):
    """False when the record's KH POS is switched off by default (その他, OTHER, 代名詞, HTML tags)."""
    if not _kh_pos_applies(record):
        return True
    return kh_pos(record) not in _KH_UNUSED_POS


def pos_matches(record, name):
    """Whether a POS name from a rule (``word-->name``) applies to a record."""
    wanted = _nfkc(name).strip()
    if wanted in _KH_NAMES_NFKC:
        if _nfkc(kh_pos(record)) == wanted:
            return True
        return (
            wanted in ("Noun", "Verb")
            and record.get("pos_kh") == wanted
            and not _is_penn_tag(record.get("pos_raw"))
        )
    folded = wanted.casefold()
    if str(record.get("pos_kh", "")).casefold() == folded:
        return True
    raw = str(record.get("pos_raw", "") or "")
    if raw.casefold() == folded:
        return True
    return folded in {part.strip().casefold() for part in raw.split(",")}


# --------------------------------------------------------------------- condition AST


@dataclass(frozen=True)
class WordSpec:
    lemma: str
    pos: str | None
    conj: str | None
    surface: str | None
    text: str


@dataclass(frozen=True)
class NumNode:
    value: float


@dataclass(frozen=True)
class SpecialNode:
    name: str


@dataclass(frozen=True)
class WordNode:
    spec: WordSpec


@dataclass(frozen=True)
class PhraseNode:
    specs: tuple
    text: str


@dataclass(frozen=True)
class StrNode:
    needle: str
    text: str


@dataclass(frozen=True)
class CodeNode:
    name: str


@dataclass(frozen=True)
class VarNode:
    name: str
    value: str


@dataclass(frozen=True)
class SetNode:
    kind: str
    members: tuple
    distance: int
    scope: str | None
    text: str


@dataclass(frozen=True)
class NotNode:
    child: object


@dataclass(frozen=True)
class BinNode:
    op: str
    left: object
    right: object


@dataclass(frozen=True)
class _Tok:
    kind: str
    value: object
    text: str


def _word_from(lemma, marker_parts, raw):
    if not lemma.strip():
        raise CodingRuleError(f"missing word before the marker in {raw!r}")
    pos = conj = surface = None
    for index in range(0, len(marker_parts), 2):
        marker, value = marker_parts[index], marker_parts[index + 1]
        if not value.strip():
            raise CodingRuleError(f"empty value after {marker!r} in {raw!r}")
        if marker == "-->":
            if pos is not None:
                raise CodingRuleError(f"two POS names in {raw!r}")
            pos = _nfkc(value).strip()
        elif marker == "->":
            if conj is not None:
                raise CodingRuleError(f"two conjugation forms in {raw!r}")
            conj = _nfkc(value).strip()
        else:
            if surface is not None:
                raise CodingRuleError(f"two surface forms in {raw!r}")
            surface = _nfkc(value).strip()
    return WordSpec(
        lemma=_fold(lemma.strip()),
        pos=pos,
        conj=conj,
        surface=surface,
        text=raw,
    )


_UNSPACED_OPERATOR_CHARS = "|&<>="


def parse_word_spec(raw):
    """``word``, ``word-->POS``, ``word->Conj``, ``word=>Surface`` and combinations."""
    unmarked = raw
    for marker in ("-->", "->", "=>"):
        unmarked = unmarked.replace(marker, "")
    bad = next((char for char in unmarked if char in _UNSPACED_OPERATOR_CHARS), None)
    if bad is not None:
        raise CodingRuleError(
            f"{raw!r} contains {bad!r} without spaces around it; put spaces around operators, "
            f'or write the word in double quotes if it really contains the symbol (e.g. "R&D")'
        )
    parts = _MARKER_RE.split(raw)
    return _word_from(parts[0], parts[1:], raw)


class _Lexer:
    def __init__(self, text):
        self.text = str(text)
        self.n = len(self.text)
        self.i = 0
        self.tokens = []

    def run(self):
        text = self.text
        while self.i < self.n:
            char = text[self.i]
            if char.isspace():
                self.i += 1
            elif char in _FULLWIDTH_FOR_HALF:
                raise self._fullwidth_error(char)
            elif char in "()":
                self.tokens.append(_Tok("op", char, char))
                self.i += 1
            elif char == '"':
                self._quoted_word()
            elif char in "'‘":
                self._string()
            elif text.startswith(("<*", "<＊"), self.i):
                self._code_ref()
            elif text.startswith("<>", self.i):
                self._variable()
            elif text[self.i : self.i + 5].casefold() == "near(" or text[self.i : self.i + 4].casefold() == "seq(":
                self._set()
            else:
                self._bare_run()
        return self.tokens

    @staticmethod
    def _fullwidth_error(char):
        half = _FULLWIDTH_FOR_HALF[char]
        return CodingRuleError(
            f"Full-width symbol {char!r} is not an operator here; use the half-width {half!r}"
        )

    def _has_marker(self, text):
        return any(marker in text for marker in ("-->", "->", "=>"))

    def _read_run(self):
        text = self.text
        start = self.i
        j = start
        depth = 0
        while j < self.n and not text[j].isspace():
            char = text[j]
            if char == "(":
                if j == start or not self._has_marker(text[start:j]):
                    break
                depth += 1
            elif char == ")":
                if depth == 0:
                    break
                depth -= 1
            j += 1
        self.i = j
        return text[start:j]

    def _bare_run(self):
        start = self.i
        run = self._read_run()
        self._classify(run, start)

    def _classify(self, run, start):
        folded = run.casefold()
        if run in {"&!", "|!"}:
            # KH Coder writes these as "and not" / "or not": the NOT is a low-precedence "not".
            self.tokens.append(_Tok("op", run[0], run[0]))
            self.tokens.append(_Tok("op", "not", "not"))
            return
        if run in _SIMPLE_OPS:
            self.tokens.append(_Tok("op", run, run))
            return
        if folded in _KEYWORD_OPS:
            self.tokens.append(_Tok("op", _KEYWORD_OPS[folded], run))
            return
        if folded in {"no.", "lw", "lc"}:
            self.tokens.append(_Tok("special", {"no.": "no.", "lw": "lw", "lc": "lc"}[folded], run))
            return
        if _NUMBER_RE.fullmatch(run):
            self.tokens.append(_Tok("num", float(run), run))
            return
        if run.startswith("!") and len(run) > 1:
            self.tokens.append(_Tok("op", "!", "!"))
            self._classify(run[1:], start + 1)
            return
        if any(char in _FULLWIDTH_OPERATORS for char in run):
            bad = next(char for char in run if char in _FULLWIDTH_OPERATORS)
            raise self._fullwidth_error(bad)
        if not self._has_marker(run) and (run[0] in _FULLWIDTH_PARENS or run[-1] in _FULLWIDTH_PARENS):
            bad = run[0] if run[0] in _FULLWIDTH_PARENS else run[-1]
            raise self._fullwidth_error(bad)
        if "+" in run:
            parts = run.split("+")
            if any(not part for part in parts):
                raise CodingRuleError(f"empty word around '+' in {run!r}")
            specs = tuple(parse_word_spec(part) for part in parts)
            self.tokens.append(_Tok("phrase", specs, run))
            return
        self.tokens.append(_Tok("word", parse_word_spec(run), run))

    def _quoted_word(self):
        text = self.text
        start = self.i
        j = self.i + 1
        buf = []
        while True:
            if j >= self.n:
                raise CodingRuleError('unterminated "..." word')
            char = text[j]
            if char == '"':
                if j + 1 < self.n and text[j + 1] == '"':
                    buf.append('"')
                    j += 2
                    continue
                break
            buf.append(char)
            j += 1
        word = "".join(buf)
        j += 1
        k = j
        while k < self.n and not text[k].isspace() and text[k] not in "()":
            k += 1
        suffix = text[j:k]
        raw = text[start:k]
        self.i = k
        if not word.strip():
            raise CodingRuleError('empty "..." word')
        if word.startswith("<>") and not suffix:
            # "<>Heading1->Chapter I": the whole variable condition, spaces allowed.
            canonical, value = _variable_parts(word[2:], raw)
            self.tokens.append(_Tok("var", (canonical, value), raw))
            return
        if suffix:
            parts = _MARKER_RE.split(suffix)
            if parts[0] != "":
                raise CodingRuleError(f"unexpected {suffix!r} after the quoted word {raw!r}")
            spec = _word_from(word, parts[1:], raw)
        else:
            spec = _word_from(word, [], raw)
        self.tokens.append(_Tok("word", spec, raw))

    def _string(self):
        text = self.text
        start = self.i
        close = "'" if text[start] == "'" else "’"
        end = text.find(close, start + 1)
        if end < 0:
            raise CodingRuleError(f"unterminated string starting with {text[start]!r}")
        content = text[start + 1 : end]
        self.i = end + 1
        needle = normalize_rule_text(content)
        if not needle:
            raise CodingRuleError("empty string '' in condition")
        self.tokens.append(_Tok("string", needle, text[start : end + 1]))

    def _code_ref(self):
        text = self.text
        start = self.i
        end = text.find(">", start + 2)
        if end < 0:
            raise CodingRuleError("missing '>' in <*code name>")
        name = collapse_rule_whitespace(text[start + 2 : end]).strip()
        if not name:
            raise CodingRuleError("empty code name in <*>")
        self.i = end + 1
        self.tokens.append(_Tok("code", name, text[start : end + 1]))

    def _variable(self):
        text = self.text
        start = self.i
        arrow = re.compile(r"-->|->").search(text, start + 2)
        if arrow is None:
            raise CodingRuleError("variable condition needs an arrow, for example <>Heading1-->Introduction")
        name = text[start + 2 : arrow.start()]
        canonical = _variable_name(name)
        k = arrow.end()
        if k < self.n and text[k] == '"':
            end = text.find('"', k + 1)
            while end >= 0 and end + 1 < self.n and text[end + 1] == '"':
                end = text.find('"', end + 2)
            if end < 0:
                raise CodingRuleError('unterminated "..." value in variable condition')
            value = text[k + 1 : end].replace('""', '"')
            end += 1
        else:
            # Unquoted: exactly one token. Spaces need double quotes, which the parser hints at.
            end = k
            while end < self.n and not text[end].isspace() and text[end] not in "()":
                end += 1
            value = text[k:end]
        value = normalize_rule_text(value)
        if not value:
            raise CodingRuleError(f"empty value after the arrow in {text[start:end]!r}")
        self.i = end
        self.tokens.append(_Tok("var", (canonical, value), text[start:end]))

    def _set(self):
        text = self.text
        start = self.i
        kind = "near" if text[start : start + 5].casefold() == "near(" else "seq"
        open_len = 5 if kind == "near" else 4
        close = text.find(")", start + open_len)
        if close < 0:
            raise CodingRuleError(f"missing ')' in {kind}(...)")
        inner = text[start + open_len : close]
        if any(char.isspace() for char in inner):
            raise CodingRuleError(f"no spaces are allowed inside {kind}(...); write members as a-b-c")
        k = close + 1
        option = ""
        if k < self.n and text[k] == "[":
            end = text.find("]", k)
            if end < 0:
                raise CodingRuleError(f"missing ']' in {kind}(...)[...]")
            option = text[k + 1 : end]
            k = end + 1
        match = _NEAR_OPTION_RE.fullmatch(option)
        if match is None:
            raise CodingRuleError(f"bad option [{option}] in {kind}(...); use [15], [b], [b15], [d0], [0]")
        scope = {"b": "sentence", "d": "paragraph"}.get(match.group(1))
        distance = int(match.group(2)) if match.group(2) else DEFAULT_NEAR_DISTANCE
        member_texts = re.split(r"-(?!->|>)", inner)
        if any(not member for member in member_texts):
            raise CodingRuleError(f"empty member in {kind}({inner})")
        members = []
        for member_text in member_texts:
            if "+" in member_text:
                raise CodingRuleError(f"{kind}(...) members must be single words, not {member_text!r}")
            members.append(parse_word_spec(member_text))
        if len(members) < 2:
            raise CodingRuleError(f"{kind}(...) needs at least two members")
        seen = set()
        for spec in members:
            key = (spec.lemma, spec.pos, spec.conj, spec.surface)
            if key in seen:
                raise CodingRuleError(f"member {spec.text!r} appears twice in {kind}({inner})")
            seen.add(key)
        self.i = k
        self.tokens.append(_Tok(kind, (tuple(members), distance, scope), text[start:k]))


def _variable_name(name):
    if not name or any(char.isspace() for char in name):
        raise CodingRuleError(f"bad variable name {name!r} in <>...-->")
    canonical = _VARIABLE_ALIASES.get(name.casefold())
    if canonical is None:
        raise CodingRuleError(f"Unknown variable {name!r}; available: {', '.join(VARIABLE_NAMES)}")
    return canonical


def _variable_parts(body, raw):
    """``body`` is the text after ``<>`` in a double-quoted variable condition."""
    arrow = re.compile(r"-->|->").search(body)
    if arrow is None:
        raise CodingRuleError(f"variable condition needs an arrow in {raw!r}")
    canonical = _variable_name(body[: arrow.start()])
    value = normalize_rule_text(body[arrow.end() :])
    if not value:
        raise CodingRuleError(f"empty value after the arrow in {raw!r}")
    return canonical, value


def _operand_node(tok):
    if tok.kind == "num":
        return NumNode(tok.value)
    if tok.kind == "special":
        return SpecialNode(tok.value)
    if tok.kind == "word":
        return WordNode(tok.value)
    if tok.kind == "phrase":
        return PhraseNode(tok.value, tok.text)
    if tok.kind == "string":
        return StrNode(tok.value, tok.text)
    if tok.kind == "code":
        return CodeNode(tok.value)
    if tok.kind == "var":
        return VarNode(*tok.value)
    members, distance, scope = tok.value
    return SetNode(tok.kind, members, distance, scope, tok.text)


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    @staticmethod
    def _is_op(tok, *symbols):
        return tok is not None and tok.kind == "op" and tok.value in symbols

    def parse(self):
        node = self._or()
        tok = self._peek()
        if tok is not None:
            if self._is_op(tok, ")"):
                raise CodingRuleError("unmatched ')'")
            previous = self.tokens[self.pos - 1]
            message = f"missing operator between {previous.text!r} and {tok.text!r}"
            if previous.kind == "var":
                message += (
                    '; a variable value is one word. For a value with spaces, put the whole condition '
                    'in double quotes, e.g. "<>Heading1->Chapter I"'
                )
            raise CodingRuleError(message)
        return node

    def _or(self):
        left = self._and()
        while self._is_op(self._peek(), "|"):
            self.pos += 1
            left = BinNode("|", left, self._and())
        return left

    def _and(self):
        left = self._not()
        while self._is_op(self._peek(), "&"):
            self.pos += 1
            left = BinNode("&", left, self._not())
        return left

    def _not(self):
        # KH Coder's "not" is SQL NOT: looser than comparisons, tighter than AND.
        if self._is_op(self._peek(), "not"):
            self.pos += 1
            return NotNode(self._not())
        return self._comparison()

    def _comparison(self):
        left = self._additive()
        while self._is_op(self._peek(), ">", "<", ">=", "<=", "=="):
            op = self._peek().value
            self.pos += 1
            left = BinNode(op, left, self._additive())
        return left

    def _additive(self):
        left = self._multiplicative()
        while self._is_op(self._peek(), "+", "-"):
            op = self._peek().value
            self.pos += 1
            left = BinNode(op, left, self._multiplicative())
        return left

    def _multiplicative(self):
        left = self._unary()
        while self._is_op(self._peek(), "*", "/"):
            op = self._peek().value
            self.pos += 1
            left = BinNode(op, left, self._unary())
        return left

    def _unary(self):
        # A bare "!" is SQL's high-precedence NOT: "! mail >= 2" is "(! mail) >= 2".
        if self._is_op(self._peek(), "!"):
            self.pos += 1
            return NotNode(self._unary())
        if self._is_op(self._peek(), "-"):
            self.pos += 1
            return BinNode("-", NumNode(0.0), self._unary())
        return self._primary()

    def _primary(self):
        tok = self._peek()
        if tok is None:
            raise CodingRuleError("unexpected end of condition; a word, number or '(' is expected")
        if tok.kind == "op":
            if tok.value == "(":
                self.pos += 1
                node = self._or()
                if not self._is_op(self._peek(), ")"):
                    raise CodingRuleError("missing ')'")
                self.pos += 1
                return node
            raise CodingRuleError(f"unexpected {tok.text!r}; a word, number or '(' is expected")
        self.pos += 1
        return _operand_node(tok)


def parse_condition(text):
    """Parse one condition into an AST. Raises CodingRuleError on any syntax error."""
    tokens = _Lexer(text).run()
    if not tokens:
        raise CodingRuleError("empty condition")
    return _Parser(tokens).parse()


def _code_refs(node):
    if isinstance(node, CodeNode):
        return [node.name]
    if isinstance(node, NotNode):
        return _code_refs(node.child)
    if isinstance(node, BinNode):
        return _code_refs(node.left) + _code_refs(node.right)
    return []


def compile_codebook(codes, japanese=False):
    """Compile ``{name: [condition]}``; raises CodingRuleError naming the first bad code.

    ``japanese`` makes a space in a string condition match any whitespace, as KH Coder does for Japanese text.
    """
    asts = {}
    for name, conditions in codes.items():
        if isinstance(conditions, str):
            conditions = [conditions]
        texts = [str(item) for item in conditions if str(item).strip()]
        if not texts:
            raise CodingRuleError(f"Code {name!r} has no condition")
        node = None
        for text in texts:
            try:
                part = parse_condition(text)
            except CodingRuleError as exc:
                raise CodingRuleError(f"Code {name!r}: {exc}") from None
            node = part if node is None else BinNode("|", node, part)
        asts[name] = node

    for name, node in asts.items():
        for ref in _code_refs(node):
            if ref not in asts:
                raise CodingRuleError(f"Code {name!r} refers to unknown code {ref!r}")

    state = {}

    def visit(name, path):
        if state.get(name) == 2:
            return
        if state.get(name) == 1:
            cycle = path[path.index(name):] + [name]
            raise CodingRuleError(
                f"Code {name!r} refers back to itself: " + " -> ".join(repr(item) for item in cycle)
            )
        state[name] = 1
        for ref in _code_refs(asts[name]):
            visit(ref, path + [name])
        state[name] = 2

    for name in asts:
        visit(name, [])
    return CompiledCodebook(asts, japanese)


# --------------------------------------------------------------------- units


@dataclass
class _UnitIndex:
    by_lemma: dict
    position_to_index: dict


@dataclass
class CodingUnit:
    """One unit of text with its token records, positions and variables.

    ``spans`` are (start, end) character offsets of each record in ``text`` (None
    when the surface could not be located).  ``positions`` count punctuation as
    words, as KH Coder's tagger does.
    """

    number: int
    text: str
    records: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    sentence_ids: list = field(default_factory=list)
    paragraph_ids: list = field(default_factory=list)
    variables: dict = field(default_factory=dict)
    document: str = ""
    page: object = None
    positions: list = None

    def __post_init__(self):
        self._segments = None
        self._punctuation = None
        count = len(self.records)
        if not self.spans:
            self.spans = [None] * count
        if len(self.spans) != count:
            raise ValueError("spans must have one entry per record")
        if not self.sentence_ids:
            self.sentence_ids = [0] * count
        if not self.paragraph_ids:
            self.paragraph_ids = [0] * count
        if self.positions is None:
            self.positions = compute_positions(self.text, self.spans)
        self._index = None
        self._index_lock = threading.Lock()

    def sentence_segments(self):
        """Character ranges of the sentences. A gap belongs to the sentence before it."""
        if self._segments is None:
            starts = []
            previous = None
            for number, span in enumerate(self.spans):
                if span is None:
                    continue
                sentence = self.sentence_ids[number]
                if previous is None:
                    starts.append(0)
                elif sentence != previous:
                    starts.append(span[0])
                previous = sentence
            if not starts:
                starts = [0]
            ends = starts[1:] + [len(self.text)]
            self._segments = list(zip(starts, ends))
        return self._segments

    def punctuation_count(self):
        """Non-space characters outside the records: between records, before the first and after the last."""
        if self._punctuation is None:
            edges = [span for span in self.spans if span is not None]
            if not edges:
                gaps = [self.text]
            else:
                gaps = [self.text[: edges[0][0]], self.text[edges[-1][1] :]]
                gaps += [self.text[a[1] : b[0]] for a, b in zip(edges, edges[1:])]
            self._punctuation = sum(1 for gap in gaps for char in gap if not char.isspace())
        return self._punctuation

    def token_count(self):
        """lw: every token that is not on the exclude list, punctuation included."""
        counted = sum(1 for record in self.records if not record.get("coding_excluded", False))
        return counted + self.punctuation_count()

    def token_length(self):
        """lc: characters of those tokens; whitespace is not counted."""
        length = sum(
            len(str(record.get("surface", "") or ""))
            for record in self.records
            if not record.get("coding_excluded", False)
        )
        return length + self.punctuation_count()

    def index(self):
        """Lemma -> record indexes, built once per unit (thread-safe)."""
        if self._index is None:
            with self._index_lock:
                if self._index is None:
                    by_lemma = defaultdict(list)
                    for number, record in enumerate(self.records):
                        key = _fold(record.get("lemma") or record.get("surface") or "")
                        by_lemma[key].append(number)
                    position_to_index = {position: number for number, position in enumerate(self.positions)}
                    self._index = _UnitIndex(dict(by_lemma), position_to_index)
        return self._index


def compute_positions(text, spans):
    """Word positions: punctuation between two records adds one position per non-space character."""
    positions = []
    current = 0
    for number, span in enumerate(spans):
        if number == 0:
            positions.append(0)
            continue
        previous = spans[number - 1]
        if previous is None or span is None:
            step = 1
        else:
            gap = text[previous[1] : span[0]]
            step = 1 + sum(1 for char in gap if not char.isspace())
        current += step
        positions.append(current)
    return positions


# --------------------------------------------------------------------- evaluation


def _truthy(value):
    """SQL truth as KH Coder's WHERE clause sees it: NULL (None) and 0 are false."""
    return value is not None and value != 0


def _and3(left, right):
    if (left is not None and not _truthy(left)) or (right is not None and not _truthy(right)):
        return 0
    if left is None or right is None:
        return None
    return 1


def _or3(left, right):
    if _truthy(left) or _truthy(right):
        return 1
    if left is None or right is None:
        return None
    return 0


def _arith(op, left, right):
    if left is None or right is None:
        return None
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    # Division by zero is SQL NULL, so the code does not apply.
    return None if right == 0 else left / right


def _compare(op, left, right):
    if left is None or right is None:
        return None
    if op == ">":
        return 1 if left > right else 0
    if op == "<":
        return 1 if left < right else 0
    if op == ">=":
        return 1 if left >= right else 0
    if op == "<=":
        return 1 if left <= right else 0
    return 1 if left == right else 0


def _record_matches_spec(record, spec):
    if spec.surface is not None and _nfkc(record.get("surface", "")) != spec.surface:
        return False
    if spec.pos is not None and not pos_matches(record, spec.pos):
        return False
    if spec.conj is not None:
        conj = spec.conj.casefold()
        allowed = {_nfkc(record.get("conj_form", "") or "").casefold(), _nfkc(record.get("pos_raw", "") or "").casefold()}
        if conj not in allowed:
            return False
    return True


@lru_cache(maxsize=512)
def _string_pattern(needle, japanese=False):
    """Case-insensitive substring pattern. In Japanese text a space matches any whitespace (KH Coder)."""
    if japanese and " " in needle:
        return re.compile(r"\s".join(re.escape(part) for part in needle.split(" ")), re.IGNORECASE)
    return re.compile(re.escape(needle), re.IGNORECASE)


def _distance_stop(positions, hold, distance, total):
    """First event index too far from ``hold`` (position of the last newly found member)."""
    if distance <= 0:
        return total
    return bisect.bisect_right(positions, hold + distance)


def _key_positions(keys):
    indexes = defaultdict(list)
    for index, key in enumerate(keys):
        indexes[key].append(index)
    return indexes


def _block_ends(groups, total):
    """For each event, the index where its sentence/paragraph block ends (``total`` without a scope)."""
    if groups is None:
        return [total] * total
    ends = [total] * total
    end = total
    for index in range(total - 1, -1, -1):
        if index + 1 < total and groups[index + 1] != groups[index]:
            end = index + 1
        ends[index] = end
    return ends


def near_walk(positions, keys, block_ends, distance, required):
    """KH Coder's near check (atom/near.pm, part 2), on events sorted in token order.

    ``keys[i]`` is the member of event i. Each start that finds every member
    gives one chain of event indexes. Distance is measured from the last newly
    found member. Returns the chains.
    """
    total = len(keys)
    chains = []
    if required < 1 or total < required:
        return chains
    indexes = _key_positions(keys)
    for start in range(total - required + 1):
        if start + 1 < total and keys[start + 1] == keys[start]:
            continue
        found = {keys[start]}
        chain = [start]
        last = start
        hold = positions[start]
        block_end = block_ends[start]
        while len(found) < required:
            candidate = None
            for key, where in indexes.items():
                if key in found:
                    continue
                at = bisect.bisect_right(where, last)
                if at < len(where) and (candidate is None or where[at] < candidate):
                    candidate = where[at]
            if candidate is None:
                break
            if candidate >= min(block_end, _distance_stop(positions, hold, distance, total)):
                break
            found.add(keys[candidate])
            chain.append(candidate)
            last = candidate
            hold = positions[candidate]
        if len(found) >= required:
            chains.append(chain)
    return chains


def seq_walk(positions, keys, block_ends, distance, sequence):
    """KH Coder's seq check (atom/sequence.pm): members in order, greedy, first occurrence only."""
    total = len(keys)
    required = len(sequence)
    chains = []
    if required < 1 or total < required:
        return chains
    indexes = _key_positions(keys)
    for start in range(total - required + 1):
        if keys[start] != sequence[0]:
            continue
        if start + 1 < total and keys[start + 1] == keys[start]:
            continue
        checked = {keys[start]}
        chain = [start]
        last = start
        hold = positions[start]
        block_end = block_ends[start]
        step = 1
        while step < required:
            want = sequence[step]
            if want in checked:
                break
            where = indexes.get(want, [])
            at = bisect.bisect_right(where, last)
            if at >= len(where):
                break
            candidate = where[at]
            if candidate >= min(block_end, _distance_stop(positions, hold, distance, total)):
                break
            checked.add(want)
            chain.append(candidate)
            last = candidate
            hold = positions[candidate]
            step += 1
        if step == required:
            chains.append(chain)
    return chains


def _rule_word_specs(node):
    if isinstance(node, WordNode):
        return [node.spec]
    if isinstance(node, PhraseNode):
        return list(node.specs)
    if isinstance(node, SetNode):
        return list(node.members)
    if isinstance(node, NotNode):
        return _rule_word_specs(node.child)
    if isinstance(node, BinNode):
        return _rule_word_specs(node.left) + _rule_word_specs(node.right)
    return []


class _Context:
    """Per-unit evaluation state. One instance per evaluation; never shared between threads."""

    def __init__(self, compiled, unit):
        self.compiled = compiled
        self.unit = unit
        self.index = unit.index()
        self._values = {}
        self._hits = {}
        self._sets = {}
        self._strings = {}

    # ---- counts

    def code_value(self, name):
        if name not in self._values:
            self._values[name] = self.value(self.compiled.asts[name])
        return self._values[name]

    def word_hits(self, spec):
        """Records that match the word. Records switched off for coding (POS, exclude list) never match."""
        hits = self._hits.get(spec)
        if hits is None:
            records = self.unit.records
            candidates = self.index.by_lemma.get(spec.lemma, ())
            hits = [
                number
                for number in candidates
                if records[number].get("coding_use", True) and _record_matches_spec(records[number], spec)
            ]
            self._hits[spec] = hits
        return hits

    def phrase_chains(self, node):
        """Every start where the phrase's words follow each other, overlapping starts included."""
        hits = [set(self.word_hits(spec)) for spec in node.specs]
        positions = self.unit.positions
        index_of = self.index.position_to_index
        chains = []
        for start in self.word_hits(node.specs[0]):
            chain = [start]
            position = positions[start]
            for offset in range(1, len(node.specs)):
                number = index_of.get(position + offset)
                if number is None or number not in hits[offset]:
                    break
                chain.append(number)
            else:
                chains.append(chain)
        return chains

    def set_result(self, node):
        """(count, chains) for near/seq. A chain is a list of (record number, member text)."""
        result = self._sets.get(node)
        if result is None:
            result = self._evaluate_set(node)
            self._sets[node] = result
        return result

    def _evaluate_set(self, node):
        texts = [spec.text for spec in node.members]
        member_of = {}
        for member, spec in enumerate(node.members):
            for number in self.word_hits(spec):
                member_of[number] = member  # a token that fits two members counts for the later one (KH hyoso2w)
        numbers = sorted(member_of)
        positions = self.unit.positions
        keys = [texts[member_of[number]] for number in numbers]
        event_positions = [positions[number] for number in numbers]
        if node.scope == "sentence":
            groups = [self.unit.sentence_ids[number] for number in numbers]
        elif node.scope == "paragraph":
            groups = [self.unit.paragraph_ids[number] for number in numbers]
        else:
            groups = None
        ends = _block_ends(groups, len(numbers))
        if node.kind == "near":
            chains = near_walk(event_positions, keys, ends, node.distance, len(node.members))
        else:
            chains = seq_walk(event_positions, keys, ends, node.distance, texts)
        resolved = [[(numbers[event], keys[event]) for event in chain] for chain in chains]
        return len(resolved), resolved

    def string_matches(self, node):
        """Matches of the string per sentence: a list of (start, end, sentence index)."""
        if node.needle not in self._strings:
            pattern = _string_pattern(node.needle, self.compiled.japanese)
            text = self.unit.text
            found = []
            for index, (start, end) in enumerate(self.unit.sentence_segments()):
                for match in pattern.finditer(text, start, end):
                    found.append((match.start(), match.end(), index))
            self._strings[node.needle] = found
        return self._strings[node.needle]

    def value(self, node):
        if isinstance(node, NumNode):
            return node.value
        if isinstance(node, SpecialNode):
            if node.name == "no.":
                return self.unit.number
            if node.name == "lw":
                return self.unit.token_count()
            return self.unit.token_length()
        if isinstance(node, WordNode):
            return len(self.word_hits(node.spec))
        if isinstance(node, PhraseNode):
            return len(self.phrase_chains(node))
        if isinstance(node, StrNode):
            return len({sentence for _start, _end, sentence in self.string_matches(node)})
        if isinstance(node, CodeNode):
            # KH Coder: 1 when the code applies, else 0 (also when its result is NULL).
            return 1 if _truthy(self.code_value(node.name)) else 0
        if isinstance(node, VarNode):
            current = normalize_rule_text(self.unit.variables.get(node.name, "") or "")
            return 1 if current.casefold() == node.value.casefold() else 0
        if isinstance(node, SetNode):
            return self.set_result(node)[0]
        if isinstance(node, NotNode):
            child = self.value(node.child)
            if child is None:
                return None
            return 0 if _truthy(child) else 1
        if isinstance(node, BinNode):
            op = node.op
            left = self.value(node.left)
            if op == "&":
                return _and3(left, self.value(node.right))
            if op == "|":
                return _or3(left, self.value(node.right))
            right = self.value(node.right)
            if op in {"+", "-", "*", "/"}:
                return _arith(op, left, right)
            return _compare(op, left, right)
        raise CodingRuleError(f"internal error: unknown node {node!r}")

    # ---- spans

    def _add(self, out, number, atom):
        span = self.unit.spans[number]
        if span is not None:
            out.append((span[0], span[1], atom))

    def collect(self, node, out):
        if isinstance(node, NotNode):
            return
        if isinstance(node, WordNode):
            for number in self.word_hits(node.spec):
                self._add(out, number, node.spec.text)
        elif isinstance(node, PhraseNode):
            spans = self.unit.spans
            for chain in self.phrase_chains(node):
                first, last = spans[chain[0]], spans[chain[-1]]
                if first is not None and last is not None:
                    out.append((first[0], last[1], node.text))
        elif isinstance(node, StrNode):
            for start, end, _sentence in self.string_matches(node):
                out.append((start, end, node.text))
        elif isinstance(node, CodeNode):
            if _truthy(self.code_value(node.name)):
                self.collect(self.compiled.asts[node.name], out)
        elif isinstance(node, SetNode):
            for chain in self.set_result(node)[1]:
                for number, member in chain:
                    self._add(out, number, member)
        elif isinstance(node, BinNode):
            if _truthy(self.value(node)):
                self.collect(node.left, out)
                self.collect(node.right, out)


def _merge_spans(items):
    ordered = sorted(set(items), key=lambda item: (item[0], -(item[1] - item[0]), item[1], item[2]))
    result = []
    for item in ordered:
        if result and item[0] < result[-1][1]:
            last = result[-1]
            if item[1] - item[0] > last[1] - last[0]:
                result[-1] = item
            continue
        result.append(item)
    return result


class CompiledCodebook:
    """Immutable compiled rules. ``evaluate``/``applies``/``matches`` are safe to call from several threads."""

    def __init__(self, asts, japanese=False):
        self.asts = dict(asts)
        self.japanese = bool(japanese)

    @property
    def code_names(self):
        return list(self.asts)

    def evaluate(self, unit):
        """{code: value}; a code applies when its value is non-zero."""
        context = _Context(self, unit)
        return {name: context.code_value(name) for name in self.asts}

    def applies(self, unit):
        return {name for name, value in self.evaluate(unit).items() if value}

    def match_result(self, code, unit):
        """(applies, spans): spans are the sorted, merged (start, end, atom_text) positive atoms of ``code``."""
        if code not in self.asts:
            raise KeyError(code)
        context = _Context(self, unit)
        if not _truthy(context.code_value(code)):
            return False, []
        out = []
        context.collect(self.asts[code], out)
        return True, _merge_spans(out)

    def matches(self, code, unit):
        """Sorted, merged (start, end, atom_text) spans of the positive atoms of ``code`` in ``unit``."""
        return self.match_result(code, unit)[1]


def _code_closure(compiled, names):
    """The named codes and every code they refer to."""
    pending = list(names)
    found = []
    while pending:
        name = pending.pop()
        if name in found or name not in compiled.asts:
            continue
        found.append(name)
        pending.extend(_code_refs(compiled.asts[name]))
    return found


def unusable_rule_words(compiled, units, limit=5, code_names=None):
    """Rule words that occur in ``units`` only as records switched off for coding (POS or exclude list).

    ``code_names`` limits the words to those codes (and the codes they refer to); default: all codes.
    """
    names = list(compiled.asts) if code_names is None else _code_closure(compiled, code_names)
    specs = []
    seen = set()
    for name in names:
        for spec in _rule_word_specs(compiled.asts[name]):
            if spec.text not in seen:
                seen.add(spec.text)
                specs.append(spec)
    unusable = []
    for spec in specs:
        loose = dataclasses.replace(spec, pos=None)
        occurs = False
        usable = False
        for unit in units:
            records = unit.records
            for number in unit.index().by_lemma.get(spec.lemma, ()):
                if _record_matches_spec(records[number], loose):
                    occurs = True
                    if records[number].get("coding_use", True) and _record_matches_spec(records[number], spec):
                        usable = True
                        break
            if usable:
                break
        if occurs and not usable:
            unusable.append(spec.text)
            if len(unusable) >= limit:
                break
    return unusable


def unusable_word_message(words):
    """Status text for ``unusable_rule_words``; empty when there is nothing to report."""
    if not words:
        return ""
    return "Not counted, as in KH Coder: " + ", ".join(words) + " (function words or excluded)"


def make_coding_unit(number, text, records, spans=None, **kwargs):
    return CodingUnit(number=number, text=text, records=list(records), spans=list(spans or []), **kwargs)


@dataclass
class CodeUnitTable:
    """Per-code unit counts, hit totals and per-document counts."""

    total_units: int
    codes: list
    unit_counts: Counter
    hit_counts: Counter
    no_code_units: int
    document_units: dict
    document_hits: dict
    note: str = ""

    def percent(self, count):
        return 100.0 * count / self.total_units if self.total_units else 0.0


def code_unit_table(units, code_names, hits_for):
    """Count units per code. ``hits_for(unit)`` returns {code: value}; a non-zero value means the code applies."""
    names = list(code_names)
    unit_counts = Counter()
    hit_counts = Counter()
    document_units = defaultdict(Counter)
    document_hits = defaultdict(Counter)
    no_code_units = 0
    total = 0
    for unit in units:
        total += 1
        values = hits_for(unit)
        document_units[unit.document]
        document_hits[unit.document]
        applied = False
        for name in names:
            value = values.get(name, 0)
            if not value:
                continue
            applied = True
            unit_counts[name] += 1
            hit_counts[name] += value
            document_units[unit.document][name] += 1
            document_hits[unit.document][name] += value
        if not applied:
            no_code_units += 1
    return CodeUnitTable(
        total_units=total,
        codes=names,
        unit_counts=unit_counts,
        hit_counts=hit_counts,
        no_code_units=no_code_units,
        document_units=dict(document_units),
        document_hits=dict(document_hits),
    )


__all__ = [
    "CodeUnitTable",
    "Codebook",
    "CodingRuleError",
    "CodingUnit",
    "CompiledCodebook",
    "DEFAULT_NEAR_DISTANCE",
    "LIST_FORMAT",
    "RULES_FORMAT",
    "VARIABLE_NAMES",
    "code_unit_table",
    "collapse_rule_whitespace",
    "compile_codebook",
    "compute_positions",
    "detect_codebook_format",
    "has_rule_notation",
    "kh_pos",
    "make_coding_unit",
    "normalize_rule_text",
    "parse_codebook_file",
    "parse_condition",
    "parse_list_codebook",
    "parse_rules_codebook",
    "parse_word_spec",
    "pos_matches",
    "quote_rule_word",
]
