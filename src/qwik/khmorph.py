"""KH Coder's own word splitting as the input of the co-occurrence network.

KH Coder keeps its word splitting in a project file ``config/khcN/khcN_ch.txt``: one token per line
(surface, reading, base form, POS, conjugation type, form), a line ``EOS`` after each text line, and
heading tags ``<H1>``..``</H5>`` as tokens with POS ``タグ``. Forced words are tokens with POS ``タグ``
written ``<word>``. This module reads that file and cuts it into the units of KH Coder's network
(the rules of its ``hyosobun()``, kh_lib/mysql_ready.pm), without any tagger.

No Tk here: the GUI calls this from its worker thread.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from . import coding as qcoding

UNIT_TYPES = ("Sentence", "Paragraph", "H1", "H2", "H3", "H4", "H5", "Page", "Document")
NOT_A_KH_FILE = "This is not a KH Coder word-splitting file (…_ch.txt)."

_HEADING_TAG = re.compile(r"<(/?)[Hh]([1-5])>")
_TAG_POS = "タグ"

# token kinds
WORD, FORCED, HEADING_OPEN, HEADING_CLOSE = "w", "f", "o", "c"


class MorphFileError(ValueError):
    """The file cannot be used as a KH Coder word-splitting file; the message is for the user."""


@dataclass(frozen=True)
class KhMorph:
    """A parsed KH Coder word-splitting file.

    ``lines``: one tuple per text line (a line ends at ``EOS``); a token is
    (kind, surface, base form, POS, heading level). ``bad_lines`` counts the lines with too few columns."""

    path: str
    name: str
    encoding: str
    lines: tuple
    bad_lines: int
    signature: tuple

    @property
    def token_count(self):
        return sum(len(line) for line in self.lines)


def _strip_pair(text):
    """KH Coder writes forced words as <word>: one pair of brackets is removed."""
    if len(text) >= 2 and text[0] == "<" and text[-1] == ">":
        return text[1:-1]
    return text


def decode_kh_bytes(data: bytes):
    """(text, encoding): strict UTF-8 (BOM allowed), else cp932, else EUC-JP."""
    for encoding in ("utf-8-sig", "cp932", "euc_jp"):
        try:
            return data.decode(encoding), ("UTF-8" if encoding == "utf-8-sig" else
                                           "Shift-JIS (cp932)" if encoding == "cp932" else "EUC-JP")
        except UnicodeDecodeError:
            continue
    raise MorphFileError("The file is not UTF-8, Shift-JIS (cp932) or EUC-JP text.")


def parse_kh_text(text: str):
    """(lines, bad_lines) of a decoded word-splitting file. Raises MorphFileError when it has no tab columns."""
    lines = []
    current = []
    bad = 0
    tab_lines = 0
    for raw in text.split("\n"):          # only \n ends a line (str.splitlines also splits at NEL and more)
        if raw.endswith("\r"):
            raw = raw[:-1]
        if raw.strip() == "EOS":
            if current:
                lines.append(tuple(current))
                current = []
            continue
        if not raw.strip():
            continue
        fields = raw.split("\t")
        if len(fields) < 4 or not fields[0]:
            bad += 1
            continue
        tab_lines += 1
        surface, base, pos = fields[0], fields[2], fields[3]
        match = _HEADING_TAG.fullmatch(surface)
        if match and pos == _TAG_POS:
            kind = HEADING_CLOSE if match[1] else HEADING_OPEN
            current.append((kind, surface, "", _TAG_POS, int(match[2])))
        elif pos == _TAG_POS:
            surface = _strip_pair(surface)
            current.append((FORCED, surface, _strip_pair(base) if base else surface, _TAG_POS, 0))
        else:
            if pos.split("-")[0] == "UNKNOWN":
                pos = "未知語"                # MeCab's unknown word
            current.append((WORD, surface, base or surface, pos, 0))
    if current:
        lines.append(tuple(current))
    if tab_lines == 0:
        raise MorphFileError(NOT_A_KH_FILE)
    return tuple(lines), bad


_CACHE_LOCK = threading.Lock()
_CACHE: dict = {}   # resolved path -> (signature, KhMorph); one entry per file


def read_kh_morph(path) -> KhMorph:
    """Parse a KH Coder word-splitting file; cached by path, size and modification time."""
    file_path = Path(path)
    try:
        stat = file_path.stat()
    except OSError as exc:
        raise MorphFileError(f"The KH Coder word-splitting file cannot be read: {file_path}") from exc
    key = str(file_path.resolve())
    signature = (stat.st_size, stat.st_mtime_ns)
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1]
    text, encoding = decode_kh_bytes(file_path.read_bytes())
    if not text.strip():
        raise MorphFileError(NOT_A_KH_FILE)
    lines, bad = parse_kh_text(text)
    morph = KhMorph(path=key, name=file_path.name, encoding=encoding, lines=lines, bad_lines=bad,
                    signature=signature)
    with _CACHE_LOCK:
        _CACHE[key] = (signature, morph)
    return morph


def file_signature(path):
    """(size, mtime) of the file now, or None when it is missing."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def compare_form(text):
    """The form the exclude list is compared with: NFKC, soft hyphens and spaces removed, casefolded
    (the same normalisation as QWIK's exclude list). Only used for comparison; names stay as in the file."""
    text = unicodedata.normalize("NFKC", str(text or "")).replace("\u00ad", "")
    return " ".join(text.split()).casefold()


def _record(kind, surface, base, pos, excluded):
    joined = kind == FORCED
    if joined:
        pos1, pos2, pos3, pos_raw = _TAG_POS, "", "", _TAG_POS
    else:
        parts = pos.split("-") + ["", "", ""]
        pos1, pos2, pos3 = parts[0], parts[1], parts[2]
        pos_raw = ",".join(pos.split("-"))
    record = {
        "surface": surface,
        "lemma": base,
        "normalized": base,
        "pos1": pos1,
        "pos2": pos2,
        "pos3": pos3,
        "pos_raw": pos_raw,
        "coding_joined": joined,
        "coding_excluded": excluded,
    }
    record["coding_use"] = (not excluded) and (joined or qcoding.pos_usable(record))
    return record


def units(morph: KhMorph, unit: str, excluded_test=None, document=None):
    """KH Coder's units for ``unit`` (Sentence, Paragraph, H1..H5, Page, Document) as CodingUnits.

    Rules of KH Coder's hyosobun(): a text line starts a new paragraph and a new sentence; 。 ends a
    sentence, except inside a heading; a heading is its own paragraph and sentence; an <Hn> resets the
    lower levels; an Hn unit is its heading and everything up to the next heading of the same or a
    higher level; text outside every Hn is in no Hn unit; Page and Document are the whole file.
    Heading texts become the unit variables Heading1..Heading5. Units without words are kept
    (they count as empty documents); build_word_table drops what has only excluded words."""
    if unit not in UNIT_TYPES:
        raise ValueError(f"unknown KH network unit: {unit}")
    if not isinstance(morph, KhMorph):
        raise TypeError("units() takes the result of read_kh_morph()")
    test = excluded_test or (lambda _form: False)
    excluded_cache = {}
    doc_name = document if document is not None else morph.name

    def excluded(base):
        """KH Coder's ignored words match the base form (genkei): 行っ is excluded by 行く, not by 行っ."""
        if base not in excluded_cache:
            excluded_cache[base] = bool(test(compare_form(base)))
        return excluded_cache[base]

    # pass 1: sentence, paragraph and heading occurrence of every word token
    sentence_id = 0
    maru = False          # the last token was a 。 that ended a sentence (KH Coder's $maru)
    midashi = False       # inside a heading (KH Coder's $midashi)
    dan = 1               # KH Coder's $dan: +1 at each line break, 0 from an Hn tag to the next line break
    occurrence = [None] * 6   # current heading occurrence per level 1..5
    occurrence_level = []     # level of each occurrence id (index = id - 1)
    occurrence_text = []      # heading text of each occurrence
    occurrence_chain = []     # the heading occurrences (levels 1..5) active when each one opens
    heading_id = None
    items = []                # (sentence, dan, (occ1..occ5), kind, surface, base, pos)
    for line_number, line in enumerate(morph.lines):
        if line_number:
            dan += 1
        if not maru:
            sentence_id += 1
        for kind, surface, base, pos, level in line:
            if kind == HEADING_OPEN:
                occurrence_level.append(level)
                occurrence_text.append([])
                heading_id = len(occurrence_level)
                occurrence[level] = heading_id
                for lower in range(level + 1, 6):
                    occurrence[lower] = None
                occurrence_chain.append(tuple(occurrence[1:]))
                midashi = True
                maru = False
                dan = 0
                continue
            if kind == HEADING_CLOSE:
                midashi = False
                heading_id = None
                maru = False
                continue
            occ = tuple(occurrence[1:])
            items.append((sentence_id, dan, occ, kind, surface, base, pos))
            if midashi and heading_id is not None:
                occurrence_text[heading_id - 1].append(surface)
            if kind == WORD and surface == "。":
                if not midashi:
                    sentence_id += 1
                    maru = True
            else:
                maru = False

    # pass 2: group the tokens into units
    groups = []   # (tokens of the unit, heading occurrences of its Heading1..5 variables)

    if unit in {"H1", "H2", "H3", "H4", "H5"}:
        level = int(unit[1])
        members = {occ_id: [] for occ_id, lvl in enumerate(occurrence_level, start=1) if lvl == level}
        for item in items:
            occ_id = item[2][level - 1]
            if occ_id is not None:
                members[occ_id].append(item)
        for occ_id in members:
            groups.append((members[occ_id], occurrence_chain[occ_id - 1]))
    elif unit == "Sentence":
        bucket = {}
        order = []
        for item in items:
            key = item[0]
            if key not in bucket:
                bucket[key] = []
                order.append(key)
            bucket[key].append(item)
        groups = [(bucket[key], bucket[key][0][2]) for key in order]
    elif unit == "Paragraph":
        # KH Coder's dan table: GROUP BY (dan, h5..h1) over the rows with dan > 0, ordered by h1..h5, dan.
        # A heading and the text after </Hn> on its line have dan 0, so they are in no paragraph.
        bucket = {}
        for item in items:
            if item[1] > 0:
                bucket.setdefault((item[2], item[1]), []).append(item)
        groups = [(bucket[key], bucket[key][0][2]) for key in
                  sorted(bucket, key=lambda k: (tuple(v or 0 for v in k[0]), k[1]))]
    else:  # Page, Document: the whole file
        groups = [(items, items[0][2])] if items else []

    result = []
    for members, chain in groups:
        if not members and unit not in {"H1", "H2", "H3", "H4", "H5"}:
            continue  # an empty H-unit is still a (zero-length) unit, as in KH Coder
        records = [_record(kind, surface, base, pos, excluded(base))
                   for _s, _p, _o, kind, surface, base, pos in members]
        variables = {}
        for lvl in range(1, 6):
            occ_at_level = chain[lvl - 1] if chain else None
            value = "".join(occurrence_text[occ_at_level - 1]).strip() if occ_at_level is not None else ""
            variables[f"Heading{lvl}"] = value
        variables["Title"] = ""
        variables["Author"] = ""
        variables["Date"] = ""
        result.append(qcoding.CodingUnit(
            number=len(result) + 1,
            text="".join(record["surface"] for record in records),
            records=records,
            variables=variables,
            document=doc_name,
        ))
    return result
