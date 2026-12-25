# SPDX-License-Identifier: GPL-3.0-or-later
#
# Derived from KH Coder (Koichi Higuchi), mysql_crossout*.pm
#
# Word table, default frequency cut and the network settings parser for the
# KH Coder-compatible co-occurrence network. Pure Python, no Tk.
"""Word table for KH Coder-style co-occurrence networks."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from . import coding as qcoding


# KH Coder hinshi ids (Japanese) in id order, then the 'other' row (9999).
KH_POS_ORDER = (
    "代名詞", "名詞", "サ変名詞", "形容動詞", "固有名詞", "組織名", "人名", "地名",
    "ナイ形容", "副詞可能", "未知語", "タグ", "感動詞", "動詞", "形容詞", "副詞",
    "名詞B", "動詞B", "形容詞B", "副詞B", "名詞C", "否定助動詞", "形容詞（非自立）",
    "その他",
)

# KH Coder's hinshi_stanford_en ids (the sort order).
KH_POS_IDS_EN = {
    "Noun": 1, "ProperNoun": 2, "Foreign": 3, "TAG": 11, "PRP": 20,
    "Adj": 25, "Adv": 30, "Verb": 35, "W": 40, "OTHER": 9999,
}
KH_POS_ORDER_EN = tuple(sorted(KH_POS_IDS_EN, key=KH_POS_IDS_EN.get))

# Switched off by default: names ending in B, 否定助動詞, 形容詞（非自立）,
# 代名詞 and その他 (English: OTHER). English PRP and W are on.
_DEFAULT_OFF = {
    "代名詞", "名詞B", "動詞B", "形容詞B", "副詞B", "否定助動詞", "形容詞（非自立）", "その他",
    "OTHER",
}
_JAPANESE_POS = set(KH_POS_ORDER)


def default_pos_names(order: Sequence[str] = KH_POS_ORDER) -> list[str]:
    """POS names selected by default, in KH Coder's order."""
    return [name for name in order if name not in _DEFAULT_OFF]


def _pos_rank(name: str) -> int:
    if name in KH_POS_ORDER:
        return KH_POS_ORDER.index(name)
    if name in KH_POS_IDS_EN:
        return KH_POS_IDS_EN[name]
    return 10_000


def _name_key(name: str, japanese: bool):
    """EUC-JP byte order for Japanese tables (code points if a name does not encode);
    case-insensitive order otherwise."""
    if not japanese:
        return (name.casefold(), name)
    try:
        return (0, name.encode("euc_jp"))
    except UnicodeEncodeError:
        return (1, tuple(ord(char) for char in name))


@dataclass
class WordTable:
    names: list           # display names ("lemma" or "lemma [POS]")
    matrix: np.ndarray    # words x documents, int64
    doc_lengths: np.ndarray
    tf: np.ndarray
    df: np.ndarray
    pos: list
    unit_numbers: list
    ignored: Counter      # surface forms left out by the exclude list


def _unit_tokens(unit):
    """(lemma, POS) per counted token: exclude-list tokens are skipped."""
    for record in unit.records:
        if record.get("coding_excluded", False):
            continue
        lemma = str(record.get("lemma") or record.get("surface") or "")
        if not lemma:
            continue
        yield lemma, qcoding.kh_pos(record)


def count_words(units) -> Counter:
    """(lemma, POS) -> number of counted tokens in the units (exclude-list tokens are skipped)."""
    counts = Counter()
    for unit in units:
        counts.update(_unit_tokens(unit))
    return counts


def build_word_table(units, pos_names, min_tf=1, max_tf=None, min_df=1, max_df=None, japanese=None,
                     corpus_tf=None) -> WordTable:
    """Count words over units, then keep the ones that pass the KH Coder filters.

    ``min_tf``/``max_tf``/``min_df``/``max_df``: 0 or None means no limit for the
    maximum values. DF is the number of units containing the word, and the matrix
    and document lengths come from the units.

    ``corpus_tf`` (optional, from ``count_words``) is KH Coder's genkei.num: the count
    of the word in the whole text, headings included, whatever the unit is. When it
    is given, min/max TF, the sort order and ``WordTable.tf`` use it; a word still
    needs DF >= max(1, min_df) in the units. Without it, TF is counted in the units.
    """
    wanted_pos = set(pos_names)
    if japanese is None:
        japanese = bool(wanted_pos & _JAPANESE_POS)
    kept_units = [
        unit for unit in units
        if any(not record.get("coding_excluded", False) for record in unit.records)
    ]

    tf = Counter()
    per_unit = []
    ignored = Counter()
    for unit in kept_units:
        counts = Counter(_unit_tokens(unit))
        per_unit.append(counts)
        tf.update(counts)
        for record in unit.records:
            if record.get("coding_excluded", False):
                ignored[str(record.get("surface") or "")] += 1

    df = Counter()
    for counts in per_unit:
        df.update(counts.keys())

    max_tf = max_tf or None
    max_df = max_df or None
    freq_of = dict(tf) if corpus_tf is None else {key: corpus_tf.get(key, tf[key]) for key in tf}
    selected = []
    for key in tf:
        lemma, pos = key
        if pos not in wanted_pos:
            continue
        freq = freq_of[key]
        if freq < min_tf or (max_tf is not None and freq > max_tf):
            continue
        doc_freq = df[key]
        if doc_freq < max(1, min_df) or (max_df is not None and doc_freq > max_df):
            continue
        selected.append(key)

    lemma_pos = defaultdict(set)
    for lemma, pos in selected:
        lemma_pos[lemma].add(pos)

    selected.sort(key=lambda key: (_pos_rank(key[1]), -freq_of[key], _name_key(key[0], japanese)))

    names, pos_list, tf_list, df_list = [], [], [], []
    rows = []
    index = {key: number for number, key in enumerate(selected)}
    for lemma, pos in selected:
        label = f"{lemma} [{pos}]" if len(lemma_pos[lemma]) > 1 else lemma
        names.append(label)
        pos_list.append(pos)
        tf_list.append(freq_of[(lemma, pos)])
        df_list.append(df[(lemma, pos)])

    matrix = np.zeros((len(selected), len(kept_units)), dtype=np.int64)
    for column, counts in enumerate(per_unit):
        for key, count in counts.items():
            row = index.get(key)
            if row is not None:
                matrix[row, column] = count
    # KH Coder's document length: every token of the unit that is not on the exclude list
    # (punctuation and particles included; the tagger's tokens are the records).
    doc_lengths = np.array(
        [sum(1 for record in unit.records if not record.get("coding_excluded", False)) for unit in kept_units],
        dtype=np.int64,
    )
    unit_numbers = [unit.number for unit in kept_units]
    return WordTable(
        names=names,
        matrix=matrix,
        doc_lengths=doc_lengths,
        tf=np.array(tf_list, dtype=np.int64),
        df=np.array(df_list, dtype=np.int64),
        pos=pos_list,
        unit_numbers=unit_numbers,
        ignored=ignored,
    )


def default_min_tf(words: Iterable[int], target: Optional[int] = None, japanese: bool = True) -> int:
    """Port of KH Coder's get_default_freq.

    ``words`` are the term frequencies of the candidate words (already limited
    by POS, max TF, min DF and max DF). The target is 75 words for Japanese and
    120 otherwise; the result is at least 2.
    """
    if target is None:
        target = 75 if japanese else 120
    freqs = sorted((int(value) for value in words), reverse=True)

    def count_at_least(minimum: int) -> int:
        return sum(1 for value in freqs if value >= minimum)

    cut = None
    words_now = None
    cumulative = 0
    counts_by_tf = Counter(freqs)
    for value in sorted(counts_by_tf, reverse=True):
        cumulative += counts_by_tf[value]
        if cumulative >= target:
            rem = value % 5
            can_0 = value - rem
            can_1 = can_0 + 5
            words_0 = count_at_least(can_0)
            words_1 = count_at_least(can_1)
            dif_0 = words_0 - target
            dif_1 = target - words_1
            if dif_0 < dif_1:
                cut, words_now = can_0, words_0
            else:
                cut, words_now = can_1, words_1
            break

    if cut is None:
        # KH Coder never gets here with a usable cut; its loop then ends at 2.
        return 2

    while words_now < target * 0.55:
        cut -= 1
        words_now = count_at_least(cut)
        if cut <= 2:
            break
    return max(2, cut)


@dataclass
class VariableRows:
    names: list           # "<>value" per row
    matrix: np.ndarray    # rows x units, 0/1
    units: list           # units kept (units with missing values are dropped)


MISSING_VALUES = {"", ".", "欠損値", "missing"}
_NUMERIC_HEADING_RE = re.compile(r"^\s*[-+]?\d+(\.\d+)?\s*$")


def is_missing_value(value) -> bool:
    text = str(value if value is not None else "").strip()
    return text.casefold() in {item.casefold() for item in MISSING_VALUES}


def drop_missing_units(units, name: str):
    """Units whose variable ``name`` is missing; KH Coder drops them from the whole table."""
    return [unit for unit in units if not is_missing_value(unit.variables.get(name))]


def variable_rows(units, name: str) -> VariableRows:
    """0/1 rows, one per value of variable ``name`` (sorted by code point)."""
    kept = drop_missing_units(units, name)
    values = sorted({str(unit.variables.get(name)).strip() for unit in kept})
    matrix = np.zeros((len(values), len(kept)), dtype=np.int64)
    position = {value: number for number, value in enumerate(values)}
    for column, unit in enumerate(kept):
        matrix[position[str(unit.variables.get(name)).strip()], column] = 1
    return VariableRows(names=[f"<>{value}" for value in values], matrix=matrix, units=kept)


def is_numeric_heading(value) -> bool:
    return bool(_NUMERIC_HEADING_RE.match(str(value if value is not None else "")))


# ----------------------------------------------------------------- settings


class NetworkSettingsError(ValueError):
    """A network setting that cannot be used; the message is for the user."""


def _number(raw, label, *, integer=False, minimum=None, maximum=None, allow_empty=False):
    text = str(raw if raw is not None else "").strip()
    if text == "":
        if allow_empty:
            return None
        raise NetworkSettingsError(f"{label}: enter a number.")
    try:
        value = float(text)
    except ValueError as exc:
        raise NetworkSettingsError(f"{label}: '{text}' is not a number.") from exc
    if not math.isfinite(value):
        raise NetworkSettingsError(f"{label}: enter a finite number.")
    if integer:
        if value != int(value):
            raise NetworkSettingsError(f"{label}: enter a whole number.")
        value = int(value)
    if minimum is not None and value < minimum:
        raise NetworkSettingsError(f"{label}: must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise NetworkSettingsError(f"{label}: must be at most {maximum}.")
    return value


def kh_network_settings(raw: dict) -> dict:
    """Validate the settings dialog's raw values.

    Keys (all optional, strings or numbers): min_tf, max_tf, min_df, max_df,
    edges, threshold, size_percent, font_percent, line_percent, plot_size.
    Empty max_tf/max_df/threshold mean no limit. Returns typed values.
    Raises NetworkSettingsError with the message to show the user.
    """
    result = {
        "min_tf": _number(raw.get("min_tf", 1), "Min. TF", integer=True, minimum=1),
        "max_tf": _number(raw.get("max_tf", ""), "Max. TF", integer=True, minimum=1, allow_empty=True),
        "min_df": _number(raw.get("min_df", 1), "Min. DF", integer=True, minimum=1),
        "max_df": _number(raw.get("max_df", ""), "Max. DF", integer=True, minimum=1, allow_empty=True),
        "edges": _number(raw.get("edges", 60), "Top", integer=True, minimum=1),
        "threshold": _number(raw.get("threshold", ""), "Coef. >=", minimum=0, maximum=1, allow_empty=True),
        "size_percent": _number(raw.get("size_percent", 100), "Size", minimum=1),
        "font_percent": _number(raw.get("font_percent", 100), "Font size", minimum=1),
        "line_percent": _number(raw.get("line_percent", 100), "Line width", minimum=1),
        "plot_size": _number(raw.get("plot_size", 640), "Plot size", integer=True, minimum=100),
    }
    if result["max_tf"] is not None and result["max_tf"] < result["min_tf"]:
        raise NetworkSettingsError("Max. TF must not be smaller than Min. TF.")
    if result["max_df"] is not None and result["max_df"] < result["min_df"]:
        raise NetworkSettingsError("Max. DF must not be smaller than Min. DF.")
    return result


def check_word_count(count: int) -> Optional[str]:
    """KH Coder's checks on the number of selected words; None when fine."""
    if count < 3:
        return "Please select at least 3 words."
    if count > 300:
        return (
            f"{count} words are selected. Networks with more than 300 words can be slow "
            "to draw. Continue?"
        )
    return None


# ------------------------------------------------------------ unknown words


def make_unknown_checker(tagger):
    """Return ``is_unknown(surface) -> bool`` for an IPADIC tagger (fugashi GenericTagger or Tagger).

    KH Coder's MeCab setup gives every out-of-dictionary token the type 未知語. A
    surface counts as unknown when it is tokenised alone and stays one token
    that the tagger marks as unknown (``node.is_unk``, or an IPADIC feature
    tuple shorter than 9 fields). Decisions are cached per surface.
    """
    cache: dict[str, bool] = {}

    def is_unknown(surface: str) -> bool:
        key = str(surface or "")
        if not key:
            return False
        if key not in cache:
            nodes = [node for node in tagger(key) if getattr(node, "surface", "")]
            verdict = False
            if len(nodes) == 1 and str(nodes[0].surface) == key:
                node = nodes[0]
                feature = getattr(node, "feature", ())
                short = isinstance(feature, (tuple, list)) and len(feature) < 9
                verdict = bool(getattr(node, "is_unk", False)) or short
            cache[key] = verdict
        return cache[key]

    return is_unknown


def apply_unknown_words(units, is_unknown):
    """Copies of ``units`` whose unknown Japanese IPADIC records have POS 未知語.

    Only the KH network uses this (coding rules are unchanged). Joined words and
    records that are not IPADIC POS are left alone. The original units and
    records are never changed.
    """
    from dataclasses import replace

    from .coding import _IPADIC_POS1

    result = []
    for unit in units:
        changed = False
        records = []
        for record in unit.records:
            pos1 = str(record.get("pos1") or "")
            if (
                not record.get("coding_joined")
                and pos1 in _IPADIC_POS1
                and pos1 != "未知語"
                and is_unknown(str(record.get("surface") or ""))
            ):
                record = dict(record, pos1="未知語", pos2="", pos3="")
                changed = True
            records.append(record)
        result.append(replace(unit, records=records) if changed else unit)
    return result
