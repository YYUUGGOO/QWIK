#!/usr/bin/env python3
"""Simple PDF KWIC browser GUI."""

import copy
import functools
import csv
import gc
import base64
import hashlib
import html
import json
import logging
import math
import os
import queue
import re
import sqlite3
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from bisect import bisect_right
from itertools import combinations
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import fitz  # PyMuPDF
import numpy as np

LOGGER = logging.getLogger("qwik")


def configure_logging(verbose=False):
    level_name = os.environ.get("QWIK_LOG_LEVEL", "DEBUG" if verbose else "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s",
    )
    LOGGER.setLevel(level)


configure_logging()

try:
    import networkx as nx
except ImportError:
    nx = None

try:
    from fugashi import GenericTagger, Tagger
except ImportError:
    GenericTagger = None
    Tagger = None

try:
    import ipadic
except ImportError:
    ipadic = None

try:
    from sudachipy import SplitMode, dictionary
except ImportError:
    SplitMode = None
    dictionary = None

try:
    from qwik.tokenization import (
        STANFORD_MODEL_FILES,
        STANFORD_TAGGER_URL,
        StanfordPOSTagger,
        stanford_model_path,
        stanford_tagger_home,
    )
except ImportError:
    STANFORD_MODEL_FILES = {}
    STANFORD_TAGGER_URL = ""
    StanfordPOSTagger = None
    stanford_model_path = None
    stanford_tagger_home = None

from qwik import coding as qcoding
from qwik import theme as qtheme
from qwik import khdraw as qkhdraw
from qwik import khlabels as qkhlabels
from qwik import khmorph as qkhmorph
from qwik import khnet as qkhnet
from qwik import khwords as qkhwords

FUGASHI_TAGGER = None
SUDACHI_TOKENIZER = None
STANFORD_TAGGERS = {}
STANFORD_TAGGER_LOCK = threading.Lock()
TOKENIZER_ENGINE = "fugashi"
TOKENIZER_LANGUAGE = "ja"
TOKENIZATION_SCHEMA_VERSION = "khcoder-compatible-v5"
STANFORD_LANGUAGE_OPTIONS = (
    ("English", "en", "english-left3words-distsim.tagger"),
    ("Arabic", "ar", "arabic.tagger"),
    ("Chinese", "zh", "chinese-distsim.tagger"),
    ("French", "fr", "french-ud.tagger"),
    ("German", "de", "german-ud.tagger"),
    ("Spanish", "es", "spanish-ud.tagger"),
)
MIN_TOKEN_LEN = 2
STOPWORDS = {
    "する",
    "ある",
    "いる",
    "こと",
    "これ",
    "それ",
    "ため",
    "よう",
    "もの",
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
}

POS_CATEGORIES = [
    "Noun",
    "Proper noun",
    "Verb",
    "Adjective",
    "Adverb",
    "Adnominal",
    "Conjunction",
    "Interjection",
    "Prefix",
    "Suffix",
    "Particle",
    "Auxiliary",
    "Other",
]

DEFAULT_COOCCURRENCE_POS = ["Noun", "Proper noun", "Verb", "Adjective", "Adverb"]
DEFAULT_TERM_FREQUENCY_POS = list(DEFAULT_COOCCURRENCE_POS)
CODES_ORDER_GLOBAL = "global"  # settings value: codes table sort_order runs over all codes
DEFAULT_COOCCURRENCE_UNIT = "Sentence"
COOCCURRENCE_METRICS = ["Jaccard", "Dice", "Simpson", "Cosine", "Euclid", "PMI", "Normalized PMI"]
NETWORK_COLOR_MODES = [
    "Modularity communities",
    "Random-walk communities",
    "Betweenness communities",
    "Betweenness centrality",
    "Degree centrality",
    "Eigenvector centrality",
    "None",
]
SENTENCE_PATTERN = re.compile(r"[^。．.!?！？\n]+[。．.!?！？]?")
ANALYSIS_UNIT_TYPES = ["Sentence", "Paragraph", "H1", "H2", "H3", "H4", "H5", "Page", "Document"]
DEFAULT_TXT_PARSE_SETTINGS = {
    "date_tag": "H1",
    "title_tag": "H2",
    "body_tags": ["H2", "H3", "H4", "H5"],
}


@dataclass
class PageText:
    path: Path
    pdf: str
    page: int
    text: str
    reference_start: int | None = None
    tokens: list[str] | None = None
    title: str = ""
    author: str = ""
    token_pos: list[tuple[str, str]] | None = None
    source_type: str = "pdf"


@dataclass
class TextUnit:
    unit_id: str
    source_path: Path
    source_name: str
    source_type: str
    document_id: str
    document_title: str
    document_author: str
    unit_type: str
    unit_index: int
    page: int | None
    char_start: int
    char_end: int
    h1: str = ""
    h2: str = ""
    h3: str = ""
    h4: str = ""
    h5: str = ""
    document_date: str = ""
    text: str = ""
    reference_start: int | None = None
    tokens: list[str] | None = None
    token_pos: list[tuple[str, str]] | None = None
    paragraph_starts: list[int] | None = None

    @property
    def path(self):
        return self.source_path

    @property
    def pdf(self):
        return self.document_title or self.source_name

    @pdf.setter
    def pdf(self, value):
        self.document_title = value

    @property
    def title(self):
        return self.document_title

    @title.setter
    def title(self, value):
        self.document_title = value

    @property
    def author(self):
        return self.document_author

    @author.setter
    def author(self, value):
        self.document_author = value


@dataclass
class BibEntry:
    key: str
    title: str
    author: str = ""
    year: str = ""
    source: str = ""
    fields: dict | None = None


@dataclass
class CooccurrenceEdge:
    left: str
    right: str
    score: float
    count: int
    metric: str


@dataclass
class CompoundCandidate:
    joined: str
    parts: tuple[str, ...]
    count: int
    score: float
    left_count: int
    right_count: int


@dataclass
class VocabularyEntry:
    lemma: str
    surfaces: list[str]
    pos_kh: str
    pos_raw: list[str]
    tf: int
    df: int
    conj_types: list[str]
    conj_forms: list[str]


REFERENCE_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "参考文献",
    "引用文献",
    "参照文献",
    "文献",
}


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t\r\f\v\u3000]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def compact_text(text):
    return "".join(char for char in normalize_text(text).casefold() if not char.isspace())


def find_reference_start(raw_text, normalized_text):
    """Return the offset in ``normalized_text`` of the first reference heading line."""
    prefix_lines = []
    for raw_line in str(raw_text).split("\n"):
        line = normalize_text(raw_line).strip(" .:：-—")
        if line and line.casefold() in REFERENCE_HEADINGS:
            before = normalize_text("\n".join(prefix_lines))
            offset = len(before) + 1 if before else 0
            match = re.compile(re.escape(line), re.IGNORECASE).search(normalized_text, max(0, offset - 1))
            return match.start() if match else None
        prefix_lines.append(raw_line)
    return None


def join_paragraphs(raw_parts):
    """Join paragraph strings with single spaces and return ``(text, starts)``."""
    texts = [text for text in (normalize_text(part) for part in raw_parts) if text]
    starts = []
    offset = 0
    for index, text in enumerate(texts):
        if index:
            offset += 1
        starts.append(offset)
        offset += len(text)
    return " ".join(texts), starts


def reference_start_within(source, start, end, piece_text):
    """Map a source unit's reference offset into the piece covering ``source.text[start:end]``."""
    reference = getattr(source, "reference_start", None)
    if reference is None or reference >= end:
        return None
    if reference <= start:
        return 0
    before = normalize_text(source.text[start:reference])
    value = len(before) + (1 if before else 0)
    return min(value, len(piece_text))


UNSPACED_SCRIPT_PATTERN = re.compile(
    r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u30ff"
    r"\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af\U00020000-\U0003ffff]"
)


def is_unspaced_script(text):
    """True when text contains a script whose words are not delimited by spaces."""
    return UNSPACED_SCRIPT_PATTERN.search(str(text)) is not None


# MeCab's tagger and lattice are not thread-safe: parallel jobs sharing one tagger silently gave wrong
# counts. Each thread therefore builds and keeps its own tagger; a tagger never leaves the thread that made it.
_FUGASHI_THREAD = threading.local()


def get_fugashi_tagger():
    """Return this thread's fugashi tagger, or None when fugashi/IPADIC is unavailable.

    FUGASHI_TAGGER is only a flag here: None (not tried), False (unavailable), or a tagger object supplied
    by a test. Real taggers live in the thread-local ``_FUGASHI_THREAD.tagger``."""
    global FUGASHI_TAGGER
    if FUGASHI_TAGGER is False:
        return None
    if FUGASHI_TAGGER is not None:
        return FUGASHI_TAGGER
    if Tagger is None and GenericTagger is None:
        return None
    tagger = getattr(_FUGASHI_THREAD, "tagger", None)
    if tagger is None:
        try:
            if ipadic is not None and GenericTagger is not None:
                tagger = GenericTagger(ipadic.MECAB_ARGS)
            else:
                tagger = Tagger()
        except Exception:
            FUGASHI_TAGGER = False
            return None
        _FUGASHI_THREAD.tagger = tagger
    return tagger


def get_sudachi_tokenizer():
    global SUDACHI_TOKENIZER
    if SUDACHI_TOKENIZER is False:
        return None
    if dictionary is None:
        return None
    if SUDACHI_TOKENIZER is None:
        try:
            SUDACHI_TOKENIZER = dictionary.Dictionary().create()
        except Exception:
            SUDACHI_TOKENIZER = False
            return None
    return SUDACHI_TOKENIZER


def get_stanford_tagger(language=None):
    language = str(language or TOKENIZER_LANGUAGE).strip().casefold() or "en"
    if language in STANFORD_TAGGERS and STANFORD_TAGGERS[language] is False:
        LOGGER.debug("Stanford POS tagger previously failed language=%s", language)
        return None
    if language not in STANFORD_TAGGERS:
        with STANFORD_TAGGER_LOCK:
            if language not in STANFORD_TAGGERS:
                LOGGER.info("Initializing Stanford POS tagger language=%s", language)
                if StanfordPOSTagger is None:
                    STANFORD_TAGGERS[language] = False
                else:
                    try:
                        STANFORD_TAGGERS[language] = StanfordPOSTagger(language)
                    except RuntimeError:
                        LOGGER.exception("Could not initialize Stanford POS tagger language=%s", language)
                        STANFORD_TAGGERS[language] = False
    tokenizer = STANFORD_TAGGERS.get(language)
    return tokenizer if tokenizer is not False else None


def stanford_model_status(language):
    """Return the local Stanford tagger installation status."""
    if stanford_tagger_home is None or not STANFORD_MODEL_FILES.get(str(language).strip().casefold()):
        return "Unsupported"
    if not shutil.which("java"):
        return "Java unavailable"
    home = stanford_tagger_home()
    model = stanford_model_path(language, home)
    return "Installed" if (home / "stanford-postagger.jar").is_file() and model.is_file() else "Missing"


def stanford_install_help():
    return (
        "Install Java 8+ and download the Stanford POS Tagger bundle from "
        "the Stanford POS Models window."
    )


def download_stanford_bundle(archive_path):
    """Download the Stanford archive using the host certificate store when possible."""
    curl = shutil.which("curl")
    if curl:
        LOGGER.info("Downloading Stanford POS bundle with curl")
        result = subprocess.run(
            [
                curl,
                "--location",
                "--fail",
                "--silent",
                "--show-error",
                "--retry",
                "2",
                "--connect-timeout",
                "20",
                "--max-time",
                "300",
                "--output",
                str(archive_path),
                STANFORD_TAGGER_URL,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return
        detail = (result.stderr or result.stdout or "curl download failed").strip().splitlines()[-1]
        LOGGER.warning("curl Stanford bundle download failed: %s", detail)

    ssl_context = ssl.create_default_context()
    try:
        import certifi
    except ImportError:
        pass
    else:
        ssl_context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(STANFORD_TAGGER_URL, timeout=60, context=ssl_context) as response, Path(archive_path).open("wb") as archive:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            archive.write(chunk)


def set_tokenizer_engine(engine, language=None):
    global TOKENIZER_ENGINE, TOKENIZER_LANGUAGE
    TOKENIZER_ENGINE = normalize_tokenizer_engine(engine)
    if language is not None:
        TOKENIZER_LANGUAGE = normalize_tokenizer_language(language)


def normalize_tokenizer_engine(engine):
    """Normalize persisted tokenizer names while keeping old projects readable."""
    value = str(engine or "fugashi").strip().casefold()
    if value in {"stanford-pos", "stanfordpostagger"}:
        return "stanford"
    return value if value in {"fugashi", "stanford"} else "fugashi"


def normalize_tokenizer_language(language):
    value = str(language or "en").strip().casefold() or "en"
    return {"zh-hans": "zh", "zh-hant": "zh"}.get(value, value)


def tokenizer_signature(engine=None, language=None):
    """Return the tokenization contract used by persisted token records."""
    selected_engine = normalize_tokenizer_engine(engine or TOKENIZER_ENGINE)
    selected_language = normalize_tokenizer_language(
        language or ("ja" if selected_engine == "fugashi" else TOKENIZER_LANGUAGE)
    )
    return f"{selected_engine}:{selected_language}:{TOKENIZATION_SCHEMA_VERSION}"


def morphological_engine_name():
    if TOKENIZER_ENGINE == "stanford":
        return f"stanford:{TOKENIZER_LANGUAGE}" if get_stanford_tagger() is not None else None
    return "fugashi" if get_fugashi_tagger() is not None else None


def token_surface(token):
    feature = getattr(token, "feature", None)
    lemma = getattr(feature, "lemma", None) if feature is not None else None
    # GenericTagger exposes the original IPADIC feature tuple rather than
    # fugashi's named feature object. Its base form
    # is field 6 (after POS1..4, conjugation type and conjugation form).
    if (not lemma or lemma == "*") and isinstance(feature, (tuple, list)) and len(feature) > 6:
        lemma = feature[6]
    if lemma and lemma != "*":
        return normalize_text(lemma)
    return normalize_text(token.surface)


def token_pos(token):
    feature = getattr(token, "feature", None)
    pos = getattr(feature, "pos1", None) if feature is not None else None
    if pos:
        return normalize_pos(pos, getattr(feature, "pos2", ""))
    if isinstance(feature, (tuple, list)) and feature:
        pos2 = feature[1] if len(feature) > 1 else ""
        return normalize_pos(feature[0], pos2)
    return "Other"


def sudachi_surface(token):
    normalized = token.normalized_form()
    if normalized and normalized != "*":
        return normalize_text(normalized)
    dictionary_form = token.dictionary_form()
    if dictionary_form and dictionary_form != "*":
        return normalize_text(dictionary_form)
    return normalize_text(token.surface())


def sudachi_pos(token):
    try:
        parts = token.part_of_speech()
    except Exception:
        return "Other"
    pos1 = parts[0] if parts else ""
    pos2 = parts[1] if len(parts) > 1 else ""
    return normalize_pos(pos1, pos2)


def normalize_pos(pos1, pos2=""):
    pos1 = str(pos1)
    pos2 = str(pos2)
    stanford_tags = {
        "NN": "Noun", "NNS": "Noun", "NNP": "Proper noun", "NNPS": "Proper noun",
        "NR": "Noun", "NT": "Noun", "FW": "Noun",
        "VB": "Verb", "VBD": "Verb", "VBG": "Verb", "VBN": "Verb", "VBP": "Verb", "VBZ": "Verb",
        "JJ": "Adjective", "JJR": "Adjective", "JJS": "Adjective",
        "RB": "Adverb", "RBR": "Adverb", "RBS": "Adverb", "WRB": "Adverb",
        "CC": "Conjunction", "UH": "Interjection", "IN": "Particle", "TO": "Particle",
        "RP": "Particle", "MD": "Auxiliary",
    }
    if pos1 in stanford_tags:
        return stanford_tags[pos1]
    if pos1 == "ADJ":
        return "Adjective"
    if pos1 == "ADV":
        return "Adverb"
    if pos1.startswith(("NN", "DTNN", "NR", "NT")):
        return "Noun"
    if pos1.startswith(("VB", "PV", "IV", "CV")) or pos1.endswith(("_SUBJ", "_OBJ")):
        return "Verb"
    if pos1.startswith("JJ"):
        return "Adjective"
    if pos1.startswith(("RB", "AD")):
        return "Adverb"
    if pos1 in {"VV", "VC"}:
        return "Verb"
    if pos1 == "VA":
        return "Adjective"
    if pos1 in {"PROPN"}:
        return "Proper noun"
    if pos1 in {"名詞", "NOUN"}:
        if pos2 in {"固有名詞", "Proper noun", "PROPN"}:
            return "Proper noun"
        return "Noun"
    if pos1 in {"動詞", "VERB"}:
        return "Verb"
    if pos1 in {"形容詞", "ADJ", "形状詞"}:
        return "Adjective"
    if pos1 in {"副詞", "ADV"}:
        return "Adverb"
    if pos1 in {"連体詞"}:
        return "Adnominal"
    if pos1 in {"接続詞", "CCONJ", "SCONJ"}:
        return "Conjunction"
    if pos1 in {"感動詞", "INTJ"}:
        return "Interjection"
    if pos1 in {"接頭辞"}:
        return "Prefix"
    if pos1 in {"接尾辞"}:
        return "Suffix"
    if pos1 in {"助詞", "ADP", "PART"}:
        return "Particle"
    if pos1 in {"助動詞", "AUX"}:
        return "Auxiliary"
    return "Other"


def token_feature_parts(token):
    """Return the POS hierarchy and conjugation data without losing IPADIC detail."""
    feature = getattr(token, "feature", None)
    if isinstance(feature, (tuple, list)):
        values = [str(value) if value and value != "*" else "" for value in feature]
        return (
            values[0] if len(values) > 0 else "",
            values[1] if len(values) > 1 else "",
            values[2] if len(values) > 2 else "",
            values[3] if len(values) > 3 else "",
            values[4] if len(values) > 4 else "",
            values[5] if len(values) > 5 else "",
        )
    if feature is None:
        return ("", "", "", "", "", "")
    return (
        str(getattr(feature, "pos1", "") or ""),
        str(getattr(feature, "pos2", "") or ""),
        str(getattr(feature, "pos3", "") or ""),
        str(getattr(feature, "pos4", "") or ""),
        str(getattr(feature, "cType", "") or ""),
        str(getattr(feature, "cForm", "") or ""),
    )


def is_hiragana_only(token):
    """Whether a lexical token is written entirely in hiragana (plus ー)."""
    return bool(token) and all("\u3040" <= char <= "\u309f" or char == "ー" for char in token)


def is_default_content_record(record):
    """KH Coder-like default eligibility for content-word analyses.

    Detailed IPADIC classifications are deliberately retained in ``pos_raw``
    and these fields, instead of flattening suffix/non-independent and
    hiragana-only forms into ordinary nouns and verbs.  Users can still
    include them by choosing a non-default POS selection (notably ``All``).
    """
    pos1 = record.get("pos1", "")
    pos2 = record.get("pos2", "")
    pos3 = record.get("pos3", "")
    lemma = record.get("lemma", "")
    if pos1 in {"名詞", "NOUN", "動詞", "VERB", "形容詞", "ADJ", "形状詞", "副詞", "ADV"}:
        if pos2 in {"接尾", "非自立", "Suffix", "Non-independent"}:
            return False
        if pos3 in {"非自立", "接尾", "Non-independent", "Suffix"}:
            return False
        if is_hiragana_only(lemma):
            return False
    return True


def uses_default_content_filter(pos_filter):
    """The default content POS preset is stricter than a user custom filter."""
    return bool(pos_filter) and set(pos_filter) == set(DEFAULT_COOCCURRENCE_POS) and len(pos_filter) == len(
        DEFAULT_COOCCURRENCE_POS
    )


def record_matches_pos_filter(record, pos_filter=None):
    if pos_filter and record["pos_kh"] not in set(pos_filter):
        return False
    return not uses_default_content_filter(pos_filter) or record.get("default_content", True)


def enrich_token_record(record):
    """Hydrate derived POS/script fields for records loaded from SQLite."""
    if not record.get("pos1"):
        parts = [part for part in str(record.get("pos_raw", "")).split(",") if part and part != "*"]
        record["pos1"] = parts[0] if parts else ""
        record["pos2"] = parts[1] if len(parts) > 1 else ""
        record["pos3"] = parts[2] if len(parts) > 2 else ""
        record["pos4"] = parts[3] if len(parts) > 3 else ""
    record.setdefault("script", "hiragana" if is_hiragana_only(record.get("lemma", "")) else "other")
    record["default_content"] = is_default_content_record(record)
    return record


def tokenize_text(text):
    return [surface for surface, _pos in tokenize_text_with_pos(text)]


def tokenize_text_records(text):
    text = normalize_text(text)
    if TOKENIZER_ENGINE == "stanford":
        tokenizer = get_stanford_tagger()
        if tokenizer is None:
            raise RuntimeError(
                f"Stanford POS Tagger is unavailable for language '{TOKENIZER_LANGUAGE}'. "
                f"{stanford_install_help()}"
            )
        records = []
        for token in tokenizer.tokenize(text):
            surface = normalize_text(token.surface)
            lemma = normalize_text(token.lemma or surface)
            pos_parts = [part for part in str(token.pos_raw or "").split(",") if part]
            pos1 = pos_parts[0] if pos_parts else ""
            pos2 = pos_parts[1] if len(pos_parts) > 1 else ""
            record = {
                "surface": surface or lemma,
                "lemma": lemma,
                "normalized": token.normalized,
                "pos_raw": token.pos_raw,
                "pos_kh": token.pos,
                "pos1": token.pos,
                "pos2": "",
                "pos3": "",
                "pos4": "",
                "script": "hiragana" if is_hiragana_only(lemma) else "other",
                "conj_type": token.conjugation_type,
                "conj_form": token.conjugation_form,
            }
            record["default_content"] = is_default_content_record(record)
            records.append(record)
        return records

    tagger = get_fugashi_tagger()
    if tagger is None:
        raise RuntimeError(
            "Fugashi/IPADIC is unavailable. Install it with: uv sync"
        )

    records = []
    for token in tagger(text):
        surface = normalize_text(getattr(token, "surface", ""))
        lemma = token_surface(token)
        if not keep_token(lemma):
            continue
        pos1, pos2, pos3, pos4, conj_type, conj_form = token_feature_parts(token)
        pos_raw = ",".join(part for part in (pos1, pos2, pos3, pos4) if part)
        normalized = lemma.casefold()
        record = {
            "surface": surface or lemma,
            "lemma": lemma,
            "normalized": normalized,
            "pos_raw": pos_raw,
            "pos_kh": normalize_pos(pos1, pos2),
            "pos1": pos1,
            "pos2": pos2,
            "pos3": pos3,
            "pos4": pos4,
            "script": "hiragana" if is_hiragana_only(lemma) else "other",
            "conj_type": conj_type,
            "conj_form": conj_form,
        }
        record["default_content"] = is_default_content_record(record)
        records.append(record)
    return records


def tokenize_text_with_pos(text):
    return [(record["normalized"], record["pos_kh"]) for record in tokenize_text_records(text)]


def unit_token_records(unit):
    records = getattr(unit, "_token_records", None)
    if records is None:
        records = tokenize_text_records(unit.text)
        unit._token_records = records
        unit.token_pos = [(record["normalized"], record["pos_kh"]) for record in records]
        unit.tokens = [record["normalized"] for record in records]
    return records


def record_value(record, target):
    if target == "surface":
        return record["surface"]
    if target == "lemma":
        return record["lemma"]
    if target == "pos":
        return record["pos_kh"]
    if target == "raw_pos":
        return record["pos_raw"]
    if target == "conj_type":
        return record["conj_type"]
    if target == "conj_form":
        return record["conj_form"]
    return record["normalized"]


def match_query(value, query, mode, ascii_flags=True):
    value = normalize_text(value or "")
    query = normalize_text(query or "")
    flags = re.IGNORECASE if ascii_flags else 0
    if mode == "Regex":
        return re.search(query, value, flags) is not None
    comparable = value.casefold() if flags else value
    needle = query.casefold() if flags else query
    if mode in {"Complete match", "literal"}:
        return comparable == needle
    if mode in {"Forward match", "forward"}:
        return comparable.startswith(needle)
    if mode in {"Backward match", "backward"}:
        return comparable.endswith(needle)
    return needle in comparable


def parse_wordlist(text):
    words = []
    regexes = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for word in (word.strip() for word in line.split(",") if word.strip()):
            if len(word) >= 2 and word.startswith("/") and word.endswith("/"):
                regexes.append(word[1:-1])
            elif word.startswith("regex:"):
                regexes.append(word[6:].strip())
            else:
                words.append(word)
    return {"words": list(dict.fromkeys(words)), "regexes": list(dict.fromkeys(regexes))}


def normalize_wordlist(value):
    if isinstance(value, dict):
        return {
            "words": list(dict.fromkeys(value.get("words", []))),
            "regexes": list(dict.fromkeys(value.get("regexes", []))),
        }
    return {"words": list(dict.fromkeys(value or [])), "regexes": []}


def wordlist_words(value):
    return normalize_wordlist(value)["words"]


def compile_wordlist_regexes(value):
    compiled = []
    for pattern in normalize_wordlist(value)["regexes"]:
        try:
            compiled.append(re.compile(pattern, re.IGNORECASE))
        except re.error:
            continue
    return compiled


def parse_join_rules(text):
    rules = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" in line:
            joined, parts_text = line.split("=", 1)
        elif ":" in line:
            joined, parts_text = line.split(":", 1)
        else:
            parts = [part.strip() for part in re.split(r"[,\s]+", line) if part.strip()]
            if len(parts) < 2:
                continue
            joined = "".join(parts)
            rules.append((tuple(parts), joined))
            continue
        parts = [part.strip() for part in re.split(r"[,\s]+", parts_text) if part.strip()]
        joined = joined.strip()
        if joined and parts:
            rules.append((tuple(parts), joined))
    return rules


def parse_variant_dictionary(text):
    variants = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" in line:
            canonical, values = line.split("=", 1)
            terms = [canonical.strip()] + [value.strip() for value in re.split(r"[,、\s]+", values) if value.strip()]
        else:
            terms = [value.strip() for value in re.split(r"[,、\s]+", line) if value.strip()]
        terms = list(dict.fromkeys(term for term in terms if term))
        for term in terms:
            variants[term] = terms
    return variants


def expand_variants(term, variant_dictionary):
    terms = [term]
    normalized = normalize_text(term)
    found = list(variant_dictionary.get(term, [])) + list(variant_dictionary.get(normalized, []))
    if not found:
        folded = normalize_text(term).casefold()
        for key, values in variant_dictionary.items():
            if normalize_text(key).casefold() == folded:
                found = values
                break
    terms.extend(found)
    return list(dict.fromkeys(value for value in terms if value))


def normalize_join_rules(rules):
    normalized = []
    for item in rules:
        if len(item) != 2:
            continue
        parts, joined = item
        normalized.append((tuple(parts), joined))
    return normalized


def _folded_join_key(parts):
    return tuple(normalize_text(part).casefold() for part in parts)


def apply_join_rules(tokens, join_rules):
    if not join_rules:
        return tokens
    result = []
    index = 0
    while index < len(tokens):
        matched = False
        for parts, joined in join_rules:
            end = index + len(parts)
            if tuple(token.casefold() for token in tokens[index:end]) == _folded_join_key(parts):
                result.append(joined)
                index = end
                matched = True
                break
        if not matched:
            result.append(tokens[index])
            index += 1
    return result


def apply_join_rules_with_pos(token_pos_pairs, join_rules):
    if not join_rules:
        return token_pos_pairs
    result = []
    index = 0
    while index < len(token_pos_pairs):
        matched = False
        for parts, joined in join_rules:
            end = index + len(parts)
            if tuple(surface.casefold() for surface, _pos in token_pos_pairs[index:end]) == _folded_join_key(parts):
                joined_pos = token_pos_pairs[index][1] if token_pos_pairs[index:end] else "Other"
                result.append((joined, joined_pos))
                index = end
                matched = True
                break
        if not matched:
            result.append(token_pos_pairs[index])
            index += 1
    return result


def records_adjacent(text, spans, index):
    """True when records ``index`` and ``index + 1`` are only separated by whitespace in ``text``."""
    first, second = spans[index], spans[index + 1]
    if first is None or second is None:
        return True
    return not text[first[1] : second[0]].strip()


def _exclusion_test(excluded_words):
    if not excluded_words:
        return lambda token: False
    wordlist = normalize_wordlist(excluded_words)
    excluded = {normalize_text(word).casefold() for word in wordlist["words"]}
    regexes = compile_wordlist_regexes(wordlist)
    return lambda token: token in excluded or any(regex.search(token) for regex in regexes)


def _strict_shift_jis_text(path):
    """The file's text decoded strictly as Shift-JIS (cp932), or None when it is not valid cp932."""
    try:
        data = Path(path).read_bytes().decode("cp932")
    except UnicodeDecodeError:
        return None
    return data.replace("\r\n", "\n").replace("\r", "\n")


def join_record_groups(text, records, join_rules):
    """Group neighbouring token records that a join rule merges.

    Returns ``(joined, start, end)`` triples over ``records``; ``joined`` is None
    for a record that stays as it is. A rule joins only records that are
    neighbours in ``text``: punctuation or other dropped material between them
    stops the join.
    """
    if not join_rules:
        return [(None, index, index + 1) for index in range(len(records))]
    spans = token_spans(text, records)
    rules = [
        (_folded_join_key(parts), joined, len(parts))
        for parts, joined in normalize_join_rules(join_rules)
        if parts
    ]
    values = [normalize_text(record["normalized"]).casefold() for record in records]
    groups = []
    index = 0
    while index < len(records):
        matched = False
        for key, joined, length in rules:
            end = index + length
            if end > len(records) or tuple(values[index:end]) != key:
                continue
            if not all(records_adjacent(text, spans, position) for position in range(index, end - 1)):
                continue
            groups.append((joined, index, end))
            index = end
            matched = True
            break
        if not matched:
            groups.append((None, index, index + 1))
            index += 1
    return groups


def joined_token_pairs(page, join_rules=None, pos_filter=None):
    """(token, POS) pairs for a unit, with join rules applied before POS filtering.

    A joined token is kept when any of its parts passes ``pos_filter`` and takes
    the POS of the first such part.
    """
    records = unit_token_records(page)
    if not join_rules:
        return [
            (record["normalized"], record["pos_kh"])
            for record in records
            if record_matches_pos_filter(record, pos_filter)
        ]
    text = normalize_text(page.text)
    result = []
    for joined, start, end in join_record_groups(text, records, join_rules):
        group = records[start:end]
        if joined is None:
            record = group[0]
            if record_matches_pos_filter(record, pos_filter):
                result.append((record["normalized"], record["pos_kh"]))
            continue
        passing = [record for record in group if record_matches_pos_filter(record, pos_filter)]
        if passing:
            result.append((joined, passing[0]["pos_kh"]))
    return result


def page_tokens(page, join_rules=None, excluded_words=None, pos_filter=None):
    tokens = [surface for surface, _pos in joined_token_pairs(page, join_rules, pos_filter)]
    if excluded_words:
        is_excluded = _exclusion_test(excluded_words)
        tokens = [token for token in tokens if not is_excluded(token)]
    return tokens


def require_tokenizer(parent=None):
    engine = morphological_engine_name()
    if engine is None:
        if TOKENIZER_ENGINE == "stanford":
            message = (
                f"Stanford POS Tagger is unavailable for language '{TOKENIZER_LANGUAGE}'.\n\n"
                f"{stanford_install_help()}"
            )
        else:
            message = (
                "No morphological tokenizer available.\n\n"
                "Install/configure fugashi+ipadic. Regex fallback is disabled."
            )
        if parent is not None:
            messagebox.showerror("Tokenizer unavailable", message, parent=parent)
        raise RuntimeError(message)
    return engine


def keep_token(token):
    """Reject only invalid tokenizer output, never user-selectable tokens.

    Length and stopword choices belong to analysis settings/POS filtering.  In
    particular this preserves one-character Japanese particles and auxiliaries
    when a user explicitly asks to inspect them.
    """
    return bool(normalize_text(token)) and not bool(re.fullmatch(r"[\W_]+", normalize_text(token)))


def source_document_id(path, suffix=""):
    resolved = str(Path(path).resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]
    base = f"{compact_text(resolved)}~{digest}"
    return f"{base}:{compact_text(suffix)}" if suffix else base


def legacy_document_id(document_id):
    """Return the pre-digest document ID so metadata saved by older versions still matches."""
    return re.sub(r"~[0-9a-f]{12}(?=:|$)", "", document_id, count=1)


def make_text_unit(
    source_path,
    source_type,
    unit_type,
    unit_index,
    text,
    page=None,
    char_start=0,
    char_end=None,
    headings=None,
    title="",
    author="",
    document_id=None,
    document_date="",
    reference_start=None,
    paragraph_starts=None,
):
    source_path = Path(source_path)
    headings = headings or {}
    document_id = document_id or source_document_id(source_path)
    unit_id = f"{document_id}:{unit_type.lower()}:{unit_index}"
    title_parts = [headings.get(str(level), "") for level in range(1, 6) if headings.get(str(level), "")]
    document_title = title or " / ".join(title_parts) or source_path.name
    return TextUnit(
        unit_id=unit_id,
        source_path=source_path,
        source_name=source_path.name,
        source_type=source_type,
        document_id=document_id,
        document_title=document_title,
        document_author=author,
        unit_type=unit_type,
        unit_index=unit_index,
        page=page,
        char_start=char_start,
        char_end=len(text) if char_end is None else char_end,
        h1=headings.get("1", ""),
        h2=headings.get("2", ""),
        h3=headings.get("3", ""),
        h4=headings.get("4", ""),
        h5=headings.get("5", ""),
        document_date=document_date,
        text=text,
        reference_start=reference_start,
        paragraph_starts=paragraph_starts,
    )


def _derived_text_unit(source_unit, unit_type, index, start, end, text):
    unit = make_text_unit(
        source_unit.path,
        source_unit.source_type,
        unit_type,
        index,
        text,
        page=source_unit.page,
        char_start=source_unit.char_start + start,
        char_end=source_unit.char_start + end,
        headings={str(level): getattr(source_unit, f"h{level}") for level in range(1, 6)},
        title=source_unit.title,
        author=source_unit.author,
        document_id=source_unit.document_id,
        document_date=getattr(source_unit, "document_date", ""),
        reference_start=reference_start_within(source_unit, start, end, text),
    )
    unit.unit_id = f"{source_unit.unit_id}:{unit_type.lower()}:{index}"
    return unit


def build_sentence_units(source_unit):
    units = []
    for index, match in enumerate(SENTENCE_PATTERN.finditer(source_unit.text), start=1):
        text = normalize_text(match.group(0))
        if not text:
            continue
        units.append(_derived_text_unit(source_unit, "Sentence", index, match.start(), match.end(), text))
    return units


def build_paragraph_units(source_unit):
    units = []
    starts = getattr(source_unit, "paragraph_starts", None)
    if starts is not None:
        cuts = sorted({0, *starts, len(source_unit.text)})
        pieces = list(zip(cuts, cuts[1:]))
    else:
        pieces = [
            (match.start(), match.end())
            for match in re.finditer(r"\S(?:.*?)(?=\n\s*\n|\Z)", source_unit.text, re.DOTALL)
        ]
    for index, (start, end) in enumerate(pieces, start=1):
        text = normalize_text(source_unit.text[start:end])
        if text:
            units.append(_derived_text_unit(source_unit, "Paragraph", index, start, end, text))
    return units


def build_document_unit(units):
    if not units:
        return None
    first = units[0]
    parts = [unit for unit in units if unit.text]
    text = " ".join(unit.text for unit in parts)
    reference_start = None
    paragraph_starts = []
    offset = 0
    for index, unit in enumerate(parts):
        if index:
            offset += 1
        paragraph_starts.append(offset)
        if reference_start is None and unit.reference_start is not None:
            reference_start = offset + unit.reference_start
        for start in getattr(unit, "paragraph_starts", None) or []:
            if start:
                paragraph_starts.append(offset + start)
        offset += len(unit.text)
    return make_text_unit(
        first.path,
        first.source_type,
        "Document",
        1,
        text,
        page=1,
        headings={},
        title=result_document_title(first),
        author=result_document_author(first),
        document_id=first.document_id,
        document_date=getattr(first, "document_date", ""),
        reference_start=reference_start,
        paragraph_starts=sorted(set(paragraph_starts)),
    )


PARAGRAPH_END_PATTERN = re.compile(r"[.!?。．！？:;：][\"'”’)\]）」』】]*$")


def merge_pdf_block_parts(raw_parts):
    """Merge PDF block fragments that continue a sentence (double-spaced layouts)."""
    merged = []
    for raw in raw_parts:
        text = normalize_text(raw)
        if not text:
            continue
        if merged and not PARAGRAPH_END_PATTERN.search(merged[-1]) and text[:1].islower():
            merged[-1] = f"{merged[-1]} {text}"
        else:
            merged.append(text)
    return merged


def pdf_page_paragraph_starts(page, raw_text, text):
    blocks = [block[4] for block in page.get_text("blocks") if block[6] == 0]
    raw_parts = []
    for block in blocks:
        raw_parts.extend(re.split(r"\n\s*\n", block))
    joined, starts = join_paragraphs(merge_pdf_block_parts(raw_parts))
    if joined == text:
        return starts
    joined, starts = join_paragraphs(re.split(r"\n\s*\n", raw_text))
    if joined == text:
        return starts
    return None


def build_page_units_from_pdf(pdf_path):
    units = []
    with fitz.open(pdf_path) as doc:
        char_start = 0
        for page_index, page in enumerate(doc, start=1):
            raw_text = page.get_text()
            text = normalize_text(raw_text)
            if not text:
                continue
            units.append(
                make_text_unit(
                    pdf_path,
                    "pdf",
                    "Page",
                    page_index,
                    text,
                    page=page_index,
                    char_start=char_start,
                    char_end=char_start + len(text),
                    reference_start=find_reference_start(raw_text, text),
                    paragraph_starts=pdf_page_paragraph_starts(page, raw_text, text),
                )
            )
            char_start += len(text) + 1
    return units


UTF8_BOM = b"\xef\xbb\xbf"
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")
KANA_PATTERN = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
HAN_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def _unrecognised_encoding(name):
    return ValueError(f"Could not recognise the text encoding of {name}. Save it as UTF-8 and try again.")


def _best_strict_decode(data, codecs_and_scores):
    """Return (text, label) for the best-scoring codec whose strict decode succeeds."""
    best = None
    for codec, label, score_fn, minimum in codecs_and_scores:
        try:
            decoded = data.decode(codec)
        except UnicodeDecodeError:
            continue
        score = score_fn(decoded)
        if score >= minimum and (best is None or score > best[0]):
            best = (score, decoded, label)
    if best is None:
        return None
    return best[1], best[2]


def decode_text_file(path):
    """Read a text file and return (text, encoding label) with newlines normalised to \\n.

    Detection order: UTF-8 (with or without BOM), UTF-16 by BOM, damaged UTF-8,
    Japanese (Shift-JIS, EUC-JP), Windows-1252 and finally GB18030 for Chinese text.
    """
    path = Path(path)
    name = path.name
    data = path.read_bytes()
    text, label = _decode_text_bytes(data, name)
    return text.replace("\r\n", "\n").replace("\r", "\n"), label


def _decode_text_bytes(data, name):
    if data.startswith(UTF16_BOMS):
        try:
            return data.decode("utf-16"), "UTF-16"
        except UnicodeDecodeError as exc:
            raise _unrecognised_encoding(name) from exc
    # BOM-less UTF-16 is valid UTF-8 full of NULs, so NULs are refused before any UTF-8 attempt.
    if b"\x00" in data:
        raise _unrecognised_encoding(name)
    if data.startswith(UTF8_BOM):
        try:
            return data[len(UTF8_BOM) :].decode("utf-8"), "UTF-8"
        except UnicodeDecodeError:
            pass
    try:
        return data.decode("utf-8"), "UTF-8"
    except UnicodeDecodeError:
        pass

    body = data[len(UTF8_BOM) :] if data.startswith(UTF8_BOM) else data
    damaged = body.decode("utf-8", errors="replace")
    non_ascii = sum(1 for char in damaged if ord(char) > 127)
    replacements = damaged.count("\ufffd")
    if non_ascii and replacements / non_ascii < 0.05:
        return damaged, "UTF-8 (damaged)"

    def japanese_score(decoded):
        non_ascii_chars = sum(1 for char in decoded if ord(char) > 127)
        return len(KANA_PATTERN.findall(decoded)) / non_ascii_chars if non_ascii_chars else 0.0

    def han_score(decoded):
        non_ascii_chars = sum(1 for char in decoded if ord(char) > 127)
        return len(HAN_PATTERN.findall(decoded)) / non_ascii_chars if non_ascii_chars else 0.0

    japanese = _best_strict_decode(
        body,
        [
            ("cp932", "Shift-JIS", japanese_score, 0.1),
            ("euc_jp", "EUC-JP", japanese_score, 0.1),
        ],
    )
    if japanese is not None:
        return japanese

    non_ascii_bytes = sum(1 for byte in body if byte > 127)
    if body and non_ascii_bytes / len(body) < 0.30:
        try:
            return body.decode("cp1252"), "Windows-1252"
        except UnicodeDecodeError:
            return body.decode("latin-1"), "Windows-1252"

    chinese = _best_strict_decode(body, [("gb18030", "GB18030", han_score, 0.5)])
    if chinese is not None:
        return chinese
    # Short Western text with many accents (e.g. "école déjà") can reach the 30% mark;
    # a strict Windows-1252 decode is still the better reading than giving up.
    try:
        return body.decode("cp1252"), "Windows-1252"
    except UnicodeDecodeError:
        raise _unrecognised_encoding(name) from None


def normalize_txt_parse_settings(settings=None):
    merged = dict(DEFAULT_TXT_PARSE_SETTINGS)
    if settings:
        merged.update(settings)
    merged["date_tag"] = str(merged.get("date_tag") or "H1").upper()
    merged["title_tag"] = str(merged.get("title_tag") or "H2").upper()
    body_tags = merged.get("body_tags") or DEFAULT_TXT_PARSE_SETTINGS["body_tags"]
    if isinstance(body_tags, str):
        body_tags = [tag.strip() for tag in body_tags.split(",") if tag.strip()]
    merged["body_tags"] = [str(tag).upper() for tag in body_tags if str(tag).upper() in {"H1", "H2", "H3", "H4", "H5"}]
    if not merged["body_tags"]:
        merged["body_tags"] = list(DEFAULT_TXT_PARSE_SETTINGS["body_tags"])
    return merged


def heading_matches(path):
    text = decode_text_file(path)[0]
    return text, list(TAG_PATTERN.finditer(text))


def leading_text_before_headings(text, matches):
    """(normalised text, plain text, end offset) of the text before the first heading.

    Markup in angle brackets is removed; the text is empty when nothing remains."""
    end = matches[0].start() if matches else len(text)
    plain = re.sub(r"<[^>]*>", " ", text[:end])
    return normalize_text(plain), plain, end


def txt_corpus_samples(path, settings=None, limit=5):
    settings = normalize_txt_parse_settings(settings)
    text, matches = heading_matches(path)
    samples = []
    leading, _leading_plain, _leading_end = leading_text_before_headings(text, matches)
    if leading:
        samples.append({"date": "", "title": Path(path).name, "body": leading[:500]})
    if len(samples) >= limit:
        return samples[:limit]
    headings = {str(level): "" for level in range(1, 6)}
    current_date = ""
    current_title = Path(path).name
    current_body = []
    title_level = settings["title_tag"].lstrip("H")
    date_level = settings["date_tag"].lstrip("H")
    body_levels = {tag.lstrip("H") for tag in settings["body_tags"]}

    def flush():
        if current_title and current_body:
            samples.append(
                {
                    "date": current_date,
                    "title": current_title,
                    "body": normalize_text(" ".join(current_body))[:500],
                }
            )

    for index, match in enumerate(matches):
        level = match.group(1)
        value = normalize_text(match.group(2))
        headings[level] = value
        for lower in range(int(level) + 1, 6):
            headings[str(lower)] = ""
        if level == date_level:
            current_date = value
        if level == title_level:
            flush()
            current_title = value
            current_body = []

        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body_raw = text[body_start:body_end]
        body = normalize_text(re.sub(r"<H[1-5]>.*?</H[1-5]>", " ", body_raw, flags=re.IGNORECASE | re.DOTALL))
        if body and level in body_levels:
            current_body.append(body)
        if len(samples) >= limit:
            break
    if len(samples) < limit:
        flush()
    return samples[:limit]


def build_heading_units(path, settings=None):
    settings = normalize_txt_parse_settings(settings)
    text = decode_text_file(path)[0]
    matches = list(TAG_PATTERN.finditer(text))
    units = []
    headings = {str(level): "" for level in range(1, 6)}
    current_document_id = source_document_id(path)
    current_document_title = Path(path).name
    current_document_date = ""
    title_level = settings["title_tag"].lstrip("H")
    date_level = settings["date_tag"].lstrip("H")
    body_levels = {tag.lstrip("H") for tag in settings["body_tags"]}

    # Text before the first heading (or the whole file when it has no headings) is kept as its own unit.
    leading, leading_plain, leading_end = leading_text_before_headings(text, matches)
    if leading:
        joined, starts = join_paragraphs(re.split(r"\n\s*\n", leading_plain))
        units.append(
            make_text_unit(
                path,
                "txt",
                "Text",
                len(units) + 1,
                leading,
                page=len(units) + 1,
                char_start=0,
                char_end=leading_end,
                headings={},
                title=Path(path).name,
                document_id=current_document_id,
                document_date="",
                paragraph_starts=starts if joined == leading else None,
            )
        )

    for index, match in enumerate(matches):
        level = match.group(1)
        value = normalize_text(match.group(2))
        headings[level] = value
        for lower in range(int(level) + 1, 6):
            headings[str(lower)] = ""
        if level == date_level:
            current_document_date = value
        if level == title_level:
            current_document_title = value
            current_document_id = source_document_id(path, f"{current_document_date}:{value}:{index}")

        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body_raw = text[body_start:body_end]
        body_plain = re.sub(r"<H[1-5]>.*?</H[1-5]>", " ", body_raw, flags=re.IGNORECASE | re.DOTALL)
        body = normalize_text(body_plain)
        if not body or level not in body_levels:
            continue
        joined, starts = join_paragraphs(re.split(r"\n\s*\n", body_plain))
        paragraph_starts = starts if joined == body else None
        title = current_document_title or " / ".join(headings[key] for key in ("1", "2", "3", "4", "5") if headings[key])
        units.append(
            make_text_unit(
                path,
                "txt",
                f"H{level}",
                len(units) + 1,
                body,
                page=len(units) + 1,
                char_start=body_start,
                char_end=body_end,
                headings=dict(headings),
                title=title,
                document_id=current_document_id,
                document_date=current_document_date,
                paragraph_starts=paragraph_starts,
            )
        )
    return units


def build_units_for_source(path, unit_type="Page", txt_settings=None):
    path = Path(path)
    if path.suffix.casefold() == ".txt":
        heading_units = build_heading_units(path, txt_settings)
        if unit_type in {"H1", "H2", "H3", "H4", "H5"}:
            return [unit for unit in heading_units if unit.unit_type == unit_type] or heading_units
        if unit_type == "Document":
            document = build_document_unit(heading_units)
            return [document] if document else []
        if unit_type == "Sentence":
            return [unit for heading in heading_units for unit in build_sentence_units(heading)]
        if unit_type == "Paragraph":
            return [unit for heading in heading_units for unit in build_paragraph_units(heading)]
        return heading_units

    page_units = build_page_units_from_pdf(path)
    if unit_type == "Document":
        document = build_document_unit(page_units)
        return [document] if document else []
    if unit_type == "Sentence":
        return [unit for page in page_units for unit in build_sentence_units(page)]
    if unit_type == "Paragraph":
        return [unit for page in page_units for unit in build_paragraph_units(page)]
    return page_units


def extract_pdf_pages(pdf_path):
    return build_page_units_from_pdf(pdf_path)


def extract_pdf_pages_job(pdf_path):
    return extract_pdf_pages(Path(pdf_path))


TAG_PATTERN = re.compile(r"<H([1-5])>(.*?)</H\1>", re.IGNORECASE | re.DOTALL)


def parse_xml_like_corpus(path, settings=None):
    return build_heading_units(path, settings)


def extract_text_corpus_pages_job(txt_path, settings=None):
    return parse_xml_like_corpus(Path(txt_path), settings)


def document_name(page):
    return str(page.path)


def pages_for_scope(pages, scope, selected_pdf_path=None):
    if scope == "Selected document" and selected_pdf_path is not None:
        selected = str(Path(selected_pdf_path).resolve())
        return [page for page in pages if str(page.path.resolve()) == selected]
    return pages


def units_for_analysis(pages, unit_type):
    if unit_type == "Page":
        return pages
    if unit_type == "Document":
        grouped = defaultdict(list)
        for page in pages:
            grouped[getattr(page, "document_id", str(page.path.resolve()))].append(page)
        return [
            unit
            for unit in (
                build_document_unit(sorted(items, key=lambda item: getattr(item, "unit_index", item.page or 0)))
                for items in grouped.values()
            )
            if unit
        ]
    if unit_type == "Sentence":
        return [unit for page in pages for unit in build_sentence_units(page)]
    if unit_type == "Paragraph":
        return [unit for page in pages for unit in build_paragraph_units(page)]
    if unit_type in {"H1", "H2", "H3", "H4", "H5"}:
        selected = [page for page in pages if getattr(page, "unit_type", "") == unit_type]
        return selected or pages
    return pages


def term_frequencies(pages, limit, join_rules=None, excluded_words=None, pos_filter=None):
    counts = Counter()
    for page in pages:
        counts.update(page_tokens(page, join_rules, excluded_words, pos_filter))
    return counts.most_common(limit)


def frequency_rows(pages, limit, mode="Term frequency", pos_filter=None, excluded_words=None):
    entries = vocabulary_entries(pages, pos_filter, merge_proper_nouns=(mode != "By POS"))
    if excluded_words:
        wordlist = normalize_wordlist(excluded_words)
        excluded = {normalize_text(word).casefold() for word in wordlist["words"]}
        regexes = compile_wordlist_regexes(wordlist)
        entries = [
            entry
            for entry in entries
            if entry.lemma not in excluded and not any(regex.search(entry.lemma) for regex in regexes)
        ]
    if mode == "By POS":
        counts = Counter()
        for entry in entries:
            counts[entry.pos_kh] += entry.tf
        return [(pos, tf, "") for pos, tf in counts.most_common(limit)]
    if mode == "Document/unit frequency":
        rows = sorted(entries, key=lambda entry: (entry.df, entry.tf, entry.lemma), reverse=True)
        return [(entry.lemma, entry.tf, entry.df) for entry in rows[:limit]]
    rows = sorted(entries, key=lambda entry: (entry.tf, entry.df, entry.lemma), reverse=True)
    return [(entry.lemma, entry.tf, entry.df) for entry in rows[:limit]]


def _vocabulary_key(record, merge_proper_nouns=False):
    lemma = record["lemma"]
    pos_kh = record["pos_kh"]
    if merge_proper_nouns and pos_kh == "Proper noun" and not is_unspaced_script(lemma):
        pos_kh = "Noun"
    return (lemma.casefold(), pos_kh)


def vocabulary_entries(pages, pos_filter=None, merge_proper_nouns=False):
    """Group tokens by case-folded lemma and POS.

    With ``merge_proper_nouns`` a capitalised "Proper noun" token counts with the
    ordinary "Noun" tokens of the same word (taggers often label the capitalised
    form of a word as a proper noun).  Japanese/CJK-like lemmas are never merged.
    """
    grouped = {}
    unit_sets = defaultdict(set)
    document_sets = defaultdict(set)
    for unit in pages:
        unit_id = getattr(unit, "unit_id", f"{unit.path}:{unit.page}")
        document_id = getattr(unit, "document_id", str(unit.path.resolve()))
        for record in unit_token_records(unit):
            if not record_matches_pos_filter(record, pos_filter):
                continue
            key = _vocabulary_key(record, merge_proper_nouns)
            entry = grouped.setdefault(
                key,
                {
                    "surfaces": Counter(),
                    "pos_raw": Counter(),
                    "tf": 0,
                    "conj_types": Counter(),
                    "conj_forms": Counter(),
                },
            )
            entry["surfaces"][record["surface"]] += 1
            if record["pos_raw"]:
                entry["pos_raw"][record["pos_raw"]] += 1
            if record["conj_type"]:
                entry["conj_types"][record["conj_type"]] += 1
            if record["conj_form"]:
                entry["conj_forms"][record["conj_form"]] += 1
            entry["tf"] += 1
            unit_sets[key].add(unit_id)
            document_sets[key].add(document_id)

    rows = []
    for (lemma, pos_kh), values in grouped.items():
        rows.append(
            VocabularyEntry(
                lemma=lemma,
                surfaces=[surface for surface, _count in values["surfaces"].most_common()],
                pos_kh=pos_kh,
                pos_raw=[pos for pos, _count in values["pos_raw"].most_common()],
                tf=values["tf"],
                df=len(unit_sets[(lemma, pos_kh)]),
                conj_types=[value for value, _count in values["conj_types"].most_common()],
                conj_forms=[value for value, _count in values["conj_forms"].most_common()],
            )
        )
    rows.sort(key=lambda item: (item.tf, item.df, item.lemma), reverse=True)
    return rows


def search_vocabulary(pages, query="", mode="Partial match", target="lemma", pos_filter=None, limit=None):
    rows = vocabulary_entries(pages, pos_filter)
    if query:
        matched = []
        for row in rows:
            values = []
            if target == "surface":
                values = row.surfaces
            elif target == "pos":
                values = [row.pos_kh]
            elif target == "raw_pos":
                values = row.pos_raw
            elif target == "conj_type":
                values = row.conj_types
            elif target == "conj_form":
                values = row.conj_forms
            else:
                values = [row.lemma]
            if any(match_query(value, query, mode) for value in values):
                matched.append(row)
        rows = matched
    return rows if limit is None else rows[:limit]


def vocabulary_statistics(pages, pos_filter=None):
    tf = Counter()
    df_sets = defaultdict(set)
    total_tokens = 0
    analyzed_tokens = 0
    for unit in pages:
        unit_id = getattr(unit, "unit_id", f"{unit.path}:{unit.page}")
        for record in unit_token_records(unit):
            total_tokens += 1
            if not record_matches_pos_filter(record, pos_filter):
                continue
            analyzed_tokens += 1
            key = (record["lemma"].casefold(), record["pos_kh"])
            tf[key] += 1
            df_sets[key].add(unit_id)
    return {
        "total_tokens": total_tokens,
        "total_types": len({key for key, count in tf.items() if count}),
        "analyzed_tokens": analyzed_tokens,
        "analyzed_types": len(tf),
        "tf_distribution": Counter(tf.values()),
        "df_distribution": Counter(len(values) for values in df_sets.values()),
        "tf_df": [(lemma, pos, count, len(df_sets[(lemma, pos)])) for (lemma, pos), count in tf.items()],
    }


def split_sentences(text):
    sentences = [normalize_text(match.group(0)) for match in SENTENCE_PATTERN.finditer(text)]
    return [sentence for sentence in sentences if sentence]


def kwic_row_for_token(page, records, index, keyword, context_tokens):
    left_records = records[max(0, index - context_tokens) : index]
    right_records = records[index + 1 : index + 1 + context_tokens]
    left_tokens = [record["normalized"] for record in left_records]
    right_tokens = [record["normalized"] for record in right_records]
    return {
        "pdf": page.pdf,
        "title": result_document_title(page),
        "author": result_document_author(page),
        "path": str(page.path),
        "page": page.page,
        "unit_id": getattr(page, "unit_id", ""),
        "unit_type": getattr(page, "unit_type", ""),
        "source_filename": page.path.name,
        "heading_path": " / ".join(getattr(page, f"h{level}", "") for level in range(1, 6) if getattr(page, f"h{level}", "")),
        "left": " ".join(left_tokens),
        "keyword": keyword,
        "right": " ".join(right_tokens),
        "left_tokens": left_tokens,
        "right_tokens": right_tokens,
    }


def _kwic_side_tokens(row, side):
    tokens = row.get(f"{side}_tokens") or []
    if tokens:
        return tokens
    # Raw text rows carry no token records: derive tokens from the context text.
    text = row.get(side, "") or ""
    if is_unspaced_script(text):
        return [char for char in text if not char.isspace()]
    return re.findall(r"\w+", text)


def sort_kwic_rows(rows, sort_key):
    if not sort_key or sort_key == "document order":
        return rows

    def token_at(row, side, offset):
        tokens = _kwic_side_tokens(row, side)
        if side == "left":
            return tokens[-offset].casefold() if len(tokens) >= offset else ""
        return tokens[offset - 1].casefold() if len(tokens) >= offset else ""

    def key(row):
        if sort_key in {"title", "author", "keyword"}:
            return str(row.get(sort_key, "")).casefold()
        if sort_key.startswith("L") and sort_key[1:].isdigit():
            return token_at(row, "left", int(sort_key[1:]))
        if sort_key.startswith("R") and sort_key[1:].isdigit():
            return token_at(row, "right", int(sort_key[1:]))
        return str(row.get(sort_key, "")).casefold()

    return sorted(rows, key=key)


def sorted_page_search(kwargs, search):
    """Run ``search(offset, limit)``; when a sort is chosen, sort all hits before paging."""
    sort_key = kwargs.get("kwic_sort") or "document order"
    if sort_key == "document order":
        return search(kwargs["offset"], kwargs["limit"])
    rows, _has_more = search(0, None)
    return page_of_rows(rows, sort_key, kwargs["offset"], kwargs["limit"])


def page_of_rows(rows, sort_key, offset=0, limit=None):
    """Sort every row first, then return one page of them and whether more follow."""
    ordered = sort_kwic_rows(rows, sort_key)
    if limit is None:
        return ordered[offset:], False
    end = offset + max(0, limit)
    return ordered[offset:end], end < len(ordered)


def token_spans(text, records):
    """Locate each record's surface in ``text`` in order; None where it cannot be found."""
    spans = []
    cursor = 0
    for record in records:
        surface = record["surface"]
        pos = text.find(surface, cursor)
        if pos == -1:
            spans.append(None)
            continue
        spans.append((pos, pos + len(surface)))
        cursor = pos + len(surface)
    return spans


def records_before(text, records, cut):
    """Keep the leading token records whose surfaces start before offset ``cut`` in ``text``."""
    kept = []
    for record, span in zip(records, token_spans(text, records)):
        if span is None:
            kept.append(record)
            continue
        if span[0] >= cut:
            break
        kept.append(record)
    return kept


def token_kwic(
    pages,
    term,
    context_tokens=10,
    offset=0,
    limit=None,
    variant_dictionary=None,
    target="normalized",
    mode="Complete match",
    pos_filter=None,
    sort_key="document order",
    exclude_references=False,
):
    variants = expand_variants(normalize_text(term), variant_dictionary or {})
    # Regex queries are used verbatim: casefolding would turn \S into \s.
    terms = variants if mode == "Regex" else {value.casefold() for value in variants}
    rows = []
    max_rows = None if limit is None else max(0, limit)
    references_started_by_document = defaultdict(bool)
    for page in pages:
        document_key = str(page.path.resolve())
        already_started = references_started_by_document[document_key]
        _text, references_started_by_document[document_key] = searchable_page_text(
            page, already_started, exclude_references
        )
        if exclude_references and already_started:
            continue
        records = unit_token_records(page)
        if exclude_references and page.reference_start is not None:
            records = records_before(page.text, records, page.reference_start)
        for index, record in enumerate(records):
            if not record_matches_pos_filter(record, pos_filter):
                continue
            value = record_value(record, target)
            comparable = value.casefold()
            if mode == "Complete match":
                matched = comparable in terms
            else:
                matched = any(match_query(value, query, mode) for query in terms)
            if not matched:
                continue
            rows.append(kwic_row_for_token(page, records, index, value, context_tokens))
    rows = sort_kwic_rows(rows, sort_key)
    sliced = rows[offset : None if max_rows is None else offset + max_rows]
    return sliced, max_rows is not None and offset + max_rows < len(rows)


def sentence_kwic(
    pages,
    term,
    regex=False,
    normalized=False,
    offset=0,
    limit=None,
    variant_dictionary=None,
    exclude_references=False,
):
    rows = []
    seen_matches = 0
    max_rows = None if limit is None else max(0, limit)
    term = normalize_text(term)
    terms = expand_variants(term, variant_dictionary or {})
    patterns = []
    if regex:
        patterns = [re.compile(term, re.IGNORECASE)]
    else:
        for value in terms:
            patterns.append(re.compile(re.escape(normalize_text(value)), re.IGNORECASE))

    references_started_by_document = defaultdict(bool)
    for page in pages:
        document_key = str(page.path.resolve())
        searchable_text, references_started_by_document[document_key] = searchable_page_text(
            page, references_started_by_document[document_key], exclude_references
        )
        for sentence in split_sentences(searchable_text):
            searchable = normalize_text(sentence) if normalized else sentence
            if not any(pattern.search(searchable) for pattern in patterns):
                continue
            if seen_matches < offset:
                seen_matches += 1
                continue
            if max_rows is not None and len(rows) >= max_rows:
                return rows, True
            rows.append(
                {
                    "pdf": page.pdf,
                    "title": result_document_title(page),
                    "author": result_document_author(page),
                    "path": str(page.path),
                    "page": page.page,
                    "unit_id": getattr(page, "unit_id", ""),
                    "unit_type": getattr(page, "unit_type", ""),
                    "source_filename": page.path.name,
                    "heading_path": " / ".join(
                        getattr(page, f"h{level}", "") for level in range(1, 6) if getattr(page, f"h{level}", "")
                    ),
                    "left": "",
                    "keyword": term,
                    "right": sentence,
                    "left_tokens": [],
                    "right_tokens": [],
                }
            )
            seen_matches += 1
    return rows, False


def term_collocates(pages, term, window=5, limit=100, variant_dictionary=None, pos_filter=None, excluded_words=None):
    target_terms = {
        value.casefold()
        for value in expand_variants(normalize_text(term), variant_dictionary or {})
    }
    collocates = Counter()
    target_count = 0
    for page in pages:
        tokens = page_tokens(page, excluded_words=excluded_words, pos_filter=pos_filter)
        for index, token in enumerate(tokens):
            comparable = token.casefold()
            if comparable not in target_terms:
                continue
            target_count += 1
            for neighbor in tokens[max(0, index - window) : index] + tokens[index + 1 : index + 1 + window]:
                collocates[neighbor] += 1
    return target_count, collocates.most_common(limit)


def keyword_comparison(focus_pages, reference_pages, limit=100, pos_filter=None, excluded_words=None):
    focus_counts = Counter()
    ref_counts = Counter()
    for page in focus_pages:
        focus_counts.update(page_tokens(page, excluded_words=excluded_words, pos_filter=pos_filter))
    for page in reference_pages:
        ref_counts.update(page_tokens(page, excluded_words=excluded_words, pos_filter=pos_filter))
    focus_total = sum(focus_counts.values())
    ref_total = sum(ref_counts.values())
    rows = []
    for term, count in focus_counts.items():
        ref_count = ref_counts[term]
        score = log_likelihood(count, focus_total, ref_count, ref_total)
        ratio = (count / focus_total) / ((ref_count / ref_total) if ref_total and ref_count else (0.5 / max(ref_total, 1)))
        rows.append((term, count, ref_count, score, ratio))
    rows.sort(key=lambda row: (row[3], row[4]), reverse=True)
    return rows[:limit]


def log_likelihood(a, total_a, b, total_b):
    if total_a == 0 or total_b == 0:
        return 0.0
    e1 = total_a * (a + b) / (total_a + total_b)
    e2 = total_b * (a + b) / (total_a + total_b)
    score = 0.0
    if a > 0 and e1 > 0:
        score += a * math.log(a / e1)
    if b > 0 and e2 > 0:
        score += b * math.log(b / e2)
    return 2 * score


def grouped_documents(pages):
    grouped = defaultdict(list)
    for page in pages:
        grouped[getattr(page, "document_id", str(page.path.resolve()))].append(page)
    docs = []
    for document_id, doc_pages in grouped.items():
        first = sorted(doc_pages, key=lambda item: item.page or getattr(item, "unit_index", 0))[0]
        sorted_pages = sorted(doc_pages, key=lambda item: item.page or getattr(item, "unit_index", 0))
        docs.append(
            {
                "path": str(first.path.resolve()),
                "document_id": document_id,
                "title": result_document_title(first),
                "author": result_document_author(first),
                "date": getattr(first, "document_date", "") or getattr(first, "h1", ""),
                "pages": sorted_pages,
                "text": " ".join(page.text for page in sorted_pages),
            }
        )
    docs.sort(key=lambda item: item["title"])
    return docs


def script_category(char):
    code = ord(char)
    if 0x3040 <= code <= 0x309F:
        return "Hiragana"
    if 0x30A0 <= code <= 0x30FF:
        return "Katakana"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return "Kanji"
    if char.isalpha() and unicodedata.name(char, "").startswith("LATIN"):
        return "Latin"
    if char.isdigit() or ("０" <= char <= "９"):
        return "Number"
    return "Other"


def script_profiles(pages):
    rows = []
    for doc in grouped_documents(pages):
        counts = Counter(script_category(char) for char in doc["text"] if not char.isspace())
        rows.append((doc["title"], counts))
    return rows


def pos_profile_pairs(page, join_rules=None):
    return joined_token_pairs(page, join_rules or [], None)


def pos_profiles(pages, join_rules=None, excluded_words=None):
    rows = []
    for doc in grouped_documents(pages):
        counts = Counter()
        for page in doc["pages"]:
            for _surface, pos in pos_profile_pairs(page, join_rules):
                counts[pos] += 1
        rows.append((doc["title"], counts))
    return rows


def document_term_matrix(pages, top_terms=25, pos_filter=None, excluded_words=None):
    docs = grouped_documents(pages)
    doc_counts = []
    totals = Counter()
    for doc in docs:
        counts = Counter()
        for page in doc["pages"]:
            counts.update(page_tokens(page, excluded_words=excluded_words, pos_filter=pos_filter))
        doc_counts.append((doc["title"], counts))
        totals.update(counts)
    terms = [term for term, _count in totals.most_common(top_terms)]
    return terms, doc_counts


YEAR_IN_DATE_PATTERN = re.compile(r"(?<!\d)(1[5-9]\d{2}|20\d{2})(?=\D|$|\d{2}(?:\d{2})?(?!\d))")


def document_year(doc):
    # The document's own date (e.g. 2025, 2025-01-02, 2025年, 20250102) wins over
    # years that merely appear in the title or the opening text.
    date_match = YEAR_IN_DATE_PATTERN.search(normalize_text(doc.get("date", "") or ""))
    if date_match:
        return date_match.group(1)
    text = f"{doc['title']} {doc['text'][:300]}"
    match = re.search(r"(?:19|20)\d{2}", text)
    return match.group(0) if match else "Unknown"


def timeline_counts(pages, term=None):
    rows = []
    pattern = None
    if term:
        pattern = re.compile(re.escape(term), re.IGNORECASE)
    counts = Counter()
    for doc in grouped_documents(pages):
        year = document_year(doc)
        if pattern:
            counts[year] += len(pattern.findall(doc["text"]))
        else:
            counts[year] += 1
    return sorted(counts.items(), key=lambda item: item[0])


def similarity_points(pages, top_terms=50, pos_filter=None, excluded_words=None):
    terms, doc_counts = document_term_matrix(pages, top_terms, pos_filter, excluded_words)
    if not terms:
        return []
    vectors = []
    for title, counts in doc_counts:
        total = sum(counts.values()) or 1
        vectors.append((title, [counts[term] / total for term in terms]))
    if len(vectors) == 1:
        return [(vectors[0][0], 0.5, 0.5)]
    points = []
    first_axis = [vector[0] for _title, vector in vectors]
    second_axis = [vector[1] if len(vector) > 1 else 0 for _title, vector in vectors]
    min_x, max_x = min(first_axis), max(first_axis)
    min_y, max_y = min(second_axis), max(second_axis)
    for title, vector in vectors:
        raw_x = vector[0]
        raw_y = vector[1] if len(vector) > 1 else 0
        x = 0.5 if max_x == min_x else (raw_x - min_x) / (max_x - min_x)
        y = 0.5 if max_y == min_y else (raw_y - min_y) / (max_y - min_y)
        points.append((title, x, y))
    return points


def compound_candidates(
    pages,
    limit=200,
    min_count=2,
    pos_filter=None,
    excluded_words=None,
):
    unigram_counts = Counter()
    pair_counts = Counter()
    total_pairs = 0
    total_tokens = 0
    is_excluded = _exclusion_test(excluded_words)

    for page in pages:
        tokens = page_tokens(page, join_rules=None, excluded_words=excluded_words, pos_filter=pos_filter)
        unigram_counts.update(tokens)
        total_tokens += len(tokens)
        # A pair must be neighbours in the unit: consecutive records, adjacent in the
        # text, both passing the POS filter and neither excluded.
        records = unit_token_records(page)
        if len(records) < 2:
            continue
        text = normalize_text(page.text)
        spans = token_spans(text, records)
        for index in range(len(records) - 1):
            first, second = records[index], records[index + 1]
            if not (record_matches_pos_filter(first, pos_filter) and record_matches_pos_filter(second, pos_filter)):
                continue
            left, right = first["normalized"], second["normalized"]
            if left == right or is_excluded(left) or is_excluded(right):
                continue
            if not records_adjacent(text, spans, index):
                continue
            if not likely_compound_parts(left, right):
                continue
            pair_counts[(left, right)] += 1
            total_pairs += 1

    if total_pairs == 0 or total_tokens == 0:
        return []

    candidates = []
    for (left, right), count in pair_counts.items():
        if count < min_count:
            continue
        expected = (unigram_counts[left] * unigram_counts[right]) / max(total_tokens, 1)
        score = count / max(expected, 0.000001)
        joined = join_compound_parts(left, right)
        candidates.append(CompoundCandidate(joined, (left, right), count, score, unigram_counts[left], unigram_counts[right]))

    candidates.sort(key=lambda item: (item.score, item.count), reverse=True)
    return candidates[:limit]


def likely_compound_parts(left, right):
    if not left or not right:
        return False
    if not (is_unspaced_script(left) or is_unspaced_script(right)):
        return False
    if re.search(r"\s", left + right):
        return False
    if re.fullmatch(r"[\W_]+|\d+", left) or re.fullmatch(r"[\W_]+|\d+", right):
        return False
    return True


def join_compound_parts(left, right):
    if is_unspaced_script(left) or is_unspaced_script(right):
        return f"{left}{right}"
    return f"{left} {right}"


def page_token_windows(page, join_rules=None, excluded_words=None, unit="Sliding window", window_size=100, pos_filter=None):
    """Return token sequences for analysis units or sliding windows.

    Callers that calculate binary association measures must derive a set from
    each sequence.  Keeping the sequence here preserves true term frequency
    for candidate selection, node weights, and Euclidean vectors.
    """
    tokens = page_tokens(page, join_rules, excluded_words, pos_filter)
    if not tokens:
        return []
    if unit == "Page":
        return [tokens]

    window_size = max(10, int(window_size))
    step = max(1, window_size // 2)
    windows = []
    if len(tokens) <= window_size:
        return [tokens]
    for start in range(0, len(tokens), step):
        chunk = tokens[start : start + window_size]
        if len(chunk) < 2:
            continue
        windows.append(chunk)
        if start + window_size >= len(tokens):
            break
    return windows


def score_cooccurrence(metric, pair_count, left_count, right_count, unit_count):
    if pair_count <= 0 or left_count <= 0 or right_count <= 0:
        return 0.0
    if metric == "Dice":
        return (2 * pair_count) / (left_count + right_count)
    if metric == "Cosine":
        return pair_count / math.sqrt(left_count * right_count)
    if metric == "Simpson":
        return pair_count / min(left_count, right_count)
    if metric == "PMI":
        return math.log2((pair_count * unit_count) / (left_count * right_count))
    if metric == "Normalized PMI":
        p_xy = pair_count / unit_count
        if p_xy <= 0:
            return 0.0
        if p_xy == 1:
            return 1.0
        pmi = math.log2((pair_count * unit_count) / (left_count * right_count))
        return pmi / -math.log2(p_xy)
    union_count = left_count + right_count - pair_count
    return pair_count / union_count if union_count else 0.0


def euclidean_similarity(left_values, right_values):
    """Return KH Coder's inverse, normalized Euclidean similarity.

    KH Coder standardizes each word's unit-frequency vector before measuring
    Euclidean distance, then turns the distance into a 0..1 similarity.  The
    normalization keeps the value usable as an edge weight and for MSTs.
    """
    if not left_values or len(left_values) != len(right_values):
        return 0.0

    def z_scores(values):
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        scale = math.sqrt(variance)
        return [0.0 for _ in values] if scale == 0 else [(value - mean) / scale for value in values]

    left = z_scores(left_values)
    right = z_scores(right_values)
    distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))
    return 1.0 / (1.0 + distance)


def cooccurrence_network(
    pages,
    top_terms=50,
    top_edges=100,
    min_score=0.0,
    min_term_count=2,
    max_term_percent=80.0,
    min_cooccurrences=2,
    metric="Jaccard",
    unit=DEFAULT_COOCCURRENCE_UNIT,
    window_size=100,
    join_rules=None,
    excluded_words=None,
    pos_filter=None,
    min_term_frequency=1,
    max_term_frequency=None,
    min_unit_frequency=1,
    max_unit_frequency=None,
    ignore_top_terms=0,
):
    started = time.perf_counter()
    LOGGER.debug(
        "Computing co-occurrence network pages=%d unit=%s metric=%s top_terms=%s top_edges=%s",
        len(pages),
        unit,
        metric,
        top_terms,
        top_edges,
    )
    min_term_frequency = max(int(min_term_frequency), int(min_term_count))
    token_sets = []
    token_counts = []
    term_units = defaultdict(set)
    term_frequencies = Counter()

    source_pages = pages if unit == "Sliding window" else units_for_analysis(pages, unit)
    window_unit = unit if unit == "Sliding window" else "Page"
    for page in source_pages:
        for token_sequence in page_token_windows(page, join_rules, excluded_words, window_unit, window_size, pos_filter):
            if len(token_sequence) < 2:
                continue
            unit_index = len(token_sets)
            # Jaccard and the other co-occurrence measures are binary by unit,
            # while term frequency and Euclidean inputs retain multiplicity.
            tokens = set(token_sequence)
            token_sets.append(tokens)
            counts = Counter(token_sequence)
            token_counts.append(counts)
            for token in tokens:
                term_units[token].add(unit_index)
            term_frequencies.update(counts)

    unit_count = len(token_sets)
    if unit_count == 0:
        LOGGER.debug("Co-occurrence network has no usable units elapsed=%.3fs", time.perf_counter() - started)
        return [], {}, {}

    max_term_count = max_term_frequency
    if max_term_count is None:
        max_term_count = float("inf")
    max_unit_count = max_unit_frequency
    if max_unit_count is None:
        max_unit_count = max(1, math.floor(unit_count * (max_term_percent / 100)))
    node_weights = Counter(term_frequencies)
    candidate_terms = [
        term
        for term, frequency in term_frequencies.most_common()
        if frequency >= max(1, int(min_term_frequency))
        and frequency <= max_term_count
        and len(term_units[term]) >= max(1, int(min_unit_frequency))
        and len(term_units[term]) <= max_unit_count
    ]
    if ignore_top_terms:
        candidate_terms = candidate_terms[max(0, int(ignore_top_terms)) :]
    candidate_set = set(candidate_terms)

    # Pair counting works on integer ids and per-unit sorted id lists, so memory
    # stays proportional to the candidate terms of one unit rather than to every
    # pair in the corpus. Each left term counts its right partners (ids greater than
    # its own) across the units it occurs in, then edges are scored immediately.
    candidate_list = sorted(candidate_set)
    term_ids = {term: index for index, term in enumerate(candidate_list)}
    units_of_term = [[] for _ in candidate_list]
    candidate_ids_by_unit = []
    for unit_index, tokens in enumerate(token_sets):
        ids = sorted(term_ids[term] for term in tokens if term in term_ids)
        candidate_ids_by_unit.append(ids)
        for term_id in ids:
            units_of_term[term_id].append(unit_index)
    token_sets = None

    # Streaming truncation keeps only the best edges seen so far; it is applied only
    # when top_edges is a plain non-negative number, so the final slice is unchanged.
    streaming_cap = None
    if isinstance(top_edges, int) and top_edges >= 0:
        streaming_cap = max(4 * top_edges, 10000)

    edges = []
    for left_id, left in enumerate(candidate_list):
        partner_counts = Counter()
        for unit_index in units_of_term[left_id]:
            ids = candidate_ids_by_unit[unit_index]
            partner_counts.update(ids[bisect_right(ids, left_id) :])
        for right_id, pair_count in partner_counts.items():
            if pair_count < min_cooccurrences:
                continue
            right = candidate_list[right_id]
            if metric == "Euclid":
                score = euclidean_similarity(
                    [counts.get(left, 0) for counts in token_counts],
                    [counts.get(right, 0) for counts in token_counts],
                )
            else:
                score = score_cooccurrence(
                    metric,
                    pair_count,
                    len(term_units[left]),
                    len(term_units[right]),
                    unit_count,
                )
            if score < min_score:
                continue
            edges.append(CooccurrenceEdge(left, right, score, pair_count, metric))
        if streaming_cap is not None and len(edges) > streaming_cap:
            edges.sort(key=lambda edge: (edge.score, edge.count), reverse=True)
            edges = edges[:top_edges]

    edges.sort(key=lambda edge: (edge.score, edge.count), reverse=True)
    edges = edges[:top_edges]
    edge_strength = Counter()
    for edge in edges:
        edge_strength[edge.left] += edge.score
        edge_strength[edge.right] += edge.score
    display_terms = sorted(
        (term for term in edge_strength if term in candidate_set),
        key=lambda term: (edge_strength[term], term_units[term], term_frequencies[term], term),
        reverse=True,
    )[: max(1, int(top_terms))]
    visible_terms = {term for edge in edges for term in (edge.left, edge.right)}
    visible_weights = {term: node_weights[term] for term in visible_terms}
    metadata = {
        "unit_count": unit_count,
        "metric": metric,
        "unit": unit,
        "window_size": window_size,
        "pos_filter": list(pos_filter or []),
        "candidate_terms": candidate_terms,
        "candidate_count": len(candidate_terms),
        "display_terms": display_terms,
        "term_frequencies": dict(term_frequencies),
        "unit_frequencies": {term: len(unit_ids) for term, unit_ids in term_units.items()},
        "min_term_frequency": int(min_term_frequency),
        "max_term_frequency": None if max_term_frequency is None else int(max_term_frequency),
        "min_unit_frequency": int(min_unit_frequency),
        "max_unit_frequency": None if max_unit_frequency is None else int(max_unit_frequency),
        "ignore_top_terms": int(ignore_top_terms),
    }
    LOGGER.debug(
        "Computed co-occurrence network units=%d candidates=%d edges=%d nodes=%d elapsed=%.3fs",
        unit_count,
        len(candidate_terms),
        len(edges),
        len(visible_weights),
        time.perf_counter() - started,
    )
    return edges, visible_weights, metadata


def cooccurrence_edge_examples(pages, left, right, limit=25):
    examples = []
    left_pattern = re.compile(re.escape(left), re.IGNORECASE)
    right_pattern = re.compile(re.escape(right), re.IGNORECASE)

    for page in pages:
        text = page.text
        left_match = left_pattern.search(text)
        right_match = right_pattern.search(text)
        if not left_match or not right_match:
            continue
        start = max(0, min(left_match.start(), right_match.start()) - 120)
        end = min(len(text), max(left_match.end(), right_match.end()) + 120)
        examples.append(
            {
                "title": result_document_title(page),
                "author": result_document_author(page),
                "page": page.page,
                "snippet": text[start:end].strip(),
            }
        )
        if len(examples) >= limit:
            break
    return examples


def searchable_page_text(page, references_started, exclude_references):
    if not exclude_references:
        return page.text, references_started
    if references_started:
        return "", True
    if page.reference_start is None:
        return page.text, False
    return page.text[: page.reference_start], True


def result_document_title(page):
    return page.title or page.pdf or page.path.name


def result_document_author(page):
    return page.author or ""


def reference_text_by_document(pages):
    grouped = defaultdict(list)
    for page in pages:
        grouped[page.path].append(page)

    references = {}
    for path, doc_pages in grouped.items():
        chunks = []
        references_started = False
        for page in sorted(doc_pages, key=lambda item: item.page):
            if references_started:
                chunks.append(page.text)
                continue
            if page.reference_start is not None:
                chunks.append(page.text[page.reference_start :])
                references_started = True
        text = normalize_text(" ".join(chunks))
        if text:
            references[str(path.resolve())] = text
    return references


def extract_citation_name_frequencies(pages):
    references = reference_text_by_document(pages)
    totals = Counter()
    per_document = defaultdict(Counter)
    examples = defaultdict(list)

    split_pattern = re.compile(r"(?=(?:[A-Z][A-Za-z'’.-]+,\s+[A-Z]|[\u3400-\u9fff々〆ヶ]{2,12}\s*[（(]?(?:19|20)\d{2}))")
    year_pattern = re.compile(r"(?:19|20)\d{2}")
    english_name_pattern = re.compile(r"\b([A-Z][A-Za-z'’.-]+),\s*(?:[A-Z](?:\.\s*)?){1,4}")
    english_year_pattern = re.compile(r"\b([A-Z][A-Za-z'’.-]{2,})\s+(?:19|20)\d{2}")
    cjk_name_pattern = re.compile(r"([\u3400-\u9fff々〆ヶ]{2,12})\s*[（(]?(?:19|20)\d{2}")

    for page in pages:
        per_document[result_document_title(page)]

    first_pages = {}
    for page in pages:
        key = str(page.path.resolve())
        first_pages.setdefault(key, page)

    for document_key, reference_text in references.items():
        page = first_pages.get(document_key)
        document = result_document_title(page) if page else Path(document_key).name
        chunks = [chunk.strip(" .;:") for chunk in split_pattern.split(reference_text) if chunk.strip()]
        for chunk in chunks:
            year_match = year_pattern.search(chunk)
            lead = chunk[: year_match.start()] if year_match else chunk[:160]
            found = []
            found.extend(match.group(1).strip() for match in english_name_pattern.finditer(lead))
            found.extend(match.group(1).strip() for match in english_year_pattern.finditer(chunk[:100]))
            found.extend(match.group(1).strip() for match in cjk_name_pattern.finditer(chunk[:80]))

            for name in dict.fromkeys(found):
                if len(name) < 2:
                    continue
                totals[name] += 1
                per_document[document][name] += 1
                if len(examples[name]) < 3:
                    examples[name].append(chunk[:220])

    return totals, per_document, examples


def build_kwic_row(page, left, keyword, right, left_tokens=None, right_tokens=None):
    """One KWIC result row for a unit; the fields every KWIC view reads."""
    return {
        "pdf": page.pdf,
        "title": result_document_title(page),
        "author": result_document_author(page),
        "path": str(page.path),
        "page": page.page,
        "unit_id": getattr(page, "unit_id", ""),
        "unit_type": getattr(page, "unit_type", ""),
        "source_filename": page.path.name,
        "heading_path": " / ".join(getattr(page, f"h{level}", "") for level in range(1, 6) if getattr(page, f"h{level}", "")),
        "left": left,
        "keyword": keyword,
        "right": right,
        "left_tokens": list(left_tokens or []),
        "right_tokens": list(right_tokens or []),
    }


def search_kwic(
    pages,
    term,
    context_chars,
    exclude_references=False,
    offset=0,
    limit=None,
    regex=False,
    normalized=False,
    variant_dictionary=None,
    match_mode="literal",
):
    term = normalize_text(term)
    if not term:
        return [], False

    terms = expand_variants(term, variant_dictionary or {})
    flags = re.IGNORECASE
    if regex or match_mode == "regex":
        patterns = [re.compile(term, flags)]
    else:
        # One alternation over all variants: a position is matched once, so
        # overlapping variants (沖縄 / 沖縄県) and case-only variants never
        # produce duplicate hits. Longer needles come first so the longest wins.
        alternatives = []
        seen_needles = set()
        needles = sorted(
            (normalize_text(value) for value in terms),
            key=len,
            reverse=True,
        )
        for needle in needles:
            if not needle or needle.casefold() in seen_needles:
                continue
            seen_needles.add(needle.casefold())
            escaped = re.escape(needle)
            if match_mode == "complete match" and not is_unspaced_script(needle):
                escaped = rf"\b{escaped}\b"
            elif match_mode == "forward match" and not is_unspaced_script(needle):
                escaped = rf"\b{escaped}"
            elif match_mode == "backward match" and not is_unspaced_script(needle):
                escaped = rf"{escaped}\b"
            alternatives.append(escaped)
        patterns = [re.compile("|".join(f"(?:{item})" for item in alternatives), re.IGNORECASE)] if alternatives else []
    rows = []
    seen_matches = 0
    has_more = False
    references_started_by_document = defaultdict(bool)
    max_rows = None if limit is None else max(0, limit)

    for page in pages:
        document_key = str(page.path.resolve())
        searchable_text, references_started = searchable_page_text(
            page,
            references_started_by_document[document_key],
            exclude_references,
        )
        references_started_by_document[document_key] = references_started

        searchable = normalize_text(searchable_text) if normalized else searchable_text
        matches = (match for pattern in patterns for match in pattern.finditer(searchable))
        for match in matches:
            if seen_matches < offset:
                seen_matches += 1
                continue
            if max_rows is not None and len(rows) >= max_rows:
                has_more = True
                return rows, has_more
            left = searchable_text[max(0, match.start() - context_chars) : match.start()]
            keyword = searchable_text[match.start() : match.end()]
            right = searchable_text[match.end() : match.end() + context_chars]
            rows.append(
                build_kwic_row(
                    page,
                    left.strip(),
                    keyword,
                    right.strip(),
                )
            )
            seen_matches += 1

    return rows, has_more


def parse_codebook(text):
    return qcoding.parse_list_codebook(text)


def clean_bib_value(value):
    value = normalize_text(value)
    value = value.replace("\\&", "&").replace("\\_", "_")
    value = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{([^{}]*)\})?", r"\1", value)
    return normalize_text(value.replace("{", "").replace("}", ""))


def clean_bib_path(value):
    """Clean a BibTeX file path without deleting backslash-separated Windows components."""
    value = normalize_text(value)
    value = value.replace("$\\backslash$", "\\")
    value = re.sub(r"\\([&_%#])", r"\1", value)
    return normalize_text(value.replace("{", "").replace("}", ""))


def read_bib_value(text, start):
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text):
        return "", start
    if text[start] in "{(":
        open_char = text[start]
        close_char = "}" if open_char == "{" else ")"
        depth = 0
        cursor = start
        while cursor < len(text):
            char = text[cursor]
            if char == open_char:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    return text[start + 1 : cursor], cursor + 1
            cursor += 1
        return text[start + 1 :], len(text)
    if text[start] == '"':
        cursor = start + 1
        escaped = False
        while cursor < len(text):
            char = text[cursor]
            if char == '"' and not escaped:
                return text[start + 1 : cursor], cursor + 1
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
            cursor += 1
        return text[start + 1 :], len(text)
    cursor = start
    while cursor < len(text) and text[cursor] != ",":
        cursor += 1
    return text[start:cursor].strip(), cursor


def parse_bib_entry(raw_entry, source):
    header_match = re.match(r"@\s*[\w-]+\s*[{(]\s*([^,\s]+)\s*,", raw_entry, re.DOTALL)
    if not header_match:
        return None
    key = header_match.group(1).strip()
    fields_text = raw_entry[header_match.end() : -1]
    fields = {}
    index = 0
    while index < len(fields_text):
        field_match = re.search(r"([A-Za-z][\w-]*)\s*=", fields_text[index:])
        if not field_match:
            break
        name = field_match.group(1).casefold()
        value_start = index + field_match.end()
        value, value_end = read_bib_value(fields_text, value_start)
        fields[name] = clean_bib_path(value) if name in {"file", "pdf"} else clean_bib_value(value)
        index = value_end + 1
    title = fields.get("title", "")
    if not title:
        return None
    author = fields.get("author", "") or fields.get("editor", "")
    year_match = re.search(r"(?:19|20)\d{2}", fields.get("year", ""))
    return BibEntry(
        key=key,
        title=title,
        author=author,
        year=year_match.group(0) if year_match else "",
        source=str(source),
        fields=fields,
    )


def parse_bibtex_file(path):
    text = decode_text_file(path)[0]
    entries = []
    index = 0
    while True:
        at_index = text.find("@", index)
        if at_index == -1:
            break
        brace_index = text.find("{", at_index)
        paren_index = text.find("(", at_index)
        open_index = min([pos for pos in [brace_index, paren_index] if pos != -1], default=-1)
        if open_index == -1:
            break
        close_char = "}" if text[open_index] == "{" else ")"
        depth = 0
        cursor = open_index
        while cursor < len(text):
            char = text[cursor]
            if char == text[open_index]:
                depth += 1
            elif char == close_char:
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        if cursor >= len(text):
            break
        entry = parse_bib_entry(text[at_index : cursor + 1], path)
        if entry:
            entries.append(entry)
        index = cursor + 1
    return entries


def read_bibtex_path(path):
    path = Path(path)
    paths = []
    if path.is_dir():
        for pattern in ("*.bib", "*.bibtex", "*.bbtex"):
            paths.extend(path.rglob(pattern))
    elif path.is_file():
        paths = [path]
    entries = []
    for bib_path in sorted(set(paths)):
        entries.extend(parse_bibtex_file(bib_path))
    return entries


BIB_PATH_SEPARATOR_PATTERN = re.compile(r"(?<!\\)[:;|]|(?<=\.pdf)[,\s]+", re.IGNORECASE)


def bib_filename_hints(entry):
    """Return normalized, casefolded PDF stems named by a BibTeX entry's file-like fields."""
    hints = set()
    fields = entry.fields or {}
    for field in ("file", "pdf", "url", "eprint"):
        value = fields.get(field, "")
        for part in BIB_PATH_SEPARATOR_PATTERN.split(value):
            part = part.strip()
            if not part.casefold().endswith(".pdf"):
                continue
            name = re.split(r"[\\/]+", part)[-1]
            if field == "url":
                name = urllib.parse.unquote(name)
            hint = normalize_text(name[: -len(".pdf")]).casefold()
            if hint:
                hints.add(hint)
    return hints


def match_bib_entry_to_document(entry, pdf_path, compact_doc, compact_title=None):
    if normalize_text(pdf_path.stem).casefold() in bib_filename_hints(entry):
        return 100
    compact_title = compact_title if compact_title is not None else compact_text(entry.title)
    if len(compact_title) < 4:
        return 0
    position = compact_doc.find(compact_title)
    if position == -1:
        return 0
    return max(40, 90 - (position // 500))


def match_bib_titles_to_pages(pages, entries):
    if not entries:
        return {}
    compact_titles = {entry.key: compact_text(entry.title) for entry in entries}
    grouped = defaultdict(list)
    for page in pages:
        grouped[page.path].append(page)
    matches = {}
    for pdf_path, doc_pages in grouped.items():
        text = " ".join(page.text for page in doc_pages)
        compact_doc = compact_text(text)
        scored = [
            (match_bib_entry_to_document(entry, pdf_path, compact_doc, compact_titles[entry.key]), len(entry.title), entry)
            for entry in entries
        ]
        scored = [item for item in scored if item[0] > 0]
        if not scored:
            continue
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        matches[str(pdf_path.resolve())] = scored[0][2]
    return matches


def json_dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def json_loads(value):
    try:
        return json.loads(value)
    except Exception:
        return {}


_KH_JAPANESE_CHAR_RE = re.compile("[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")


def _kh_is_forced_rule(rule):
    """KH Coder's forced word: a Japanese join rule whose joined text is its parts written together."""
    parts, joined = rule
    if not parts or not _KH_JAPANESE_CHAR_RE.search(str(joined)):
        return False
    return normalize_text(joined) == "".join(normalize_text(part) for part in parts)


def kh_forced_words(rules):
    """Forced words of the KH network, longest first (they are cut from the text before tokenising)."""
    words = {normalize_text(joined) for parts, joined in normalize_join_rules(rules or []) if parts and _kh_is_forced_rule((parts, joined))}
    return sorted((word for word in words if word), key=len, reverse=True)


def _kh_tokenise_forced(text, forced):
    """Tokenise ``text`` with the forced words cut out first: longest word first, left to right, plain
    string match; the pieces between them are tokenised on their own."""
    if not forced:
        return tokenize_text_records(text)
    pattern = re.compile("|".join(re.escape(word) for word in forced))
    records, position = [], 0
    for match in pattern.finditer(text):
        if match.start() > position:
            records.extend(tokenize_text_records(text[position : match.start()]))
        word = match.group(0)
        records.append({
            "surface": word, "normalized": word, "lemma": word, "pos_raw": "名詞,一般",
            "pos1": "名詞", "pos2": "一般", "pos3": "*", "_kh_forced": True,
        })
        position = match.end()
    if position < len(text):
        records.extend(tokenize_text_records(text[position:]))
    return records


def _merged_join_record(group, joined):
    merged = dict(group[0])
    merged.update(surface=joined, lemma=joined, normalized=joined)
    return merged


def _sentence_or_paragraph_id(starts, offset, previous):
    if offset is None:
        return previous
    return max(0, bisect_right(starts, offset) - 1)


def _coding_flags(record, joined, excluded_test):
    """KH Coder's word selection: exclude-list words are never used; POS switched off by default are not used
    unless the record is a joined word (KH Coder's タグ)."""
    excluded = bool(excluded_test(str(record.get("surface", "") or "")))
    use = (not excluded) and (joined or qcoding.pos_usable(record))
    return {"coding_excluded": excluded, "coding_use": use, "coding_joined": bool(joined)}


def _rules_japanese():
    """True for the Japanese rules (KH Coder's POS names, forced words, unknown words).

    The fugashi engine is Japanese only; the Stanford engine is Japanese only when its language is "ja"."""
    if TOKENIZER_ENGINE == "fugashi":
        return True
    return TOKENIZER_ENGINE == "stanford" and str(TOKENIZER_LANGUAGE or "").strip().casefold() == "ja"


def coding_units(units, exclude_references=False, join_rules=None, tokenize=True, exclude_words=None):
    """Build ``qwik.coding.CodingUnit`` objects from GUI units.

    References are cut exactly as in ``token_kwic`` (``searchable_page_text`` and
    ``records_before``); units left empty by that are dropped. Numbers follow the
    given list, so dropped units keep their place. ``tokenize=False`` skips the
    tagger (enough for word-list codes, which match on text only).
    """
    result = []
    excluded_test = _exclusion_test(exclude_words)
    references_started_by_document = defaultdict(bool)
    for number, page in enumerate(units, start=1):
        document_key = str(page.path.resolve())
        already_started = references_started_by_document[document_key]
        text, references_started_by_document[document_key] = searchable_page_text(
            page, already_started, exclude_references
        )
        if not text.strip():
            continue

        records = []
        spans = []
        if tokenize:
            all_records = unit_token_records(page)
            if exclude_references and page.reference_start is not None:
                all_records = records_before(page.text, all_records, page.reference_start)
            for record in all_records:
                enrich_token_record(record)
            all_spans = token_spans(page.text, all_records)
            for joined, start, end in join_record_groups(page.text, all_records, join_rules or []):
                group = all_records[start:end]
                group_spans = all_spans[start:end]
                if joined is None:
                    # A copy: the page's cached records are never changed for coding.
                    record = dict(group[0])
                    span = group_spans[0]
                else:
                    first, last = group_spans[0], group_spans[-1]
                    span = (first[0], last[1]) if first is not None and last is not None else None
                    record = _merged_join_record(group, joined)
                record.update(_coding_flags(record, joined is not None, excluded_test))
                records.append(record)
                spans.append(span)

        sentence_starts = [match.start() for match in SENTENCE_PATTERN.finditer(text)]
        paragraph_starts = sorted(
            {0, *(start for start in (getattr(page, "paragraph_starts", None) or []) if 0 < start < len(text))}
        )
        sentence_ids = []
        paragraph_ids = []
        previous_sentence = previous_paragraph = 0
        for span in spans:
            offset = span[0] if span is not None else None
            previous_sentence = _sentence_or_paragraph_id(sentence_starts, offset, previous_sentence)
            previous_paragraph = _sentence_or_paragraph_id(paragraph_starts, offset, previous_paragraph)
            sentence_ids.append(previous_sentence)
            paragraph_ids.append(previous_paragraph)

        variables = {f"Heading{level}": getattr(page, f"h{level}", "") or "" for level in range(1, 6)}
        variables.update(
            {
                "Title": result_document_title(page),
                "Author": result_document_author(page),
                "Date": getattr(page, "document_date", "") or "",
                "Filename": page.path.name,
            }
        )
        result.append(
            qcoding.CodingUnit(
                number=number,
                text=text,
                records=records,
                spans=spans,
                sentence_ids=sentence_ids,
                paragraph_ids=paragraph_ids,
                variables=variables,
                document=page.pdf,
                page=page,
            )
        )
    return result


def _paragraph_bounds(page, text):
    """Sorted paragraph start offsets of a unit's text (0 always included)."""
    return sorted({0, *(start for start in (getattr(page, "paragraph_starts", None) or []) if 0 < start < len(text))})


def search_rule_kwic(
    units,
    compiled,
    code_name,
    context_chars,
    exclude_references=False,
    join_rules=None,
    offset=0,
    limit=None,
    paragraph_context=False,
    exclude_words=None,
):
    """KWIC rows for a rule-based code: one row per positive match, or one context-only row when the code applies without one.

    The units are evaluated as given (the caller passes the analysis units, so
    the rows and Code Frequency count the same units). ``paragraph_context``
    only limits the displayed left/right text to the paragraph of the match; a
    code without a positive match shows its first paragraph.
    """
    rows = []
    for unit in coding_units(units, exclude_references, join_rules, exclude_words=exclude_words):
        applies, spans = compiled.match_result(code_name, unit)
        if not applies:
            continue
        page = unit.page
        text = unit.text
        starts = _paragraph_bounds(page, text) if paragraph_context else [0]
        if not spans:
            end_of_first = starts[1] if len(starts) > 1 else len(text)
            row = build_kwic_row(page, "", "", text[:end_of_first].strip())
            row["code"] = code_name
            row["search_term"] = ""
            rows.append(row)
            continue
        for start, end, atom in spans:
            if paragraph_context:
                para_start = max(bound for bound in starts if bound <= start)
                para_end = min((bound for bound in starts if bound > start), default=len(text))
                left_from, right_to = para_start, para_end
            else:
                left_from = max(0, start - context_chars)
                right_to = end + context_chars
            row = build_kwic_row(
                page,
                text[left_from:start].strip(),
                text[start:end],
                text[end:right_to].strip(),
            )
            row["code"] = code_name
            row["search_term"] = atom
            rows.append(row)
    end = None if limit is None else offset + max(0, limit)
    has_more = end is not None and end < len(rows)
    return rows[offset:end], has_more


def code_term_hit_counter(codes):
    """Per-unit hit counts for word-list codes; a code applies to a unit with at least one hit."""
    patterns = {}
    for code_name, terms in codes.items():
        normalized_terms = [normalize_text(term) for term in terms if normalize_text(term)]
        if normalized_terms:
            patterns[code_name] = re.compile(
                "|".join(re.escape(term) for term in sorted(normalized_terms, key=len, reverse=True)),
                re.IGNORECASE,
            )

    def hits_for(unit):
        return {name: sum(1 for _match in pattern.finditer(unit.text)) for name, pattern in patterns.items()}

    return hits_for


def has_saved_rule_notation(codes):
    return any(qcoding.has_rule_notation(term) for terms in codes.values() for term in terms)


def search_code_kwic(pages, code_name, terms, context_chars, exclude_references=False, offset=0, limit=None):
    # One search over all of the code's terms, so each hit is counted once and
    # the rows agree with code_frequencies. Rows come back in document order.
    normalized_terms = [normalize_text(term) for term in terms]
    normalized_terms = [term for term in normalized_terms if term]
    if not normalized_terms:
        return [], False
    first = normalized_terms[0]
    rows, has_more = search_kwic(
        pages,
        first,
        context_chars,
        exclude_references,
        offset=offset,
        limit=limit,
        variant_dictionary={first: normalized_terms},
    )
    by_folded = {}
    for term in normalized_terms:
        by_folded.setdefault(term.casefold(), term)
    for row in rows:
        keyword = row["keyword"]
        row["code"] = code_name
        row["search_term"] = by_folded.get(keyword.casefold(), keyword)
    return rows, has_more


def code_frequencies(pages, codes, exclude_references=False):
    totals = Counter()
    per_document = defaultdict(Counter)
    for page in pages:
        per_document[page.pdf]

    compiled = {}
    for code_name, terms in codes.items():
        normalized_terms = [normalize_text(term) for term in terms if normalize_text(term)]
        if not normalized_terms:
            continue
        flags = re.IGNORECASE
        pattern = re.compile("|".join(re.escape(term) for term in sorted(normalized_terms, key=len, reverse=True)), flags)
        compiled[code_name] = pattern

    references_started_by_document = defaultdict(bool)
    for page in pages:
        document_key = str(page.path.resolve())
        searchable_text, references_started = searchable_page_text(
            page,
            references_started_by_document[document_key],
            exclude_references,
        )
        references_started_by_document[document_key] = references_started
        if not searchable_text:
            continue
        for code_name, pattern in compiled.items():
            count = sum(1 for _match in pattern.finditer(searchable_text))
            if count:
                totals[code_name] += count
                per_document[page.pdf][code_name] += count

    return totals, per_document


def init_project_db(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pdf_paths (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            sort_order INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS codes (
            name TEXT NOT NULL,
            term TEXT NOT NULL,
            sort_order INTEGER NOT NULL,
            PRIMARY KEY (name, term)
        );
        CREATE TABLE IF NOT EXISTS bib_entries (
            key TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL DEFAULT '',
            year TEXT NOT NULL,
            source TEXT NOT NULL,
            fields_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS indexed_pages (
            path TEXT NOT NULL,
            display_name TEXT NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            reference_start INTEGER,
            tokens_json TEXT,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'pdf',
            PRIMARY KEY (path, page)
        );
        CREATE TABLE IF NOT EXISTS document_metadata (
            path TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS text_units (
            unit_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            document_title TEXT NOT NULL DEFAULT '',
            document_author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT '',
            unit_type TEXT NOT NULL,
            unit_index INTEGER NOT NULL,
            page INTEGER,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            h1 TEXT NOT NULL DEFAULT '',
            h2 TEXT NOT NULL DEFAULT '',
            h3 TEXT NOT NULL DEFAULT '',
            h4 TEXT NOT NULL DEFAULT '',
            h5 TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            reference_start INTEGER,
            paragraph_starts TEXT,
            FOREIGN KEY(document_id) REFERENCES documents(document_id)
        );
        CREATE INDEX IF NOT EXISTS idx_text_units_document_id ON text_units(document_id);
        CREATE INDEX IF NOT EXISTS idx_text_units_type ON text_units(unit_type);
        CREATE TABLE IF NOT EXISTS tokens (
            token_id INTEGER PRIMARY KEY AUTOINCREMENT,
            unit_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            surface TEXT NOT NULL,
            lemma TEXT NOT NULL,
            normalized TEXT NOT NULL,
            pos_raw TEXT NOT NULL DEFAULT '',
            pos_kh TEXT NOT NULL DEFAULT '',
            conj_type TEXT NOT NULL DEFAULT '',
            conj_form TEXT NOT NULL DEFAULT '',
            FOREIGN KEY(unit_id) REFERENCES text_units(unit_id)
        );
        CREATE INDEX IF NOT EXISTS idx_tokens_unit_id ON tokens(unit_id);
        CREATE INDEX IF NOT EXISTS idx_tokens_lemma ON tokens(lemma);
        CREATE INDEX IF NOT EXISTS idx_tokens_surface ON tokens(surface);
        CREATE INDEX IF NOT EXISTS idx_tokens_normalized ON tokens(normalized);
        CREATE INDEX IF NOT EXISTS idx_tokens_pos_kh ON tokens(pos_kh);
        CREATE TABLE IF NOT EXISTS token_stats (
            term TEXT NOT NULL,
            pos_kh TEXT NOT NULL,
            term_frequency INTEGER NOT NULL,
            unit_frequency INTEGER NOT NULL,
            document_frequency INTEGER NOT NULL,
            PRIMARY KEY(term, pos_kh)
        );
        """
    )
    ensure_column(conn, "bib_entries", "author", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "title", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "author", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "source_type", "TEXT NOT NULL DEFAULT 'pdf'")
    ensure_column(conn, "documents", "document_date", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "text_units", "document_date", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "text_units", "paragraph_starts", "TEXT")
    migrate_documents_source_path_unique(conn)


def migrate_documents_source_path_unique(conn):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents'").fetchone()
    if not row or "source_path TEXT NOT NULL UNIQUE" not in (row[0] or ""):
        return
    conn.executescript(
        """
        ALTER TABLE documents RENAME TO documents_old;
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT ''
        );
        INSERT OR REPLACE INTO documents(document_id, source_path, source_name, source_type, title, author, document_date)
        SELECT document_id, source_path, source_name, source_type, title, author, document_date
        FROM documents_old;
        DROP TABLE documents_old;
        """
    )


def rebuild_token_stats(conn):
    conn.execute("DELETE FROM token_stats")
    conn.execute(
        """
        INSERT INTO token_stats(term, pos_kh, term_frequency, unit_frequency, document_frequency)
        SELECT
            tokens.normalized,
            tokens.pos_kh,
            COUNT(*) AS term_frequency,
            COUNT(DISTINCT tokens.unit_id) AS unit_frequency,
            COUNT(DISTINCT text_units.document_id) AS document_frequency
        FROM tokens
        JOIN text_units ON text_units.unit_id = tokens.unit_id
        GROUP BY tokens.normalized, tokens.pos_kh
        """
    )


def as_text_unit(page):
    if isinstance(page, TextUnit):
        return page
    return make_text_unit(
        page.path,
        page.source_type,
        "Page",
        page.page,
        page.text,
        page=page.page,
        title=page.title or page.pdf,
        author=page.author,
        reference_start=page.reference_start,
    )


def ensure_column(conn, table, column, definition):
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


PROJECT_SETTINGS_COLUMNS = {"key", "value"}
PROJECT_PDF_PATH_COLUMNS = {"path"}


def is_project_db(path):
    """True when ``path`` is a QWIK project database. Opened read-only, so nothing is written."""
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"settings", "pdf_paths", "codes"} <= tables:
            return False
        settings_columns = {row[1] for row in conn.execute("PRAGMA table_info(settings)")}
        pdf_columns = {row[1] for row in conn.execute("PRAGMA table_info(pdf_paths)")}
        return PROJECT_SETTINGS_COLUMNS <= settings_columns and PROJECT_PDF_PATH_COLUMNS <= pdf_columns
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()


def save_project_db(path, data):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0 and not is_project_db(path):
        raise ValueError(f"{path.name} is not a QWIK project; choose another file name.")
    with sqlite3.connect(path) as conn:
        init_project_db(conn)
        conn.execute("DELETE FROM settings")
        conn.execute("DELETE FROM pdf_paths")
        conn.execute("DELETE FROM codes")
        conn.execute("DELETE FROM bib_entries")
        conn.execute("DELETE FROM indexed_pages")
        conn.execute("DELETE FROM document_metadata")
        conn.execute("DELETE FROM tokens")
        conn.execute("DELETE FROM token_stats")
        conn.execute("DELETE FROM text_units")
        conn.execute("DELETE FROM documents")

        tokenizer_engine = normalize_tokenizer_engine(data.get("tokenizer_engine", "fugashi"))
        tokenizer_language = normalize_tokenizer_language(str(
            data.get("tokenizer_language", "ja" if tokenizer_engine == "fugashi" else TOKENIZER_LANGUAGE)
        ).strip().casefold() or ("ja" if tokenizer_engine == "fugashi" else "en"))
        settings = {
            "version": "1",
            "tokenizer_engine": tokenizer_engine,
            "tokenizer_language": tokenizer_language,
            "tokenizer_signature": tokenizer_signature(tokenizer_engine, tokenizer_language),
            "search_term": data.get("search_term", ""),
            "context_chars": str(data.get("context_chars", 60)),
            "kwic_mode": data.get("kwic_mode", "Literal"),
            "context_mode": data.get("context_mode", "Characters"),
            "analysis_unit": data.get("analysis_unit", "Page"),
            "kwic_target": data.get("kwic_target", "raw text"),
            "kwic_match_mode": data.get("kwic_match_mode", "literal"),
            "kwic_sort": data.get("kwic_sort", "document order"),
            "kwic_pos_filter_json": json_dumps(data.get("kwic_pos_filter", POS_CATEGORIES)),
            "exclude_references": "1" if data.get("exclude_references") else "0",
            "analysis_level": data.get("analysis_level", "Corpus"),
            "top_terms": str(data.get("top_terms", 50)),
            "min_jaccard": str(data.get("min_jaccard", 0.05)),
            "cooc_metric": data.get("cooc_metric", "Jaccard"),
            "cooc_unit": data.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT),
            "cooc_window": str(data.get("cooc_window", 100)),
            "min_cooc": str(data.get("min_cooc", 2)),
            "min_term_count": str(data.get("min_term_count", 2)),
            "max_term_count": str(data.get("max_term_count", 0)),
            "min_unit_count": str(data.get("min_unit_count", 1)),
            "max_unit_count": str(data.get("max_unit_count", 0)),
            "ignore_top_terms": str(data.get("ignore_top_terms", 0)),
            "max_term_percent": str(data.get("max_term_percent", 80.0)),
            "top_edges": str(data.get("top_edges", 120)),
            "network_color_mode": data.get("network_color_mode", "Modularity communities"),
            "network_edge_width": "1" if data.get("network_edge_width") else "0",
            "network_edge_labels": "1" if data.get("network_edge_labels") else "0",
            "network_mst_highlight": "1" if data.get("network_mst_highlight", True) else "0",
            "network_mst_only": "1" if data.get("network_mst_only") else "0",
            "network_small_nodes": "1" if data.get("network_small_nodes") else "0",
            "cooc_pos_filter_json": json_dumps(data.get("cooc_pos_filter", DEFAULT_COOCCURRENCE_POS)),
            "termfreq_pos_filter_json": json_dumps(data.get("termfreq_pos_filter", DEFAULT_TERM_FREQUENCY_POS)),
            "frequency_mode": data.get("frequency_mode", "Term frequency"),
            "codebook_path": data.get("codebook_path", ""),
            "bibtex_path": data.get("bibtex_path", ""),
            "selected_code": data.get("selected_code", ""),
            "codebook_format": data.get("codebook_format", qcoding.LIST_FORMAT),
            "join_rules_path": data.get("join_rules_path", ""),
            "exclude_words_path": data.get("exclude_words_path", ""),
            "variant_dictionary_path": data.get("variant_dictionary_path", ""),
            "variant_dictionary_json": json_dumps(data.get("variant_dictionary", {})),
            "txt_parse_settings_json": json_dumps(data.get("txt_parse_settings", {})),
            "join_rules_json": json_dumps(data.get("join_rules", [])),
            "exclude_words_json": json_dumps(normalize_wordlist(data.get("exclude_words", []))),
            "codes_order": CODES_ORDER_GLOBAL,
        }
        conn.executemany("INSERT INTO settings(key, value) VALUES (?, ?)", settings.items())
        conn.executemany(
            "INSERT INTO pdf_paths(path, sort_order) VALUES (?, ?)",
            [(path_value, index) for index, path_value in enumerate(data.get("pdf_paths", []))],
        )

        # sort_order runs over all codes, so the codebook order can be read back.
        code_rows = []
        for code_name, terms in data.get("codes", {}).items():
            for term in terms:
                code_rows.append((code_name, term, len(code_rows)))
        conn.executemany("INSERT INTO codes(name, term, sort_order) VALUES (?, ?, ?)", code_rows)
        bib_rows = [
            (entry.key, entry.title, entry.author, entry.year, entry.source, json_dumps(entry.fields or {}))
            for entry in data.get("bib_entries", [])
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO bib_entries(key, title, author, year, source, fields_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            bib_rows,
        )
        pages = [as_text_unit(page) for page in data.get("pages", [])]
        page_rows = [
            (
                str(page.path.resolve()),
                page.pdf,
                page.page or page.unit_index,
                page.text,
                page.reference_start,
                json_dumps(page.tokens) if page.tokens is not None else "",
                page.title,
                page.author,
                page.source_type,
            )
            for page in pages
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO indexed_pages(path, display_name, page, text, reference_start, tokens_json, title, author, source_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            page_rows,
        )
        metadata_rows = [
            (path_value, values.get("title", ""), values.get("author", ""))
            for path_value, values in data.get("metadata", {}).items()
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO document_metadata(path, title, author) VALUES (?, ?, ?)",
            metadata_rows,
        )
        document_rows = {}
        text_unit_rows = []
        token_rows = []
        for page in pages:
            document_rows[page.document_id] = (
                page.document_id,
                str(page.path.resolve()),
                page.source_name,
                page.source_type,
                result_document_title(page),
                result_document_author(page),
                getattr(page, "document_date", ""),
            )
            text_unit_rows.append(
                (
                    page.unit_id,
                    page.document_id,
                    str(page.path.resolve()),
                    page.source_name,
                    page.source_type,
                    page.document_title,
                    page.document_author,
                    getattr(page, "document_date", ""),
                    page.unit_type,
                    page.unit_index,
                    page.page,
                    page.char_start,
                    page.char_end,
                    page.h1,
                    page.h2,
                    page.h3,
                    page.h4,
                    page.h5,
                    page.text,
                    page.reference_start,
                    json_dumps(page.paragraph_starts) if page.paragraph_starts is not None else None,
                )
            )
            records = getattr(page, "_token_records", None)
            if records is not None:
                for position, record in enumerate(records):
                    token_rows.append(
                        (
                            page.unit_id,
                            position,
                            record["surface"],
                            record["lemma"],
                            record["normalized"],
                            record["pos_raw"],
                            record["pos_kh"],
                            record["conj_type"],
                            record["conj_form"],
                        )
                    )
            elif page.token_pos is not None:
                for position, (surface, pos) in enumerate(page.token_pos):
                    token_rows.append((page.unit_id, position, surface, surface, surface, pos, pos, "", ""))

        conn.executemany(
            """
            INSERT OR REPLACE INTO documents(document_id, source_path, source_name, source_type, title, author, document_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            list(document_rows.values()),
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO text_units(
                unit_id, document_id, source_path, source_name, source_type, document_title, document_author, document_date,
                unit_type, unit_index, page, char_start, char_end, h1, h2, h3, h4, h5, text, reference_start, paragraph_starts
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            text_unit_rows,
        )
        conn.executemany(
            """
            INSERT INTO tokens(unit_id, position, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            token_rows,
        )
        rebuild_token_stats(conn)


def load_project_db(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Project file not found: {path}")
    if not is_project_db(path):
        raise ValueError("This file is not a QWIK project.")
    with sqlite3.connect(path) as conn:
        init_project_db(conn)
        settings = dict(conn.execute("SELECT key, value FROM settings"))
        pdf_paths = [
            row[0]
            for row in conn.execute("SELECT path FROM pdf_paths ORDER BY sort_order, id")
        ]
        codes = defaultdict(list)
        # Projects saved with the global codes order keep the codebook order; older ones (sort_order restarts
        # for each code) can only be read in name order.
        if settings.get("codes_order") == CODES_ORDER_GLOBAL:
            code_query = "SELECT name, term FROM codes ORDER BY sort_order, name"
        else:
            code_query = "SELECT name, term FROM codes ORDER BY name, sort_order"
        for name, term in conn.execute(code_query):
            codes[name].append(term)
        bib_entries = [
            BibEntry(
                key=key,
                title=title,
                year=year,
                author=author,
                source=source,
                fields=json_loads(fields_json),
            )
            for key, title, author, year, source, fields_json in conn.execute(
                "SELECT key, title, author, year, source, fields_json FROM bib_entries ORDER BY key"
            )
        ]
        page_rows = list(
            conn.execute(
                """
                SELECT path, display_name, page, text, reference_start, tokens_json, title, author, source_type
                FROM indexed_pages
                ORDER BY path, page
                """
            )
        )
        text_unit_rows = list(
            conn.execute(
                """
                SELECT unit_id, document_id, source_path, source_name, source_type, document_title, document_author, document_date,
                       unit_type, unit_index, page, char_start, char_end, h1, h2, h3, h4, h5, text, reference_start, paragraph_starts
                FROM text_units
                ORDER BY source_path, unit_index
                """
            )
        )
        token_rows = defaultdict(list)
        for row in conn.execute(
            """
            SELECT unit_id, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form
            FROM tokens ORDER BY unit_id, position
            """
        ):
            unit_id, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form = row
            token_rows[unit_id].append(
                {
                    "surface": surface,
                    "lemma": lemma,
                    "normalized": normalized.casefold(),
                    "pos_raw": pos_raw,
                    "pos_kh": pos_kh,
                    "conj_type": conj_type,
                    "conj_form": conj_form,
                }
            )
        for records in token_rows.values():
            for record in records:
                enrich_token_record(record)
        metadata = {
            path: {"title": title, "author": author}
            for path, title, author in conn.execute("SELECT path, title, author FROM document_metadata")
        }

    pages = [
        TextUnit(
            unit_id=unit_id,
            document_id=document_id,
            source_path=Path(source_path),
            source_name=source_name,
            source_type=source_type,
            document_title=document_title,
            document_author=document_author,
            document_date=document_date,
            unit_type=unit_type,
            unit_index=unit_index,
            page=page,
            char_start=char_start,
            char_end=char_end,
            h1=h1,
            h2=h2,
            h3=h3,
            h4=h4,
            h5=h5,
            text=text,
            reference_start=reference_start,
            paragraph_starts=json_loads(paragraph_starts_json) if paragraph_starts_json else None,
            tokens=[record["normalized"] for record in token_rows[unit_id]] if token_rows.get(unit_id) else None,
            token_pos=[(record["normalized"], record["pos_kh"]) for record in token_rows[unit_id]]
            if token_rows.get(unit_id)
            else None,
        )
        for (
            unit_id,
            document_id,
            source_path,
            source_name,
            source_type,
            document_title,
            document_author,
            document_date,
            unit_type,
            unit_index,
            page,
            char_start,
            char_end,
            h1,
            h2,
            h3,
            h4,
            h5,
            text,
            reference_start,
            paragraph_starts_json,
        ) in text_unit_rows
    ]
    raw_stored_engine = settings.get("tokenizer_engine", "fugashi")
    stored_engine = normalize_tokenizer_engine(raw_stored_engine)
    stored_language = normalize_tokenizer_language(str(
        settings.get("tokenizer_language", "ja" if stored_engine == "fugashi" else "en")
    ).strip().casefold() or ("ja" if stored_engine == "fugashi" else "en"))
    stored_signature = settings.get("tokenizer_signature", "")
    tokens_are_current = (
        stored_signature == tokenizer_signature(stored_engine, stored_language)
    )
    for page in pages:
        records = token_rows.get(page.unit_id)
        if records and tokens_are_current:
            page._token_records = records
        elif not tokens_are_current:
            page.tokens = None
            page.token_pos = None

    return {
        "pdf_paths": pdf_paths,
        "tokenizer_engine": stored_engine,
        "tokenizer_language": stored_language,
        "tokenizer_signature": stored_signature,
        "search_term": settings.get("search_term", ""),
        "context_chars": int(settings.get("context_chars", 60)),
        "kwic_mode": settings.get("kwic_mode", "Literal"),
        "context_mode": settings.get("context_mode", "Characters"),
        "analysis_unit": settings.get("analysis_unit", "Page"),
        "kwic_target": settings.get("kwic_target", "raw text"),
        "kwic_match_mode": settings.get("kwic_match_mode", "literal"),
        "kwic_sort": settings.get("kwic_sort", "document order"),
        "kwic_pos_filter": json_loads(settings.get("kwic_pos_filter_json", json_dumps(POS_CATEGORIES))),
        "exclude_references": settings.get("exclude_references", "0") == "1",
        "analysis_level": settings.get("analysis_level", "Corpus"),
        "top_terms": int(settings.get("top_terms", 50)),
        "min_jaccard": float(settings.get("min_jaccard", 0.05)),
        "cooc_metric": settings.get("cooc_metric", "Jaccard"),
        # Existing projects which explicitly saved Page keep that selection;
        # projects without this setting use the sentence-level default.
        "cooc_unit": settings.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT),
        "cooc_window": int(settings.get("cooc_window", 100)),
        "min_cooc": int(settings.get("min_cooc", 2)),
        "min_term_count": int(settings.get("min_term_count", 2)),
        "max_term_count": int(settings.get("max_term_count", 0)),
        "min_unit_count": int(settings.get("min_unit_count", 1)),
        "max_unit_count": int(settings.get("max_unit_count", 0)),
        "ignore_top_terms": int(settings.get("ignore_top_terms", 0)),
        "max_term_percent": float(settings.get("max_term_percent", 80.0)),
        "top_edges": int(settings.get("top_edges", 120)),
        "network_color_mode": settings.get("network_color_mode", "Modularity communities"),
        "network_edge_width": settings.get("network_edge_width", "0") == "1",
        "network_edge_labels": settings.get("network_edge_labels", "0") == "1",
        "network_mst_highlight": settings.get("network_mst_highlight", "1") == "1",
        "network_mst_only": settings.get("network_mst_only", "0") == "1",
        "network_small_nodes": settings.get("network_small_nodes", "0") == "1",
        "cooc_pos_filter": json_loads(settings.get("cooc_pos_filter_json", json_dumps(DEFAULT_COOCCURRENCE_POS))),
        "termfreq_pos_filter": json_loads(
            settings.get("termfreq_pos_filter_json", json_dumps(DEFAULT_TERM_FREQUENCY_POS))
        ),
        "frequency_mode": settings.get("frequency_mode", "Term frequency"),
        "codebook_path": settings.get("codebook_path", ""),
        "bibtex_path": settings.get("bibtex_path", ""),
        "selected_code": settings.get("selected_code", ""),
        "codebook_format": settings.get("codebook_format", qcoding.LIST_FORMAT) or qcoding.LIST_FORMAT,
        "join_rules_path": settings.get("join_rules_path", ""),
        "exclude_words_path": settings.get("exclude_words_path", ""),
        "variant_dictionary_path": settings.get("variant_dictionary_path", ""),
        "variant_dictionary": json_loads(settings.get("variant_dictionary_json", "{}")),
        "txt_parse_settings": json_loads(settings.get("txt_parse_settings_json", "{}")),
        "join_rules": normalize_join_rules(json_loads(settings.get("join_rules_json", "[]"))),
        "exclude_words": normalize_wordlist(json_loads(settings.get("exclude_words_json", "[]"))),
        "codes": dict(codes),
        "bib_entries": bib_entries,
        "metadata": metadata,
        "pages": pages
        or [
            as_text_unit(
                PageText(
                    path=Path(path),
                    pdf=display_name,
                    page=page,
                    text=text,
                    reference_start=reference_start,
                    tokens=json_loads(tokens_json) if tokens_json else None,
                    title=title,
                    author=author,
                    source_type=source_type,
                )
            )
            for path, display_name, page, text, reference_start, tokens_json, title, author, source_type in page_rows
        ],
    }


APP_VERSION = "0.1.0"
# Main-window pages in sidebar order: (key, label).
MAIN_PAGES = (
    ("sources", "Sources"),
    ("words", "Words"),
    ("concordance", "Concordance"),
    ("codes", "Codes"),
    ("analysis", "Analysis"),
)


class KWICApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("QWIK")
        self.fonts = qtheme.apply_theme(self)

        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation = 0
        self.pages = []
        self.results = []
        self.tree_result_indexes = {}
        self.events = queue.Queue()
        self.project_path = None
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.variant_dictionary = {}
        self.txt_parse_settings = {}
        self.txt_parse_settings = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.join_rules = []
        self.exclude_words = normalize_wordlist([])
        self.indexing = False
        self.searching = False
        self.analysis_running = False
        self.results_page = 0
        self.results_page_size = 100
        self.results_has_more = False
        self.current_search = None
        self.tokenizer_engine_var = tk.StringVar(value="fugashi")
        self.tokenizer_language_var = tk.StringVar(value="ja")
        # globals and the UI agree from the start (the UI variables are the source of truth)
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        self.kwic_mode_var = tk.StringVar(value="Literal")
        self.context_mode_var = tk.StringVar(value="Characters")
        self.analysis_unit_var = tk.StringVar(value="Page")
        self.kwic_target_var = tk.StringVar(value="raw text")
        self.kwic_match_mode_var = tk.StringVar(value="literal")
        self.kwic_sort_var = tk.StringVar(value="document order")
        self.kwic_pos_filter = list(POS_CATEGORIES)

        self._build_ui()
        self.after(100, self._process_events)

    def _build_ui(self):
        """Main window: menu bar, sidebar with one entry per page, the pages, and a status bar.

        Every page is built by its own _build_<page>_page method. Controls that need indexed
        sources, a codebook or results are registered with _gate() and kept up to date by
        refresh_action_states().
        """
        self.status_var = tk.StringVar(value="Add sources, then index them.")
        self.project_name_var = tk.StringVar(value="Untitled project")
        self.project_name_var.trace_add("write", lambda *_: self.title(f"{self.project_name_var.get()} \u2014 QWIK"))
        self.join_status_var = tk.StringVar(value="None loaded")
        self.exclude_status_var = tk.StringVar(value="None loaded")
        self.variant_status_var = tk.StringVar(value="None loaded")
        self.bib_status_var = tk.StringVar(value="No BibTeX loaded.")
        self.code_status_var = tk.StringVar(value="No codebook loaded.")
        self.results_page_var = tk.StringVar(value="No KWIC results.")
        self.term_var = tk.StringVar()
        self.context_var = tk.IntVar(value=60)
        self.exclude_references_var = tk.BooleanVar(value=False)
        self.code_var = tk.StringVar()
        self.source_item_paths = {}
        self.source_item_documents = {}
        self._action_states = {}
        self._gated_menu_items = []
        self._nav_buttons = {}
        self._pages = {}
        self.current_page = None
        self.context_cell_value = ""
        self._create_analysis_vars()

        self._build_menus()
        self._build_status_bar()
        shell = ttk.Frame(self)
        shell.pack(fill=tk.BOTH, expand=True)
        shell.rowconfigure(0, weight=1)
        shell.columnconfigure(1, weight=1)
        self._build_sidebar(shell)

        host = ttk.Frame(shell, padding=(qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_SM))
        host.grid(row=0, column=1, sticky="nsew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)
        builders = {
            "sources": self._build_sources_page,
            "words": self._build_words_page,
            "concordance": self._build_concordance_page,
            "codes": self._build_codes_page,
            "analysis": self._build_analysis_page,
        }
        for key, _label in MAIN_PAGES:
            page = builders[key](host)
            page.grid(row=0, column=0, sticky="nsew")
            self._pages[key] = page

        self._build_shortcuts()
        qtheme.fit_window(self, *qtheme.MAIN_WINDOW, *qtheme.MIN_WINDOW)
        self.show_page("sources")
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def _create_analysis_vars(self):
        self.analysis_level_var = tk.StringVar(value="Corpus")
        self.top_terms_var = tk.IntVar(value=50)
        self.min_jaccard_var = tk.DoubleVar(value=0.05)
        self.cooc_metric_var = tk.StringVar(value="Jaccard")
        self.cooc_unit_var = tk.StringVar(value=DEFAULT_COOCCURRENCE_UNIT)
        self.cooc_window_var = tk.IntVar(value=100)
        self.min_cooc_var = tk.IntVar(value=2)
        self.min_term_count_var = tk.IntVar(value=2)
        self.max_term_count_var = tk.IntVar(value=0)
        self.min_unit_count_var = tk.IntVar(value=1)
        self.max_unit_count_var = tk.IntVar(value=0)
        self.ignore_top_terms_var = tk.IntVar(value=0)
        self.max_term_percent_var = tk.DoubleVar(value=80.0)
        self.top_edges_var = tk.IntVar(value=120)
        self.network_color_mode_var = tk.StringVar(value="Modularity communities")
        self.network_edge_width_var = tk.BooleanVar(value=False)
        self.network_edge_labels_var = tk.BooleanVar(value=False)
        self.network_mst_highlight_var = tk.BooleanVar(value=True)
        self.network_mst_only_var = tk.BooleanVar(value=False)
        self.network_small_nodes_var = tk.BooleanVar(value=False)
        self.cooc_pos_filter = list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var = tk.StringVar(value="Term frequency")

    # ------------------------------------------------------------ shell

    def _build_sidebar(self, parent):
        side = ttk.Frame(parent, style="Sidebar.TFrame", padding=(qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_LG, qtheme.SP_MD), width=200)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        ttk.Label(side, text="Project", style="Sidebar.TLabel").pack(anchor="w")
        ttk.Label(side, textvariable=self.project_name_var, style="Sidebar.TLabel", wraplength=168).pack(
            anchor="w", pady=(qtheme.SP_XS, 0)
        )
        ttk.Separator(side).pack(fill=tk.X, pady=qtheme.SP_MD)
        for index, (key, label) in enumerate(MAIN_PAGES, start=1):
            button = ttk.Button(
                side,
                text=f"{index}  {label}",
                style="Nav.TButton",
                command=lambda page_key=key: self.show_page(page_key),
            )
            button.pack(fill=tk.X, pady=2)
            self._nav_buttons[key] = button

    def _build_status_bar(self):
        bar = ttk.Frame(self, style="StatusBar.TFrame", padding=(qtheme.SP_MD, qtheme.SP_XS))
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(bar, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.busy = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.status_bar = bar

    def show_page(self, key):
        """Raise one page and mark its sidebar entry. Ignored before the pages exist."""
        pages = self.__dict__.get("_pages")
        if not pages or key not in pages:
            return
        pages[key].tkraise()
        for name, button in self._nav_buttons.items():
            button.state(["selected"] if name == key else ["!selected"])
        self.current_page = key

    def _page_header(self, page, title, hint):
        ttk.Label(page, text=title, style="Heading.TLabel").pack(anchor="w")
        ttk.Label(page, text=hint, style="Muted.TLabel", wraplength=720, justify="left").pack(
            anchor="w", pady=(qtheme.SP_XS, qtheme.SP_MD)
        )

    def _note_row(self, parent, card=False):
        """A line under a row of controls that holds the reasons for disabled controls."""
        row = ttk.Frame(parent, style="Card.TFrame" if card else "TFrame")
        row.pack(fill=tk.X, pady=(qtheme.SP_XS, 0))
        row.note_style = "CardHint.TLabel" if card else "Hint.TLabel"
        return row

    def _gate(self, key, widget, need, desc, reason, note_parent=None):
        """Register a control whose enabled state follows refresh_action_states().

        need: a key of _need_flags(); desc: tooltip when enabled; reason: shown on the note line
        (a _note_row) and as tooltip when disabled. Pack the widget before calling this."""
        note = None
        if note_parent is not None:
            note = ttk.Label(note_parent, style=getattr(note_parent, "note_style", "Hint.TLabel"))
            note.pack(side=tk.LEFT, padx=(0, qtheme.SP_MD))
        tip = qtheme.tooltip(widget, desc)
        self._action_states[key] = {
            "widget": widget,
            "need": need,
            "desc": desc,
            "reason": reason,
            "note": note,
            "tip": tip,
        }
        return widget

    def _add_menu_button(self, parent, text, commands):
        """A menu button whose menu holds (label, command) pairs."""
        button = ttk.Menubutton(parent, text=text)
        menu = tk.Menu(button, tearoff=False)
        for label, command in commands:
            menu.add_command(label=label, command=command)
        button["menu"] = menu
        return button

    def _build_menus(self):
        mod = "Command" if sys.platform == "darwin" else "Control"
        mod_label = "Cmd" if sys.platform == "darwin" else "Ctrl"
        menubar = tk.Menu(self, tearoff=False)
        self.config(menu=menubar)
        self._menu_bar = menubar

        def add_menu(label):
            menu = tk.Menu(menubar, tearoff=False)
            menubar.add_cascade(label=label, menu=menu)
            return menu

        def gated(menu, label, command, need, accelerator=None):
            menu.add_command(label=label, command=command, accelerator=accelerator or "")
            self._gated_menu_items.append((menu, label, need))

        file_menu = add_menu("File")
        file_menu.add_command(label="New project", command=self.request_new_project, accelerator=f"{mod_label}+N")
        file_menu.add_command(label="Open project…", command=self.request_open_project, accelerator=f"{mod_label}+O")
        file_menu.add_command(label="Save project", command=self.save_project, accelerator=f"{mod_label}+S")
        file_menu.add_separator()
        if sys.platform == "darwin":
            self.createcommand("tk::mac::Quit", self.request_quit)
        else:
            file_menu.add_command(label="Quit", command=self.request_quit, accelerator=f"{mod_label}+Q")

        corpus_menu = add_menu("Corpus")
        corpus_menu.add_command(label="Add PDFs…", command=self.add_pdfs)
        corpus_menu.add_command(label="Add text corpus…", command=self.add_txt_corpus)
        corpus_menu.add_command(label="Add folder…", command=self.add_folder)
        corpus_menu.add_separator()
        gated(corpus_menu, "Index sources", self.index_pdfs, "sources")
        gated(corpus_menu, "Remove all sources", self.request_remove_all, "sources")
        corpus_menu.add_separator()
        gated(corpus_menu, "Load codebook…", self.load_codes, "always")
        corpus_menu.add_command(label="Load BibTeX…", command=self.load_bibtex)
        gated(corpus_menu, "Metadata…", self.open_metadata_manager, "pages")
        gated(corpus_menu, "Crossref…", self.show_crossref, "pages")

        words_menu = add_menu("Words")
        words_menu.add_command(label="Load join words…", command=self.load_join_words)
        words_menu.add_command(label="Load exclude words…", command=self.load_exclude_words)
        words_menu.add_command(label="Load variants…", command=self.load_variants)
        words_menu.add_separator()
        gated(words_menu, "Run pre-processing", self.run_preprocessing, "pages")
        gated(words_menu, "Find compounds…", self.show_compound_candidates, "pages")
        gated(words_menu, "Search words…", self.show_vocabulary_search, "pages")
        words_menu.add_separator()
        words_menu.add_command(label="Stanford POS models…", command=self.open_stanford_model_manager)

        analysis_menu = add_menu("Analysis")
        gated(analysis_menu, "Term frequency…", self.show_term_frequency, "pages")
        gated(analysis_menu, "Co-occurrence network (QWIK)…", self.show_qwik_cooccurrence, "pages")
        analysis_menu.add_command(
            label="Co-occurrence network (KH Coder compatible)…", command=self.show_cooccurrence_network
        )
        gated(analysis_menu, "Collocates…", self.show_collocates, "pages_term")
        gated(analysis_menu, "Subcorpus keywords…", self.show_subcorpus_keywords, "pages")
        gated(analysis_menu, "Analysis dashboard…", self.show_analysis_dashboard, "pages")
        analysis_menu.add_separator()
        gated(analysis_menu, "Code frequency…", self.show_code_frequency, "codes")

        view_menu = add_menu("View")
        for index, (key, label) in enumerate(MAIN_PAGES, start=1):
            view_menu.add_command(
                label=f"{label}",
                command=lambda page_key=key: self.show_page(page_key),
                accelerator=f"{mod_label}+{index}",
            )
        view_menu.add_separator()
        view_menu.add_command(label="Go to search", command=self.go_to_search, accelerator=f"{mod_label}+F")

        help_menu = add_menu("Help")
        help_menu.add_command(label="About QWIK", command=self.show_about)
        if sys.platform == "darwin":
            self.createcommand("tk::mac::ShowAboutDialog", self.show_about)

    def _build_shortcuts(self):
        """Shortcuts are bound once, on the main window. Digits and F use Cmd/Ctrl so typing is never taken."""
        mod = "Command" if sys.platform == "darwin" else "Control"
        self.bind(f"<{mod}-n>", lambda _e: self.request_new_project())
        self.bind(f"<{mod}-o>", lambda _e: self.request_open_project())
        self.bind(f"<{mod}-s>", lambda _e: self.save_project())
        self.bind(f"<{mod}-f>", lambda _e: self.go_to_search())
        for index, (key, _label) in enumerate(MAIN_PAGES, start=1):
            self.bind(f"<{mod}-Key-{index}>", lambda _e, page_key=key: self.show_page(page_key))
        if sys.platform != "darwin":
            self.bind(f"<{mod}-q>", lambda _e: self.request_quit())
        self.protocol("WM_DELETE_WINDOW", self.request_quit)

    def go_to_search(self):
        self.show_page("concordance")
        entry = self.__dict__.get("term_entry")
        if entry is not None:
            entry.focus_set()
            entry.selection_range(0, tk.END)

    def show_about(self):
        messagebox.showinfo(
            "About QWIK",
            f"QWIK {APP_VERSION}\nCorpus analysis for Japanese texts.\n\nLicense: GPL-3.0-or-later",
            parent=self,
        )

    # ------------------------------------------------------------ pages

    def _build_sources_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Sources",
            "Add PDFs, a text corpus or a folder, then index them. Search, words and analyses use the indexed text.",
        )
        actions = ttk.Frame(page)
        actions.pack(fill=tk.X, pady=(0, qtheme.SP_SM))
        self.index_button = ttk.Button(actions, text="Index sources", command=self.index_pdfs)
        self.index_button.pack(side=tk.LEFT)
        notes = self._note_row(page)
        notes.pack_configure(pady=(0, qtheme.SP_SM))
        self._gate(
            "index", self.index_button, "sources",
            "Read the sources and build the index.", "Index: add sources first.", note_parent=notes,
        )
        add_button = self._add_menu_button(
            actions, "Add…", [("PDFs…", self.add_pdfs), ("Text corpus…", self.add_txt_corpus), ("Folder…", self.add_folder)]
        )
        add_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        remove_button = ttk.Button(actions, text="Remove all", command=self.request_remove_all)
        remove_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate(
            "remove", remove_button, "sources",
            "Remove all sources and the index.", "Remove all: no sources to remove.", note_parent=notes,
        )

        self.source_tree = qtheme.table(
            page,
            ("filename", "date", "title", "author", "type", "units", "body", "path"),
            headings={
                "filename": "Filename", "date": "Date", "title": "Title", "author": "Author",
                "type": "Type", "units": "Units", "body": "Body", "path": "Path",
            },
            widths={
                "filename": 180, "date": 90, "title": 300, "author": 160, "type": 70,
                "units": 70, "body": 320, "path": 420,
            },
            height=8,
        )
        self.source_tree.container.pack(fill=tk.BOTH, expand=True)
        self.source_hint = ttk.Frame(self.source_tree.container, style="Card.TFrame", padding=qtheme.SP_LG)
        ttk.Label(
            self.source_hint, text="No sources yet. Add PDFs, a text corpus or a folder.", style="CardHeading.TLabel"
        ).pack()
        self._add_menu_button(
            self.source_hint, "Add sources…",
            [("PDFs…", self.add_pdfs), ("Text corpus…", self.add_txt_corpus), ("Folder…", self.add_folder)],
        ).pack(pady=(qtheme.SP_SM, 0))

        biblio = qtheme.section(page, "Bibliography", hint="Match BibTeX entries and metadata to the documents.")
        biblio.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(biblio.body, style="Card.TFrame")
        row.pack(fill=tk.X)
        biblio_notes = self._note_row(biblio.body, card=True)
        ttk.Button(row, text="Load BibTeX…", command=self.load_bibtex).pack(side=tk.LEFT)
        metadata_button = ttk.Button(row, text="Metadata…", command=self.open_metadata_manager)
        metadata_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("metadata", metadata_button, "pages", "Edit title and author per document.", "Metadata: index sources first.", note_parent=biblio_notes)
        crossref_button = ttk.Button(row, text="Crossref…", command=self.show_crossref)
        crossref_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("crossref", crossref_button, "pages", "Look up citations in Crossref.", "Crossref: index sources first.", note_parent=biblio_notes)
        ttk.Label(row, textvariable=self.bib_status_var, style="CardStatus.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        return page

    def _build_words_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Words",
            "Set how text is split into words, load word lists, then run pre-processing before analysis.",
        )

        tokenizer = qtheme.section(page, "Tokenizer", hint="How the Japanese text is split into words.")
        tokenizer.pack(fill=tk.X)
        row = ttk.Frame(tokenizer.body, style="Card.TFrame")
        row.pack(fill=tk.X)
        ttk.Radiobutton(
            row, text="fugashi (IPADIC)", value="fugashi",
            variable=self.tokenizer_engine_var, command=self.set_tokenizer_from_ui, style="Card.TRadiobutton",
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            row, text="Stanford POS", value="stanford",
            variable=self.tokenizer_engine_var, command=self.set_tokenizer_from_ui, style="Card.TRadiobutton",
        ).pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        ttk.Label(row, text="Language", style="CardMuted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_LG, qtheme.SP_XS))
        language_selector = ttk.Combobox(
            row,
            textvariable=self.tokenizer_language_var,
            values=[language for _label, language, _model in STANFORD_LANGUAGE_OPTIONS],
            state="readonly",
            width=9,
        )
        language_selector.pack(side=tk.LEFT)
        language_selector.bind("<<ComboboxSelected>>", lambda _event: self.set_tokenizer_from_ui())
        ttk.Button(row, text="Stanford POS models…", command=self.open_stanford_model_manager).pack(
            side=tk.LEFT, padx=(qtheme.SP_LG, 0)
        )

        lists = qtheme.section(page, "Word lists", hint="Each list is read from a plain text file, one entry per line.")
        lists.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        grid = ttk.Frame(lists.body, style="Card.TFrame")
        grid.pack(fill=tk.X)
        grid.columnconfigure(1, weight=1)
        word_lists = (
            ("Join words", "Joins tokens that belong together.", self.join_status_var, self.load_join_words,
             "Load join words: a UTF-8 text file, one rule per line, e.g. JoinedWord = part1, part2."),
            ("Exclude words", "Left out of co-occurrence and term counts.", self.exclude_status_var, self.load_exclude_words,
             "Load exclude words: a UTF-8 text file, words separated by commas or lines; /regex/ entries allowed."),
            ("Variants", "Maps spelling variants to one form.", self.variant_status_var, self.load_variants,
             "Load variants: a UTF-8 text file, one group per line, e.g. canonical = variant1, variant2."),
        )
        for row_index, (label, hint, status_var, command, tip) in enumerate(word_lists):
            ttk.Label(grid, text=label, style="CardHeading.TLabel").grid(
                row=row_index, column=0, sticky="w", padx=(0, qtheme.SP_MD), pady=qtheme.SP_XS
            )
            text_column = ttk.Frame(grid, style="Card.TFrame")
            text_column.grid(row=row_index, column=1, sticky="w", pady=qtheme.SP_XS)
            ttk.Label(text_column, text=hint, style="CardHint.TLabel").pack(anchor="w")
            ttk.Label(text_column, textvariable=status_var, style="CardStatus.TLabel").pack(anchor="w")
            load_button = ttk.Button(grid, text="Load…", command=command)
            load_button.grid(row=row_index, column=2, sticky="e", pady=qtheme.SP_XS)
            qtheme.tooltip(load_button, tip)

        actions = qtheme.section(page, "Prepare and search", hint="These need indexed sources.")
        actions.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(actions.body, style="Card.TFrame")
        row.pack(fill=tk.X)
        run_button = ttk.Button(row, text="Run pre-processing", style="Primary.TButton", command=self.run_preprocessing)
        run_button.pack(side=tk.LEFT)
        notes = self._note_row(actions.body, card=True)
        self._gate("preprocess", run_button, "pages", "Split all text units with the current settings.", "Run pre-processing: index sources first.", note_parent=notes)
        compounds_button = ttk.Button(row, text="Find compounds…", command=self.show_compound_candidates)
        compounds_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("compounds", compounds_button, "pages", "Suggest compound words to join.", "Find compounds: index sources first.", note_parent=notes)
        words_button = ttk.Button(row, text="Search words…", command=self.show_vocabulary_search)
        words_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        self._gate("words", words_button, "pages", "Look up words and their counts.", "Search words: index sources first.", note_parent=notes)
        return page

    def _build_concordance_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Concordance (KWIC)",
            "Every hit of the search term with its left and right context. Double-click a row to open its PDF.",
        )

        search_row = ttk.Frame(page)
        search_row.pack(fill=tk.X)
        ttk.Label(search_row, text="Search", style="Heading.TLabel").pack(side=tk.LEFT)
        self.term_entry = ttk.Entry(search_row, textvariable=self.term_var, width=40)
        self.term_entry.pack(side=tk.LEFT, padx=(qtheme.SP_SM, qtheme.SP_SM), fill=tk.X, expand=True)
        self.term_entry.bind("<Return>", lambda _event: self.run_search())
        search_button = ttk.Button(search_row, text="Search", style="Primary.TButton", command=self.run_search)
        search_button.pack(side=tk.LEFT)
        notes = self._note_row(page)
        self._gate("search", search_button, "search", "Search the indexed text.", "Search: index sources first.", note_parent=notes)

        options = ttk.Frame(page)
        options.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        ttk.Label(options, text="Match").pack(side=tk.LEFT)
        ttk.Combobox(
            options, textvariable=self.kwic_mode_var, values=["Literal", "Regex", "Normalized", "Lemma"],
            state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG))
        context_group = ttk.Frame(options)
        context_group.pack(side=tk.LEFT, padx=(0, qtheme.SP_LG))
        ttk.Label(context_group, text="Context").pack(side=tk.LEFT)
        ttk.Spinbox(context_group, from_=20, to=300, increment=10, textvariable=self.context_var, width=5).pack(
            side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_XS)
        )
        ttk.Combobox(
            context_group, textvariable=self.context_mode_var, values=["Characters", "Tokens", "Sentence"],
            state="readonly", width=10,
        ).pack(side=tk.LEFT)
        ttk.Label(options, text="Unit").pack(side=tk.LEFT)
        ttk.Combobox(
            options, textvariable=self.analysis_unit_var, values=ANALYSIS_UNIT_TYPES, state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))
        options_more = ttk.Frame(page)
        options_more.pack(fill=tk.X, pady=(0, qtheme.SP_SM))
        ttk.Checkbutton(options_more, text="Exclude references", variable=self.exclude_references_var).pack(side=tk.LEFT)
        ttk.Button(options_more, text="More settings…", command=self.show_kwic_settings).pack(side=tk.LEFT, padx=(qtheme.SP_LG, 0))

        columns = ("code", "title", "author", "page", "left", "keyword", "right")
        self.tree = qtheme.table(
            page,
            columns,
            headings={
                "code": "Code", "title": "Title", "author": "Author", "page": "Page",
                "left": "Left context", "keyword": "Keyword", "right": "Right context",
            },
            widths={
                "code": 150, "title": 240, "author": 160, "page": 60,
                "left": 360, "keyword": 120, "right": 360,
            },
            height=9,
        )
        self.tree.container.pack(fill=tk.BOTH, expand=True)
        self.tree.column("page", anchor=tk.CENTER)
        self.tree.column("left", anchor=tk.E)
        self.tree.column("keyword", anchor=tk.CENTER)
        self.configure_result_columns(show_code=False)
        self.tree.bind("<Double-1>", self.open_selected_pdf)
        self.tree.bind("<Button-2>", self.show_result_context_menu)
        self.tree.bind("<Button-3>", self.show_result_context_menu)
        self.result_menu = tk.Menu(self, tearoff=False)
        self.result_menu.add_command(label="Copy Cell", command=self.copy_context_cell)
        self.result_menu.add_command(label="Copy Title", command=lambda: self.copy_context_field("title"))
        self.result_menu.add_command(label="Copy Author", command=lambda: self.copy_context_field("author"))
        self.result_menu.add_command(label="Copy Filename", command=lambda: self.copy_context_field("filename"))
        self.result_menu.add_separator()
        self.result_menu.add_command(label="Open in PDF viewer", command=self.open_selected_in_system_pdf_viewer)

        pager = ttk.Frame(page)
        pager.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        previous_button = ttk.Button(pager, text="Previous 100", command=self.previous_results_page)
        previous_button.pack(side=tk.LEFT)
        next_button = ttk.Button(pager, text="Next 100", command=self.next_results_page)
        next_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Label(pager, textvariable=self.results_page_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        export_button = ttk.Button(pager, text="Export CSV…", command=self.export_csv)
        export_button.pack(side=tk.RIGHT)
        notes = self._note_row(page)
        self._gate("previous", previous_button, "prev", "Show the previous 100 hits.", "Previous: this is the first page.", note_parent=notes)
        self._gate("next", next_button, "next", "Show the next 100 hits.", "Next: no more hits.", note_parent=notes)
        self._gate("export", export_button, "results", "Save the hits as a CSV file.", "Export: no results to export.", note_parent=notes)
        return page

    def _build_codes_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Codes",
            "Load a codebook (word lists or KH Coder rules) to search, count or show its codes in context.",
        )
        codebook = qtheme.section(page, "Codebook", hint="The codebook file is read as plain text.")
        codebook.pack(fill=tk.X)
        row = ttk.Frame(codebook.body, style="Card.TFrame")
        row.pack(fill=tk.X)
        ttk.Button(row, text="Load codebook…", command=self.load_codes).pack(side=tk.LEFT)
        ttk.Label(row, textvariable=self.code_status_var, style="CardStatus.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))

        codes = qtheme.section(page, "Code list", hint="Choose a code, then show its hits or its frequency.")
        codes.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        row = ttk.Frame(codes.body, style="Card.TFrame")
        row.pack(fill=tk.X)
        ttk.Label(row, text="Code", style="CardMuted.TLabel").pack(side=tk.LEFT)
        self.code_combo = ttk.Combobox(row, textvariable=self.code_var, values=[], state="readonly", width=36)
        self.code_combo.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0), fill=tk.X, expand=True)
        buttons = ttk.Frame(codes.body, style="Card.TFrame")
        buttons.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        kwic_button = ttk.Button(buttons, text="Show in concordance", style="Primary.TButton", command=self.run_code_search)
        kwic_button.pack(side=tk.LEFT)
        frequency_button = ttk.Button(buttons, text="Code frequency…", command=self.show_code_frequency)
        frequency_button.pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        notes = self._note_row(codes.body, card=True)
        self._gate("code_kwic", kwic_button, "codes", "Show the hits of this code in the concordance.",
                   "Show in concordance: load a codebook and index sources first.", note_parent=notes)
        self._gate("code_frequency", frequency_button, "codes", "Count the documents and hits per code.",
                   "Code frequency: load a codebook and index sources first.", note_parent=notes)
        return page

    def _build_analysis_page(self, host):
        page = ttk.Frame(host)
        self._page_header(
            page,
            "Analysis",
            "Choose the scope, then an analysis. Collocates and the dashboard use the Term, the same as the concordance search.",
        )
        scope = ttk.Frame(page)
        scope.pack(fill=tk.X, pady=(0, qtheme.SP_MD))
        ttk.Label(scope, text="Scope").pack(side=tk.LEFT)
        ttk.Combobox(
            scope, textvariable=self.analysis_level_var, values=["Corpus", "Selected document"],
            state="readonly", width=18,
        ).pack(side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG))
        ttk.Label(scope, text="Top terms").pack(side=tk.LEFT)
        ttk.Spinbox(scope, from_=10, to=300, increment=10, textvariable=self.top_terms_var, width=5).pack(
            side=tk.LEFT, padx=(qtheme.SP_XS, qtheme.SP_LG)
        )
        ttk.Label(scope, text="Term").pack(side=tk.LEFT)
        ttk.Entry(scope, textvariable=self.term_var, width=18).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))

        cards = ttk.Frame(page)
        cards.pack(fill=tk.BOTH, expand=True)
        cards.columnconfigure(0, weight=1, uniform="analysis")
        cards.columnconfigure(1, weight=1, uniform="analysis")
        entries = (
            ("analysis_frequency", "Term frequency",
             "Counts how often each word occurs, by word type.", "Show term frequency",
             self.show_term_frequency, "pages"),
            ("analysis_qwik_network", "Co-occurrence network (QWIK)",
             "Links words that appear close together in the text.", "Open QWIK network settings",
             self.show_qwik_cooccurrence, "pages"),
            ("analysis_kh_network", "Co-occurrence network (KH Coder compatible)",
             "KH Coder-style network from a KH Coder file. Works without sources.", "Open KH Coder network",
             self.show_cooccurrence_network, "always"),
            ("analysis_collocates", "Collocates",
             "Words that appear near the search term.", "Show collocates",
             self.show_collocates, "pages_term"),
            ("analysis_keywords", "Subcorpus keywords",
             "Words that are unusually frequent in the chosen scope compared with the rest.", "Show keywords",
             self.show_subcorpus_keywords, "pages"),
            ("analysis_dashboard", "Analysis dashboard",
             "Charts for the indexed text: overview, terms, timeline and similarity.", "Open dashboard",
             self.show_analysis_dashboard, "pages"),
        )
        for index, (key, title, explanation, button_text, command, need) in enumerate(entries):
            card = qtheme.section(cards, title, hint=explanation, wraplength=380)
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=(0, qtheme.SP_MD) if index % 2 == 0 else 0,
                      pady=(0, qtheme.SP_MD))
            button = ttk.Button(card.body, text=button_text, command=command)
            button.pack(anchor="w")
            notes = self._note_row(card.body, card=True)
            self._gate(key, button, need, explanation, "Index sources first." if need != "pages_term"
                       else "Index sources and enter a search term first.", note_parent=notes)
        return page

    # ------------------------------------------------------------ state

    def _need_flags(self):
        """What each gate needs, computed from the app state. Stub-safe: missing attributes count as empty."""
        indexing = bool(getattr(self, "indexing", False))
        searching = bool(getattr(self, "searching", False))
        pages = bool(self.pages)
        term = bool(self.term_var.get().strip())
        results_page = getattr(self, "results_page", 0)
        return {
            "always": True,
            "sources": bool(self.pdf_paths) and not indexing,
            "pages": pages,
            "pages_term": pages and term,
            "codes": pages and bool(self.codes),
            "search": pages and not searching,
            "results": bool(self.results),
            "prev": results_page > 0,
            "next": bool(getattr(self, "results_has_more", False)),
        }

    def refresh_action_states(self):
        """Recompute every enabled/disabled state, reason, tooltip, menu entry and status text.

        Called after indexing, Remove all, new/open project, save, codebook load, word-list load and
        search, so no control or label can show a stale state. Safe on test stubs."""
        needs = self._need_flags()
        for entry in self.__dict__.get("_action_states", {}).values():
            enabled = needs.get(entry["need"], True)
            entry["widget"].state(["!disabled"] if enabled else ["disabled"])
            entry["tip"].set_text(entry["desc"] if enabled else entry["reason"])
            if entry["note"] is not None:
                entry["note"].configure(text="" if enabled else entry["reason"])
        for menu, label, need in self.__dict__.get("_gated_menu_items", []):
            menu.entryconfigure(label, state="normal" if needs.get(need, True) else "disabled")

        index_entry = self.__dict__.get("_action_states", {}).get("index")
        if index_entry is not None:
            index_entry["widget"].configure(style="Primary.TButton" if self.pdf_paths else "TButton")
        hint = self.__dict__.get("source_hint")
        if hint is not None:
            if self.pdf_paths:
                hint.place_forget()
            else:
                hint.place(relx=0.5, rely=0.45, anchor="center")

        self.project_name_var.set(Path(self.project_path).stem if self.project_path else "Untitled project")
        self.join_status_var.set(
            f"{len(self.join_rules)} rules from {self.join_rules_path.name}" if self.join_rules_path else "None loaded"
        )
        if self.exclude_words_path:
            words = len(wordlist_words(self.exclude_words))
            self.exclude_status_var.set(f"{words} words from {self.exclude_words_path.name}")
        else:
            self.exclude_status_var.set("None loaded")
        self.variant_status_var.set(
            f"{len(self.variant_dictionary)} entries from {self.variant_dictionary_path.name}"
            if self.variant_dictionary_path
            else "None loaded"
        )

    def start_busy(self):
        self.busy.pack(side=tk.RIGHT)
        self.busy.start(50)

    def stop_busy(self):
        self.busy.stop()
        self.busy.pack_forget()

    def _state_fingerprint(self):
        """Cheap fingerprint of what save_project writes: sources, codebook, word lists, metadata, search term, tokenizer."""
        state = {
            "sources": [str(path) for path in self.pdf_paths],
            "codes": self.codes,
            "codebook": str(self.codebook_path or ""),
            "bibtex": str(self.bibtex_path or ""),
            "metadata": self.metadata_overrides,
            "join": str(self.join_rules_path or ""),
            "join_rules": self.join_rules,
            "exclude": str(self.exclude_words_path or ""),
            "variants": str(self.variant_dictionary_path or ""),
            "txt": self.txt_parse_settings,
            "term": self.term_var.get(),
            "tokenizer": [self.tokenizer_engine_var.get(), self.tokenizer_language_var.get()],
        }
        encoded = json_dumps(state).encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()

    def _unsaved_summary(self):
        parts = [f"{len(self.pdf_paths)} sources", f"{len(self.codes)} codes"]
        if self.metadata_overrides:
            parts.append("metadata edits")
        if self.term_var.get().strip():
            parts.append(f"search term “{self.term_var.get().strip()}”")
        return ", ".join(parts)

    def confirm_discard(self, action):
        """Ask before work that is not saved is thrown away. True when nothing changed since the last save, open or new."""
        if self._state_fingerprint() == self._saved_fingerprint:
            return True
        return messagebox.askyesno(
            "Discard the current project?",
            f"{action} will discard unsaved work: {self._unsaved_summary()}.\n\n"
            "Save the project first if you want to keep it. Continue?",
            default=messagebox.NO,
            icon=messagebox.WARNING,
            parent=self,
        )

    def request_new_project(self):
        if self.confirm_discard("New project"):
            self.new_project()

    def request_open_project(self):
        if self.confirm_discard("Opening a project"):
            self.open_project()

    def request_quit(self):
        if self.confirm_discard("Quitting"):
            self.destroy()

    def request_remove_all(self):
        count = len(self.pdf_paths)
        if not count:
            return
        if messagebox.askyesno(
            "Remove all sources?",
            f"Remove the {count} sources and the index? Sources are not deleted from disk, "
            "but they must be added again.",
            default=messagebox.NO,
            icon=messagebox.WARNING,
            parent=self,
        ):
            self.clear_index()

    def new_project(self):
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation += 1
        self.pages = []
        self.results = []
        self.project_path = None
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.variant_dictionary = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.join_rules = []
        self.exclude_words = normalize_wordlist([])
        self.tokenizer_engine_var.set("fugashi")
        self.tokenizer_language_var.set("ja")
        set_tokenizer_engine("fugashi", "ja")
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.results_has_more = False
        self.current_search = None
        self.term_var.set("")
        self.kwic_mode_var.set("Literal")
        self.context_mode_var.set("Characters")
        self.analysis_unit_var.set("Page")
        self.kwic_target_var.set("raw text")
        self.kwic_match_mode_var.set("literal")
        self.kwic_sort_var.set("document order")
        self.kwic_pos_filter = list(POS_CATEGORIES)
        self.context_var.set(60)
        self.exclude_references_var.set(False)
        self.analysis_level_var.set("Corpus")
        self.top_terms_var.set(50)
        self.min_jaccard_var.set(0.05)
        self.cooc_metric_var.set("Jaccard")
        self.cooc_unit_var.set(DEFAULT_COOCCURRENCE_UNIT)
        self.cooc_window_var.set(100)
        self.min_cooc_var.set(2)
        self.min_term_count_var.set(2)
        self.max_term_count_var.set(0)
        self.min_unit_count_var.set(1)
        self.max_unit_count_var.set(0)
        self.ignore_top_terms_var.set(0)
        self.max_term_percent_var.set(80.0)
        self.top_edges_var.set(120)
        self.network_color_mode_var.set("Modularity communities")
        self.network_edge_width_var.set(False)
        self.network_edge_labels_var.set(False)
        self.network_mst_highlight_var.set(True)
        self.network_mst_only_var.set(False)
        self.network_small_nodes_var.set(False)
        self.cooc_pos_filter = list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var.set("Term frequency")
        self.code_var.set("")
        self.code_combo.configure(values=[])
        self.code_status_var.set("No codebook loaded.")
        self.bib_status_var.set("No BibTeX loaded.")
        self.results_page_var.set("No KWIC results.")
        self.refresh_source_view()
        self._clear_results()
        self.status_var.set("New project.")
        self._saved_fingerprint = self._state_fingerprint()
        self.show_page("sources")
        self.refresh_action_states()

    def open_project(self):
        project_file = filedialog.askopenfilename(
            title="Open KWIC project",
        )
        if not project_file:
            return

        try:
            data = load_project_db(project_file)
        except Exception as exc:
            messagebox.showerror("Open project failed", str(exc))
            return

        self.project_generation += 1
        missing = []
        paths = []
        for raw_path in data.get("pdf_paths", []):
            path = Path(raw_path)
            if path.is_file():
                paths.append(path)
            else:
                missing.append(str(path))

        self.pdf_paths = []
        self.missing_paths = [Path(raw_path) for raw_path in missing]
        self.pages = data.get("pages", [])
        self.results = []
        self.project_path = Path(project_file)
        self.term_var.set(data.get("search_term", ""))
        self.context_var.set(int(data.get("context_chars", 60)))
        self.kwic_mode_var.set(data.get("kwic_mode", "Literal"))
        self.context_mode_var.set(data.get("context_mode", "Characters"))
        self.analysis_unit_var.set(data.get("analysis_unit", "Page"))
        self.kwic_target_var.set(data.get("kwic_target", "raw text"))
        self.kwic_match_mode_var.set(data.get("kwic_match_mode", "literal"))
        self.kwic_sort_var.set(data.get("kwic_sort", "document order"))
        self.kwic_pos_filter = [pos for pos in data.get("kwic_pos_filter", POS_CATEGORIES) if pos in POS_CATEGORIES] or list(POS_CATEGORIES)
        self.tokenizer_engine_var.set(normalize_tokenizer_engine(data.get("tokenizer_engine", "fugashi")))
        stored_engine = self.tokenizer_engine_var.get()
        self.tokenizer_language_var.set(data.get("tokenizer_language", "ja" if stored_engine == "fugashi" else "en"))
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        self.exclude_references_var.set(bool(data.get("exclude_references", False)))
        self.analysis_level_var.set(data.get("analysis_level", "Corpus"))
        self.top_terms_var.set(int(data.get("top_terms", 50)))
        self.min_jaccard_var.set(float(data.get("min_jaccard", 0.05)))
        self.cooc_metric_var.set(data.get("cooc_metric", "Jaccard"))
        self.cooc_unit_var.set(data.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT))
        self.cooc_window_var.set(int(data.get("cooc_window", 100)))
        self.min_cooc_var.set(int(data.get("min_cooc", 2)))
        self.min_term_count_var.set(int(data.get("min_term_count", 2)))
        self.max_term_count_var.set(int(data.get("max_term_count", 0)))
        self.min_unit_count_var.set(int(data.get("min_unit_count", 1)))
        self.max_unit_count_var.set(int(data.get("max_unit_count", 0)))
        self.ignore_top_terms_var.set(int(data.get("ignore_top_terms", 0)))
        self.max_term_percent_var.set(float(data.get("max_term_percent", 80.0)))
        self.top_edges_var.set(int(data.get("top_edges", 120)))
        self.network_color_mode_var.set(data.get("network_color_mode", "Modularity communities"))
        self.network_edge_width_var.set(bool(data.get("network_edge_width", False)))
        self.network_edge_labels_var.set(bool(data.get("network_edge_labels", False)))
        self.network_mst_highlight_var.set(bool(data.get("network_mst_highlight", True)))
        self.network_mst_only_var.set(bool(data.get("network_mst_only", False)))
        self.network_small_nodes_var.set(bool(data.get("network_small_nodes", False)))
        self.cooc_pos_filter = [
            pos for pos in data.get("cooc_pos_filter", DEFAULT_COOCCURRENCE_POS) if pos in POS_CATEGORIES
        ] or list(DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = [
            pos for pos in data.get("termfreq_pos_filter", DEFAULT_TERM_FREQUENCY_POS) if pos in POS_CATEGORIES
        ] or list(DEFAULT_TERM_FREQUENCY_POS)
        self.frequency_mode_var.set(data.get("frequency_mode", "Term frequency"))
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = qcoding.LIST_FORMAT
        self.bibtex_path = None
        self.bib_entries = data.get("bib_entries", [])
        self.bib_matches = {}
        self.metadata_overrides = data.get("metadata", {})
        self.variant_dictionary_path = Path(data["variant_dictionary_path"]) if data.get("variant_dictionary_path") else None
        self.variant_dictionary = data.get("variant_dictionary", {})
        self.txt_parse_settings = data.get("txt_parse_settings", {})
        self.join_rules_path = Path(data["join_rules_path"]) if data.get("join_rules_path") else None
        self.exclude_words_path = Path(data["exclude_words_path"]) if data.get("exclude_words_path") else None
        self.join_rules = normalize_join_rules(data.get("join_rules", []))
        self.exclude_words = normalize_wordlist(data.get("exclude_words", []))
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.code_var.set("")
        self.code_combo.configure(values=[])
        self.code_status_var.set("No codebook loaded.")
        self.bib_status_var.set(
            f"{len(self.bib_entries)} BibTeX entries loaded from project DB"
            if self.bib_entries
            else "No BibTeX loaded."
        )

        saved_codes = data.get("codes", {})
        self.codebook_format = data.get("codebook_format") or qcoding.LIST_FORMAT
        if saved_codes:
            self.codes = saved_codes
            code_names = list(saved_codes)
            self.code_combo.configure(values=code_names)
            self.code_status_var.set(f"{len(saved_codes)} codes loaded from project DB")
            if self.codebook_format != qcoding.RULES_FORMAT and has_saved_rule_notation(saved_codes):
                self.code_status_var.set("Reload the codebook to use KH Coder rules")

        codebook_path = data.get("codebook_path")
        if not saved_codes and codebook_path and Path(codebook_path).is_file():
            self.load_codes_from_path(Path(codebook_path))

        saved_code = data.get("selected_code", "")
        if saved_code in self.codes:
            self.code_var.set(saved_code)
        elif self.codes and not self.code_var.get():
            self.code_var.set(next(iter(self.codes)))

        bibtex_path = data.get("bibtex_path")
        if not self.bib_entries and bibtex_path and Path(bibtex_path).exists():
            self.load_bibtex_from_path(Path(bibtex_path), show_errors=False)

        self.apply_metadata_overrides()
        self.refresh_source_view()
        self._clear_results()
        self._add_paths(paths)

        status = f"Opened project: {self.project_path.name}. Sources selected: {len(self.pdf_paths)}. Index to search."
        if missing:
            status += f" Missing sources: {len(missing)}"
            messagebox.showwarning("Missing sources", "\n".join(missing[:30]))
        self.status_var.set(status)
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def save_project(self):
        previous_project_path = self.project_path
        if self.project_path is None:
            project_file = filedialog.asksaveasfilename(
                title="Save KWIC project",
            )
            if not project_file:
                return
            self.project_path = Path(project_file)
            if self.project_path.suffix == "":
                self.project_path = self.project_path.with_suffix(".kwicdb")

        pdf_paths = list(dict.fromkeys([str(path.resolve()) for path in self.pdf_paths] + [str(path) for path in self.missing_paths]))
        data = {
            "version": 1,
            "pdf_paths": pdf_paths,
            "tokenizer_engine": self.tokenizer_engine_var.get(),
            "tokenizer_language": self.tokenizer_language_var.get(),
            "search_term": self.term_var.get(),
            "context_chars": int(self.context_var.get()),
            "kwic_mode": self.kwic_mode_var.get(),
            "context_mode": self.context_mode_var.get(),
            "analysis_unit": self.analysis_unit_var.get(),
            "kwic_target": self.kwic_target_var.get(),
            "kwic_match_mode": self.kwic_match_mode_var.get(),
            "kwic_sort": self.kwic_sort_var.get(),
            "kwic_pos_filter": self.kwic_pos_filter,
            "exclude_references": bool(self.exclude_references_var.get()),
            "analysis_level": self.analysis_level_var.get(),
            "top_terms": int(self.top_terms_var.get()),
            "min_jaccard": float(self.min_jaccard_var.get()),
            "cooc_metric": self.cooc_metric_var.get(),
            "cooc_unit": self.cooc_unit_var.get(),
            "cooc_window": int(self.cooc_window_var.get()),
            "min_cooc": int(self.min_cooc_var.get()),
            "min_term_count": int(self.min_term_count_var.get()),
            "max_term_count": int(self.max_term_count_var.get()),
            "min_unit_count": int(self.min_unit_count_var.get()),
            "max_unit_count": int(self.max_unit_count_var.get()),
            "ignore_top_terms": int(self.ignore_top_terms_var.get()),
            "max_term_percent": float(self.max_term_percent_var.get()),
            "top_edges": int(self.top_edges_var.get()),
            "network_color_mode": self.network_color_mode_var.get(),
            "network_edge_width": bool(self.network_edge_width_var.get()),
            "network_edge_labels": bool(self.network_edge_labels_var.get()),
            "network_mst_highlight": bool(self.network_mst_highlight_var.get()),
            "network_mst_only": bool(self.network_mst_only_var.get()),
            "network_small_nodes": bool(self.network_small_nodes_var.get()),
            "cooc_pos_filter": self.cooc_pos_filter,
            "termfreq_pos_filter": self.termfreq_pos_filter,
            "frequency_mode": self.frequency_mode_var.get(),
            "codebook_path": str(self.codebook_path.resolve()) if self.codebook_path else "",
            "bibtex_path": str(self.bibtex_path.resolve()) if self.bibtex_path else "",
            "selected_code": self.code_var.get(),
            "codebook_format": self.codebook_format,
            "codes": self.codes,
            "bib_entries": self.bib_entries,
            "metadata": self.metadata_overrides,
            "variant_dictionary_path": str(self.variant_dictionary_path.resolve()) if self.variant_dictionary_path else "",
            "variant_dictionary": self.variant_dictionary,
            "txt_parse_settings": self.txt_parse_settings,
            "pages": self.pages,
            "join_rules_path": str(self.join_rules_path.resolve()) if self.join_rules_path else "",
            "exclude_words_path": str(self.exclude_words_path.resolve()) if self.exclude_words_path else "",
            "join_rules": self.join_rules,
            "exclude_words": self.exclude_words,
        }

        try:
            save_project_db(self.project_path, data)
        except Exception as exc:
            self.project_path = previous_project_path
            messagebox.showerror("Save project failed", str(exc))
            return

        self.status_var.set(f"Saved project: {self.project_path}")
        self._saved_fingerprint = self._state_fingerprint()
        self.refresh_action_states()

    def add_pdfs(self):
        files = filedialog.askopenfilenames(
            title="Select PDF files",
        )
        self._add_paths(Path(file) for file in files)

    def add_txt_corpus(self):
        files = filedialog.askopenfilenames(
            title="Select XML-like TXT corpus files",
        )
        paths = [Path(file) for file in files]
        if paths:
            TXTImportSettingsWindow(self, paths)

    def add_folder(self):
        folder = filedialog.askdirectory(title="Select folder containing PDFs or TXT corpora")
        if folder:
            paths = []
            seen = set()
            for path in Path(folder).rglob("*"):
                if not path.is_file() or path.suffix.casefold() not in {".pdf", ".txt"}:
                    continue
                resolved = str(path.resolve()).casefold()
                if resolved not in seen:
                    seen.add(resolved)
                    paths.append(path)
            self._add_paths(sorted(paths, key=lambda path: str(path).casefold()))

    def add_txt_paths_with_settings(self, paths, settings):
        normalized = normalize_txt_parse_settings(settings)
        for path in paths:
            self.txt_parse_settings[str(Path(path).resolve())] = normalized
        self._add_paths(paths)

    def _add_paths(self, paths):
        existing = {str(path.resolve()).casefold() for path in self.pdf_paths}
        added = 0

        for path in paths:
            path = Path(path)
            if path.suffix.casefold() not in {".pdf", ".txt"} or not path.is_file():
                continue
            resolved = path.resolve()
            resolved_key = str(resolved).casefold()
            if resolved_key in existing:
                continue
            self.pdf_paths.append(path)
            self.missing_paths = [missing for missing in self.missing_paths if str(missing.resolve()).casefold() != resolved_key]
            existing.add(resolved_key)
            added += 1

        self.refresh_source_view()
        self.status_var.set(f"Sources selected: {len(self.pdf_paths)} ({added} added)")
        self.refresh_action_states()

    def refresh_source_view(self):
        if not hasattr(self, "source_tree"):
            return
        selected_path = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        for item in self.source_tree.get_children():
            self.source_tree.delete(item)
        self.source_item_paths = {}
        self.source_item_documents = {}
        for index, row in enumerate(self.document_metadata_rows()):
            item_id = str(index)
            self.source_item_paths[item_id] = row["path"]
            self.source_item_documents[item_id] = row["document_id"]
            self.source_tree.insert(
                "",
                tk.END,
                iid=item_id,
                values=(
                    row["filename"],
                    row["date"],
                    row["title"],
                    row["author"],
                    row["source_type"],
                    row["pages"],
                    row["body_preview"],
                    row["path"],
                ),
            )
            if selected_document_id and row["document_id"] == selected_document_id:
                self.source_tree.selection_set(item_id)
                self.source_tree.focus(item_id)
            elif not selected_document_id and selected_path is not None and row["path"] == str(selected_path.resolve()):
                self.source_tree.selection_set(item_id)
                self.source_tree.focus(item_id)

    def configure_result_columns(self, show_code=False):
        display_columns = ("title", "author", "page", "left", "keyword", "right")
        if show_code:
            display_columns = ("code",) + display_columns
        self.tree.configure(displaycolumns=display_columns)

    def set_tokenizer_from_ui(self):
        set_tokenizer_engine(self.tokenizer_engine_var.get(), self.tokenizer_language_var.get())
        for page in self.pages:
            page.tokens = None
            page.token_pos = None
            if hasattr(page, "_token_records"):
                delattr(page, "_token_records")
        language = self.tokenizer_language_var.get() if self.tokenizer_engine_var.get() == "stanford" else "Japanese"
        self.status_var.set(f"Tokenizer set to {self.tokenizer_engine_var.get()} ({language}).")

    def open_stanford_model_manager(self):
        StanfordModelManagerWindow(self)

    def stanford_models_changed(self):
        """Drop cached Java taggers and token records after model changes."""
        for tagger in STANFORD_TAGGERS.values():
            if tagger is not False:
                tagger.close()
        STANFORD_TAGGERS.clear()
        if self.tokenizer_engine_var.get() == "stanford":
            self.set_tokenizer_from_ui()

    def run_preprocessing(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before pre-processing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        self.start_busy()
        self.status_var.set("Pre-processing text units...")
        threading.Thread(target=self._preprocess_worker, args=(list(self.pages), self.project_generation), daemon=True).start()

    def _preprocess_worker(self, pages, generation):
        started = time.perf_counter()
        LOGGER.info("Starting pre-processing text_units=%d", len(pages))
        try:
            total_tokens = 0
            for index, page in enumerate(pages, start=1):
                records = tokenize_text_records(page.text)
                page._token_records = records
                page.token_pos = [(record["normalized"], record["pos_kh"]) for record in records]
                page.tokens = [record["normalized"] for record in records]
                total_tokens += len(records)
                if index % 25 == 0:
                    self.events.put(("status", f"Pre-processed {index}/{len(pages)} text units..."))
            LOGGER.info(
                "Finished pre-processing text_units=%d tokens=%d elapsed=%.3fs",
                len(pages),
                total_tokens,
                time.perf_counter() - started,
            )
            self.events.put(("preprocessed", total_tokens, None, generation))
        except Exception as exc:
            LOGGER.exception("Pre-processing failed after %.3fs", time.perf_counter() - started)
            self.events.put(("preprocessed", 0, exc, generation))

    def clear_index(self):
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation += 1
        self.pages = []
        self.results = []
        self.results_page = 0
        self.results_has_more = False
        self.current_search = None
        self.refresh_source_view()
        self._clear_results()
        self.status_var.set("Cleared.")
        self.refresh_action_states()

    def index_pdfs(self):
        if self.indexing:
            messagebox.showinfo("Indexing", "Indexing is already running.")
            return
        if not self.pdf_paths:
            messagebox.showwarning("No sources", "Add PDF files, TXT corpus files, or a folder first.")
            return

        self.indexing = True
        self.start_busy()
        self.status_var.set("Indexing sources...")
        thread = threading.Thread(
            target=self._index_worker,
            args=(list(self.pdf_paths), dict(self.txt_parse_settings), self.project_generation),
            daemon=True,
        )
        thread.start()

    def _index_worker(self, pdf_paths, txt_parse_settings, generation):
        started = time.perf_counter()
        pages = []
        errors = []

        worker_count = min(4, len(pdf_paths))
        futures = {}
        encoding_notes = []
        LOGGER.info("Starting indexing sources=%d process_workers=%d", len(pdf_paths), worker_count)

        try:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                for path in pdf_paths:
                    LOGGER.debug("Submitting source for indexing path=%s", path)
                    if path.suffix.casefold() == ".txt":
                        settings = txt_parse_settings.get(str(path.resolve()), DEFAULT_TXT_PARSE_SETTINGS)
                        future = executor.submit(extract_text_corpus_pages_job, str(path), settings)
                    else:
                        future = executor.submit(extract_pdf_pages_job, str(path))
                    futures[future] = path

                for index, future in enumerate(as_completed(futures), start=1):
                    path = futures[future]
                    self.events.put(("status", f"Indexed {index}/{len(pdf_paths)}: {path.name}"))
                    try:
                        pdf_pages = future.result()
                        if not pdf_pages and path.suffix.casefold() == ".pdf":
                            errors.append(f"{path.name}: no extractable text found; PDF may be image-only or scanned.")
                        elif not pdf_pages:
                            errors.append(f"{path.name}: no XML-like H1-H5 documents found.")
                        pages.extend(pdf_pages)
                        if path.suffix.casefold() == ".txt":
                            label = decode_text_file(path)[1]
                            if label != "UTF-8":
                                encoding_notes.append(f"{path.name} ({label})")
                    except Exception as exc:
                        LOGGER.exception("Indexing failed path=%s", path)
                        errors.append(f"{path.name}: {exc}")
        except BrokenProcessPool as exc:
            LOGGER.exception("Indexing process pool failed")
            errors.append(f"PDF parsing process failed: {exc}")

        LOGGER.info(
            "Finished indexing sources=%d text_units=%d errors=%d elapsed=%.3fs",
            len(pdf_paths),
            len(pages),
            len(errors),
            time.perf_counter() - started,
        )
        self.events.put(("indexed", pages, errors, generation, encoding_notes))

    def run_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching.")
            return

        term = self.term_var.get().strip()
        if not term:
            messagebox.showwarning("No search term", "Enter a search term.")
            return

        self.show_page("concordance")
        self.results_page = 0
        self.current_search = {"mode": "kwic", "term": term}
        self.start_search_thread("kwic", term=term)

    def start_search_thread(self, mode, **kwargs):
        if self.searching:
            messagebox.showinfo("Searching", "A search is already running.")
            return
        self.searching = True
        self.start_busy()
        self.status_var.set("Searching...")
        kwargs = self.search_kwargs(kwargs)
        thread = threading.Thread(target=self._search_worker, args=(mode, kwargs), daemon=True)
        thread.start()

    def search_kwargs(self, kwargs, offset=None, limit=None):
        kwargs["context_chars"] = max(1, int(self.context_var.get()))
        kwargs["exclude_references"] = self.exclude_references_var.get()
        kwargs["offset"] = self.results_page * self.results_page_size if offset is None else offset
        kwargs["limit"] = self.results_page_size if limit is None else limit
        kwargs["kwic_mode"] = self.kwic_mode_var.get()
        kwargs["context_mode"] = self.context_mode_var.get()
        kwargs["analysis_unit"] = self.analysis_unit_var.get()
        kwargs["kwic_target"] = self.kwic_target_var.get()
        kwargs["kwic_match_mode"] = self.kwic_match_mode_var.get()
        kwargs["kwic_sort"] = self.kwic_sort_var.get()
        kwargs["kwic_pos_filter"] = self.kwic_pos_filter
        kwargs["variant_dictionary"] = self.variant_dictionary
        kwargs["join_rules"] = list(self.join_rules)
        kwargs["codes"] = {name: list(terms) for name, terms in self.codes.items()}
        kwargs["codebook_format"] = self.codebook_format
        kwargs["exclude_words"] = copy.deepcopy(self.exclude_words)
        kwargs["japanese"] = _rules_japanese()
        return kwargs

    def _search_worker(self, mode, kwargs):
        started = time.perf_counter()
        LOGGER.info("Starting search mode=%s offset=%s limit=%s", mode, kwargs.get("offset"), kwargs.get("limit"))
        try:
            rows, has_more, label = self.perform_search(mode, kwargs)
            LOGGER.info(
                "Finished search mode=%s rows=%d has_more=%s elapsed=%.3fs",
                mode,
                len(rows),
                has_more,
                time.perf_counter() - started,
            )
            self.events.put(("search_done", rows, label, mode, kwargs["offset"], kwargs["limit"], has_more, None))
        except Exception as exc:
            LOGGER.exception("Search failed mode=%s after %.3fs", mode, time.perf_counter() - started)
            self.events.put(("search_done", [], "", mode, kwargs.get("offset", 0), kwargs.get("limit", 0), False, exc))

    def perform_search(self, mode, kwargs):
        context_chars = kwargs["context_chars"]
        search_pages = units_for_analysis(self.pages, kwargs.get("analysis_unit", "Page"))
        if kwargs.get("context_mode") == "Paragraph":
            search_pages = units_for_analysis(search_pages, "Paragraph")
        elif kwargs.get("context_mode") == "Selected unit":
            context_chars = 100000
        if mode == "kwic":
            token_target = {
                "surface": "surface",
                "lemma": "lemma",
                "normalized": "normalized",
                "POS": "pos",
                "conjugation type": "conj_type",
                "conjugation form": "conj_form",
            }.get(kwargs["kwic_target"], "normalized")
            token_mode = {
                "literal": "Partial match",
                "regex": "Regex",
                "complete match": "Complete match",
                "partial match": "Partial match",
                "forward match": "Forward match",
                "backward match": "Backward match",
            }.get(kwargs["kwic_match_mode"], "Complete match")
            if kwargs["kwic_target"] != "raw text" or kwargs["context_mode"] == "Tokens" or kwargs["kwic_mode"] == "Lemma":
                rows, has_more = token_kwic(
                    search_pages,
                    kwargs["term"],
                    context_tokens=context_chars,
                    offset=kwargs["offset"],
                    limit=kwargs["limit"],
                    variant_dictionary=kwargs["variant_dictionary"],
                    target=token_target,
                    mode=token_mode if kwargs["kwic_match_mode"] != "literal" else "Complete match",
                    pos_filter=kwargs["kwic_pos_filter"],
                    sort_key=kwargs["kwic_sort"],
                    exclude_references=kwargs["exclude_references"],
                )
            elif kwargs["context_mode"] == "Sentence":
                rows, has_more = sorted_page_search(
                    kwargs,
                    lambda offset, limit: sentence_kwic(
                        search_pages,
                        kwargs["term"],
                        regex=kwargs["kwic_mode"] == "Regex",
                        normalized=kwargs["kwic_mode"] == "Normalized",
                        offset=offset,
                        limit=limit,
                        variant_dictionary=kwargs["variant_dictionary"],
                        exclude_references=kwargs["exclude_references"],
                    ),
                )
            else:
                rows, has_more = sorted_page_search(
                    kwargs,
                    lambda offset, limit: search_kwic(
                        search_pages,
                        kwargs["term"],
                        context_chars,
                        kwargs["exclude_references"],
                        offset=offset,
                        limit=limit,
                        regex=kwargs["kwic_mode"] == "Regex",
                        normalized=kwargs["kwic_mode"] == "Normalized",
                        variant_dictionary=kwargs["variant_dictionary"],
                        match_mode=kwargs["kwic_match_mode"],
                    ),
                )
            return rows, has_more, repr(kwargs["term"])
        code_name = kwargs["code_name"]
        # Snapshot taken on the main thread by search_kwargs; direct callers fall back to the current state.
        codes = kwargs.get("codes", self.codes)
        codebook_format = kwargs.get("codebook_format", self.codebook_format)
        if codebook_format == qcoding.RULES_FORMAT:
            rule_units = units_for_analysis(self.pages, kwargs.get("analysis_unit", "Page"))
            compiled = qcoding.compile_codebook(codes, japanese=kwargs.get("japanese", False))
            rows, has_more = sorted_page_search(
                kwargs,
                lambda offset, limit: search_rule_kwic(
                    rule_units,
                    compiled,
                    code_name,
                    context_chars,
                    kwargs["exclude_references"],
                    kwargs.get("join_rules", []),
                    offset=offset,
                    limit=limit,
                    paragraph_context=kwargs.get("context_mode") == "Paragraph",
                    exclude_words=kwargs.get("exclude_words"),
                ),
            )
            label = f"code {code_name!r}"
            note_units = coding_units(
                rule_units,
                kwargs["exclude_references"],
                kwargs.get("join_rules", []),
                exclude_words=kwargs.get("exclude_words"),
            )
            note = qcoding.unusable_word_message(
                qcoding.unusable_rule_words(compiled, note_units, code_names=[code_name])
            )
            return rows, has_more, f"{label}. {note}" if note else label
        rows, has_more = sorted_page_search(
            kwargs,
            lambda offset, limit: search_code_kwic(
                search_pages,
                code_name,
                codes[code_name],
                context_chars,
                kwargs["exclude_references"],
                offset=offset,
                limit=limit,
            ),
        )
        return rows, has_more, f"code {code_name!r}"

    def load_codes(self):
        codebook_file = filedialog.askopenfilename(
            title="Load codebook",
        )
        if not codebook_file:
            return
        self.load_codes_from_path(Path(codebook_file))

    def load_codes_from_path(self, path):
        try:
            text, encoding = decode_text_file(path)
            if encoding == "GB18030" and not str(TOKENIZER_LANGUAGE).casefold().startswith("zh"):
                # Short Japanese text without kana is not recognised as Shift-JIS by decode_text_file.
                shift_jis = _strict_shift_jis_text(path)
                if shift_jis is not None:
                    text, encoding = shift_jis, "Shift-JIS"
            codebook = qcoding.parse_codebook_file(text)
            if codebook.format == qcoding.RULES_FORMAT:
                qcoding.compile_codebook(codebook.codes)
        except Exception as exc:
            messagebox.showerror("Load codes failed", str(exc))
            return

        self.codebook_path = path
        self.codes = codebook.codes
        self.codebook_format = codebook.format
        code_names = list(self.codes)
        self.code_combo.configure(values=code_names)
        if code_names and self.code_var.get() not in self.codes:
            self.code_var.set(code_names[0])
        kind = "KH Coder rules" if codebook.format == qcoding.RULES_FORMAT else "word lists"
        if encoding != "UTF-8":
            kind = f"{kind}, {encoding}"
        self.code_status_var.set(f"{len(self.codes)} codes loaded from {path.name} ({kind})")
        self.refresh_action_states()

    def show_vocabulary_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching vocabulary.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        VocabularySearchWindow(self)

    def show_kwic_settings(self):
        KWICSettingsWindow(self)

    def add_vocabulary_word_to_codebook(self, word):
        code_name = self.code_var.get() or "Vocabulary"
        if self.codebook_format == qcoding.RULES_FORMAT:
            term = qcoding.quote_rule_word(word)
            conditions = self.codes.get(code_name) or []
            base = conditions[0] if conditions else ""
            if base.strip() and qcoding.condition_has_alternative(base, word):
                self.status_var.set(f"{word} is already an alternative of code {code_name}.")
                return
            self.codes[code_name] = [f"{base} | {term}" if base.strip() else term]
        else:
            self.codes.setdefault(code_name, [])
            if word not in self.codes[code_name]:
                self.codes[code_name].append(word)
        code_names = list(self.codes)
        self.code_combo.configure(values=code_names)
        self.code_var.set(code_name)
        self.code_status_var.set(f"{len(self.codes)} codes available.")
        self.status_var.set(f"Added {word} to code {code_name}.")

    def add_vocabulary_word_to_exclude_list(self, word):
        words = wordlist_words(self.exclude_words)
        if word not in words:
            words.append(word)
        self.exclude_words = {"words": words, "regexes": normalize_wordlist(self.exclude_words)["regexes"]}
        self.status_var.set(f"Added {word} to exclude list.")

    def add_vocabulary_join_candidate(self, word):
        parts = tuple(part for part in re.split(r"\s+", word.strip()) if part)
        if len(parts) >= 2 and all(parts != existing for existing, _joined in self.join_rules):
            self.join_rules.append((parts, "".join(parts)))
            self.status_var.set(f"Added join candidate for {word}.")
        else:
            self.status_var.set(f"No join rule added for {word}.")

    def load_bibtex(self):
        bibtex_path = filedialog.askopenfilename(title="Load BibTeX file")
        if not bibtex_path:
            folder = filedialog.askdirectory(title="Or select a BibTeX folder")
            bibtex_path = folder
        if not bibtex_path:
            return
        self.start_busy()
        self.status_var.set("Loading BibTeX...")
        thread = threading.Thread(
            target=self._bibtex_worker,
            args=(Path(bibtex_path), list(self.pages), self.project_generation),
            daemon=True,
        )
        thread.start()

    def _bibtex_worker(self, path, pages, generation):
        try:
            entries = read_bibtex_path(path)
            matches = match_bib_titles_to_pages(pages, entries) if pages else {}
            self.events.put(("bibtex_done", path, entries, matches, None, generation))
        except Exception as exc:
            self.events.put(("bibtex_done", path, [], {}, exc, generation))

    def load_bibtex_from_path(self, path, show_errors=True):
        try:
            entries = read_bibtex_path(path)
        except Exception as exc:
            if show_errors:
                messagebox.showerror("Load BibTeX failed", str(exc))
            return
        self.bibtex_path = path
        self.bib_entries = entries
        self.apply_bib_matches()
        self.bib_status_var.set(f"{len(entries)} BibTeX entries loaded from {path.name}")

    def load_join_words(self):
        path = filedialog.askopenfilename(title="Load token join wordlist")
        if not path:
            return
        try:
            self.join_rules = parse_join_rules(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load join words failed", str(exc))
            return
        self.join_rules_path = Path(path)
        for page in self.pages:
            page.tokens = None
            page.token_pos = None
        self.status_var.set(f"Loaded {len(self.join_rules)} token join rules.")
        self.refresh_action_states()

    def load_exclude_words(self):
        path = filedialog.askopenfilename(title="Load co-occurrence exclude wordlist")
        if not path:
            return
        try:
            self.exclude_words = parse_wordlist(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load exclude words failed", str(exc))
            return
        self.exclude_words_path = Path(path)
        words = len(wordlist_words(self.exclude_words))
        regexes = len(normalize_wordlist(self.exclude_words)["regexes"])
        self.status_var.set(f"Loaded {words} excluded words and {regexes} excluded regexes.")
        self.refresh_action_states()

    def load_variants(self):
        path = filedialog.askopenfilename(title="Load variant dictionary")
        if not path:
            return
        try:
            self.variant_dictionary = parse_variant_dictionary(Path(path).read_text(encoding="utf-8-sig"))
        except Exception as exc:
            messagebox.showerror("Load variants failed", str(exc))
            return
        self.variant_dictionary_path = Path(path)
        self.status_var.set(f"Loaded {len(self.variant_dictionary)} variant lookup entries.")
        self.refresh_action_states()

    def show_compound_candidates(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before finding compounds.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        CompoundCandidateWindow(self)

    def add_join_rules(self, candidates):
        existing = {parts for parts, _joined in self.join_rules}
        added = 0
        for candidate in candidates:
            if candidate.parts in existing:
                continue
            self.join_rules.append((candidate.parts, candidate.joined))
            existing.add(candidate.parts)
            added += 1
        if added:
            for page in self.pages:
                page.tokens = None
                page.token_pos = None
                if hasattr(page, "_token_records"):
                    delattr(page, "_token_records")
        self.status_var.set(f"Added {added} compound join rules.")
        return added

    def apply_bib_matches(self):
        if not self.pages or not self.bib_entries:
            self.bib_matches = {}
            return
        self.bib_matches = match_bib_titles_to_pages(self.pages, self.bib_entries)
        self._assign_bib_matches()
        if self.bib_entries:
            self.bib_status_var.set(f"{len(self.bib_matches)} PDFs matched to BibTeX titles")
        self.refresh_source_view()

    def _assign_bib_matches(self):
        for page in self.pages:
            if page.source_type == "txt":
                continue
            entry = self.bib_matches.get(str(page.path.resolve()))
            page.title = entry.title if entry else ""
            page.author = entry.author if entry else ""
            page.pdf = entry.title if entry else page.path.name

    def set_document_metadata(self, pdf_path, title, author):
        raw_key = str(pdf_path)
        resolved = str(Path(raw_key).resolve()) if Path(raw_key).exists() else raw_key
        title = normalize_text(title)
        author = normalize_text(author)
        self.metadata_overrides[resolved] = {"title": title, "author": author}
        updated = 0
        display_name = raw_key
        for page in self.pages:
            if str(page.path.resolve()) != resolved and getattr(page, "document_id", "") != resolved:
                continue
            display_name = page.path.name
            page.title = title
            page.author = author
            page.pdf = title or page.path.name
            updated += 1
        if updated:
            self._render_results()
            self.refresh_source_view()
            self.status_var.set(f"Updated metadata for {display_name}.")
        else:
            self.refresh_source_view()
            self.status_var.set(f"Saved metadata for {raw_key}; it will apply after indexing.")
        return updated

    def _metadata_override_for(self, document_id, path):
        for key in (document_id, legacy_document_id(document_id), str(Path(path).resolve())):
            metadata = self.metadata_overrides.get(key)
            if metadata:
                return metadata
        return {}

    def apply_metadata_overrides(self):
        for page in self.pages:
            metadata = self._metadata_override_for(getattr(page, "document_id", ""), page.path)
            if not metadata:
                continue
            page.title = metadata.get("title", "")
            page.author = metadata.get("author", "")
            page.pdf = page.title or page.path.name
        self.refresh_source_view()

    def document_metadata_rows(self):
        pages_by_document = defaultdict(list)
        for page in self.pages:
            pages_by_document[getattr(page, "document_id", str(page.path.resolve()))].append(page)
        rows = []
        seen_documents = set()
        seen_source_paths = set()
        for document_id, doc_pages in pages_by_document.items():
            first_page = sorted(doc_pages, key=lambda item: (str(item.path), item.page or 0, getattr(item, "unit_index", 0)))[0]
            key = document_id
            seen_documents.add(key)
            seen_source_paths.add(str(first_page.path.resolve()))
            metadata = self._metadata_override_for(document_id, first_page.path)
            body = normalize_text(" ".join(page.text for page in sorted(doc_pages, key=lambda item: getattr(item, "unit_index", item.page or 0))))
            rows.append(
                {
                    "path": str(first_page.path.resolve()),
                    "metadata_key": key,
                    "document_id": document_id,
                    "filename": first_page.path.name,
                    "date": getattr(first_page, "document_date", "") or first_page.h1,
                    "title": metadata.get("title", first_page.title),
                    "author": metadata.get("author", first_page.author),
                    "source_type": first_page.source_type,
                    "pages": len(doc_pages),
                    "body_preview": body[:240],
                }
            )
        for path in self.pdf_paths:
            key = str(path.resolve())
            if key in seen_source_paths:
                continue
            doc_pages = []
            first_page = doc_pages[0] if doc_pages else None
            metadata = self._metadata_override_for(key, path)
            source_type = first_page.source_type if first_page else path.suffix.casefold().lstrip(".")
            rows.append(
                {
                    "path": key,
                    "metadata_key": key,
                    "document_id": key,
                    "filename": path.name,
                    "date": "",
                    "title": metadata.get("title", first_page.title if first_page else ""),
                    "author": metadata.get("author", first_page.author if first_page else ""),
                    "source_type": source_type,
                    "pages": len(doc_pages),
                    "body_preview": "",
                }
            )
        return sorted(rows, key=lambda row: (row["filename"], row["date"], row["title"]))

    def open_metadata_manager(self):
        if not self.pdf_paths:
            messagebox.showwarning("No sources", "Add PDF or TXT sources first.")
            return
        MetadataWindow(self)

    def show_crossref(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before reading references.")
            return
        totals, per_document, examples = extract_citation_name_frequencies(self.pages)
        CrossrefWindow(self, totals, per_document, examples)
        self.status_var.set(f"Crossref extracted {len(totals)} cited names.")

    def run_code_search(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before searching.")
            return
        if not self.codes:
            messagebox.showwarning("No codes", "Load a codebook first.")
            return
        self.show_page("concordance")

        code_name = self.code_var.get()
        if code_name not in self.codes:
            messagebox.showwarning("No code selected", "Select a code.")
            return

        if self.codebook_format == qcoding.RULES_FORMAT:
            try:
                require_tokenizer(self)
            except RuntimeError:
                return
        self.results_page = 0
        self.current_search = {"mode": "code", "code_name": code_name}
        self.start_search_thread("code", code_name=code_name)

    def _render_results(self):
        self._clear_results()
        self.configure_result_columns(show_code=any(row.get("code") for row in self.results))
        start = self.results_page * self.results_page_size
        end = start + len(self.results)
        for index, row in enumerate(self.results):
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(
                    row.get("code", ""),
                    row.get("title", row.get("pdf", "")),
                    row.get("author", ""),
                    row["page"],
                    row["left"],
                    row["keyword"],
                    row["right"],
                ),
            )
            self.tree_result_indexes[item_id] = index
        if self.results:
            more = "+" if self.results_has_more else ""
            self.results_page_var.set(f"Showing {start + 1}-{end}{more} KWIC rows")
        else:
            self.results_page_var.set("No KWIC results.")

    def previous_results_page(self):
        if self.results_page <= 0 or not self.current_search:
            return
        self.results_page -= 1
        self.start_search_thread(**self.current_search)

    def next_results_page(self):
        if not self.results_has_more or not self.current_search:
            return
        self.results_page += 1
        self.start_search_thread(**self.current_search)

    def _clear_results(self):
        self.tree_result_indexes = {}
        for item in self.tree.get_children():
            self.tree.delete(item)

    def open_selected_pdf(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return

        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return

        row = self.results[index]
        source_path = Path(row["path"])
        if source_path.suffix.casefold() != ".pdf":
            TextSourceViewer(self, row)
            return
        PDFPageViewer(self, Path(row["path"]), row["page"], row["keyword"])

    def show_result_context_menu(self, event):
        item_id = self.tree.identify_row(event.y)
        if not item_id:
            return
        self.tree.selection_set(item_id)
        index = self.tree_result_indexes.get(item_id)
        if index is None:
            return
        row = self.results[index]
        column_id = self.tree.identify_column(event.x)
        self.context_cell_value = self.context_value_for_column(row, column_id)
        is_pdf = Path(row["path"]).suffix.casefold() == ".pdf"
        self.result_menu.entryconfigure("Copy Cell", state=tk.NORMAL if self.context_cell_value else tk.DISABLED)
        self.result_menu.entryconfigure("Open in PDF viewer", state=tk.NORMAL if is_pdf else tk.DISABLED)
        self.result_menu.tk_popup(event.x_root, event.y_root)

    def context_value_for_column(self, row, column_id):
        display_columns = self.tree["displaycolumns"]
        if display_columns == "#all":
            visible_columns = self.tree["columns"]
        else:
            visible_columns = display_columns
        try:
            column_index = int(column_id.lstrip("#")) - 1
            column_name = visible_columns[column_index]
        except Exception:
            return ""
        if column_name == "title":
            return row.get("title", row.get("pdf", ""))
        if column_name == "author":
            return row.get("author", "")
        if column_name == "page":
            return str(row.get("page", ""))
        return str(row.get(column_name, ""))

    def copy_to_clipboard(self, value):
        self.clipboard_clear()
        self.clipboard_append(value)
        self.status_var.set("Copied to clipboard.")

    def copy_context_cell(self):
        if self.context_cell_value:
            self.copy_to_clipboard(self.context_cell_value)

    def copy_context_field(self, field):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return
        row = self.results[index]
        if field == "filename":
            value = Path(row["path"]).name
        elif field == "title":
            value = row.get("title", row.get("pdf", ""))
        else:
            value = row.get(field, "")
        if value:
            self.copy_to_clipboard(str(value))

    def open_selected_in_system_pdf_viewer(self):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.tree_result_indexes.get(selection[0])
        if index is None:
            return
        row = self.results[index]
        path = Path(row["path"])
        if path.suffix.casefold() != ".pdf":
            messagebox.showwarning("Not a PDF", "This result does not come from a PDF file.")
            return
        try:
            open_file_with_system_viewer(path)
        except Exception as exc:
            messagebox.showerror("Open PDF failed", str(exc))

    def export_csv(self):
        if not self.results:
            messagebox.showwarning("No results", "Run a KWIC search before exporting.")
            return

        output_path = filedialog.asksaveasfilename(
            title="Save KWIC CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        selection = self.tree.selection()
        rows = self.results
        if selection and messagebox.askyesno("Export selected rows", "Export only selected KWIC rows?"):
            indexes = [self.tree_result_indexes[item] for item in selection if item in self.tree_result_indexes]
            rows = [self.results[index] for index in indexes]
        elif self.current_search and messagebox.askyesno("Export all results", "Export all matching KWIC rows instead of the current page?"):
            mode = self.current_search["mode"]
            base = {key: value for key, value in self.current_search.items() if key != "mode"}
            rows, _has_more, _label = self.perform_search(mode, self.search_kwargs(base, offset=0, limit=None))

        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(
                out,
                fieldnames=[
                    "code",
                    "search_term",
                    "title",
                    "author",
                    "filename",
                    "path",
                    "page",
                    "unit_id",
                    "unit_type",
                    "heading_path",
                    "left",
                    "L5",
                    "L4",
                    "L3",
                    "L2",
                    "L1",
                    "keyword",
                    "R1",
                    "R2",
                    "R3",
                    "R4",
                    "R5",
                    "right",
                ],
            )
            writer.writeheader()
            for row in rows:
                left_tokens = row.get("left_tokens", [])
                right_tokens = row.get("right_tokens", [])
                writer.writerow(
                    {
                        "code": row.get("code", ""),
                        "search_term": row.get("search_term", row.get("keyword", "")),
                        "title": row.get("title", row.get("pdf", "")),
                        "author": row.get("author", ""),
                        "filename": Path(row["path"]).name,
                        "path": row["path"],
                        "page": row["page"],
                        "unit_id": row.get("unit_id", ""),
                        "unit_type": row.get("unit_type", ""),
                        "heading_path": row.get("heading_path", ""),
                        "left": row["left"],
                        "L5": left_tokens[-5] if len(left_tokens) >= 5 else "",
                        "L4": left_tokens[-4] if len(left_tokens) >= 4 else "",
                        "L3": left_tokens[-3] if len(left_tokens) >= 3 else "",
                        "L2": left_tokens[-2] if len(left_tokens) >= 2 else "",
                        "L1": left_tokens[-1] if len(left_tokens) >= 1 else "",
                        "keyword": row["keyword"],
                        "R1": right_tokens[0] if len(right_tokens) >= 1 else "",
                        "R2": right_tokens[1] if len(right_tokens) >= 2 else "",
                        "R3": right_tokens[2] if len(right_tokens) >= 3 else "",
                        "R4": right_tokens[3] if len(right_tokens) >= 4 else "",
                        "R5": right_tokens[4] if len(right_tokens) >= 5 else "",
                        "right": row["right"],
                    }
                )

        self.status_var.set(f"Exported: {output_path}")

    def selected_pdf_path(self):
        selection = self.source_tree.selection()
        if not selection:
            return None
        selected = self.source_item_paths.get(selection[0])
        if selected is None:
            return None
        selected = Path(selected)
        for path in self.pdf_paths:
            if path.resolve() == selected:
                return path
        return selected

    def selected_document_id(self):
        selection = self.source_tree.selection()
        if not selection:
            return None
        return self.source_item_documents.get(selection[0])

    def analysis_pages(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return []

        scope = self.analysis_level_var.get()
        selected_path = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        if scope == "Selected document" and selected_path is None and selected_document_id is None:
            messagebox.showwarning("No document selected", "Select a source document first.")
            return []

        if scope == "Selected document" and selected_document_id:
            scoped_pages = [page for page in self.pages if getattr(page, "document_id", "") == selected_document_id]
        else:
            scoped_pages = pages_for_scope(self.pages, scope, selected_path)
        scoped_pages = units_for_analysis(scoped_pages, self.analysis_unit_var.get())
        if not scoped_pages:
            messagebox.showwarning("No text", "No indexed text is available for this analysis scope.")
        return scoped_pages

    def analysis_title(self):
        if self.analysis_level_var.get() == "Selected document":
            selected_document_id = self.selected_document_id()
            for row in self.document_metadata_rows():
                if row["document_id"] == selected_document_id:
                    return row["title"] or row["filename"]
            selected = self.selected_pdf_path()
            return selected.name if selected else "Selected document"
        return "Corpus"

    def show_term_frequency(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        TermFrequencySettingsWindow(self)

    def show_analysis_dashboard(self):
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        term = self.term_var.get().strip()
        AnalysisDashboardWindow(self, self.pages, term, self.join_rules, self.exclude_words, self.termfreq_pos_filter)

    def build_term_frequency(self, settings):
        self.analysis_level_var.set(settings["analysis_level"])
        self.analysis_unit_var.set(settings.get("analysis_unit", self.analysis_unit_var.get()))
        self.frequency_mode_var.set(settings.get("frequency_mode", "Term frequency"))
        self.top_terms_var.set(settings["top_terms"])
        self.termfreq_pos_filter = list(settings["pos_filter"])

        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        try:
            tokenizer = require_tokenizer(self)
        except RuntimeError:
            return

        limit = 1_000_000 if settings.get("all_words") else max(1, int(settings["top_terms"]))
        try:
            rows = frequency_rows(
                scoped_pages,
                limit,
                settings.get("frequency_mode", "Term frequency"),
                settings["pos_filter"],
                self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        FrequencyWindow(self, self.analysis_title(), rows)
        self.status_var.set(f"Term frequency ready ({tokenizer}).")

    def show_code_frequency(self):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        if not self.codes:
            messagebox.showwarning("No codes", "Load a codebook first.")
            return
        if self.codebook_format == qcoding.RULES_FORMAT:
            try:
                require_tokenizer(self)
            except RuntimeError:
                return
        codes = {name: list(terms) for name, terms in self.codes.items()}
        codebook_format = self.codebook_format
        join_rules = list(self.join_rules)
        exclude_words = copy.deepcopy(self.exclude_words)
        japanese = _rules_japanese()
        exclude_references = bool(self.exclude_references_var.get())
        analysis_title = self.analysis_title()
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building code frequency in worker thread...")
        threading.Thread(
            target=self._code_frequency_worker,
            args=(
                scoped_pages,
                analysis_title,
                codes,
                codebook_format,
                exclude_references,
                join_rules,
                self.project_generation,
                exclude_words,
                japanese,
            ),
            daemon=True,
            name="code-frequency-worker",
        ).start()

    def _code_frequency_worker(
        self,
        scoped_pages,
        title,
        codes,
        codebook_format,
        exclude_references,
        join_rules,
        generation,
        exclude_words=None,
        japanese=False,
    ):
        started = time.perf_counter()
        names = list(codes)  # codebook order
        try:
            if codebook_format == qcoding.RULES_FORMAT:
                require_tokenizer()
                compiled = qcoding.compile_codebook(codes, japanese=japanese)
                units = coding_units(scoped_pages, exclude_references, join_rules, exclude_words=exclude_words)
                hits_for = compiled.evaluate
            else:
                units = coding_units(scoped_pages, exclude_references, None, tokenize=False)
                hits_for = code_term_hit_counter(codes)
            table = qcoding.code_unit_table(units, names, hits_for)
            if codebook_format == qcoding.RULES_FORMAT:
                table.note = qcoding.unusable_word_message(qcoding.unusable_rule_words(compiled, units))
            LOGGER.info(
                "Finished code frequency format=%s units=%d codes=%d elapsed=%.3fs",
                codebook_format,
                table.total_units,
                len(names),
                time.perf_counter() - started,
            )
            self.events.put(("code_frequency_done", title, table, names, codebook_format, generation, None))
        except Exception as exc:
            LOGGER.exception("Code frequency failed after %.3fs", time.perf_counter() - started)
            self.events.put(("code_frequency_done", title, None, names, codebook_format, generation, exc))

    def analysis_pages_for_level(self, level):
        """Pages for the analysis level without any dialog (safe to call from worker threads)."""
        if level != "Selected document":
            return list(self.pages)
        selected_document_id = self.selected_document_id()
        selected_path = self.selected_pdf_path()
        if selected_document_id:
            return [page for page in self.pages if getattr(page, "document_id", None) == selected_document_id]
        if selected_path is not None:
            key = str(Path(selected_path).resolve())
            return [page for page in self.pages if str(page.path.resolve()) == key]
        return []

    def kh_apply_unknown(self, units):
        """KH Coder's MeCab unknown-word type (未知語) for Japanese IPADIC records; network only."""
        if not _rules_japanese() or TOKENIZER_ENGINE != "fugashi":
            return units
        tagger = get_fugashi_tagger()
        if tagger is None:
            raise RuntimeError("Fugashi/IPADIC is unavailable. Install it with: uv sync")
        return qkhwords.apply_unknown_words(units, qkhwords.make_unknown_checker(tagger))

    def start_kh_network(self, settings):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        if settings.get("split_source") == "kh":
            pages = []   # KH Coder's word splitting: the file is the text
            title = f"KH Coder word splitting: {Path(settings.get('morph_path') or '').name}"
        else:
            pages = self.analysis_pages_for_level(settings["analysis_level"])
            if not pages:
                messagebox.showwarning("No text", "No text units for the chosen analysis level.")
                return
            title = self.analysis_title()
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building the KH Coder-compatible network in worker thread...")
        self.kh_confirm = {}
        threading.Thread(
            target=self._kh_network_worker,
            args=(pages, title, settings),
            daemon=True,
            name="kh-network-worker",
        ).start()

    def _kh_network_worker(self, pages, title, settings):
        started = time.perf_counter()
        try:
            file_mode = settings.get("split_source") == "kh"
            if not file_mode:
                require_tokenizer()
            # KH Coder's splitting: no tagger, no join rules, no unknown-word pass (the file has them)
            units, corpus = kh_word_source(
                file_mode, settings["unit"], self.exclude_words, pages=pages, join_rules=self.join_rules,
                apply_unknown=None if file_mode else self.kh_apply_unknown,
                path=settings.get("morph_path"), signature=settings.get("morph_signature"),
            )
            variable_mode = settings["edge_type"] != "words - words"
            if variable_mode:
                units = qkhwords.drop_missing_units(units, settings["variable"])
            table = qkhwords.build_word_table(
                units, settings["pos_names"], settings["min_tf"], settings["max_tf"],
                settings["min_df"], settings["max_df"], japanese=_rules_japanese(), corpus_tf=corpus,
            )
            if len(table.names) < 3:
                raise ValueError("Please select at least 3 words.")
            if len(table.names) > 300:
                token = threading.Event()
                self.kh_confirm = {"event": token, "answer": False}
                self.events.put(("kh_network_confirm", len(table.names), self.kh_confirm))
                token.wait()
                if not self.kh_confirm.get("answer"):
                    self.events.put(("kh_network_done", title, None, None, settings, "cancelled"))
                    return
            matrix = table.matrix.astype(float)
            names = list(table.names)
            n_variables = 0
            if variable_mode:
                rows = qkhwords.variable_rows(units, settings["variable"])
                matrix = np.vstack([matrix, rows.matrix.astype(float)])
                names += rows.names
                n_variables = len(rows.names)
            net = qkhnet.build_network(
                matrix,
                names,
                doc_lengths=table.doc_lengths,
                method=KH_METHOD_CODES[settings["method"]],
                edges=settings["edges"],
                threshold=settings["threshold"] if settings["filter"] == "Coef" else None,
                mst_only=settings["mst_only"],
                n_variables=n_variables,
                standardize=settings["standardize"],
            )
            note = ""
            layout_fn = getattr(qkhnet, "layout", None)
            if layout_fn is None:
                note = "Layout is not available in khnet yet: showing a circle layout."
                count = len(net.nodes)
                angles = [2 * math.pi * index / max(1, count) for index in range(count)]
                layout = np.array([[math.cos(a), math.sin(a)] for a in angles]) if count else np.zeros((0, 2))
            else:
                layout = np.asarray(layout_fn(net), dtype=float)
            result = {
                "net": net,
                "names": names,
                "matrix": matrix,
                "layout": layout,
                "units": units,
                "variables": variable_mode,
                "settings": settings,
                "note": note,
            }
            LOGGER.info("KH network built nodes=%d edges=%d elapsed=%.3fs",
                        len(net.nodes), len(net.edges), time.perf_counter() - started)
            self.events.put(("kh_network_done", title, pages, result, settings, None))
        except qkhnet.NoEdgesError:
            self.events.put(("kh_network_done", title, None, None, settings, "No edges to draw!"))
        except Exception as exc:
            LOGGER.exception("KH network failed after %.3fs", time.perf_counter() - started)
            self.events.put(("kh_network_done", title, None, None, settings, str(exc) or repr(exc)))

    def show_qwik_cooccurrence(self):
        """Direct entry to the QWIK co-occurrence settings (the KH Coder-compatible network has its own entry)."""
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        if not self.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.")
            return
        try:
            require_tokenizer(self)
        except RuntimeError:
            return
        CooccurrenceSettingsWindow(self)

    def show_cooccurrence_network(self):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        KHNetworkSettingsWindow(self)

    def show_collocates(self):
        term = self.term_var.get().strip()
        if not term:
            messagebox.showwarning("No term", "Enter a search term first.")
            return
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return
        try:
            require_tokenizer(self)
            target_count, rows = term_collocates(
                scoped_pages,
                term,
                window=max(1, int(self.context_var.get())),
                limit=max(1, int(self.top_terms_var.get())),
                variant_dictionary=self.variant_dictionary,
                pos_filter=self.termfreq_pos_filter,
                excluded_words=self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        CollocateWindow(self, term, target_count, rows)

    def show_subcorpus_keywords(self):
        selected = self.selected_pdf_path()
        selected_document_id = self.selected_document_id()
        if selected is None and selected_document_id is None:
            messagebox.showwarning("No source selected", "Select a source in File Prep & Metadata first.")
            return
        if selected_document_id:
            focus = [page for page in self.pages if getattr(page, "document_id", "") == selected_document_id]
            reference = [page for page in self.pages if getattr(page, "document_id", "") != selected_document_id]
        else:
            focus = pages_for_scope(self.pages, "Selected document", selected)
            reference = [page for page in self.pages if str(page.path.resolve()) != str(selected.resolve())]
        focus = units_for_analysis(focus, self.analysis_unit_var.get())
        reference = units_for_analysis(reference, self.analysis_unit_var.get())
        if not focus or not reference:
            messagebox.showwarning("Need comparison data", "Index the selected source and at least one reference source.")
            return
        try:
            rows = keyword_comparison(
                focus,
                reference,
                limit=max(1, int(self.top_terms_var.get())),
                pos_filter=self.termfreq_pos_filter,
                excluded_words=self.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return
        KeywordComparisonWindow(self, self.analysis_title(), rows)

    def build_cooccurrence_network(self, settings):
        if self.analysis_running:
            messagebox.showinfo("Analysis", "An analysis is already running.")
            return
        self.analysis_level_var.set(settings["analysis_level"])
        scoped_pages = self.analysis_pages()
        if not scoped_pages:
            return

        self.top_terms_var.set(settings["top_terms"])
        self.min_jaccard_var.set(settings["min_score"])
        self.cooc_metric_var.set(settings["metric"])
        self.cooc_unit_var.set(settings["unit"])
        self.cooc_window_var.set(settings["window_size"])
        self.min_cooc_var.set(settings["min_cooccurrences"])
        self.min_term_count_var.set(settings["min_term_count"])
        self.max_term_count_var.set(settings["max_term_count"])
        self.min_unit_count_var.set(settings["min_unit_count"])
        self.max_unit_count_var.set(settings["max_unit_count"])
        self.ignore_top_terms_var.set(settings["ignore_top_terms"])
        self.max_term_percent_var.set(settings["max_term_percent"])
        self.top_edges_var.set(settings["top_edges"])
        self.cooc_pos_filter = list(settings["pos_filter"])

        limit = max(2, int(settings["top_terms"]))
        min_score = float(settings["min_score"])
        metric = settings["metric"]
        if metric != "PMI":
            min_score = max(0.0, min(1.0, min_score))
        top_edges = max(1, int(settings["top_edges"]))
        min_cooc = max(1, int(settings["min_cooccurrences"]))
        min_term_count = max(1, int(settings["min_term_count"]))
        max_term_count = max(0, int(settings["max_term_count"])) or None
        min_unit_count = max(1, int(settings["min_unit_count"]))
        max_unit_count = max(0, int(settings["max_unit_count"])) or None
        ignore_top_terms = max(0, int(settings["ignore_top_terms"]))
        max_term_percent = max(1.0, min(100.0, float(settings["max_term_percent"])))
        unit = settings["unit"]
        window_size = max(10, int(settings["window_size"]))
        pos_filter = settings["pos_filter"]
        network_args = {
            "top_terms": limit,
            "top_edges": top_edges,
            "min_score": min_score,
            "min_term_count": min_term_count,
            "max_term_percent": max_term_percent,
            "min_cooccurrences": min_cooc,
            "metric": metric,
            "unit": unit,
            "window_size": window_size,
            "join_rules": list(self.join_rules),
            "excluded_words": self.exclude_words,
            "pos_filter": list(pos_filter),
            "min_term_frequency": min_term_count,
            "max_term_frequency": max_term_count,
            "min_unit_frequency": min_unit_count,
            "max_unit_frequency": max_unit_count,
            "ignore_top_terms": ignore_top_terms,
        }
        self.analysis_running = True
        self.start_busy()
        self.status_var.set("Building co-occurrence network in worker thread...")
        analysis_title = self.analysis_title()
        LOGGER.info(
            "Starting co-occurrence analysis pages=%d unit=%s metric=%s top_terms=%d",
            len(scoped_pages),
            unit,
            metric,
            limit,
        )
        threading.Thread(
            target=self._cooccurrence_worker,
            args=(scoped_pages, analysis_title, settings, network_args),
            daemon=True,
            name="cooccurrence-worker",
        ).start()

    def _cooccurrence_worker(self, scoped_pages, analysis_title, settings, network_args):
        started = time.perf_counter()
        try:
            tokenizer = require_tokenizer()
            LOGGER.info("Co-occurrence tokenizer ready engine=%s", tokenizer)
            edges, node_weights, metadata = cooccurrence_network(
                scoped_pages,
                **network_args,
            )
            LOGGER.info(
                "Finished co-occurrence analysis tokenizer=%s edges=%d nodes=%d elapsed=%.3fs",
                tokenizer,
                len(edges),
                len(node_weights),
                time.perf_counter() - started,
            )
            self.events.put(
                (
                    "cooccurrence_done",
                    analysis_title,
                    scoped_pages,
                    edges,
                    node_weights,
                    metadata,
                    settings,
                    network_args["min_score"],
                    tokenizer,
                    None,
                )
            )
        except Exception as exc:
            LOGGER.exception("Co-occurrence analysis failed after %.3fs", time.perf_counter() - started)
            self.events.put(("cooccurrence_done", analysis_title, None, None, None, None, settings, 0, "", exc))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "status":
                    self.status_var.set(event[1])
                elif event[0] == "indexed":
                    if event[3] != self.project_generation:
                        self.indexing = False
                        self.stop_busy()
                        self.status_var.set("Discarded indexing results from the previous project.")
                        continue
                    missing_keys = {str(missing.resolve()).casefold() for missing in self.missing_paths}
                    kept_pages = [page for page in self.pages if str(page.path.resolve()).casefold() in missing_keys]
                    self.pages = event[1] + kept_pages
                    self.apply_bib_matches()
                    self.apply_metadata_overrides()
                    errors = event[2]
                    encoding_notes = event[4] if len(event) > 4 else []
                    self.indexing = False
                    self.stop_busy()
                    status = f"Indexed {len(self.pdf_paths)} sources, {len(self.pages)} text units."
                    if encoding_notes:
                        status += " Not UTF-8, please check: " + ", ".join(encoding_notes) + "."
                    if errors:
                        status += f" Errors: {len(errors)}"
                        messagebox.showwarning("Indexing errors", "\n".join(errors[:20]))
                    self.status_var.set(status)
                    self.refresh_action_states()
                elif event[0] == "search_done":
                    rows = event[1]
                    label = event[2]
                    mode = event[3]
                    offset = event[4]
                    limit = event[5]
                    has_more = event[6]
                    error = event[7]
                    self.searching = False
                    self.stop_busy()
                    if error:
                        messagebox.showerror("Search failed", str(error))
                        self.status_var.set("Search failed.")
                        continue
                    self.results = rows
                    self.results_has_more = has_more
                    self._render_results()
                    self.refresh_action_states()
                    end = offset + len(rows)
                    if rows:
                        more = " More available." if has_more else ""
                        self.status_var.set(f"Matches {offset + 1}-{end} for {label}.{more}")
                    else:
                        self.status_var.set(f"No matches for {label}.")
                elif event[0] == "code_frequency_done":
                    _event_name, title, table, names, codebook_format, generation, error = event
                    self.analysis_running = False
                    self.stop_busy()
                    if generation != self.project_generation:
                        self.status_var.set("Discarded code frequency results from the previous project.")
                        continue
                    if error:
                        messagebox.showerror("Code frequency failed", str(error), parent=self)
                        self.status_var.set("Code frequency failed.")
                        continue
                    note = getattr(table, "note", "") if table is not None else ""
                    if note:
                        self.status_var.set(note)
                    CodeFrequencyWindow(self, title, table, names, codebook_format)
                    self.status_var.set("Code frequency ready.")
                elif event[0] == "kh_network_confirm":
                    count, box = event[1], event[2]
                    box["answer"] = messagebox.askyesno(
                        "Many words",
                        f"{count} words are selected. Networks with more than 300 words can be slow to draw. Continue?",
                        parent=self,
                    )
                    box["event"].set()
                    if not box["answer"]:
                        self.status_var.set("Network cancelled.")
                elif event[0] == "kh_network_done":
                    _name, title, pages, result, settings, error = event
                    self.analysis_running = False
                    self.stop_busy()
                    if error == "cancelled":
                        self.status_var.set("Network cancelled.")
                        continue
                    if error:
                        if error == "No edges to draw!":
                            messagebox.showinfo("Co-occurrence network", error, parent=self)
                        else:
                            messagebox.showerror("Co-occurrence network failed", error, parent=self)
                        self.status_var.set("Co-occurrence network failed.")
                        continue
                    KHNetworkWindow(self, title, pages, result)
                    self.status_var.set("KH Coder-compatible network ready.")
                elif event[0] == "cooccurrence_done":
                    (
                        _event_name,
                        title,
                        scoped_pages,
                        edges,
                        node_weights,
                        metadata,
                        settings,
                        min_score,
                        tokenizer,
                        error,
                    ) = event
                    self.analysis_running = False
                    self.stop_busy()
                    if error:
                        messagebox.showerror("Co-occurrence analysis failed", str(error), parent=self)
                        self.status_var.set("Co-occurrence analysis failed.")
                        continue
                    CooccurrenceWindow(
                        self,
                        title,
                        scoped_pages,
                        edges,
                        node_weights,
                        metadata,
                        min_score,
                        color_mode=settings["color_mode"],
                        edge_width=settings["edge_width"],
                        edge_labels=settings["edge_labels"],
                        mst_highlight=settings["mst_highlight"],
                        mst_only=settings["mst_only"],
                        small_nodes=settings["small_nodes"],
                    )
                    self.status_var.set(f"Co-occurrence network ready ({tokenizer}).")
                elif event[0] == "preprocessed":
                    total_tokens, error = event[1], event[2]
                    self.stop_busy()
                    if event[3] != self.project_generation:
                        continue
                    if error:
                        messagebox.showerror("Pre-processing failed", str(error))
                        self.status_var.set("Pre-processing failed.")
                        continue
                    if self.project_path is not None:
                        try:
                            self.save_project()
                        except Exception:
                            pass
                    self.status_var.set(f"Pre-processing complete: {total_tokens} tokens cached.")
                elif event[0] == "bibtex_done":
                    path, entries, matches, error = event[1], event[2], event[3], event[4]
                    self.stop_busy()
                    if event[5] != self.project_generation:
                        continue
                    if error:
                        messagebox.showerror("Load BibTeX failed", str(error))
                        self.status_var.set("BibTeX load failed.")
                        continue
                    self.bibtex_path = path
                    self.bib_entries = entries
                    self.bib_matches = matches
                    self._assign_bib_matches()
                    self.apply_metadata_overrides()
                    self.bib_status_var.set(f"{len(entries)} BibTeX entries; {len(matches)} PDFs matched")
                    self.status_var.set("BibTeX loaded.")
        except queue.Empty:
            pass

        self.after(100, self._process_events)


class StanfordModelManagerWindow(tk.Toplevel):
    """Embedded manager for the Stanford POS Tagger Java distribution."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent_app = parent
        self.title("Stanford POS models")
        qtheme.dialog_size(self, 680, 510, 600, 420)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.events = queue.Queue()
        self.downloading = False
        self.language_vars = {}
        self.status_vars = {}
        self.status_var = tk.StringVar(value="Select languages, then download the Stanford bundle.")
        self.model_dir_var = tk.StringVar(value=f"Installed at {stanford_tagger_home()}")
        self.download_button = None
        self._build_ui()
        self.refresh_status()
        self.after(100, self._process_events)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        self.download_button = ttk.Button(footer, text="Download selected", command=self.download_selected, style="Primary.TButton")
        self.download_button.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        scroll = qtheme.ScrollableFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(scroll.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            outer,
            text=(
                "Download the Stanford POS Tagger 4.2.0 bundle. QWIK keeps one Java "
                "tagger server alive and reuses it across the corpus. Java 8+ is required."
            ),
            wraplength=600,
        ).pack(anchor=tk.W)
        ttk.Label(outer, textvariable=self.model_dir_var, style="Muted.TLabel", wraplength=600).pack(
            anchor=tk.W, pady=(qtheme.SP_XS, qtheme.SP_MD)
        )

        language_card = qtheme.section(outer, "Language models", wraplength=600)
        language_card.pack(fill=tk.BOTH, expand=True)
        language_frame = language_card.body
        language_frame.columnconfigure(1, weight=1)
        ttk.Label(language_frame, text="Download", style="CardHeading.TLabel").grid(row=0, column=0, sticky=tk.W, padx=(0, qtheme.SP_LG))
        ttk.Label(language_frame, text="Language", style="CardHeading.TLabel").grid(row=0, column=1, sticky=tk.W)
        ttk.Label(language_frame, text="Status", style="CardHeading.TLabel").grid(row=0, column=2, sticky=tk.W, padx=(qtheme.SP_LG, 0))

        for row, (label, language, _model) in enumerate(STANFORD_LANGUAGE_OPTIONS, start=1):
            selected = tk.BooleanVar(value=language in {"en", "zh", "de"})
            status = tk.StringVar(value="Checking...")
            self.language_vars[language] = selected
            self.status_vars[language] = status
            ttk.Checkbutton(language_frame, variable=selected, style="Card.TCheckbutton").grid(row=row, column=0, sticky=tk.W)
            ttk.Label(language_frame, text=f"{label} ({language})", style="Card.TLabel").grid(row=row, column=1, sticky=tk.W, pady=2)
            ttk.Label(language_frame, textvariable=status, style="CardMuted.TLabel").grid(row=row, column=2, sticky=tk.W, padx=(qtheme.SP_LG, 0))

        actions = ttk.Frame(outer)
        actions.pack(fill=tk.X, pady=(qtheme.SP_MD, qtheme.SP_SM))
        ttk.Button(actions, text="Select common", command=self.select_common).pack(side=tk.LEFT)
        ttk.Button(actions, text="Refresh", command=self.refresh_status).pack(side=tk.LEFT, padx=(qtheme.SP_XS, 0))

        status_card = qtheme.section(outer, "Activity", wraplength=600)
        status_card.pack(fill=tk.X)
        ttk.Label(status_card.body, textvariable=self.status_var, style="Card.TLabel", wraplength=600).pack(anchor=tk.W)

    def select_common(self):
        for language, variable in self.language_vars.items():
            variable.set(language in {"en", "ar", "zh"})

    def refresh_status(self):
        for language, variable in self.status_vars.items():
            variable.set(stanford_model_status(language))
        if not self.downloading:
            if not shutil.which("java"):
                self.status_var.set("Java 8+ is required to run the Stanford POS Tagger.")
            else:
                self.status_var.set("Select languages, then download the Stanford bundle.")
            if self.download_button is not None:
                self.download_button.configure(state=tk.NORMAL)

    def download_selected(self):
        if self.downloading:
            return
        selected = [language for language, variable in self.language_vars.items() if variable.get()]
        if not selected:
            messagebox.showwarning("No languages selected", "Select at least one language model.", parent=self)
            return
        self.downloading = True
        self.download_button.configure(state=tk.DISABLED)
        self.status_var.set("Preparing to download the Stanford POS Tagger bundle (about 75 MB)...")
        threading.Thread(target=self._download_worker, args=(selected,), daemon=True).start()

    def _download_worker(self, languages):
        completed = []
        errors = []
        temporary_directory = None
        try:
            LOGGER.info("Starting Stanford POS bundle download url=%s", STANFORD_TAGGER_URL)
            temporary_directory = Path(tempfile.mkdtemp(prefix="qwik-stanford-"))
            archive_path = temporary_directory / "stanford-tagger.zip"
            self.events.put(("status", "Downloading Stanford POS bundle..."))
            download_stanford_bundle(archive_path)

            extraction_directory = temporary_directory / "extracted"
            extraction_directory.mkdir()
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    member_path = Path(member.filename)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise RuntimeError("The Stanford download contained an unsafe archive path.")
                archive.extractall(extraction_directory)
            source_directory = next(
                (path.parent for path in extraction_directory.rglob("stanford-postagger.jar")),
                None,
            )
            if source_directory is None:
                raise RuntimeError("The Stanford download did not contain stanford-postagger.jar.")
            target_directory = stanford_tagger_home()
            target_directory.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_directory, target_directory, dirs_exist_ok=True)
            completed = languages
            LOGGER.info("Finished Stanford POS bundle install directory=%s", target_directory)
            self.events.put(("status", "Stanford POS bundle installed."))
        except Exception as exc:
            LOGGER.exception("Stanford POS bundle download failed")
            errors.append(str(exc))
        finally:
            if temporary_directory is not None:
                shutil.rmtree(temporary_directory, ignore_errors=True)
        self.events.put(("complete", completed, errors))

    def _process_events(self):
        try:
            while True:
                event = self.events.get_nowait()
                if event[0] == "status":
                    self.status_var.set(event[1])
                elif event[0] == "complete":
                    completed, errors = event[1], event[2]
                    self.downloading = False
                    self.refresh_status()
                    if completed:
                        self.parent_app.stanford_models_changed()
                    if errors:
                        self.status_var.set(
                            f"Downloaded {len(completed)} model(s); error: {errors[0]}"
                        )
                    else:
                        self.status_var.set(f"Downloaded {len(completed)} model(s).")
                    self.download_button.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._process_events)


class AnalysisDashboardWindow(tk.Toplevel):
    PALETTE = list(qtheme.CATEGORICAL)

    def __init__(self, parent, pages, term, join_rules, excluded_words, pos_filter):
        super().__init__(parent)
        self.title("Analysis dashboard")
        qtheme.dialog_size(self, 1240, 840, 700, 420)
        self.pages = pages
        self.term = term
        self.join_rules = join_rules
        self.excluded_words = excluded_words
        self.pos_filter = pos_filter
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def set_canvas_scrollregion(self, canvas, width, height):
        canvas.configure(scrollregion=(0, 0, max(width, canvas.winfo_width()), max(height, canvas.winfo_height())))

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_SM, pady=qtheme.SP_SM)
        self.add_overview_tab(notebook)
        self.add_term_frequency_tab(notebook)
        self.add_kwic_heatmap_tab(notebook)
        self.add_collocate_tab(notebook)
        self.add_script_profile_tab(notebook)
        self.add_pos_profile_tab(notebook)
        self.add_ego_network_tab(notebook)
        self.add_document_term_tab(notebook)
        self.add_timeline_tab(notebook)
        self.add_similarity_tab(notebook)

    def canvas_tab(self, notebook, title):
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=title)
        canvas = tk.Canvas(frame, background=qtheme.SURFACE)
        y_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=canvas.yview)
        x_scroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=canvas.xview)
        canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set, scrollregion=(0, 0, 1200, 800))
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        canvas.bind("<MouseWheel>", lambda event, item=canvas: item.yview_scroll(int(-1 * (event.delta / 120)), "units"))
        canvas.bind("<Shift-MouseWheel>", lambda event, item=canvas: item.xview_scroll(int(-1 * (event.delta / 120)), "units"))
        return frame, canvas

    def add_overview_tab(self, notebook):
        outer = ttk.Frame(notebook)
        notebook.add(outer, text="Overview")
        canvas = tk.Canvas(outer, background=qtheme.SURFACE)
        y_scroll = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        x_scroll = ttk.Scrollbar(outer, orient=tk.HORIZONTAL, command=canvas.xview)
        frame = ttk.Frame(canvas, padding=12)
        window_id = canvas.create_window((0, 0), window=frame, anchor=tk.NW)
        canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        frame.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window_id, width=max(event.width, 900)))
        canvas.bind("<MouseWheel>", lambda event: canvas.yview_scroll(int(-1 * (event.delta / 120)), "units"))
        canvas.bind("<Shift-MouseWheel>", lambda event: canvas.xview_scroll(int(-1 * (event.delta / 120)), "units"))
        docs = grouped_documents(self.pages)
        token_total = 0
        for page in self.pages:
            token_total += len(page_tokens(page, self.join_rules, self.excluded_words, self.pos_filter))
        rows = [
            ("Documents", len(docs)),
            ("Text units/pages", len(self.pages)),
            ("Tokens", token_total),
            ("Current term", self.term or "(none)"),
            ("Tokenizer POS filter", ", ".join(self.pos_filter or [])),
        ]
        for index, (label, value) in enumerate(rows):
            ttk.Label(frame, text=label, font=qtheme.font("bold")).grid(row=index, column=0, sticky=tk.W, pady=6)
            ttk.Label(frame, text=str(value), wraplength=900).grid(row=index, column=1, sticky=tk.W, pady=6, padx=(12, 0))

    def add_term_frequency_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Term Frequency")
        rows = term_frequencies(self.pages, 30, self.join_rules, self.excluded_words, self.pos_filter)
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, "Top Terms"))

    def add_kwic_heatmap_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "KWIC Heatmap")
        data = self.kwic_heatmap_data()
        canvas.after(100, lambda: self.draw_heatmap(canvas, data, "Document Positions"))

    def add_collocate_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Collocates")
        if not self.term:
            canvas.after(100, lambda: canvas.create_text(20, 20, anchor=tk.NW, text="Enter a search term to show collocates."))
            return
        _count, rows = term_collocates(self.pages, self.term, window=8, limit=25, pos_filter=self.pos_filter, excluded_words=self.excluded_words)
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, f"Collocates for {self.term}"))

    def add_script_profile_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Scripts")
        rows = script_profiles(self.pages)
        canvas.after(100, lambda: self.draw_stacked_bars(canvas, rows, ["Kanji", "Hiragana", "Katakana", "Latin", "Number", "Other"], "Script Profile"))

    def add_pos_profile_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "POS")
        rows = pos_profiles(self.pages, self.join_rules, self.excluded_words)
        canvas.after(100, lambda: self.draw_stacked_bars(canvas, rows, POS_CATEGORIES, "POS Distribution"))

    def add_ego_network_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Ego Network")
        if not self.term:
            canvas.after(100, lambda: canvas.create_text(20, 20, anchor=tk.NW, text="Enter a search term to show ego network."))
            return
        _count, collocates = term_collocates(self.pages, self.term, window=8, limit=20, pos_filter=self.pos_filter, excluded_words=self.excluded_words)
        canvas.after(100, lambda: self.draw_ego_network(canvas, self.term, collocates))

    def add_document_term_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Doc-Term Heatmap")
        terms, doc_counts = document_term_matrix(self.pages, 25, self.pos_filter, self.excluded_words)
        canvas.after(100, lambda: self.draw_doc_term_heatmap(canvas, terms, doc_counts))

    def add_timeline_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Timeline")
        rows = timeline_counts(self.pages, self.term or None)
        label = f"Timeline for {self.term}" if self.term else "Documents by Year"
        canvas.after(100, lambda: self.draw_bar_chart(canvas, rows, label))

    def add_similarity_tab(self, notebook):
        _frame, canvas = self.canvas_tab(notebook, "Similarity Map")
        points = similarity_points(self.pages, 50, self.pos_filter, self.excluded_words)
        canvas.after(100, lambda: self.draw_similarity_map(canvas, points))

    def draw_bar_chart(self, canvas, rows, title):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 700)
        height = max(canvas.winfo_height(), 90 + max(len(rows), 1) * 34)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        if not rows:
            canvas.create_text(20, 55, anchor=tk.NW, text="No data.")
            return
        max_value = max(value for _label, value in rows) or 1
        top = 60
        bar_height = max(12, min(24, (height - top - 20) / len(rows) - 4))
        label_width = 220
        for index, (label, value) in enumerate(rows):
            y = top + index * (bar_height + 4)
            bar_width = (width - label_width - 80) * (value / max_value)
            canvas.create_text(10, y + bar_height / 2, anchor=tk.W, text=str(label)[:34])
            canvas.create_rectangle(label_width, y, label_width + bar_width, y + bar_height, fill="#4e79a7", outline="")
            canvas.create_text(label_width + bar_width + 6, y + bar_height / 2, anchor=tk.W, text=str(value))

    def draw_heatmap(self, canvas, data, title):
        canvas.delete("all")
        cell = 24
        width = max(canvas.winfo_width(), 260 + 10 * cell)
        height = max(canvas.winfo_height(), 90 + max(len(data), 1) * cell)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        if not data:
            canvas.create_text(20, 55, anchor=tk.NW, text="No current search term or no matches.")
            return
        x0, y0 = 220, 60
        max_value = max(max(row) for _title, row in data) or 1
        for col in range(10):
            canvas.create_text(x0 + col * cell + cell / 2, y0 - 12, text=str(col + 1))
        for row_index, (title, row) in enumerate(data):
            y = y0 + row_index * cell
            canvas.create_text(10, y + cell / 2, anchor=tk.W, text=title[:32])
            for col, value in enumerate(row):
                intensity = int(255 - 180 * (value / max_value))
                color = f"#{intensity:02x}{intensity:02x}ff"
                canvas.create_rectangle(x0 + col * cell, y, x0 + (col + 1) * cell, y + cell, fill=color, outline="#dddddd")

    def draw_stacked_bars(self, canvas, rows, categories, title):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 800)
        height = max(canvas.winfo_height(), 90 + min(len(rows), 30) * 30)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text=title, font=("TkDefaultFont", 14, "bold"))
        y = 60
        for row_index, (doc_title, counts) in enumerate(rows[:30]):
            total = sum(counts.values()) or 1
            x = 220
            canvas.create_text(10, y + 10, anchor=tk.W, text=doc_title[:32])
            for index, category in enumerate(categories):
                value = counts.get(category, 0)
                if not value:
                    continue
                w = (width - 280) * (value / total)
                canvas.create_rectangle(x, y, x + w, y + 20, fill=self.PALETTE[index % len(self.PALETTE)], outline="")
                x += w
            y += 26

    def draw_ego_network(self, canvas, term, collocates):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 900)
        height = max(canvas.winfo_height(), 700)
        self.set_canvas_scrollregion(canvas, width, height)
        cx, cy = width / 2, height / 2
        canvas.create_oval(cx - 36, cy - 36, cx + 36, cy + 36, fill="#4e79a7", outline="#333333")
        canvas.create_text(cx, cy, text=term, fill="white")
        max_count = max((count for _word, count in collocates), default=1)
        radius = min(width, height) * 0.36
        for index, (word, count) in enumerate(collocates):
            angle = 2 * math.pi * index / max(len(collocates), 1)
            x, y = cx + math.cos(angle) * radius, cy + math.sin(angle) * radius
            canvas.create_line(cx, cy, x, y, fill="#9ab")
            size = 10 + 20 * (count / max_count)
            canvas.create_oval(x - size, y - size, x + size, y + size, fill="#f28e2b", outline="#333333")
            canvas.create_text(x, y + size + 12, text=word)

    def draw_doc_term_heatmap(self, canvas, terms, doc_counts):
        data = []
        for title, counts in doc_counts[:35]:
            data.append((title, [counts[term] for term in terms[:20]]))
        self.draw_heatmap(canvas, data, "Document-Term Heatmap")

    def draw_similarity_map(self, canvas, points):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 1000)
        height = max(canvas.winfo_height(), 700)
        self.set_canvas_scrollregion(canvas, width, height)
        canvas.create_text(20, 20, anchor=tk.NW, text="Similarity Map", font=("TkDefaultFont", 14, "bold"))
        if not points:
            canvas.create_text(20, 55, anchor=tk.NW, text="No data.")
            return
        for title, x_norm, y_norm in points:
            x = 80 + x_norm * (width - 160)
            y = 70 + y_norm * (height - 140)
            canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#59a14f", outline="#333333")
            canvas.create_text(x + 10, y, anchor=tk.W, text=title[:28])

    def kwic_heatmap_data(self):
        if not self.term:
            return []
        pattern = re.compile(re.escape(self.term), re.IGNORECASE)
        rows = []
        for doc in grouped_documents(self.pages):
            text = doc["text"]
            if not text:
                continue
            buckets = [0] * 10
            for match in pattern.finditer(text):
                bucket = min(9, int((match.start() / max(len(text), 1)) * 10))
                buckets[bucket] += 1
            if any(buckets):
                rows.append((doc["title"], buckets))
        return rows[:35]


class VocabularySearchWindow(tk.Toplevel):
    TARGETS = {
        "Lemma/baseform": "lemma",
        "Surface form": "surface",
        "POS": "pos",
        "Conjugation type": "conj_type",
        "Conjugation form": "conj_form",
    }

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Search words")
        qtheme.dialog_size(self, 1050, 760, 880, 420)
        self.rows = []
        self.pos_vars = {}
        self._build_ui()
        self.refresh()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Stats…", command=self.show_stats).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Search").pack(side=tk.LEFT)
        self.query_var = tk.StringVar()
        entry = ttk.Entry(toolbar, textvariable=self.query_var, width=28)
        entry.pack(side=tk.LEFT, padx=(6, 8))
        entry.bind("<Return>", lambda _event: self.refresh())

        self.mode_var = tk.StringVar(value="Partial match")
        ttk.Combobox(
            toolbar,
            textvariable=self.mode_var,
            values=["Complete match", "Partial match", "Forward match", "Backward match", "Regex"],
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.target_var = tk.StringVar(value="Lemma/baseform")
        ttk.Combobox(
            toolbar,
            textvariable=self.target_var,
            values=list(self.TARGETS),
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(toolbar, text="Search", command=self.refresh, style="Primary.TButton").pack(side=tk.LEFT)

        pos_frame = ttk.LabelFrame(self, text="POS filter", padding=6)
        pos_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in DEFAULT_TERM_FREQUENCY_POS)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var).grid(row=index // 7, column=index % 7, sticky=tk.W)

        columns = ("lemma", "surfaces", "pos", "raw_pos", "tf", "df", "conj_type", "conj_form")
        self.tree = ttk.Treeview(self, columns=columns, show="headings")
        headings = {
            "lemma": "Lemma",
            "surfaces": "Surface forms",
            "pos": "KH POS",
            "raw_pos": "Raw POS",
            "tf": "TF",
            "df": "DF (cases)",
            "conj_type": "Conj. type",
            "conj_form": "Conj. form",
        }
        widths = {"lemma": 180, "surfaces": 220, "pos": 100, "raw_pos": 180, "tf": 70, "df": 70, "conj_type": 120, "conj_form": 120}
        for column, text in headings.items():
            self.tree.heading(column, text=text)
            self.tree.column(column, width=widths[column], anchor=tk.E if column in {"tf", "df"} else tk.W)
        y_scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        y_scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        self.tree.bind("<Double-1>", lambda _event: self.open_kwic_for_selection("lemma"))

        self.menu = tk.Menu(self, tearoff=False)
        self.menu.add_command(label="Open lemma KWIC", command=lambda: self.open_kwic_for_selection("lemma"))
        self.menu.add_command(label="Open surface KWIC", command=lambda: self.open_kwic_for_selection("surface"))
        self.menu.add_command(label="Copy word", command=self.copy_selection)
        self.menu.add_separator()
        self.menu.add_command(label="Add to codebook", command=self.add_to_codebook)
        self.menu.add_command(label="Add to exclude list", command=self.add_to_exclude)
        self.menu.add_command(label="Add join candidate", command=self.add_join_candidate)
        self.tree.bind("<Button-2>", self.show_menu)
        self.tree.bind("<Button-3>", self.show_menu)

    def selected_pos(self):
        return [pos for pos, var in self.pos_vars.items() if var.get()]

    def refresh(self):
        try:
            scoped = self.parent.analysis_pages() or self.parent.pages
            self.rows = search_vocabulary(
                scoped,
                self.query_var.get().strip(),
                self.mode_var.get(),
                self.TARGETS[self.target_var.get()],
                self.selected_pos(),
            )
        except RuntimeError as exc:
            messagebox.showerror("Vocabulary search failed", str(exc), parent=self)
            return
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(self.rows):
            self.tree.insert(
                "",
                tk.END,
                iid=str(index),
                values=(
                    row.lemma,
                    ", ".join(row.surfaces[:8]),
                    row.pos_kh,
                    ", ".join(row.pos_raw[:4]),
                    row.tf,
                    row.df,
                    ", ".join(row.conj_types[:4]),
                    ", ".join(row.conj_forms[:4]),
                ),
            )
        self.parent.status_var.set(f"Vocabulary search returned {len(self.rows)} rows.")

    def selected_entry(self):
        selection = self.tree.selection()
        if not selection:
            return None
        return self.rows[int(selection[0])]

    def selected_word(self, target="lemma"):
        entry = self.selected_entry()
        if entry is None:
            return ""
        return entry.surfaces[0] if target == "surface" and entry.surfaces else entry.lemma

    def open_kwic_for_selection(self, target):
        word = self.selected_word(target)
        if not word:
            return
        self.parent.term_var.set(word)
        self.parent.kwic_target_var.set("surface" if target == "surface" else "lemma")
        self.parent.context_mode_var.set("Tokens")
        self.parent.run_search()

    def copy_selection(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.copy_to_clipboard(word)

    def add_to_codebook(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.add_vocabulary_word_to_codebook(word)

    def add_to_exclude(self):
        word = self.selected_word("lemma")
        if word:
            self.parent.add_vocabulary_word_to_exclude_list(word)

    def add_join_candidate(self):
        word = self.selected_word("surface")
        if word:
            self.parent.add_vocabulary_join_candidate(word)

    def show_menu(self, event):
        item_id = self.tree.identify_row(event.y)
        if item_id:
            self.tree.selection_set(item_id)
            self.menu.tk_popup(event.x_root, event.y_root)

    def show_stats(self):
        scoped = self.parent.analysis_pages() or self.parent.pages
        VocabularyStatsWindow(self, vocabulary_statistics(scoped, self.selected_pos()))

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save vocabulary CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["lemma", "surface_forms", "kh_pos", "raw_pos", "tf", "df", "conj_types", "conj_forms"])
            for row in self.rows:
                writer.writerow(
                    [
                        row.lemma,
                        "; ".join(row.surfaces),
                        row.pos_kh,
                        "; ".join(row.pos_raw),
                        row.tf,
                        row.df,
                        "; ".join(row.conj_types),
                        "; ".join(row.conj_forms),
                    ]
                )


class VocabularyStatsWindow(tk.Toplevel):
    def __init__(self, parent, stats):
        super().__init__(parent)
        self.title("Vocabulary statistics")
        qtheme.dialog_size(self, 900, 760, 700, 420)
        self.stats = stats
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        top = ttk.Frame(self, padding=10)
        top.pack(fill=tk.X)
        metrics = [
            ("Total tokens", self.stats["total_tokens"]),
            ("Total types", self.stats["total_types"]),
            ("Analyzed tokens", self.stats["analyzed_tokens"]),
            ("Analyzed types", self.stats["analyzed_types"]),
        ]
        for label, value in metrics:
            ttk.Label(top, text=f"{label}: {value}").pack(side=tk.LEFT, padx=(0, 18))
        canvas = tk.Canvas(self, background="white")
        canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        canvas.after(100, lambda: self.draw(canvas))

    def draw(self, canvas):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 600)
        height = max(canvas.winfo_height(), 380)
        data = self.stats["tf_df"]
        if not data:
            canvas.create_text(20, 20, anchor=tk.NW, text="No vocabulary data.")
            return
        max_tf = max(tf for _term, _pos, tf, _df in data) or 1
        max_df = max(df for _term, _pos, _tf, df in data) or 1
        canvas.create_text(20, 20, anchor=tk.NW, text="TF-DF scatter")
        canvas.create_line(60, height - 50, width - 30, height - 50, fill="#444")
        canvas.create_line(60, 50, 60, height - 50, fill="#444")
        for _term, _pos, tf, df in data[:2500]:
            x = 60 + (df / max_df) * (width - 100)
            y = height - 50 - (tf / max_tf) * (height - 110)
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#4e79a7", outline="")


class KWICSettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Concordance settings (KWIC)")
        self.pos_vars = {}
        qtheme.dialog_size(self, 560, 620, 480, 420)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.apply)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Apply", style="Primary.TButton", command=self.apply).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Search and display", hint="What counts as a hit and how hits are shown.")
        basic.pack(fill=tk.X)
        grid = basic.body
        fields = [
            ("Search target", "target", self.parent.kwic_target_var, ["raw text", "surface", "lemma", "normalized", "POS", "conjugation type", "conjugation form"], "The text the term is matched against."),
            ("Search mode", "mode", self.parent.kwic_match_mode_var, ["literal", "regex", "complete match", "partial match", "forward match", "backward match"], "How the term must match."),
            ("Context kind", "context", self.parent.context_mode_var, ["Characters", "Tokens", "Sentence", "Paragraph", "Selected unit"], "How much text is shown around a hit."),
            ("Unit", "unit", self.parent.analysis_unit_var, ANALYSIS_UNIT_TYPES, "The piece of text searched as one item."),
            ("Sort", "sort", self.parent.kwic_sort_var, ["document order", "title", "author", "keyword", "L1", "L2", "L3", "L4", "L5", "R1", "R2", "R3", "R4", "R5"], "The order of the hits."),
        ]
        self.vars = {}
        for row, (label, key, parent_var, values, hint) in enumerate(fields):
            var = tk.StringVar(value=parent_var.get())
            self.vars[key] = var
            qtheme.field(
                grid, label,
                lambda row, var=var, values=values: ttk.Combobox(row, textvariable=var, values=values, state="readonly", width=24),
                hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel",
            ).pack(fill=tk.X, pady=qtheme.SP_XS)

        self.exclude_var = tk.BooleanVar(value=self.parent.exclude_references_var.get())
        ttk.Checkbutton(grid, text="Exclude references", variable=self.exclude_var, style="Card.TCheckbutton").pack(
            anchor="w", pady=(qtheme.SP_SM, 0)
        )

        advanced = qtheme.section(outer, "Advanced: word types (POS)", hint="POS = part of speech. Only hits whose word is one of the checked types are shown.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        pos_frame = advanced.body
        selected = set(self.parent.kwic_pos_filter or POS_CATEGORIES)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )

    def apply(self):
        self.parent.kwic_target_var.set(self.vars["target"].get())
        self.parent.kwic_match_mode_var.set(self.vars["mode"].get())
        self.parent.context_mode_var.set(self.vars["context"].get())
        self.parent.analysis_unit_var.set(self.vars["unit"].get())
        self.parent.kwic_sort_var.set(self.vars["sort"].get())
        self.parent.exclude_references_var.set(self.exclude_var.get())
        self.parent.kwic_pos_filter = [pos for pos, var in self.pos_vars.items() if var.get()]
        self.destroy()


class FrequencyWindow(tk.Toplevel):
    def __init__(self, parent, title, rows):
        super().__init__(parent)
        self.title(f"Term frequency - {title}")
        self.rows = rows
        qtheme.dialog_size(self, 520, 760, 420, 360)
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Label(self, text=title, style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")

        tree = qtheme.table(
            self, ("rank", "term", "frequency", "df"),
            headings={"rank": "#", "term": "Term", "frequency": "Frequency", "df": "DF (cases)"},
            widths={"rank": 50, "term": 300, "frequency": 120, "df": 90},
        )
        self.tree = tree
        tree.column("rank", anchor=tk.CENTER)
        tree.column("frequency", anchor=tk.E)
        tree.column("df", anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, row in enumerate(self.rows, start=1):
            term, frequency = row[0], row[1]
            df = row[2] if len(row) > 2 else ""
            tree.insert("", tk.END, values=(rank, term, frequency, df))
        qtheme.restripe(tree)

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(
            title="Save term frequency CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["rank", "term", "frequency", "df_cases"])
            for rank, row in enumerate(self.rows, start=1):
                writer.writerow([rank, row[0], row[1], row[2] if len(row) > 2 else ""])


class CollocateWindow(tk.Toplevel):
    def __init__(self, parent, term, target_count, rows):
        super().__init__(parent)
        self.title(f"Collocates - {term}")
        self.rows = rows
        qtheme.dialog_size(self, 620, 760, 420, 360)
        self._build_ui(term, target_count)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, term, target_count):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Label(self, text=f"{term}: {target_count} hits", style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")
        tree = qtheme.table(self, ("rank", "term", "frequency"),
                            headings={"rank": "#", "term": "Collocate", "frequency": "Frequency"},
                            widths={"rank": 50, "term": 360, "frequency": 120})
        tree.column("rank", anchor=tk.CENTER)
        tree.column("frequency", anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, (term, frequency) in enumerate(self.rows, start=1):
            tree.insert("", tk.END, values=(rank, term, frequency))
        qtheme.restripe(tree)


class KeywordComparisonWindow(tk.Toplevel):
    def __init__(self, parent, title, rows):
        super().__init__(parent)
        self.title(f"Subcorpus keywords - {title}")
        self.rows = rows
        qtheme.dialog_size(self, 780, 760, 560, 360)
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Label(self, text=title, style="Heading.TLabel", padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0)).pack(anchor="w")
        ttk.Label(self, text="Log likelihood: how strongly a word stands out in this scope against the rest (higher = more distinctive). Ratio: its relative frequency in the scope divided by that in the rest.",
                  style="Hint.TLabel", wraplength=720, padding=(qtheme.SP_MD, 0)).pack(anchor="w")
        columns = ("rank", "term", "focus", "reference", "ll", "ratio")
        tree = qtheme.table(
            self, columns,
            headings={"rank": "#", "term": "Keyword", "focus": "Focus", "reference": "Reference",
                      "ll": "Log likelihood", "ratio": "Ratio"},
            widths={"rank": 50, "term": 260, "focus": 90, "reference": 90, "ll": 120, "ratio": 90},
        )
        tree.column("rank", anchor=tk.CENTER)
        for column in ("focus", "reference", "ll", "ratio"):
            tree.column(column, anchor=tk.E)
        tree.container.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=(qtheme.SP_SM, qtheme.SP_MD))
        for rank, (term, focus, reference, score, ratio) in enumerate(self.rows, start=1):
            tree.insert("", tk.END, values=(rank, term, focus, reference, f"{score:.3f}", f"{ratio:.3f}"))
        qtheme.restripe(tree)


class TXTImportSettingsWindow(tk.Toplevel):
    TAGS = ["H1", "H2", "H3", "H4", "H5"]

    def __init__(self, parent, paths):
        super().__init__(parent)
        self.parent = parent
        self.paths = [Path(path) for path in paths]
        self.title("TXT corpus tags")
        self.body_vars = {}
        qtheme.dialog_size(self, 980, 780, 640, 420)
        self._build_ui()
        self.refresh_sample()
        qtheme.bind_keys(self, self.destroy, primary=self.apply)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Add TXT", style="Primary.TButton", command=self.apply).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        top = ttk.Frame(outer)
        top.pack(fill=tk.X)
        ttk.Label(top, text=f"{len(self.paths)} TXT file(s) selected", style="Heading.TLabel").pack(side=tk.LEFT)
        self.encoding_var = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.encoding_var, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_LG, 0))

        basic = qtheme.section(outer, "Tags", hint="A tag is a line that starts with the tag name in the file, e.g. H1 = a top-level heading.")
        basic.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        self.date_tag_var = tk.StringVar(value=DEFAULT_TXT_PARSE_SETTINGS["date_tag"])
        qtheme.field(
            basic.body, "Date tag",
            lambda row: ttk.Combobox(row, textvariable=self.date_tag_var, values=self.TAGS, state="readonly", width=8),
            hint="Line that holds the date.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        self.title_tag_var = tk.StringVar(value=DEFAULT_TXT_PARSE_SETTINGS["title_tag"])
        qtheme.field(
            basic.body, "Title tag",
            lambda row: ttk.Combobox(row, textvariable=self.title_tag_var, values=self.TAGS, state="readonly", width=8),
            hint="Line that holds the title.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        body_row = ttk.Frame(basic.body, style="Card.TFrame")
        body_row.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        ttk.Label(body_row, text="Body tags", style="CardMuted.TLabel", width=18, anchor="w").pack(side=tk.LEFT)
        defaults = set(DEFAULT_TXT_PARSE_SETTINGS["body_tags"])
        for tag in self.TAGS:
            var = tk.BooleanVar(value=tag in defaults)
            self.body_vars[tag] = var
            ttk.Checkbutton(body_row, text=tag, variable=var, command=self.refresh_sample, style="Card.TCheckbutton").pack(
                side=tk.LEFT, padx=(0, qtheme.SP_MD)
            )
        self.date_tag_var.trace_add("write", lambda *_args: self.refresh_sample())
        self.title_tag_var.trace_add("write", lambda *_args: self.refresh_sample())

        preview = qtheme.section(outer, "Preview", hint="The first documents as they will be parsed.")
        preview.pack(fill=tk.BOTH, expand=True, pady=(qtheme.SP_MD, 0))
        self.sample_tree = qtheme.table(preview.body, ("date", "title", "body"),
                                        headings={"date": "Date", "title": "Title", "body": "Body sample"},
                                        widths={"date": 100, "title": 300, "body": 520}, height=6)
        self.sample_tree.container.pack(fill=tk.BOTH, expand=True)

        advanced = qtheme.section(outer, "Advanced: text sample", hint="The beginning of the file as read, to check the encoding and the tags.")
        advanced.pack(fill=tk.BOTH, expand=True, pady=(qtheme.SP_MD, 0))
        raw_frame = advanced.body
        self.raw_text = tk.Text(raw_frame, height=6, wrap=tk.WORD)
        raw_scroll = ttk.Scrollbar(raw_frame, orient=tk.VERTICAL, command=self.raw_text.yview)
        self.raw_text.configure(yscrollcommand=raw_scroll.set)
        self.raw_text.grid(row=0, column=0, sticky="nsew")
        raw_scroll.grid(row=0, column=1, sticky="ns")
        raw_frame.rowconfigure(0, weight=1)
        raw_frame.columnconfigure(0, weight=1)

    def settings(self):
        return normalize_txt_parse_settings(
            {
                "date_tag": self.date_tag_var.get(),
                "title_tag": self.title_tag_var.get(),
                "body_tags": [tag for tag, var in self.body_vars.items() if var.get()],
            }
        )

    def refresh_sample(self):
        if not hasattr(self, "sample_tree"):
            return
        for item in self.sample_tree.get_children():
            self.sample_tree.delete(item)
        path = self.paths[0]
        try:
            samples = txt_corpus_samples(path, self.settings(), limit=8)
            raw_text_value, encoding_label = decode_text_file(path)
            raw = raw_text_value[:4000]
        except Exception as exc:
            samples = [{"date": "", "title": "Parse failed", "body": str(exc)}]
            raw = ""
            encoding_label = "unknown"
        self.encoding_var.set(f"Detected encoding: {encoding_label}")
        for sample in samples:
            self.sample_tree.insert("", tk.END, values=(sample["date"], sample["title"], sample["body"]))
        qtheme.restripe(self.sample_tree)
        self.raw_text.delete("1.0", tk.END)
        self.raw_text.insert("1.0", raw)

    def apply(self):
        settings = self.settings()
        if not settings["body_tags"]:
            messagebox.showwarning("No body tags", "Select at least one body tag.", parent=self)
            return
        self.parent.add_txt_paths_with_settings(self.paths, settings)
        self.destroy()


class MetadataWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Metadata management")
        qtheme.dialog_size(self, 900, 760, 700, 420)
        self.rows = []
        self.selected_key = None
        self._build_ui()
        self.refresh()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        table_frame = ttk.Frame(main)
        main.add(table_frame, weight=3)

        columns = ("filename", "date", "title", "author", "pages", "body")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        self.tree.heading("filename", text="Filename")
        self.tree.heading("date", text="Date")
        self.tree.heading("title", text="Publication name")
        self.tree.heading("author", text="Author")
        self.tree.heading("pages", text="Indexed pages")
        self.tree.heading("body", text="Body")
        self.tree.column("filename", width=170, anchor=tk.W)
        self.tree.column("date", width=80, anchor=tk.W)
        self.tree.column("title", width=180, anchor=tk.W)
        self.tree.column("author", width=140, anchor=tk.W)
        self.tree.column("pages", width=90, anchor=tk.E)
        self.tree.column("body", width=240, anchor=tk.W)
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        x_scroll = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=scroll.set, xscrollcommand=x_scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        edit_frame = ttk.Frame(main, padding=10)
        main.add(edit_frame, weight=2)
        # Set after the window is mapped: the table's requested width would otherwise decide the split.
        self.after_idle(lambda: main.sashpos(0, 560))

        ttk.Label(edit_frame, text="Publication name").pack(anchor=tk.W)
        self.title_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.title_var).pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Author").pack(anchor=tk.W)
        self.author_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.author_var).pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Date").pack(anchor=tk.W)
        self.date_var = tk.StringVar()
        ttk.Entry(edit_frame, textvariable=self.date_var, state="readonly").pack(fill=tk.X, pady=(4, 12))

        ttk.Label(edit_frame, text="Body preview").pack(anchor=tk.W)
        self.body_text = tk.Text(edit_frame, height=8, width=34, wrap=tk.WORD)
        self.body_text.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        ttk.Button(edit_frame, text="Apply to document", style="Primary.TButton", command=self.apply_metadata).pack(anchor=tk.W)
        ttk.Button(edit_frame, text="Refresh", command=self.refresh).pack(anchor=tk.W, pady=(8, 0))

        self.status_var = tk.StringVar(value="")
        ttk.Label(edit_frame, textvariable=self.status_var, wraplength=320).pack(fill=tk.X, pady=(16, 0))

    def refresh(self):
        self.rows = self.parent.document_metadata_rows()
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, row in enumerate(self.rows):
            self.tree.insert(
                "",
                tk.END,
                iid=str(index),
                values=(row["filename"], row["date"], row["title"], row["author"], row["pages"], row["body_preview"]),
            )

    def on_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        row = self.rows[int(selection[0])]
        self.selected_key = row["metadata_key"]
        self.title_var.set(row["title"])
        self.author_var.set(row["author"])
        self.date_var.set(row["date"])
        self.body_text.delete("1.0", tk.END)
        self.body_text.insert("1.0", row["body_preview"])
        self.status_var.set(row["filename"])

    def apply_metadata(self):
        if not self.selected_key:
            messagebox.showwarning("No document selected", "Select a document first.", parent=self)
            return
        updated = self.parent.set_document_metadata(
            self.selected_key,
            self.title_var.get(),
            self.author_var.get(),
        )
        self.refresh()
        self.status_var.set(f"Updated {updated} indexed pages.")


class CompoundCandidateWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Compound candidates")
        qtheme.dialog_size(self, 980, 760, 760, 420)
        self.candidates = []
        self.item_indexes = {}
        self.pos_vars = {}
        self._build_ui()
        self.refresh_candidates()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Add all visible", command=self.add_all).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Add selected to join words", command=self.add_selected, style="Primary.TButton").pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        controls = ttk.Frame(self, padding=8)
        controls.pack(fill=tk.X)

        ttk.Label(controls, text="Min count").pack(side=tk.LEFT)
        self.min_count_var = tk.IntVar(value=2)
        ttk.Spinbox(controls, from_=1, to=100, increment=1, textvariable=self.min_count_var, width=5).pack(
            side=tk.LEFT,
            padx=(6, 12),
        )

        ttk.Label(controls, text="Limit").pack(side=tk.LEFT)
        self.limit_var = tk.IntVar(value=200)
        ttk.Spinbox(controls, from_=20, to=2000, increment=20, textvariable=self.limit_var, width=6).pack(
            side=tk.LEFT,
            padx=(6, 12),
        )

        ttk.Button(controls, text="Refresh", command=self.refresh_candidates).pack(side=tk.LEFT)

        pos_frame = ttk.LabelFrame(self, text="Word types", padding=8)
        pos_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        selected = {"Noun", "Proper noun", "Verb", "Adjective"}
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(pos_frame, text=pos, variable=var).grid(
                row=index // 5,
                column=index % 5,
                sticky=tk.W,
                padx=(0, 14),
                pady=2,
            )

        columns = ("joined", "parts", "count", "score", "left_count", "right_count")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("joined", text="Compound")
        self.tree.heading("parts", text="Join rule parts")
        self.tree.heading("count", text="Pair count")
        self.tree.heading("score", text="Association")
        self.tree.heading("left_count", text="Left freq")
        self.tree.heading("right_count", text="Right freq")
        self.tree.column("joined", width=220, anchor=tk.W)
        self.tree.column("parts", width=260, anchor=tk.W)
        self.tree.column("count", width=90, anchor=tk.E)
        self.tree.column("score", width=100, anchor=tk.E)
        self.tree.column("left_count", width=90, anchor=tk.E)
        self.tree.column("right_count", width=90, anchor=tk.E)

        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))

    def selected_pos(self):
        return [pos for pos, var in self.pos_vars.items() if var.get()]

    def refresh_candidates(self):
        pos_filter = self.selected_pos()
        if not pos_filter:
            messagebox.showwarning("No word types", "Select at least one word type.", parent=self)
            return
        try:
            self.candidates = compound_candidates(
                self.parent.pages,
                limit=max(1, int(self.limit_var.get())),
                min_count=max(1, int(self.min_count_var.get())),
                pos_filter=pos_filter,
                excluded_words=self.parent.exclude_words,
            )
        except RuntimeError as exc:
            messagebox.showerror("Tokenizer unavailable", str(exc), parent=self)
            return

        self.item_indexes = {}
        for item in self.tree.get_children():
            self.tree.delete(item)
        for index, candidate in enumerate(self.candidates):
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(
                    candidate.joined,
                    " ".join(candidate.parts),
                    candidate.count,
                    f"{candidate.score:.3f}",
                    candidate.left_count,
                    candidate.right_count,
                ),
            )
            self.item_indexes[item_id] = index

    def selected_candidates(self):
        selected = []
        for item in self.tree.selection():
            index = self.item_indexes.get(item)
            if index is not None:
                selected.append(self.candidates[index])
        return selected

    def add_selected(self):
        candidates = self.selected_candidates()
        if not candidates:
            messagebox.showwarning("No candidates selected", "Select one or more candidate rows.", parent=self)
            return
        self.parent.add_join_rules(candidates)

    def add_all(self):
        if not self.candidates:
            messagebox.showwarning("No candidates", "Refresh candidates first.", parent=self)
            return
        self.parent.add_join_rules(self.candidates)


class CrossrefWindow(tk.Toplevel):
    def __init__(self, parent, totals, per_document, examples):
        super().__init__(parent)
        self.title("Crossref")
        qtheme.dialog_size(self, 1000, 760, 800, 420)
        self.totals = totals
        self.per_document = per_document
        self.examples = examples
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export CSV…", command=self.export_csv).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        toolbar = ttk.Frame(self, padding=qtheme.SP_MD)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text="Citation name frequencies from reference sections", style="Heading.TLabel").pack(side=tk.LEFT)

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        totals_frame = ttk.Frame(notebook)
        docs_frame = ttk.Frame(notebook)
        examples_frame = ttk.Frame(notebook)
        notebook.add(totals_frame, text="Totals")
        notebook.add(docs_frame, text="Per Document")
        notebook.add(examples_frame, text="Examples")

        self.total_tree = ttk.Treeview(totals_frame, columns=("name", "frequency"), show="headings")
        self.total_tree.heading("name", text="Name")
        self.total_tree.heading("frequency", text="Frequency")
        self.total_tree.column("name", width=360, anchor=tk.W)
        self.total_tree.column("frequency", width=120, anchor=tk.E)
        self.total_tree.pack(fill=tk.BOTH, expand=True)
        for name, count in self.totals.most_common():
            self.total_tree.insert("", tk.END, values=(name, count))

        doc_columns = ("document", "name", "frequency")
        self.doc_tree = ttk.Treeview(docs_frame, columns=doc_columns, show="headings")
        self.doc_tree.heading("document", text="Document")
        self.doc_tree.heading("name", text="Name")
        self.doc_tree.heading("frequency", text="Frequency")
        self.doc_tree.column("document", width=360, anchor=tk.W)
        self.doc_tree.column("name", width=260, anchor=tk.W)
        self.doc_tree.column("frequency", width=100, anchor=tk.E)
        self.doc_tree.pack(fill=tk.BOTH, expand=True)
        for document in sorted(self.per_document):
            for name, count in self.per_document[document].most_common():
                self.doc_tree.insert("", tk.END, values=(document, name, count))

        example_columns = ("name", "example")
        self.example_tree = ttk.Treeview(examples_frame, columns=example_columns, show="headings")
        self.example_tree.heading("name", text="Name")
        self.example_tree.heading("example", text="Reference snippet")
        self.example_tree.column("name", width=220, anchor=tk.W)
        self.example_tree.column("example", width=700, anchor=tk.W)
        self.example_tree.pack(fill=tk.BOTH, expand=True)
        for name in sorted(self.examples):
            for example in self.examples[name]:
                self.example_tree.insert("", tk.END, values=(name, example))

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save Crossref CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["section", "document", "name", "frequency", "example"])
            for name, count in self.totals.most_common():
                writer.writerow(["total", "", name, count, ""])
            for document in sorted(self.per_document):
                for name, count in self.per_document[document].most_common():
                    writer.writerow(["document", document, name, count, ""])
            for name in sorted(self.examples):
                for example in self.examples[name]:
                    writer.writerow(["example", "", name, "", example])


class TermFrequencySettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Term frequency settings")
        self.pos_vars = {}
        qtheme.dialog_size(self, 620, 740, 560, 420)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.show_frequency)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Show frequency", style="Primary.TButton", command=self.show_frequency).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Basic", hint="What to count and how to show it.")
        basic.pack(fill=tk.X)
        self.analysis_level_var = tk.StringVar(value=self.parent.analysis_level_var.get())
        self.top_terms_var = tk.IntVar(value=self.parent.top_terms_var.get())
        self.frequency_mode_var = tk.StringVar(value=self.parent.frequency_mode_var.get())
        qtheme.field(
            basic.body, "Analyze level",
            lambda row: ttk.Combobox(row, textvariable=self.analysis_level_var, values=["Corpus", "Selected document"], state="readonly", width=22),
            hint="Whole corpus, or the selected source.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        qtheme.field(
            basic.body, "Top terms",
            lambda row: ttk.Spinbox(row, from_=10, to=1000, increment=10, textvariable=self.top_terms_var, width=10),
            hint="How many terms are listed.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        qtheme.field(
            basic.body, "Frequency mode",
            lambda row: ttk.Combobox(row, textvariable=self.frequency_mode_var, values=["Term frequency", "Document/unit frequency", "By POS"], state="readonly", width=22),
            hint="Occurrences, or in how many units the term appears.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)

        self.content_words_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(basic.body, text="Content words only", variable=self.content_words_var,
                        command=self.select_content_from_toggle, style="Card.TCheckbutton").pack(anchor="w", pady=(qtheme.SP_SM, 0))
        types = qtheme.section(basic.body, "Word types from tokenizer", hint="Tick the word types (part of speech) to count.")
        types.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        selected = set(self.parent.termfreq_pos_filter or DEFAULT_TERM_FREQUENCY_POS)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(types.body, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )
        pos_buttons = ttk.Frame(types.body, style="Card.TFrame")
        pos_buttons.grid(row=len(POS_CATEGORIES) // 3 + 1, column=0, columnspan=3, sticky=tk.W, pady=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="Content words", command=self.select_content_pos).pack(side=tk.LEFT)
        ttk.Button(pos_buttons, text="All", command=self.select_all_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="None", command=self.clear_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))

        advanced = qtheme.section(outer, "Advanced", hint="Rarely needed: the unit and the raw extracted words.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        self.analysis_unit_var = tk.StringVar(value=self.parent.analysis_unit_var.get())
        qtheme.field(
            advanced.body, "Analysis unit",
            lambda row: ttk.Combobox(row, textvariable=self.analysis_unit_var, values=ANALYSIS_UNIT_TYPES, state="readonly", width=22),
            hint="The piece of text counted as one unit.", hint_style="CardHint.TLabel", style="CardMuted.TLabel",
        ).pack(fill=tk.X, pady=qtheme.SP_XS)
        self.all_words_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(advanced.body, text="All extracted words (including those not in the word types above)",
                        variable=self.all_words_var, style="Card.TCheckbutton").pack(anchor="w", pady=(qtheme.SP_SM, 0))

    def select_content_pos(self):
        selected = set(DEFAULT_TERM_FREQUENCY_POS)
        for pos, var in self.pos_vars.items():
            var.set(pos in selected)

    def select_all_pos(self):
        for var in self.pos_vars.values():
            var.set(True)

    def clear_pos(self):
        for var in self.pos_vars.values():
            var.set(False)

    def settings(self):
        return {
            "analysis_level": self.analysis_level_var.get(),
            "analysis_unit": self.analysis_unit_var.get(),
            "frequency_mode": self.frequency_mode_var.get(),
            "all_words": self.all_words_var.get(),
            "top_terms": int(self.top_terms_var.get()),
            "pos_filter": [pos for pos, var in self.pos_vars.items() if var.get()],
        }

    def select_content_from_toggle(self):
        if self.content_words_var.get():
            self.select_content_pos()

    def show_frequency(self):
        settings = self.settings()
        if not settings["pos_filter"]:
            messagebox.showwarning("No word types", "Select at least one tokenizer word type.", parent=self)
            return
        self.destroy()
        self.parent.build_term_frequency(settings)


class CooccurrenceSettingsWindow(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Co-occurrence network settings (QWIK)")
        self.pos_vars = {}
        qtheme.dialog_size(self, 860, 780, 720, 480)
        self.resizable(True, True)
        self._build_ui()
        qtheme.bind_keys(self, self.destroy, primary=self.create_network)
        self.transient(parent)
        self.grab_set()

    def _build_ui(self):
        actions = qtheme.button_bar(self)
        ttk.Button(actions, text="Create network", style="Primary.TButton", command=self.create_network).pack(side=tk.RIGHT)
        ttk.Button(actions, text="Cancel", command=self.destroy).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        body = qtheme.ScrollableFrame(self)
        body.pack(fill=tk.BOTH, expand=True)
        outer = ttk.Frame(body.inner, padding=qtheme.SP_MD)
        outer.pack(fill=tk.BOTH, expand=True)

        basic = qtheme.section(outer, "Basic", hint="Which words are linked, and how strong a link must be.")
        basic.pack(fill=tk.X)
        self.analysis_level_var = tk.StringVar(value=self.parent.analysis_level_var.get())
        self.metric_var = tk.StringVar(value=self.parent.cooc_metric_var.get())
        self.unit_var = tk.StringVar(value=self.parent.cooc_unit_var.get())
        self.numeric_vars = {}

        def combo(key_var, values, width=22):
            return lambda row: ttk.Combobox(row, textvariable=key_var, values=values, state="readonly", width=width)

        def spin(key, label, value, from_value, to_value, increment):
            var = tk.DoubleVar(value=value) if isinstance(value, float) else tk.IntVar(value=value)
            self.numeric_vars[key] = var
            return lambda row: ttk.Spinbox(row, from_=from_value, to=to_value, increment=increment, textvariable=var, width=10)

        basic_rows = [
            ("Analyze level", combo(self.analysis_level_var, ["Corpus", "Selected document"]), "Whole corpus, or the selected source."),
            ("Metric", combo(self.metric_var, COOCCURRENCE_METRICS), "How the link strength is calculated."),
            ("Co-occurrence unit", combo(self.unit_var, ["Sliding window"] + ANALYSIS_UNIT_TYPES), "Where two words count as close."),
            ("Top terms", spin("top_terms", "Top terms", self.parent.top_terms_var.get(), 10, 500, 10), "Number of words in the network."),
            ("Visible edges", spin("top_edges", "Visible edges", self.parent.top_edges_var.get(), 10, 2000, 10), "Strongest links to draw."),
            ("Min co-occurrences", spin("min_cooccurrences", "Min co-occurrences", self.parent.min_cooc_var.get(), 1, 100, 1), "A pair must occur together at least this often."),
            ("Min score", spin("min_score", "Min score", self.parent.min_jaccard_var.get(), -10.0, 10.0, 0.01), "Lowest link strength to draw."),
        ]
        for label, factory, hint in basic_rows:
            qtheme.field(basic.body, label, factory, hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(
                fill=tk.X, pady=qtheme.SP_XS
            )
        types = qtheme.section(basic.body, "Word types from tokenizer", hint="Tick the word types (part of speech) to link.")
        types.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        selected = set(self.parent.cooc_pos_filter or DEFAULT_COOCCURRENCE_POS)
        for index, pos in enumerate(POS_CATEGORIES):
            var = tk.BooleanVar(value=pos in selected)
            self.pos_vars[pos] = var
            ttk.Checkbutton(types.body, text=pos, variable=var, style="Card.TCheckbutton").grid(
                row=index // 3, column=index % 3, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )
        pos_buttons = ttk.Frame(types.body, style="Card.TFrame")
        pos_buttons.grid(row=len(POS_CATEGORIES) // 3 + 1, column=0, columnspan=3, sticky=tk.W, pady=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="Content words", command=self.select_content_pos).pack(side=tk.LEFT)
        ttk.Button(pos_buttons, text="All", command=self.select_all_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))
        ttk.Button(pos_buttons, text="None", command=self.clear_pos).pack(side=tk.LEFT, padx=(qtheme.SP_SM, 0))

        advanced = qtheme.section(outer, "Advanced", hint="Frequency limits, layout and display. Change only with a reason.")
        advanced.pack(fill=tk.X, pady=(qtheme.SP_MD, 0))
        rare_rows = [
            ("Min term frequency", spin("min_term_count", "", self.parent.min_term_count_var.get(), 1, 500, 1), "Words rarer than this are left out."),
            ("Max term frequency", spin("max_term_count", "", self.parent.max_term_count_var.get(), 0, 100000, 10), "0 = no limit."),
            ("Min unit frequency", spin("min_unit_count", "", self.parent.min_unit_count_var.get(), 1, 100000, 1), "Units in which a word must occur."),
            ("Max unit frequency", spin("max_unit_count", "", self.parent.max_unit_count_var.get(), 0, 100000, 10), "0 = no limit."),
            ("Ignore most frequent terms", spin("ignore_top_terms", "", self.parent.ignore_top_terms_var.get(), 0, 500, 1), "Skip this many of the most frequent words."),
            ("Max term coverage %", spin("max_term_percent", "", self.parent.max_term_percent_var.get(), 1.0, 100.0, 5.0), "Drop words found in more than this share of units."),
            ("Window size", spin("window_size", "", self.parent.cooc_window_var.get(), 20, 1000, 20), "Tokens per window (sliding window unit)."),
        ]
        for label, factory, hint in rare_rows:
            qtheme.field(advanced.body, label, factory, hint=hint, hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(
                fill=tk.X, pady=qtheme.SP_XS
            )
        network = qtheme.section(advanced.body, "Network display", hint="Colours and drawing options.")
        network.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        self.color_mode_var = tk.StringVar(value=self.parent.network_color_mode_var.get())
        qtheme.field(network.body, "Colour / grouping",
                     combo(self.color_mode_var, NETWORK_COLOR_MODES, width=28), hint="How nodes are coloured.",
                     hint_style="CardHint.TLabel", style="CardMuted.TLabel").pack(fill=tk.X, pady=qtheme.SP_XS)
        self.edge_width_var = tk.BooleanVar(value=self.parent.network_edge_width_var.get())
        self.edge_labels_var = tk.BooleanVar(value=self.parent.network_edge_labels_var.get())
        self.mst_highlight_var = tk.BooleanVar(value=self.parent.network_mst_highlight_var.get())
        self.mst_only_var = tk.BooleanVar(value=self.parent.network_mst_only_var.get())
        self.small_nodes_var = tk.BooleanVar(value=self.parent.network_small_nodes_var.get())
        checks = [
            ("Strong edges are thicker", self.edge_width_var), ("Show edge coefficients", self.edge_labels_var),
            ("Highlight Prim minimum spanning tree", self.mst_highlight_var), ("Draw MST only", self.mst_only_var),
            ("Use small circles for nodes", self.small_nodes_var),
        ]
        checks_frame = ttk.Frame(network.body, style="Card.TFrame")
        checks_frame.pack(fill=tk.X, pady=(qtheme.SP_SM, 0))
        for index, (text, var) in enumerate(checks):
            ttk.Checkbutton(checks_frame, text=text, variable=var, style="Card.TCheckbutton").grid(
                row=index // 2, column=index % 2, sticky=tk.W, padx=(0, qtheme.SP_LG), pady=qtheme.SP_XS
            )

    def select_content_pos(self):
        selected = set(DEFAULT_COOCCURRENCE_POS)
        for pos, var in self.pos_vars.items():
            var.set(pos in selected)

    def select_all_pos(self):
        for var in self.pos_vars.values():
            var.set(True)

    def clear_pos(self):
        for var in self.pos_vars.values():
            var.set(False)

    def settings(self):
        pos_filter = [pos for pos, var in self.pos_vars.items() if var.get()]
        return {
            "analysis_level": self.analysis_level_var.get(),
            "metric": self.metric_var.get(),
            "unit": self.unit_var.get(),
            "top_terms": int(self.numeric_vars["top_terms"].get()),
            "top_edges": int(self.numeric_vars["top_edges"].get()),
            "min_score": float(self.numeric_vars["min_score"].get()),
            "min_cooccurrences": int(self.numeric_vars["min_cooccurrences"].get()),
            "min_term_count": int(self.numeric_vars["min_term_count"].get()),
            "max_term_count": int(self.numeric_vars["max_term_count"].get()),
            "min_unit_count": int(self.numeric_vars["min_unit_count"].get()),
            "max_unit_count": int(self.numeric_vars["max_unit_count"].get()),
            "ignore_top_terms": int(self.numeric_vars["ignore_top_terms"].get()),
            "max_term_percent": float(self.numeric_vars["max_term_percent"].get()),
            "window_size": int(self.numeric_vars["window_size"].get()),
            "pos_filter": pos_filter,
            "color_mode": self.color_mode_var.get(),
            "edge_width": bool(self.edge_width_var.get()),
            "edge_labels": bool(self.edge_labels_var.get()),
            "mst_highlight": bool(self.mst_highlight_var.get()),
            "mst_only": bool(self.mst_only_var.get()),
            "small_nodes": bool(self.small_nodes_var.get()),
        }

    def create_network(self):
        settings = self.settings()
        if not settings["pos_filter"]:
            messagebox.showwarning("No word types", "Select at least one tokenizer word type.", parent=self)
            return
        self.destroy()
        self.parent.build_cooccurrence_network(settings)


class CodeFrequencyWindow(tk.Toplevel):
    def __init__(self, parent, title, table, code_names, codebook_format=None):
        super().__init__(parent)
        self.title(f"Code frequency - {title}")
        qtheme.dialog_size(self, 900, 760, 640, 420)
        self.table = table
        self.code_names = list(code_names)
        self.codebook_format = codebook_format or qcoding.LIST_FORMAT
        self._build_ui(title)
        qtheme.bind_keys(self, self.destroy)

    @property
    def is_list(self):
        return self.codebook_format == qcoding.LIST_FORMAT

    def _percent(self, count):
        return f"{self.table.percent(count):.2f}%"

    def _percent_number(self, count):
        return f"{self.table.percent(count):.2f}"

    def _sorted_codes(self):
        """Codes in codebook order (the order of the codebook file or project)."""
        return list(self.code_names)

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        ttk.Button(footer, text="Export per document CSV…", command=self.export_per_document_csv).pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        ttk.Button(footer, text="Export totals CSV…", command=self.export_totals_csv).pack(
            side=tk.RIGHT, padx=(0, qtheme.SP_SM))

        toolbar = ttk.Frame(self, padding=(qtheme.SP_MD, qtheme.SP_MD, qtheme.SP_MD, 0))
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=title, style="Heading.TLabel").pack(side=tk.LEFT)
        ttk.Label(toolbar, text=f"N = {self.table.total_units}", style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))
        note = getattr(self.table, "note", "")
        if note:
            ttk.Label(toolbar, text=note, style="Muted.TLabel").pack(side=tk.LEFT, padx=(qtheme.SP_MD, 0))

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_MD, pady=qtheme.SP_MD)

        totals_frame = ttk.Frame(notebook)
        docs_frame = ttk.Frame(notebook)
        notebook.add(totals_frame, text="Units by code")
        notebook.add(docs_frame, text="Per document")

        columns = ("code", "units", "percent", "hits") if self.is_list else ("code", "units", "percent")
        headings = {"code": "Code", "units": "Units", "percent": "Percent", "hits": "Hits"}
        widths = {"code": 380, "units": 110, "percent": 110, "hits": 110}
        self.total_tree = qtheme.table(totals_frame, columns, headings=headings, widths=widths, height=12)
        for column in columns:
            self.total_tree.column(column, anchor=tk.W if column == "code" else tk.E)
        self.total_tree.container.pack(fill=tk.BOTH, expand=True)
        for code in self._sorted_codes():
            values = [code, self.table.unit_counts[code], self._percent(self.table.unit_counts[code])]
            if self.is_list:
                values.append(self.table.hit_counts[code])
            self.total_tree.insert("", tk.END, values=values)
        no_code_values = ["#no code", self.table.no_code_units, self._percent(self.table.no_code_units)]
        if self.is_list:
            no_code_values.append("")
        self.total_tree.insert("", tk.END, values=no_code_values)
        total_values = ["N of units", self.table.total_units, self._percent(self.table.total_units)]
        if self.is_list:
            total_values.append("")
        self.total_tree.insert("", tk.END, values=total_values)
        qtheme.restripe(self.total_tree)

        doc_columns = ["document"] + self.code_names
        doc_headings = {"document": "Document"}
        doc_headings.update({code: code for code in self.code_names})
        doc_widths = {"document": 280}
        doc_widths.update({code: 110 for code in self.code_names})
        self.doc_tree = qtheme.table(docs_frame, doc_columns, headings=doc_headings, widths=doc_widths, height=12)
        self.doc_tree.column("document", anchor=tk.W)
        for code in self.code_names:
            self.doc_tree.column(code, anchor=tk.E)
        self.doc_tree.container.pack(fill=tk.BOTH, expand=True)

        for document in sorted(self.table.document_units):
            counts = self._document_counts(document)
            self.doc_tree.insert("", tk.END, values=[document] + [counts[code] for code in self.code_names])
        qtheme.restripe(self.doc_tree)

    def _document_counts(self, document):
        source = self.table.document_hits if self.is_list else self.table.document_units
        return source.get(document, Counter())

    def export_totals_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save code totals CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            header = ["code", "units", "percent"] + (["total_hits"] if self.is_list else [])
            writer.writerow(header)
            for code in self._sorted_codes():
                row = [code, self.table.unit_counts[code], self._percent_number(self.table.unit_counts[code])]
                if self.is_list:
                    row.append(self.table.hit_counts[code])
                writer.writerow(row)
            row = ["#no code", self.table.no_code_units, self._percent_number(self.table.no_code_units)]
            writer.writerow(row + ([""] if self.is_list else []))
            row = ["N of units", self.table.total_units, self._percent_number(self.table.total_units)]
            writer.writerow(row + ([""] if self.is_list else []))

    def export_per_document_csv(self):
        output_path = filedialog.asksaveasfilename(title="Save per-document code CSV", defaultextension=".csv")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["document"] + self.code_names)
            for document in sorted(self.table.document_units):
                counts = self._document_counts(document)
                writer.writerow([document] + [counts[code] for code in self.code_names])


# ------------------------------------------------------------ KH Coder network units


KH_NETWORK_UNIT_TYPES = ("Sentence", "Paragraph", "H1", "H2", "H3", "H4", "H5", "Page", "Document")


def _kh_level(page):
    """Heading level of a page (1..5), 0 for text that is not under a heading."""
    kind = str(getattr(page, "unit_type", "") or "")
    return int(kind[1]) if len(kind) == 2 and kind[0] == "H" and kind[1] in "12345" else 0


def _kh_heading(page, level):
    return normalize_text(str(getattr(page, f"h{level}", "") or ""))


def _kh_japanese_sentences(text):
    """KH Coder: a sentence ends after 。 and at a line end; ！ ？ and ． do not split."""
    sentences, buffer = [], []
    for char in text:
        if char == "\n":
            if buffer:
                sentences.append("".join(buffer))
            buffer = []
            continue
        buffer.append(char)
        if char == "。":
            sentences.append("".join(buffer))
            buffer = []
    if buffer:
        sentences.append("".join(buffer))
    return [normalize_text(item) for item in sentences if normalize_text(item)]


def _kh_japanese_paragraphs(text):
    """KH Coder: each line is a paragraph."""
    return [normalize_text(line) for line in text.split("\n") if normalize_text(line)]


def _kh_document_key(page):
    """KH Coder's document is the source file: QWIK's TXT title headings do not start a new one."""
    return str(page.path.resolve())


def _kh_doc_items(doc_pages):
    """(kind, text, page) in document order: headings (own, and ancestors that have no page of
    their own, once each) and bodies."""
    items, seen = [], set()
    for page in doc_pages:
        level = _kh_level(page)
        if not level:
            items.append(("body", page.text, page))
            continue
        for ancestor in range(1, level):
            heading = _kh_heading(page, ancestor)
            key = tuple(_kh_heading(page, number) for number in range(1, ancestor + 1))
            if heading and key not in seen:
                seen.add(key)
                items.append(("heading", heading, page))
        seen.add(tuple(_kh_heading(page, number) for number in range(1, level + 1)))
        items.append(("heading", _kh_heading(page, level), page))
        items.append(("body", page.text, page))
    return [(kind, text, page) for kind, text, page in items if kind == "heading" or normalize_text(text)]


def _kh_qwik_sentences(page, text):
    """QWIK's sentence split for a page body (other languages)."""
    if text == page.text:
        return [normalize_text(item.text) for item in build_sentence_units(page)]
    return [normalize_text(m.group(0)) for m in SENTENCE_PATTERN.finditer(text) if normalize_text(m.group(0))]


@functools.lru_cache(maxsize=4)
def _kh_source_text(path):
    """The decoded text of a TXT source (cached: one read per document)."""
    return decode_text_file(path)[0]


def _kh_body_raw(page):
    """The source lines of a TXT body (between its heading tags), or None for other sources."""
    if getattr(page, "source_type", "") != "txt":
        return None
    return _kh_source_text(str(Path(page.source_path)))[page.char_start:page.char_end]


def _kh_paragraph_segments(page, text, japanese):
    """KH Coder's paragraphs of a page body: each line (Japanese), or QWIK's paragraphs (other languages).

    The text after an <Hn> tag on the heading's own line has dan 0 in KH Coder, so it is in no paragraph:
    the first paragraph of a body that starts on the heading line is dropped."""
    body = text == page.text
    if japanese:
        raw = _kh_body_raw(page) if body else None
        if raw is not None:
            segments = [normalize_text(line) for line in raw.split("\n") if normalize_text(line)]
        else:
            segments = _kh_japanese_paragraphs(text)
    else:
        segments = _kh_qwik_paragraphs(page, text)
    if body and _kh_level(page):
        raw = _kh_body_raw(page)
        if raw is not None and raw.split("\n", 1)[0].strip() and segments:
            segments = segments[1:]
    return segments


def _kh_compare_form(text):
    """The form the exclude list is compared with (NFKC, casefolded, as the list itself is)."""
    return normalize_text(text).casefold()


def _kh_qwik_paragraphs(page, text):
    """QWIK's paragraph split for a page body (other languages)."""
    if text == page.text:
        return [normalize_text(item.text) for item in build_paragraph_units(page)]
    return [normalize_text(item) for item in re.split(r"\n\s*\n", text) if normalize_text(item)]


def kh_network_units(pages, unit, exclude_words=None, join_rules=None, records_cache=None):
    """CodingUnits for KH Coder's co-occurrence network (no unknown-word pass; see apply_unknown_words).

    ``unit``: Sentence, Paragraph, H1..H5, Page or Document. Heading text is counted
    once: H-units hold their own heading, then the deeper headings and bodies
    that follow it in the same document; Sentence and Paragraph units take each
    heading as its own sentence or paragraph; Page and Document units include
    the page's own heading. Japanese sentences split only after 。 and at line
    ends; paragraphs are lines. Other languages keep QWIK's sentence and paragraph splits.
    """
    if unit not in KH_NETWORK_UNIT_TYPES:
        raise ValueError(f"unknown KH network unit: {unit}")
    excluded_test = _exclusion_test(exclude_words)
    rules = list(join_rules or [])
    forced = kh_forced_words(rules)
    other_rules = [rule for rule in rules if not _kh_is_forced_rule(rule)]
    japanese = _rules_japanese()
    cache = {} if records_cache is None else records_cache

    def records_for(text):
        text = normalize_text(text)
        if not text:
            return []
        if text not in cache:
            records = _kh_tokenise_forced(text, forced)
            for record in records:
                enrich_token_record(record)
            groups = join_record_groups(text, records, other_rules) if other_rules else [
                (None, index, index + 1) for index in range(len(records))
            ]
            built = []
            for joined, start, end in groups:
                group = records[start:end]
                if joined is None and group[0].pop("_kh_forced", False):
                    # a forced word is a joined record (KH Coder's タグ), whatever its parts are
                    joined = group[0]["surface"]
                else:
                    group[0].pop("_kh_forced", None)
                record = dict(group[0]) if joined is None else _merged_join_record(group, joined)
                # KH Coder's ignored words match the base form (genkei), not the surface
                record.update(_coding_flags(
                    record, joined is not None,
                    lambda _surface, _record=record: excluded_test(_kh_compare_form(_record.get("lemma") or _surface)),
                ))
                built.append(record)
            cache[text] = built
        return [dict(record) for record in cache[text]]

    doc_order, by_doc = [], {}
    for page in pages:
        key = _kh_document_key(page)
        if key not in by_doc:
            by_doc[key] = []
            doc_order.append(key)
        by_doc[key].append(page)

    specs = []  # (pieces, variable page)

    if unit in {"H1", "H2", "H3", "H4", "H5"}:
        level = int(unit[1])
        for key in doc_order:
            current = None
            for page in by_doc[key]:
                page_level = _kh_level(page)
                if page_level == 0:
                    continue
                if page_level == level:
                    current = [[_kh_heading(page, level), page.text], page]
                    specs.append(current)
                elif page_level < level:
                    current = None
                else:
                    if current is None:
                        heading = _kh_heading(page, level)
                        if not heading:
                            continue
                        current = [[heading], page]
                        specs.append(current)
                    current[0].extend([_kh_heading(page, page_level), page.text])
        pieces_specs = [(pieces, var_page) for pieces, var_page in specs]
    elif unit == "Document":
        for key in doc_order:
            items = _kh_doc_items(by_doc[key])
            specs.append(([text for _kind, text, _page in items], by_doc[key][0]))
        pieces_specs = specs
    elif unit == "Page":
        for key in doc_order:
            for page in by_doc[key]:
                level = _kh_level(page)
                pieces = ([_kh_heading(page, level)] if level else []) + [page.text]
                specs.append((pieces, page))
        pieces_specs = specs
    else:  # Sentence or Paragraph: one unit per sentence (headings are their own) or paragraph
        for key in doc_order:
            for kind, text, page in _kh_doc_items(by_doc[key]):
                if kind == "heading":
                    if unit == "Sentence":
                        specs.append(([text], page))
                    continue  # KH Coder's paragraphs never include a heading (dan 0)
                if unit == "Sentence":
                    if japanese:
                        segments = _kh_japanese_sentences(text)
                    else:
                        segments = _kh_qwik_sentences(page, text)
                else:
                    segments = _kh_paragraph_segments(page, text, japanese)
                for segment in segments:
                    specs.append(([segment], page))
        pieces_specs = specs

    result = []
    for pieces, var_page in pieces_specs:
        texts = [normalize_text(piece) for piece in pieces if normalize_text(piece)]
        if not texts:
            continue
        records = []
        for text in texts:
            records.extend(records_for(text))
        if not any(not record.get("coding_excluded", False) for record in records):
            continue
        variables = {f"Heading{number}": _kh_heading(var_page, number) for number in range(1, 6)}
        variables["Title"] = str(getattr(var_page, "title", "") or "")
        variables["Author"] = str(getattr(var_page, "author", "") or "")
        variables["Date"] = str(getattr(var_page, "document_date", "") or "")
        result.append(
            qcoding.CodingUnit(
                number=len(result) + 1,
                text="\n".join(texts),
                records=records,
                variables=variables,
                document=_kh_document_key(var_page),
                page=var_page,
            )
        )
    return result


def kh_default_unit(pages):
    """KH Coder's default unit: the finest heading level present, else Paragraph."""
    levels = {_kh_level(page) for page in pages}
    for level in (5, 4, 3, 2, 1):
        if level in levels:
            return f"H{level}"
    return "Paragraph"



class CooccurrenceWindow(tk.Toplevel):
    PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc949", "#9c755f"]

    def __init__(
        self,
        parent,
        title,
        pages,
        edges,
        node_weights,
        metadata,
        min_score,
        color_mode="Modularity communities",
        edge_width=False,
        edge_labels=False,
        mst_highlight=True,
        mst_only=False,
        small_nodes=False,
    ):
        super().__init__(parent)
        self.title(f"{metadata['metric']} co-occurrence - {title}")
        qtheme.dialog_size(self, 1240, 860, 800, 480)
        self.pages = pages
        self.edges = edges
        self.node_weights = node_weights
        self.metadata = metadata
        self.min_score = min_score
        self.color_mode = color_mode
        self.edge_width = edge_width
        self.edge_labels = edge_labels
        self.mst_highlight = mst_highlight
        self.small_nodes = small_nodes
        self.edge_item_ids = {}
        self.mst_only_var = tk.BooleanVar(value=mst_only)
        self.node_item_ids = {}
        self._draw_queue = queue.Queue()
        self._draw_pending = False
        self._draw_generation = 0
        self._draw_dirty = False
        self._build_ui(title)

    def close_window(self):
        """Esc, Close and the window's close button. Subclasses override this for their own cleanup."""
        self.destroy()

    def _build_ui(self, title):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.close_window).pack(side=tk.RIGHT)
        export_button = qtheme.menubutton_with_commands(
            footer, "Export…",
            [("CSV…", self.export_csv), ("HTML…", self.export_html),
             ("Pajek…", self.export_pajek), ("GraphML…", self.export_graphml)],
        )
        export_button.pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        qtheme.bind_keys(self, self.close_window)

        toolbar = ttk.Frame(self, padding=qtheme.SP_SM)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=(
                f"{title} - {self.metadata['metric']} >= {self.min_score:.2f}; "
                f"{self.metadata['unit']} units: {self.metadata['unit_count']}; "
                f"{self.metadata.get('candidate_count', len(self.node_weights))} terms"
            ),
            style="Heading.TLabel",
        ).pack(side=tk.LEFT)
        ttk.Checkbutton(
            toolbar,
            text="Minimum spanning tree only",
            variable=self.mst_only_var,
            command=self.refresh_edge_view,
        ).pack(side=tk.RIGHT)

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True, padx=qtheme.SP_SM, pady=(0, qtheme.SP_SM))

        canvas_frame = ttk.Frame(main)
        main.add(canvas_frame, weight=3)
        self.canvas = tk.Canvas(canvas_frame, background="white")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.draw_network())

        table_frame = ttk.Frame(main)
        main.add(table_frame, weight=2)

        columns = ("term_a", "term_b", "score", "cooccurrences")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        self.tree.heading("term_a", text="Term A")
        self.tree.heading("term_b", text="Term B")
        self.tree.heading("score", text=self.metadata["metric"])
        self.tree.heading("cooccurrences", text="Co-units")
        self.tree.column("term_a", width=180, anchor=tk.W)
        self.tree.column("term_b", width=180, anchor=tk.W)
        self.tree.column("score", width=80, anchor=tk.E)
        self.tree.column("cooccurrences", width=80, anchor=tk.E)
        self.tree.bind("<Double-1>", self.show_selected_edge_examples)

        scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

        self.refresh_edge_table()

        self.after(100, self.draw_network)
        self.after(100, self._process_draw_events)

    def mst_edges(self, edges=None):
        edges = list(self.edges if edges is None else edges)
        if len(edges) <= 1:
            return edges
        if nx is not None:
            graph = nx.Graph()
            for edge in edges:
                graph.add_edge(
                    edge.left,
                    edge.right,
                    distance=(max(item.score for item in edges) - edge.score) + 0.000001,
                    score=edge.score,
                )
            tree = nx.minimum_spanning_tree(graph, weight="distance")
            keep = {tuple(sorted((left, right))) for left, right in tree.edges()}
            return [edge for edge in edges if tuple(sorted((edge.left, edge.right))) in keep]

        parent = {}

        def find(node):
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        kept = []
        for edge in sorted(edges, key=lambda item: item.score, reverse=True):
            left_root = find(edge.left)
            right_root = find(edge.right)
            if left_root == right_root:
                continue
            parent[right_root] = left_root
            kept.append(edge)
        return kept

    def visible_edges(self):
        if not self.mst_only_var.get():
            return self.edges
        return self.mst_edges(self.edges)

    def refresh_edge_table(self):
        self.edge_item_ids = {}
        for item in self.tree.get_children():
            self.tree.delete(item)
        edge_indexes = {id(edge): index for index, edge in enumerate(self.edges)}
        for edge in self.visible_edges():
            item_id = self.tree.insert(
                "",
                tk.END,
                values=(edge.left, edge.right, f"{edge.score:.3f}", edge.count),
            )
            self.edge_item_ids[item_id] = edge_indexes[id(edge)]

    def refresh_edge_view(self):
        self.refresh_edge_table()
        self.draw_network()

    def graph(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        graph = nx.Graph() if nx is not None else defaultdict(set)
        if nx is not None:
            for node, weight in self.node_weights.items():
                graph.add_node(node, weight=weight)
            for edge in edges:
                graph.add_edge(
                    edge.left,
                    edge.right,
                    weight=edge.score,
                    count=edge.count,
                    distance=1.0 / max(edge.score, 0.000001),
                )
            return graph

        graph = defaultdict(set)
        for edge in edges:
            graph[edge.left].add(edge.right)
            graph[edge.right].add(edge.left)
        return graph

    def visible_nodes(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        connected = {term for edge in edges for term in (edge.left, edge.right)}
        ordered = self.metadata.get("display_terms") or self.metadata.get("candidate_terms") or list(self.node_weights)
        if self.small_nodes:
            return [term for term in ordered if term in self.node_weights][:120]
        return [term for term in ordered if term in connected][:120]

    @staticmethod
    def _blend_color(value, low="#f5f5f5", high="#7f0000"):
        value = max(0.0, min(1.0, value))
        low_rgb = tuple(int(low[index : index + 2], 16) for index in (1, 3, 5))
        high_rgb = tuple(int(high[index : index + 2], 16) for index in (1, 3, 5))
        rgb = tuple(round(a + (b - a) * value) for a, b in zip(low_rgb, high_rgb))
        return "#%02x%02x%02x" % rgb

    _network_note = ""

    def _note_network_fallback(self, message):
        # Runs in worker threads as well: only log and store the text, no Tk calls.
        LOGGER.warning("Network colours or layout: %s", message)
        self._network_note = message

    def community_memberships(self, nodes, edges):
        graph = self.graph(edges)
        if nx is None:
            self._note_network_fallback("networkx is not installed; showing connected groups instead")
            groups = []
            unseen = set(nodes)
            while unseen:
                start = unseen.pop()
                group = {start}
                stack = [start]
                while stack:
                    current = stack.pop()
                    neighbours = graph[current] if isinstance(graph, defaultdict) else graph.neighbors(current)
                    for neighbour in neighbours:
                        if neighbour in unseen:
                            unseen.remove(neighbour)
                            group.add(neighbour)
                            stack.append(neighbour)
                groups.append(group)
            return groups

        mode = self.color_mode
        try:
            if mode == "Random-walk communities":
                return list(nx.algorithms.community.asyn_lpa_communities(graph, weight="weight", seed=42))
            if mode == "Betweenness communities":
                generator = nx.algorithms.community.girvan_newman(graph)
                return [set(group) for group in next(generator)]
            return [set(group) for group in nx.algorithms.community.greedy_modularity_communities(graph, weight="weight")]
        except Exception as exc:
            self._note_network_fallback(f"community detection failed ({exc}); showing connected groups instead")
            return [set(group) for group in nx.connected_components(graph)]

    def node_colors(self, nodes, edges):
        if self.color_mode == "None":
            return {node: "#bdbdbd" for node in nodes}
        centrality_modes = {
            "Betweenness centrality": "betweenness",
            "Degree centrality": "degree",
            "Eigenvector centrality": "eigenvector",
        }
        if self.color_mode in centrality_modes and nx is None:
            self._note_network_fallback("networkx is not installed; centrality colours are unavailable")
        if self.color_mode in centrality_modes and nx is not None:
            graph = self.graph(edges)
            try:
                if centrality_modes[self.color_mode] == "betweenness":
                    values = nx.betweenness_centrality(graph, weight="distance", normalized=True)
                elif centrality_modes[self.color_mode] == "degree":
                    values = dict(graph.degree(weight=None))
                else:
                    values = nx.eigenvector_centrality(graph, weight="weight", max_iter=1000)
                maximum = max((values.get(node, 0.0) for node in nodes), default=0.0)
                return {
                    node: self._blend_color(values.get(node, 0.0) / maximum if maximum else 0.0)
                    for node in nodes
                }
            except Exception as exc:
                self._note_network_fallback(f"centrality colours failed ({exc}); nodes shown without them")

        colors = {}
        if self.color_mode in {"Modularity communities", "Random-walk communities", "Betweenness communities"}:
            for index, community in enumerate(self.community_memberships(nodes, edges)):
                color = self.PALETTE[index % len(self.PALETTE)]
                for node in community:
                    colors[node] = color
        return {node: colors.get(node, "#bdbdbd") for node in nodes}

    def layout_positions(self, nodes, edges, width, height):
        if nx is not None and edges:
            graph = self.graph(edges)
            try:
                graph = graph.subgraph(nodes).copy()
                k = max(0.35, 1.8 / math.sqrt(max(len(nodes), 1)))
                raw_positions = nx.spring_layout(
                    graph,
                    weight="weight",
                    seed=42,
                    iterations=220,
                    k=k,
                    scale=2.4,
                )
                xs = [pos[0] for pos in raw_positions.values()]
                ys = [pos[1] for pos in raw_positions.values()]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                pad = 130
                positions = {}
                for node in nodes:
                    x, y = raw_positions[node]
                    x_norm = 0.5 if max_x == min_x else (x - min_x) / (max_x - min_x)
                    y_norm = 0.5 if max_y == min_y else (y - min_y) / (max_y - min_y)
                    positions[node] = (pad + x_norm * (width - 2 * pad), pad + y_norm * (height - 2 * pad))
                return self.relax_positions(positions, width, height, pad)
            except Exception as exc:
                self._note_network_fallback(f"layout with networkx failed ({exc}); using a circular layout")

        if nx is None and edges:
            self._note_network_fallback("networkx is not installed; using a circular layout")
        center_x = width / 2
        center_y = height / 2
        radius = min(width, height) * 0.38
        positions = {
            node: (
                center_x + math.cos((2 * math.pi * index) / max(len(nodes), 1)) * radius,
                center_y + math.sin((2 * math.pi * index) / max(len(nodes), 1)) * radius,
            )
            for index, node in enumerate(nodes)
        }
        return self.relax_positions(positions, width, height, 90)

    def relax_positions(self, positions, width, height, pad):
        if len(positions) < 2:
            return positions
        positions = dict(positions)
        nodes = list(positions)
        min_distances = {node: 42 + min(90, len(node) * 4) for node in nodes}
        for _iteration in range(80):
            moved = False
            for index, left in enumerate(nodes):
                x1, y1 = positions[left]
                for right in nodes[index + 1 :]:
                    x2, y2 = positions[right]
                    dx = x2 - x1
                    dy = y2 - y1
                    distance = math.hypot(dx, dy) or 0.01
                    required = (min_distances[left] + min_distances[right]) * 0.42
                    if distance >= required:
                        continue
                    push = (required - distance) / 2
                    ux = dx / distance
                    uy = dy / distance
                    x1 -= ux * push
                    y1 -= uy * push
                    x2 += ux * push
                    y2 += uy * push
                    positions[left] = (min(max(x1, pad), width - pad), min(max(y1, pad), height - pad))
                    positions[right] = (min(max(x2, pad), width - pad), min(max(y2, pad), height - pad))
                    moved = True
            if not moved:
                break
        return positions

    def draw_network(self):
        """Schedule expensive graph layout work away from Tk's main thread."""
        edges = list(self.visible_edges())
        if not edges:
            self._draw_generation += 1
            self._draw_pending = False
            self._draw_dirty = False
            self._render_network(None)
            return
        if self._draw_pending:
            self._draw_dirty = True
            return

        width = max(self.canvas.winfo_width(), 600)
        height = max(self.canvas.winfo_height(), 500)
        nodes = self.visible_nodes(edges)
        self._draw_generation += 1
        generation = self._draw_generation
        self._draw_pending = True
        threading.Thread(
            target=self._prepare_network_draw,
            args=(generation, edges, nodes, width, height),
            daemon=True,
            name="network-layout-worker",
        ).start()

    def _prepare_network_draw(self, generation, edges, nodes, width, height):
        started = time.perf_counter()
        self._network_note = ""
        try:
            node_colors = self.node_colors(nodes, edges)
            positions = self.layout_positions(nodes, edges, width, height)
            mst = {tuple(sorted((edge.left, edge.right))) for edge in self.mst_edges(self.edges)}
            community_by_node = {}
            if self.color_mode in {
                "Modularity communities",
                "Random-walk communities",
                "Betweenness communities",
            }:
                for index, group in enumerate(self.community_memberships(nodes, edges)):
                    for node in group:
                        community_by_node[node] = index
            self._draw_queue.put(
                (
                    "ready",
                    generation,
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                    width,
                    height,
                    None,
                )
            )
            LOGGER.debug(
                "Prepared co-occurrence graph layout nodes=%d edges=%d elapsed=%.3fs",
                len(nodes),
                len(edges),
                time.perf_counter() - started,
            )
        except Exception as exc:
            LOGGER.exception("Network graph layout failed after %.3fs", time.perf_counter() - started)
            self._draw_queue.put(("ready", generation, None, None, None, None, None, None, 0, 0, exc))

    def _process_draw_events(self):
        try:
            while True:
                event = self._draw_queue.get_nowait()
                if event[0] != "ready":
                    continue
                (
                    _event_name,
                    generation,
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                    width,
                    height,
                    error,
                ) = event
                if generation != self._draw_generation:
                    continue
                self._draw_pending = False
                if error:
                    self._render_network(None)
                    self.canvas.create_text(20, 20, anchor=tk.NW, text=f"Network layout failed: {error}")
                    continue
                self._render_network(
                    edges,
                    nodes,
                    node_colors,
                    positions,
                    mst,
                    community_by_node,
                )
                if self._draw_dirty:
                    self._draw_dirty = False
                    self.draw_network()
        except queue.Empty:
            pass
        if self.winfo_exists():
            self._draw_after_id = self.after(100, self._process_draw_events)

    def _render_network(
        self,
        edges,
        nodes=None,
        node_colors=None,
        positions=None,
        mst=None,
        community_by_node=None,
    ):
        self.canvas.delete("all")
        self.node_item_ids = {}
        if self._network_note:
            canvas_height = max(self.canvas.winfo_height(), 500)
            self.canvas.create_text(
                12, canvas_height - 12, anchor=tk.SW, text=self._network_note, fill="#7f0000"
            )
        if not edges:
            self.canvas.create_text(20, 20, anchor=tk.NW, text="No co-occurrences found.")
            return

        nodes = nodes or self.visible_nodes(edges)
        node_colors = node_colors or self.node_colors(nodes, edges)
        positions = positions or self.layout_positions(nodes, edges, max(self.canvas.winfo_width(), 600), max(self.canvas.winfo_height(), 500))

        visible = set(nodes)
        max_score = max((edge.score for edge in edges), default=1)
        min_score = min((edge.score for edge in edges), default=0)
        mst = mst or {tuple(sorted((edge.left, edge.right))) for edge in self.mst_edges(self.edges)}
        community_by_node = community_by_node or {}
        for edge in edges:
            if edge.left not in visible or edge.right not in visible:
                continue
            x1, y1 = positions[edge.left]
            x2, y2 = positions[edge.right]
            if max_score == min_score:
                edge_strength = 1
            else:
                edge_strength = (edge.score - min_score) / (max_score - min_score)
            is_mst = tuple(sorted((edge.left, edge.right))) in mst
            width_px = (1.5 + edge_strength * 5) if self.edge_width else 1.5
            if self.mst_highlight and is_mst:
                width_px += 2
            fill = "#333333" if self.mst_highlight and is_mst else ("#4b647f" if edge_strength > 0.7 else "#93a9bf")
            dash = None
            if community_by_node:
                left_group = community_by_node.get(edge.left)
                right_group = community_by_node.get(edge.right)
                if left_group != right_group:
                    dash = (4, 4)
            self.canvas.create_line(x1, y1, x2, y2, fill=fill, width=width_px, dash=dash)
            if self.edge_labels:
                label_id = self.canvas.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    text=f"{edge.score:.3f}",
                    fill="#333333",
                    font=("TkDefaultFont", 8),
                )
                bbox = self.canvas.bbox(label_id)
                if bbox:
                    rect_id = self.canvas.create_rectangle(
                        bbox[0] - 2, bbox[1] - 1, bbox[2] + 2, bbox[3] + 1,
                        fill="white", outline="",
                    )
                    self.canvas.tag_lower(rect_id, label_id)

        max_weight = max(self.node_weights.values(), default=1)
        for node in nodes:
            x, y = positions[node]
            node_radius = 6 if self.small_nodes else 6 + (self.node_weights[node] / max_weight) * 13
            oval_id = self.canvas.create_oval(
                x - node_radius,
                y - node_radius,
                x + node_radius,
                y + node_radius,
                fill=node_colors.get(node, "#ffffff"),
                outline="#333333",
                width=2,
            )
            self.node_item_ids[oval_id] = node
            self.canvas.tag_bind(oval_id, "<Double-1>", lambda _event, term=node: self.show_node_examples(term))
            label_y = y + node_radius + 14
            label_id = self.canvas.create_text(x, label_y, text=node, fill="#222222", font=("TkDefaultFont", 10))
            bbox = self.canvas.bbox(label_id)
            if bbox:
                rect_id = self.canvas.create_rectangle(
                    bbox[0] - 3,
                    bbox[1] - 2,
                    bbox[2] + 3,
                    bbox[3] + 2,
                    fill="white",
                    outline="#dddddd",
                )
                self.canvas.tag_lower(rect_id, label_id)

    def show_node_examples(self, term):
        examples = []
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        for page in self.pages:
            match = pattern.search(page.text)
            if not match:
                continue
            start = max(0, match.start() - 120)
            end = min(len(page.text), match.end() + 120)
            examples.append(
                {
                    "title": result_document_title(page),
                    "author": result_document_author(page),
                    "page": page.page,
                    "snippet": page.text[start:end].strip(),
                }
            )
            if len(examples) >= 25:
                break
        NodeExamplesWindow(self, term, examples)

    def show_selected_edge_examples(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        index = self.edge_item_ids.get(selection[0])
        if index is None:
            return
        edge = self.edges[index]
        examples = cooccurrence_edge_examples(self.pages, edge.left, edge.right)
        EdgeExamplesWindow(self, edge, examples)

    def export_csv(self):
        output_path = filedialog.asksaveasfilename(
            title="Save co-occurrence CSV",
            defaultextension=".csv",
        )
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow([
                "term_a", "term_b", "metric", "score", "cooccurring_units",
                "term_a_frequency", "term_b_frequency", "term_a_unit_frequency",
                "term_b_unit_frequency", "unit", "unit_count",
            ])
            for edge in self.visible_edges():
                writer.writerow(
                    [
                        edge.left,
                        edge.right,
                        edge.metric,
                        f"{edge.score:.6f}",
                        edge.count,
                        self.metadata.get("term_frequencies", {}).get(edge.left, self.node_weights.get(edge.left, 0)),
                        self.metadata.get("term_frequencies", {}).get(edge.right, self.node_weights.get(edge.right, 0)),
                        self.metadata.get("unit_frequencies", {}).get(edge.left, 0),
                        self.metadata.get("unit_frequencies", {}).get(edge.right, 0),
                        self.metadata["unit"],
                        self.metadata["unit_count"],
                    ]
                )

    def _export_nodes(self, edges=None):
        edges = self.visible_edges() if edges is None else edges
        connected = {term for edge in edges for term in (edge.left, edge.right)}
        if self.small_nodes:
            nodes = [term for term in self.metadata.get("display_terms", self.metadata.get("candidate_terms", [])) if term in self.node_weights]
        else:
            nodes = [term for term in self.metadata.get("display_terms", self.metadata.get("candidate_terms", [])) if term in connected]
        return nodes or sorted(connected)

    def export_pajek(self):
        output_path = filedialog.asksaveasfilename(title="Save Pajek network", defaultextension=".net")
        if not output_path:
            return
        edges = self.visible_edges()
        nodes = self._export_nodes(edges)
        node_ids = {node: index for index, node in enumerate(nodes, start=1)}
        with open(output_path, "w", encoding="utf-8") as out:
            out.write(f"*Vertices {len(nodes)}\n")
            for node, node_id in node_ids.items():
                label = node.replace('"', "'")
                out.write(f'{node_id} "{label}"\n')
            out.write("*Edges\n")
            for edge in edges:
                if edge.left in node_ids and edge.right in node_ids:
                    out.write(f"{node_ids[edge.left]} {node_ids[edge.right]} {edge.score:.8f}\n")

    def export_html(self):
        output_path = filedialog.asksaveasfilename(title="Save interactive HTML network", defaultextension=".html")
        if not output_path:
            return
        edges = self.visible_edges()
        nodes = self._export_nodes(edges)
        node_ids = {node: index for index, node in enumerate(nodes)}
        payload = {
            "nodes": [
                {"id": index, "name": node, "frequency": self.node_weights.get(node, 0)}
                for node, index in node_ids.items()
            ],
            "links": [
                {"source": node_ids[edge.left], "target": node_ids[edge.right], "score": edge.score}
                for edge in edges if edge.left in node_ids and edge.right in node_ids
            ],
            "metric": self.metadata["metric"],
        }
        data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
        html_document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Co-occurrence network</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;background:#fff;color:#222}}#meta{{padding:12px;border-bottom:1px solid #ddd}}svg{{width:100vw;height:calc(100vh - 52px);display:block}}line{{stroke:#a0a0a0}}circle{{stroke:#333;stroke-width:1.5;fill:#4e79a7}}text{{font-size:12px;pointer-events:none}}.tip{{position:fixed;background:#222;color:#fff;padding:5px 8px;border-radius:3px;display:none}}</style>
</head><body><div id="meta">{html.escape(self.metadata["metric"])} co-occurrence network · drag nodes · hover for frequency</div><svg id="network"></svg><div class="tip" id="tip"></div>
<script>
const data={data}; const svg=document.querySelector('#network'), tip=document.querySelector('#tip');
const W=()=>svg.clientWidth, H=()=>svg.clientHeight;
const nodes=data.nodes.map((n,i)=>({{...n,x:W()/2+Math.cos(i*6.283/Math.max(data.nodes.length,1))*Math.min(W(),H())*.3,y:H()/2+Math.sin(i*6.283/Math.max(data.nodes.length,1))*Math.min(W(),H())*.3}}));
const byId=new Map(nodes.map(n=>[n.id,n])); const links=data.links.map(l=>({{...l,a:byId.get(l.source),b:byId.get(l.target)}}));
const linkLayer=document.createElementNS('http://www.w3.org/2000/svg','g'), nodeLayer=document.createElementNS('http://www.w3.org/2000/svg','g'); svg.append(linkLayer,nodeLayer);
for(const l of links){{const e=document.createElementNS('http://www.w3.org/2000/svg','line');e.style.strokeWidth=String(1+Math.min(5,l.score*5));linkLayer.append(e);l.el=e;}}
for(const n of nodes){{const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('r',String(6+Math.sqrt(n.frequency||1)));c.addEventListener('pointerdown',ev=>drag(ev,n));c.addEventListener('pointerenter',()=>{{tip.textContent=n.name+' · frequency '+n.frequency;tip.style.display='block';}});c.addEventListener('pointermove',ev=>{{tip.style.left=(ev.clientX+10)+'px';tip.style.top=(ev.clientY+10)+'px';}});c.addEventListener('pointerleave',()=>tip.style.display='none');nodeLayer.append(c);n.el=c;const t=document.createElementNS('http://www.w3.org/2000/svg','text');t.textContent=n.name;nodeLayer.append(t);n.label=t;}}
function draw(){{for(const l of links){{l.el.setAttribute('x1',l.a.x);l.el.setAttribute('y1',l.a.y);l.el.setAttribute('x2',l.b.x);l.el.setAttribute('y2',l.b.y);}}for(const n of nodes){{n.el.setAttribute('cx',n.x);n.el.setAttribute('cy',n.y);n.label.setAttribute('x',n.x+9);n.label.setAttribute('y',n.y+4);}}}}function drag(ev,n){{ev.preventDefault();const move=e=>{{n.x=e.clientX;n.y=e.clientY-52;draw();}};const up=()=>{{window.removeEventListener('pointermove',move);window.removeEventListener('pointerup',up);}};window.addEventListener('pointermove',move);window.addEventListener('pointerup',up);}}window.addEventListener('resize',draw);draw();
</script></body></html>'''
        Path(output_path).write_text(html_document, encoding="utf-8")

    def export_graphml(self):
        output_path = filedialog.asksaveasfilename(title="Save GraphML", defaultextension=".graphml")
        if not output_path:
            return
        with open(output_path, "w", encoding="utf-8") as out:
            edges = self.visible_edges()
            visible_nodes = self._export_nodes(edges)
            node_ids = {node: f"n{index}" for index, node in enumerate(visible_nodes)}
            out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
            out.write('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
            out.write('  <key id="label" for="node" attr.name="label" attr.type="string"/>\n')
            out.write('  <key id="weight" for="node" attr.name="weight" attr.type="int"/>\n')
            out.write('  <key id="unit_frequency" for="node" attr.name="unit_frequency" attr.type="int"/>\n')
            out.write('  <key id="score" for="edge" attr.name="score" attr.type="double"/>\n')
            out.write('  <key id="count" for="edge" attr.name="count" attr.type="int"/>\n')
            out.write('  <key id="metric" for="edge" attr.name="metric" attr.type="string"/>\n')
            out.write('  <graph edgedefault="undirected">\n')
            for node, node_id in node_ids.items():
                weight = self.node_weights[node]
                unit_frequency = self.metadata.get("unit_frequencies", {}).get(node, 0)
                out.write(
                    f'    <node id="{node_id}"><data key="label">{html.escape(node)}</data>'
                    f'<data key="weight">{weight}</data><data key="unit_frequency">{unit_frequency}</data></node>\n'
                )
            for index, edge in enumerate(edges):
                if edge.left not in node_ids or edge.right not in node_ids:
                    continue
                out.write(
                    f'    <edge id="e{index}" source="{node_ids[edge.left]}" '
                    f'target="{node_ids[edge.right]}">'
                    f'<data key="score">{edge.score:.8f}</data>'
                    f'<data key="count">{edge.count}</data>'
                    f'<data key="metric">{html.escape(edge.metric)}</data>'
                    "</edge>\n"
                )
            out.write("  </graph>\n</graphml>\n")


# ------------------------------------------------------ KH Coder co-occurrence network windows

KH_NETWORK_DEFAULTS = {
    "analysis_level": "Corpus",
    "unit": "Paragraph",
    "min_tf": 2,
    "max_tf": "",
    "min_df": 1,
    "max_df": "",
    "pos_names": None,
    "edge_type": "words - words",
    "variable": "Heading1",
    "method": "Jaccard",
    "filter": "Top",
    "edges": 60,
    "threshold": 0.2,
    "standardize": True,
    "darker_lines": False,
    "show_coef": False,
    "bubble": True,
    "bubble_percent": 100,
    "smaller_nodes": False,
    "mst_highlight": False,
    "mst_only": False,
    "correlation": "None",
    "avoid_overlap": True,
    "transparent": True,
    "grayscale": False,
    "font_percent": 100,
    "bold": False,
    "plot_size": 640,
    "edge_line_percent": 100,
    "node_line_percent": 100,
    "color_mode": "Subgraph: modularity",
    "split_source": "qwik",      # "qwik" (QWIK's tagger) or "kh" (KH Coder's word-splitting file)
    "morph_path": "",
    "morph_signature": None,
}
KH_METHOD_CODES = {"Jaccard": "binary", "Dice": "Dice", "Simpson": "Simpson", "Cosine": "pearson", "Euclid": "euclid"}
KH_COMMUNITY_CODES = {
    "Subgraph: betweenness": "com-b", "Subgraph: random walks": "com-r", "Subgraph: modularity": "com-g",
}
# Margins of KH Coder's picture in pixels per dpi/72 unit: left, top, bottom (calibrated to the reference)
KH_PANEL_MARGINS_K = (9.36, 7.6, 11.92)
KH_CENTRALITY_CODES = {"Centrality: betweenness": "cnt-b", "Centrality: degree": "cnt-d", "Centrality: eigenvector": "cnt-e"}


def kh_initial_colour(settings):
    """The colour a result opens with: KH Coder colours a correlation network by Correlation (word_netgraph.pm: ax + 1)."""
    if settings.get("correlation", "None") != "None":
        return "Correlation"
    return settings["color_mode"]


def _kh_morph_checked(path, signature=None):
    """The parsed KH Coder file, after checking it is the file that was chosen."""
    if not path:
        raise qkhmorph.MorphFileError("Choose the KH Coder word-splitting file (config/khcN/khcN_ch.txt) first.")
    current = qkhmorph.file_signature(path)
    if current is None:
        raise qkhmorph.MorphFileError(f"The KH Coder word-splitting file cannot be read: {Path(path).name}")
    if signature is not None and tuple(signature) != tuple(current):
        raise qkhmorph.MorphFileError("The KH Coder word-splitting file has changed since it was chosen. Choose it again.")
    return qkhmorph.read_kh_morph(path)


def kh_morph_units(path, unit, exclude_words=None, signature=None):
    """KH Coder's units from its word-splitting file (worker thread). ``signature`` is the file's size and
    modification time when it was chosen; a changed file is refused rather than read silently."""
    return qkhmorph.units(_kh_morph_checked(path, signature), unit, _exclusion_test(exclude_words))


def kh_word_source(file_mode, unit, exclude_words=None, *, pages=(), join_rules=None, apply_unknown=None,
                   path=None, signature=None):
    """(units, corpus_tf) for a word table: the units of the network, and KH Coder's genkei.num, the count of
    each word in the whole text (every heading and every text outside the unit, each text once).

    The whole text is the Document units, so the counts follow the same exclude list, forced words and
    unknown-word pass as the units. In file mode the file is the text; in QWIK mode the text is the pages of
    the chosen analysis level, and the tokens are cached once for both calls."""
    if file_mode:
        morph = _kh_morph_checked(path, signature)
        test = _exclusion_test(exclude_words)
        return qkhmorph.units(morph, unit, test), qkhwords.count_words(qkhmorph.units(morph, "Document", test))
    cache = {}
    units = kh_network_units(pages, unit, exclude_words, join_rules, records_cache=cache)
    document = kh_network_units(pages, "Document", exclude_words, join_rules, records_cache=cache)
    if apply_unknown is not None:
        units = apply_unknown(units)
        document = apply_unknown(document)
    return units, qkhwords.count_words(document)


def kh_unit_examples(units, term, limit=25):
    """Examples of a node from the units' own text (KH Coder file mode; there are no pages)."""
    examples = []
    for unit in units:
        if not any(record.get("lemma") == term for record in unit.records):
            continue
        at = unit.text.find(term)
        start = max(0, at - 120) if at >= 0 else 0
        snippet = unit.text[start:start + 240 + (len(term) if at >= 0 else 0)].strip()
        examples.append({"title": unit.document, "author": "", "page": unit.number, "snippet": snippet})
        if len(examples) >= limit:
            break
    return examples


def kh_edge_examples(units, left, right, limit=25):
    examples = []
    for unit in units:
        lemmas = {record.get("lemma") for record in unit.records}
        if left not in lemmas or right not in lemmas:
            continue
        examples.append({"title": unit.document, "author": "", "page": unit.number,
                         "snippet": unit.text[:240].strip()})
        if len(examples) >= limit:
            break
    return examples


def kh_numeric_variable(units, choice):
    """Numeric value per unit for correlation: the unit number ("Position") or a numeric heading."""
    values = []
    for position, unit in enumerate(units, start=1):
        if choice == "Position":
            values.append(float(position))
            continue
        raw = str(unit.variables.get(choice, "") or "").strip()
        if not qkhwords.is_numeric_heading(raw):
            return None
        values.append(float(raw))
    return values


def _discard_kh_window(window, after_attr):
    """Destroy a KH window on the main thread and collect its cycles there.

    The windows hold Tk variables in reference cycles. If the cycle is freed by a garbage collection that
    runs in a worker thread, Tk refuses the call ("main thread is not in main loop"). So the pending
    poll is cancelled, the window destroyed, and the collection runs on the main thread after this event."""
    pending = getattr(window, after_attr, None)
    if pending:
        try:
            window.after_cancel(pending)
        except tk.TclError:
            pass
    master = window.master
    window.destroy()
    if master is not None:
        master.after_idle(gc.collect)
    else:  # pragma: no cover - a window always has a master here
        gc.collect()


class KHNetworkSettingsWindow(tk.Toplevel):
    """KH Coder's 'Co-occurrence Network' settings, in two columns for a 13 inch screen."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title("Co-occurrence Network (KH Coder compatible)")
        qtheme.dialog_size(self, 1000, 760, 900, 560)
        self.settings = dict(KH_NETWORK_DEFAULTS)
        self.settings.update(getattr(parent, "kh_network_settings", {}) or {})
        self.check_queue = queue.Queue()
        self.pos_vars = {}
        # automatic minimum TF: each request has a generation and the settings it was made for
        self._tf_generation = 0
        self._tf_running = False
        self._tf_requested_key = None
        self._tf_user_generation = None   # generation during which the user last typed a minimum TF
        self._tf_quiet = False            # True while the program itself writes the minimum TF
        self._ok_waiting = False
        self._build_ui()
        self._fill_defaults()
        self._poll_after_id = self.after(100, self._poll_check)
        qtheme.bind_keys(self, self._discard, primary=self.ok)

    def _discard(self):
        """Close on the main thread and free the Tk variables now (see _discard_kh_window)."""
        _discard_kh_window(self, "_poll_after_id")

    # ------------------------------------------------------------- layout
    def _build_ui(self):
        footer = qtheme.button_bar(self, pad=(8, 4, 8, 8))
        ttk.Button(footer, text="QWIK's own network…", command=self.open_qwik_network).pack(side=tk.LEFT)
        self.ok_button = ttk.Button(footer, text="OK", style="Primary.TButton", command=self.ok)
        self.ok_button.pack(side=tk.RIGHT)
        ttk.Button(footer, text="Cancel", command=self._discard).pack(side=tk.RIGHT, padx=(0, qtheme.SP_SM))
        self.calc_var = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.calc_var).pack(side=tk.RIGHT, padx=(0, qtheme.SP_MD))

        scroll = qtheme.ScrollableFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True)
        body = ttk.Frame(scroll.inner, padding=8)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.LabelFrame(body, text="Select the unit & words", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        right = ttk.LabelFrame(body, text="Co-Occurrence Network Options", padding=8)
        right.grid(row=0, column=1, sticky="nsew")

        self.level_var = tk.StringVar(value="Corpus")
        ttk.Label(left, text="Analyze level").grid(row=0, column=0, sticky="w")
        level_frame = ttk.Frame(left)
        level_frame.grid(row=0, column=1, sticky="w")
        self.level_frame = level_frame
        ttk.Radiobutton(level_frame, text="Corpus", value="Corpus", variable=self.level_var).pack(side=tk.LEFT)
        ttk.Radiobutton(level_frame, text="Selected document", value="Selected document",
                        variable=self.level_var).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(left, text="Unit").grid(row=1, column=0, sticky="w", pady=4)
        self.unit_var = tk.StringVar()
        self.unit_box = ttk.Combobox(left, textvariable=self.unit_var, state="readonly",
                                     values=list(KH_NETWORK_UNIT_TYPES), width=14)
        self.unit_box.grid(row=1, column=1, sticky="w", pady=4)
        self.unit_box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_default_tf())

        self.entries = {}
        for row, (key, label) in enumerate(
            (("min_tf", "Min. TF"), ("max_tf", "Max. TF"), ("min_df", "Min. DF"), ("max_df", "Max. DF")), start=2
        ):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            ttk.Entry(left, textvariable=var, width=10).grid(row=row, column=1, sticky="w", pady=2)
            self.entries[key] = var
        self.entries["min_tf"].trace_add("write", self._on_min_tf_written)

        ttk.Label(left, text="Part of speech").grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 2))
        pos_frame = ttk.Frame(left)
        pos_frame.grid(row=7, column=0, columnspan=2, sticky="nsew")
        left.rowconfigure(7, weight=1)
        canvas = tk.Canvas(pos_frame, height=230, width=300, highlightthickness=0)
        scroll = ttk.Scrollbar(pos_frame, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        last_region = {}

        def fit_width(event):
            # The inner frame takes the canvas width; the scroll region changes only when its size does.
            canvas.itemconfigure(window_id, width=event.width)

        def update_region(_event=None):
            region = canvas.bbox("all")
            if region and region != last_region.get("value"):
                last_region["value"] = region
                canvas.configure(scrollregion=region)

        canvas.bind("<Configure>", fit_width)
        inner.bind("<Configure>", update_region)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.pos_inner = inner
        self.pos_canvas = canvas

        buttons = ttk.Frame(left)
        buttons.grid(row=8, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(buttons, text="All", command=lambda: self._set_pos(True)).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Default", command=lambda: self._set_pos_default()).pack(side=tk.LEFT, padx=4)
        ttk.Button(buttons, text="Clear", command=lambda: self._set_pos(False)).pack(side=tk.LEFT)
        ttk.Button(buttons, text="Check", command=self.check_words).pack(side=tk.LEFT, padx=(12, 0))
        self.count_var = tk.StringVar(value="Number of selected words: -")
        ttk.Label(left, textvariable=self.count_var).grid(row=9, column=0, columnspan=2, sticky="w", pady=(4, 0))
        split = ttk.LabelFrame(left, text="Word splitting", padding=4)
        split.grid(row=11, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.split_var = tk.StringVar(value="qwik")
        self.morph_path = ""
        self.morph_sig = None
        ttk.Radiobutton(split, text="QWIK (MeCab)", value="qwik", variable=self.split_var,
                        command=self._split_changed).grid(row=0, column=0, sticky="w")
        ttk.Radiobutton(split, text="KH Coder project file", value="kh", variable=self.split_var,
                        command=self._split_changed).grid(row=0, column=1, sticky="w")
        self.morph_button = ttk.Button(split, text="Choose…", command=self.choose_morph_file)
        self.morph_button.grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.morph_name_var = tk.StringVar(value="No file chosen")
        ttk.Label(split, textvariable=self.morph_name_var).grid(row=1, column=1, sticky="w", pady=(4, 0))
        ttk.Label(split, text="KH Coder: config/khcN/khcN_ch.txt", foreground="gray").grid(
            row=2, column=0, columnspan=2, sticky="w")
        self.split_note_var = tk.StringVar(value="")
        ttk.Label(split, textvariable=self.split_note_var, wraplength=380, justify=tk.LEFT).grid(
            row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(
            left, wraplength=380, justify=tk.LEFT,
            text="Join rules act as KH Coder's forced words; the exclude list acts as its ignored words.",
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self._build_options(right)

    def _build_options(self, right):
        self.opt = {}
        edge_frame = ttk.Frame(right)
        edge_frame.grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(edge_frame, text="Type of edges").grid(row=0, column=0, sticky="w")
        self.edge_type_var = tk.StringVar(value="words - words")
        for index, label in enumerate(("words - words", "words - variables", "headings")):
            ttk.Radiobutton(edge_frame, text=label, value=label, variable=self.edge_type_var,
                            command=self._update_option_state).grid(row=1 + index, column=0, sticky="w")
        ttk.Label(edge_frame, text="Variable").grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.variable_var = tk.StringVar(value="Heading1")
        self.variable_box = ttk.Combobox(edge_frame, textvariable=self.variable_var, state="readonly",
                                         values=["Heading1", "Heading2", "Heading3", "Heading4", "Heading5",
                                                 "Title", "Author", "Date"], width=12)
        self.variable_box.grid(row=4, column=1, sticky="w", pady=(4, 0))

        filter_frame = ttk.LabelFrame(right, text="Filter edges", padding=4)
        filter_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=6)
        ttk.Label(filter_frame, text="coefficient").grid(row=0, column=0, sticky="w")
        self.method_var = tk.StringVar(value="Jaccard")
        ttk.Combobox(filter_frame, textvariable=self.method_var, state="readonly", width=10,
                     values=list(KH_METHOD_CODES)).grid(row=0, column=1, sticky="w")
        self.filter_var = tk.StringVar(value="Top")
        ttk.Radiobutton(filter_frame, text="Top", value="Top", variable=self.filter_var,
                        command=self._update_option_state).grid(row=1, column=0, sticky="w")
        self.edges_var = tk.StringVar(value="60")
        ttk.Entry(filter_frame, textvariable=self.edges_var, width=8).grid(row=1, column=1, sticky="w")
        ttk.Radiobutton(filter_frame, text="Coef. >=", value="Coef", variable=self.filter_var,
                        command=self._update_option_state).grid(row=2, column=0, sticky="w")
        self.threshold_var = tk.StringVar(value="0.2")
        ttk.Entry(filter_frame, textvariable=self.threshold_var, width=8).grid(row=2, column=1, sticky="w")

        self.checks = {}
        items = (
            ("standardize", "Standardize coef. (variables only; Top only)", True),
            ("darker_lines", "Darker lines for stronger edges", False),
            ("show_coef", "Show coef.", False),
            ("bubble", "Bubble plot", True),
            ("smaller_nodes", "Smaller Nodes (excludes bubble plot)", False),
            ("mst_highlight", "Highlight the minimum spanning tree", False),
            ("mst_only", "Draw the minimum spanning tree only", False),
            ("avoid_overlap", "Avoid overlapping of labels", True),
            ("transparent", "Transparent colours", True),
            ("grayscale", "Grayscale", False),
            ("bold", "Bold", False),
        )
        row = 2
        for key, label, default in items:
            var = tk.BooleanVar(value=default)
            check = ttk.Checkbutton(right, text=label, variable=var)
            check.grid(row=row, column=0, columnspan=3, sticky="w")
            self.checks[key] = (var, check)
            row += 1

        bubble_row = ttk.Frame(right)
        bubble_row.grid(row=row, column=0, columnspan=3, sticky="w")
        ttk.Label(bubble_row, text="size").pack(side=tk.LEFT, padx=(18, 4))
        self.bubble_var = tk.StringVar(value="100")
        ttk.Entry(bubble_row, textvariable=self.bubble_var, width=6).pack(side=tk.LEFT)
        ttk.Label(bubble_row, text="%").pack(side=tk.LEFT)
        row += 1

        corr_row = ttk.Frame(right)
        corr_row.grid(row=row, column=0, columnspan=3, sticky="w", pady=(4, 0))
        self.correlation_on = tk.BooleanVar(value=False)
        ttk.Checkbutton(corr_row, text="Explore changes in co-occurrence patterns: correlation with",
                        variable=self.correlation_on, command=self._update_option_state).pack(side=tk.LEFT)
        self.correlation_var = tk.StringVar(value="Position")
        self.correlation_box = ttk.Combobox(corr_row, textvariable=self.correlation_var, width=12, state="readonly",
                                            values=["Position", "Heading1", "Heading2", "Heading3", "Heading4", "Heading5"])
        self.correlation_box.pack(side=tk.LEFT, padx=4)
        row += 1

        size_row = ttk.LabelFrame(right, text="Plot", padding=4)
        size_row.grid(row=row, column=0, columnspan=3, sticky="ew", pady=6)
        self.font_var = tk.StringVar(value="100")
        self.plot_var = tk.StringVar(value="640")
        self.edge_line_var = tk.StringVar(value="100")
        self.node_line_var = tk.StringVar(value="100")
        for index, (label, var) in enumerate((("Font size %", self.font_var), ("Plot size", self.plot_var),
                                              ("Line width: edge %", self.edge_line_var),
                                              ("node %", self.node_line_var))):
            ttk.Label(size_row, text=label).grid(row=index // 2, column=(index % 2) * 2, sticky="w", padx=(0, 4))
            ttk.Entry(size_row, textvariable=var, width=7).grid(row=index // 2, column=(index % 2) * 2 + 1, sticky="w")
        self.color_box_values = list(KH_COMMUNITY_CODES) + list(KH_CENTRALITY_CODES) + ["None"]

    def _update_option_state(self):
        variables = self.edge_type_var.get() != "words - words"
        self.variable_box.configure(state="readonly" if variables else "disabled")
        standardize_var, standardize_check = self.checks["standardize"]
        top = self.filter_var.get() == "Top"
        standardize_check.configure(state="normal" if (variables and top) else "disabled")
        if not (variables and top):
            standardize_var.set(False)
        mst_only_var, mst_only_check = self.checks["mst_only"]
        mst_only_check.configure(state="disabled" if variables else "normal")
        if variables:
            mst_only_var.set(False)
        self.correlation_box.configure(state="readonly" if self.correlation_on.get() else "disabled")
        bubble_var, bubble_check = self.checks["bubble"]
        small_var, _small = self.checks["smaller_nodes"]
        if small_var.get():
            bubble_var.set(False)

    # ------------------------------------------------------------- defaults
    def _fill_defaults(self):
        pages = list(getattr(self.parent, "pages", []) or [])
        last = self.settings.get("unit")
        if not last or last not in KH_NETWORK_UNIT_TYPES:
            last = kh_default_unit(pages)
        self.unit_var.set(last)
        self.level_var.set(self.settings.get("analysis_level", "Corpus"))
        def text_of(value):
            return "" if value in (None, "") else str(value)

        self.entries["min_tf"].set(text_of(self.settings.get("min_tf", 2)))
        self.entries["max_tf"].set(text_of(self.settings.get("max_tf")))
        self.entries["min_df"].set(text_of(self.settings.get("min_df", 1)))
        self.entries["max_df"].set(text_of(self.settings.get("max_df")))
        self.edge_type_var.set(self.settings.get("edge_type", "words - words"))
        self.variable_var.set(self.settings.get("variable", "Heading1"))
        self.split_var.set(self.settings.get("split_source", "qwik"))
        self.morph_path = self.settings.get("morph_path", "") or ""
        self.morph_sig = self.settings.get("morph_signature")
        self.morph_name_var.set(Path(self.morph_path).name if self.morph_path else "No file chosen")
        self._split_changed(refresh=False)
        self.method_var.set(self.settings.get("method", "Jaccard"))
        self.filter_var.set("Coef" if self.settings.get("filter") == "Coef" else "Top")
        self.edges_var.set(str(self.settings.get("edges", 60)))
        self.threshold_var.set(text_of(self.settings.get("threshold", 0.2)))
        for key, (var, _check) in self.checks.items():
            var.set(bool(self.settings.get(key, KH_NETWORK_DEFAULTS.get(key, False))))
        self.bubble_var.set(text_of(self.settings.get("bubble_percent", 100)))
        self.font_var.set(text_of(self.settings.get("font_percent", 100)))
        self.plot_var.set(text_of(self.settings.get("plot_size", 640)))
        self.edge_line_var.set(text_of(self.settings.get("edge_line_percent", 100)))
        self.node_line_var.set(text_of(self.settings.get("node_line_percent", 100)))
        self.correlation_on.set(self.settings.get("correlation", "None") != "None")
        if self.settings.get("correlation", "None") != "None":
            self.correlation_var.set(self.settings["correlation"])
        self._build_pos_checks()
        chosen = self.settings.get("pos_names")
        if chosen is None:
            self._set_pos_default()
        else:
            self._set_pos(False)
            for name in chosen:
                if name in self.pos_vars:
                    self.pos_vars[name].set(True)
        self._update_option_state()
        self.refresh_default_tf()

    def _pos_list(self):
        return list(qkhwords.KH_POS_ORDER) if _rules_japanese() else list(qkhwords.KH_POS_ORDER_EN)

    def _build_pos_checks(self):
        for child in self.pos_inner.winfo_children():
            child.destroy()
        self.pos_vars = {}
        for name in self._pos_list():
            var = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.pos_inner, text=name, variable=var).pack(anchor="w")
            self.pos_vars[name] = var

    def _set_pos(self, value):
        for var in self.pos_vars.values():
            var.set(value)

    def _set_pos_default(self):
        order = qkhwords.KH_POS_ORDER if _rules_japanese() else qkhwords.KH_POS_ORDER_EN
        names = set(qkhwords.default_pos_names(order))
        for name, var in self.pos_vars.items():
            var.set(name in names)

    def selected_pos(self):
        return [name for name in self._pos_list() if self.pos_vars.get(name) and self.pos_vars[name].get()]

    # ------------------------------------------------------------- checks
    def _start_background(self, job, done):
        def run():
            try:
                done(("ok", job()))
            except Exception as exc:  # reported to the user, never swallowed
                LOGGER.exception("KH network check failed")
                done(("error", str(exc)))

        threading.Thread(target=run, daemon=True, name="kh-network-check").start()

    def _on_min_tf_written(self, *_args):
        if not self._tf_quiet:
            self._tf_user_generation = self._tf_generation

    def _tf_key(self):
        """The settings the automatic minimum TF depends on (read on the main thread)."""
        return (self.level_var.get(), self.unit_var.get(), self.edge_type_var.get(),
                self.variable_var.get(), tuple(self.selected_pos()), self.split_var.get(), self.morph_path)

    def _split_changed(self, refresh=True):
        kh = self.split_var.get() == "kh"
        for child in self.level_frame.winfo_children():
            child.configure(state="disabled" if kh else "normal")
        self.morph_button.configure(state="normal" if kh else "disabled")
        self.split_note_var.set("KH Coder word splitting: the exclude list applies; join rules do not."
                                if kh else "")
        if refresh:
            self.refresh_default_tf()

    def choose_morph_file(self):
        path = filedialog.askopenfilename(
            parent=self, title="KH Coder word-splitting file",
            filetypes=[("KH Coder word splitting", "*_ch.txt"), ("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        self.morph_path = path
        self.morph_sig = qkhmorph.file_signature(path)
        self.morph_name_var.set(Path(path).name)
        self.split_var.set("kh")
        self._split_changed()

    def _poll_check(self):
        try:
            while True:
                kind, payload = self.check_queue.get_nowait()
                if kind == "default_tf":
                    generation, key, result = payload
                    if generation != self._tf_generation:
                        continue  # superseded by a later request
                    self._tf_running = False
                    if result[0] == "error":
                        if self._ok_waiting:
                            self._ok_waiting = False
                            self.ok_button.state(["!disabled"])
                        self.calc_var.set("")
                        messagebox.showerror("Word splitting", result[1], parent=self)
                        continue
                    if key != self._tf_key():
                        self.refresh_default_tf()  # settings changed while it ran: ask again
                        continue
                    if result[0] == "ok" and self._tf_user_generation != generation:
                        self._tf_quiet = True
                        try:
                            self.entries["min_tf"].set(str(result[1]))
                        finally:
                            self._tf_quiet = False
                    if self._ok_waiting:
                        self._ok_waiting = False
                        self.ok_button.state(["!disabled"])
                        self.calc_var.set("")
                        self.ok()
                        if not self.winfo_exists():
                            return
                elif kind == "count":
                    if payload[0] == "ok":
                        self.count_var.set(f"Number of selected words: {payload[1]}")
                    else:
                        self.count_var.set("Number of selected words: -")
                        messagebox.showerror("Check failed", payload[1], parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self._poll_after_id = self.after(100, self._poll_check)

    def refresh_default_tf(self):
        order = qkhwords.KH_POS_ORDER if _rules_japanese() else qkhwords.KH_POS_ORDER_EN
        if self.split_var.get() == "kh" and not self.morph_path:
            self._tf_running = False
            return  # nothing to count until a file is chosen
        snap = self._snapshot()
        pos_names = snap["pos_names"] or qkhwords.default_pos_names(order)
        self._tf_generation += 1
        generation = self._tf_generation
        key = self._tf_key()
        self._tf_requested_key = key
        self._tf_running = True

        def job():
            table, _units = self._word_table_for(snap, pos_names)
            return qkhwords.default_min_tf(table.tf.tolist(), japanese=_rules_japanese())

        self._start_background(job, lambda result: self.check_queue.put(("default_tf", (generation, key, result))))

    def _snapshot(self):
        """Tk values read on the main thread, for the worker to use."""
        level = self.level_var.get()
        return {
            "split_source": self.split_var.get(),
            "morph_path": self.morph_path,
            "morph_sig": self.morph_sig,
            "exclude_words": self.parent.exclude_words,
            "pages": list(self.parent.analysis_pages_for_level(level)) if self.split_var.get() != "kh" else [],
            "unit": self.unit_var.get(),
            "variable_mode": self.edge_type_var.get() != "words - words",
            "variable": self.variable_var.get(),
            "pos_names": self.selected_pos(),
        }

    def _word_table_for(self, snap, pos_names, limits=None):
        """(word table, units) for a snapshot of the dialog and a POS list; ``limits`` are the parsed TF/DF values."""
        units, corpus = kh_word_source(
            snap["split_source"] == "kh", snap["unit"], snap["exclude_words"],
            pages=snap["pages"], join_rules=self.parent.join_rules, apply_unknown=self.parent.kh_apply_unknown,
            path=snap["morph_path"], signature=snap["morph_sig"],
        )
        # TF is the whole text's count, taken before the units without the variable are dropped
        if snap["variable_mode"]:
            units = qkhwords.drop_missing_units(units, snap["variable"])
        if limits is None:
            limits = {"min_tf": 1, "max_tf": None, "min_df": 1, "max_df": None}
        table = qkhwords.build_word_table(units, pos_names, limits["min_tf"], limits["max_tf"],
                                          limits["min_df"], limits["max_df"], corpus_tf=corpus)
        return table, units

    def check_words(self):
        try:
            parsed = qkhwords.kh_network_settings({
                "min_tf": self.entries["min_tf"].get(),
                "max_tf": self.entries["max_tf"].get(),
                "min_df": self.entries["min_df"].get(),
                "max_df": self.entries["max_df"].get(),
            })
        except qkhwords.NetworkSettingsError as exc:
            messagebox.showerror("Check", str(exc), parent=self)
            return
        snap = self._snapshot()
        pos_names = snap["pos_names"]
        self.count_var.set("Number of selected words: counting...")

        def job():
            table, _units = self._word_table_for(snap, pos_names, parsed)
            return len(table.names)

        self._start_background(job, lambda result: self.check_queue.put(("count", result)))

    # ------------------------------------------------------------- OK
    def open_qwik_network(self):
        self._discard()
        CooccurrenceSettingsWindow(self.parent)

    def ok(self):
        kh = self.split_var.get() == "kh"
        if kh:
            if not self.morph_path:
                messagebox.showwarning("Word splitting", "Choose the KH Coder word-splitting file "
                                       "(config/khcN/khcN_ch.txt) first.", parent=self)
                return
            if qkhmorph.file_signature(self.morph_path) is None:
                messagebox.showerror("Word splitting", "The KH Coder word-splitting file cannot be read: "
                                     f"{Path(self.morph_path).name}", parent=self)
                return
            if qkhmorph.file_signature(self.morph_path) != self.morph_sig:
                messagebox.showwarning("Word splitting", "The file has changed since it was chosen. "
                                       "Choose it again.", parent=self)
                return
        elif not self.parent.pages:
            messagebox.showwarning("Not indexed", "Index sources before analyzing.", parent=self)
            return
        if self._tf_user_generation != self._tf_generation:
            # the user has not typed a minimum TF since the last request: use the automatic value
            if self._tf_key() != self._tf_requested_key:
                self.refresh_default_tf()
            if self._tf_running:
                self._ok_waiting = True
                self.ok_button.state(["disabled"])
                self.calc_var.set("Calculating the minimum TF…")
                return
        try:
            raw = {
                "min_tf": self.entries["min_tf"].get(),
                "max_tf": self.entries["max_tf"].get(),
                "min_df": self.entries["min_df"].get(),
                "max_df": self.entries["max_df"].get(),
                "edges": self.edges_var.get(),
                "threshold": self.threshold_var.get() if self.filter_var.get() == "Coef" else "",
                "size_percent": 100,
                "font_percent": self.font_var.get(),
                "line_percent": self.edge_line_var.get(),
                "plot_size": self.plot_var.get(),
            }
            if self.filter_var.get() == "Top":
                raw["threshold"] = ""
            parsed = qkhwords.kh_network_settings(raw)
            pos_names = self.selected_pos()
            if not pos_names:
                raise qkhwords.NetworkSettingsError("Select at least one part of speech.")
            if self.filter_var.get() == "Coef" and parsed["threshold"] is None:
                raise qkhwords.NetworkSettingsError("Coef. >=: enter a number between 0 and 1.")
            bubble = _kh_number(self.bubble_var.get(), "Bubble size %", minimum=1)
        except qkhwords.NetworkSettingsError as exc:
            messagebox.showerror("Co-occurrence network", str(exc), parent=self)
            return
        settings = {
            "analysis_level": self.level_var.get(),
            "unit": self.unit_var.get(),
            "split_source": "kh" if kh else "qwik",
            "morph_path": self.morph_path if kh else "",
            "morph_signature": self.morph_sig if kh else None,
            "min_tf": parsed["min_tf"],
            "max_tf": parsed["max_tf"],
            "min_df": parsed["min_df"],
            "max_df": parsed["max_df"],
            "pos_names": pos_names,
            "edge_type": self.edge_type_var.get(),
            "variable": self.variable_var.get(),
            "method": self.method_var.get(),
            "filter": self.filter_var.get(),
            "edges": parsed["edges"],
            "threshold": parsed["threshold"],
            "standardize": bool(self.checks["standardize"][0].get()),
            "darker_lines": bool(self.checks["darker_lines"][0].get()),
            "show_coef": bool(self.checks["show_coef"][0].get()),
            "bubble": bool(self.checks["bubble"][0].get()),
            "bubble_percent": bubble,
            "smaller_nodes": bool(self.checks["smaller_nodes"][0].get()),
            "mst_highlight": bool(self.checks["mst_highlight"][0].get()),
            "mst_only": bool(self.checks["mst_only"][0].get()),
            "correlation": self.correlation_var.get() if self.correlation_on.get() else "None",
            "avoid_overlap": bool(self.checks["avoid_overlap"][0].get()),
            "transparent": bool(self.checks["transparent"][0].get()),
            "grayscale": bool(self.checks["grayscale"][0].get()),
            "font_percent": parsed["font_percent"],
            "bold": bool(self.checks["bold"][0].get()),
            "plot_size": parsed["plot_size"],
            "edge_line_percent": parsed["line_percent"],
            "node_line_percent": _kh_number(self.node_line_var.get(), "Node line width %", minimum=1),
            "color_mode": self.settings.get("color_mode", KH_NETWORK_DEFAULTS["color_mode"]),
        }
        self.parent.kh_network_settings = dict(settings)
        self._discard()
        self.parent.start_kh_network(settings)


def _kh_number(raw, label, minimum=1):
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise qkhwords.NetworkSettingsError(f"{label}: '{raw}' is not a number.") from exc
    if value < minimum:
        raise qkhwords.NetworkSettingsError(f"{label}: must be at least {minimum}.")
    return value


class KHNetworkWindow(CooccurrenceWindow):
    """Result of the KH Coder-compatible network, drawn as KH Coder's ggplot2 picture (network.txt).

    Layout and the label step are computed once in the worker thread; the picture is redrawn on the
    canvas in KH Coder's pixel space (width 4/3 of the plot size) and scaled evenly to the window."""

    # Word labels: 4 * font_size * .pt, times dpi / 72, times 1.28. The factor is measured on the
    # reference picture (沖縄: 34 px of ink, 36 px advance); the source of it is not in the R code we have.
    # Coefficient labels (3.5 * .pt) already match the reference without it.
    NODE_LABEL_FACTOR = 1.28

    def __init__(self, parent, title, pages, result):
        self.kh = result
        self.kh_units = result.get("units", [])
        self.kh_pos_cache = {}
        self.kh_color_cache = {}
        self.kh_labels = {}
        self.kh_nodes_drawn = {}
        net = result["net"]
        names = result["names"]
        matrix = result["matrix"]
        settings = result["settings"]
        self.kh_settings = settings

        method_label = settings["method"]
        edges = []
        for vertex_i, vertex_j, weight in net.vertex_edges:
            row_i, row_j = net.nodes[vertex_i], net.nodes[vertex_j]
            pair = int(np.count_nonzero((matrix[row_i] > 0) & (matrix[row_j] > 0)))
            edges.append(CooccurrenceEdge(names[row_i], names[row_j], float(weight), pair, method_label))
        frequencies = {names[row]: freq for row, freq in enumerate(net.frequencies)}
        metadata = {
            "metric": method_label,
            "unit": settings["unit"],
            "unit_count": len(self.kh_units) or result.get("unit_count", 0),
            "candidate_count": len(names),
            "display_terms": [names[net.nodes[v]] for v in range(len(net.nodes))],
        }
        min_score = min((edge.score for edge in edges), default=0.0)
        super().__init__(
            parent, title, pages, edges, frequencies, metadata, min_score,
            mst_highlight=settings["mst_highlight"], mst_only=False, small_nodes=settings["smaller_nodes"],
        )
        self.kh_show_coef = tk.BooleanVar(value=settings["show_coef"])
        self.kh_darker = tk.BooleanVar(value=settings["darker_lines"])
        self.kh_bubble = tk.BooleanVar(value=settings["bubble"])
        self.kh_smaller = tk.BooleanVar(value=settings["smaller_nodes"])
        self.kh_gray = tk.BooleanVar(value=settings["grayscale"])
        self.kh_mst = tk.BooleanVar(value=settings["mst_highlight"])
        self.kh_avoid = tk.BooleanVar(value=settings.get("avoid_overlap", True))
        self.kh_color = tk.StringVar(value=kh_initial_colour(settings))
        self._drop_base_mst_checkbox()
        self._build_kh_controls()
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        if result.get("note"):
            self.status_note = result["note"]
            LOGGER.warning("KH network: %s", result["note"])

    def close_window(self):
        self._discard()

    # ------------------------------------------------------------- toolbar
    def _drop_base_mst_checkbox(self):
        for widget in self.winfo_children():
            for child in widget.winfo_children():
                if isinstance(child, ttk.Checkbutton) and str(child.cget("text")) == "Minimum spanning tree only":
                    child.destroy()

    def _build_kh_controls(self):
        main = [child for child in self.winfo_children() if isinstance(child, ttk.PanedWindow)][0]
        info_bar = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, 0))
        info_bar.pack(fill=tk.X, before=main)
        self.kh_info_label = ttk.Label(info_bar, text=self._info_line(), style="Muted.TLabel")
        self.kh_info_label.pack(side=tk.LEFT)
        bar = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, qtheme.SP_XS))
        bar.pack(fill=tk.X, before=main)
        ttk.Label(bar, text="Colour:").pack(side=tk.LEFT, padx=(0, qtheme.SP_XS))
        values = list(KH_COMMUNITY_CODES) + list(KH_CENTRALITY_CODES) + ["None"]
        if self.kh_settings.get("correlation", "None") != "None":
            values.insert(0, "Correlation")
        if self.kh.get("variables"):
            values = ["color", "grayscale"]
            self.kh_color.set("color")
        box = ttk.Combobox(bar, textvariable=self.kh_color, values=values, state="readonly", width=24)
        box.pack(side=tk.LEFT)
        box.bind("<<ComboboxSelected>>", lambda _e: self.draw_network())
        checks = ttk.Frame(self, padding=(qtheme.SP_SM, 0, qtheme.SP_SM, qtheme.SP_XS))
        checks.pack(fill=tk.X, before=main)
        for index, (text, var) in enumerate((("Show coef.", self.kh_show_coef), ("Darker lines", self.kh_darker),
                          ("Bubble plot", self.kh_bubble), ("Smaller nodes", self.kh_smaller),
                          ("Grayscale", self.kh_gray), ("MST", self.kh_mst), ("Avoid overlap", self.kh_avoid))):
            ttk.Checkbutton(checks, text=text, variable=var, command=self._on_option_changed).grid(
                row=index // 4, column=index % 4, sticky=tk.W, padx=(0, qtheme.SP_MD), pady=qtheme.SP_XS)

    def _info_line(self):
        net = self.kh["net"]
        shown_nodes, shown_edges = len(net.nodes), len(net.vertex_edges)
        # KH Coder: graph.density of the drawn graph (edges / possible pairs of its vertices)
        density = 2.0 * shown_edges / (shown_nodes * (shown_nodes - 1)) if shown_nodes > 1 else 0.0
        line = qkhdraw.info_line(
            shown_nodes, net.total_nodes, shown_edges, net.total_edges, density, net.threshold,
        )
        if self.kh_settings.get("split_source") == "kh":
            line = f"Words: KH Coder word splitting: {Path(self.kh_settings.get('morph_path') or '').name}. {line}"
        return line

    def _uses_kh_file(self):
        return self.kh_settings.get("split_source") == "kh"

    def show_node_examples(self, term):
        if not self._uses_kh_file():
            return super().show_node_examples(term)
        NodeExamplesWindow(self, term, kh_unit_examples(self.kh_units, term))

    def show_selected_edge_examples(self, _event=None):
        if not self._uses_kh_file():
            return super().show_selected_edge_examples(_event)
        selection = self.tree.selection()
        if not selection:
            return
        index = self.edge_item_ids.get(selection[0])
        if index is None:
            return
        edge = self.edges[index]
        EdgeExamplesWindow(self, edge, kh_edge_examples(self.kh_units, edge.left, edge.right))

    def _on_option_changed(self):
        self.kh_info_label.configure(text=self._info_line())
        self.draw_network()

    # ------------------------------------------------------------- data
    def _vertex_names(self):
        net = self.kh["net"]
        return [self.kh["names"][net.nodes[v]] for v in range(len(net.nodes))]

    def _plot_size(self):
        return int(self.kh_settings.get("plot_size", 640))

    def _community_members(self, code):
        if code not in self.kh_color_cache:
            try:
                members = qkhnet.communities(self.kh["net"], code)
            except Exception as exc:  # shown, not silent
                LOGGER.exception("KH network communities failed")
                self.status_note = f"Communities failed: {exc}"
                members = [1] * len(self._vertex_names())
            self.kh_color_cache[code] = members
        return self.kh_color_cache[code]

    def _centrality(self, code):
        key = ("centrality", code)
        if key not in self.kh_color_cache:
            self.kh_color_cache[key] = [float(v) for v in qkhnet.centrality(self.kh["net"], code)]
        return self.kh_color_cache[key]

    def _positions(self):
        """Node positions 0..1 per axis, after the label step when Avoid overlap is on."""
        key = ("positions", bool(self.kh_avoid.get()))
        if key not in self.kh_pos_cache:
            self.kh_pos_cache[key] = qkhlabels.final_positions(
                self.kh["layout"], self._vertex_names(), self._plot_size(),
                avoid_overlap=bool(self.kh_avoid.get()),
            )
        return self.kh_pos_cache[key]

    def _correlations(self):
        """KH Coder's correlation (network.txt p4): Pearson of the edge's co-presence, and of each word's
        presence, with the variable; clamped to the limits; NaN where the R code gives NA."""
        choice = self.kh_settings.get("correlation", "None")
        if choice == "None":
            return None
        values = kh_numeric_variable(self.kh_units, choice)
        if values is None:
            messagebox.showwarning(
                "Correlation",
                f"{choice} is not numeric in every unit: choose Position or numeric headings.",
                parent=self,
            )
            return None
        y = [float(v) for v in values]
        matrix = self.kh["matrix"]
        net = self.kh["net"]
        present = matrix > 0
        edge_pos = []
        for vertex_i, vertex_j, _weight in net.vertex_edges:
            both = present[net.nodes[vertex_i]] & present[net.nodes[vertex_j]]
            edge_pos.append(qkhdraw.pearson([float(v) for v in both], y))
        if edge_pos and all(math.isnan(v) for v in edge_pos):
            edge_pos = [0.0 for _ in edge_pos]
        low = float(self.kh_settings.get("cor_var_min", -1))
        high = float(self.kh_settings.get("cor_var_max", 1))
        edge_pos = [qkhdraw.clamp_correlation(v, low, high) if not math.isnan(v) else v for v in edge_pos]
        finite = [v for v in edge_pos if not math.isnan(v)]
        lo_e, hi_e = (min(finite), max(finite)) if finite else (0.0, 0.0)
        node_pos = []
        for row in net.nodes:
            value = qkhdraw.pearson([float(v) for v in present[row]], y)
            if not math.isnan(value):
                value = min(hi_e, max(lo_e, value))
            node_pos.append(value)
        return node_pos, edge_pos, (lo_e, hi_e)

    # ------------------------------------------------------------- drawing
    def _node_colour(self, v, members, counts, levels, centrality, cor, degree, mode, grey):
        """(fill colour, or None for no-fill) of one word, as the ggplot2 colour scales give it."""
        if mode in KH_COMMUNITY_CODES:
            if counts[members[v]] <= 1:
                return "#FFFFFF"
            palette = qkhdraw.community_grey(levels) if grey else qkhdraw.community_palette(levels)
            return palette.get(members[v], "#FFFFFF")
        if mode in KH_CENTRALITY_CODES and centrality is not None:
            low, high = min(centrality), max(centrality)
            if grey:
                palette = [qkhdraw.grey(1 - 0.6 * i / 99) for i in range(100)]
            else:
                palette = qkhdraw.centrality_palette()
            return qkhdraw.palette_colour(palette, centrality[v], low, high)
        if mode == "Correlation" and cor is not None:
            node_value = cor[0][v]
            if math.isnan(node_value):
                return "#7F7F7F"
            lo_e, hi_e = cor[2]
            if grey:
                palette = [qkhdraw.grey(1 - i / 99) for i in range(100)]
            else:
                palette = qkhdraw.correlation_palette()
            return qkhdraw.palette_colour(palette, node_value, lo_e, hi_e)
        if mode in ("color", "grayscale") and self.kh.get("variables"):
            top = max(degree) + 1 if max(degree) else 1
            index = min(4, degree[v] * 5 // top)
            return qkhdraw.DEGREE_BASE[index]
        return "#FFFFFF"

    def draw_network(self, size=None):
        """Redraw the picture. ``size`` (width, height in pixels) overrides the canvas size, for tests."""
        canvas = self.canvas
        canvas.delete("all")
        self.kh_labels = {}
        self.kh_nodes_drawn = {}
        if size is None:
            cw, ch = max(canvas.winfo_width(), 300), max(canvas.winfo_height(), 300)
        else:
            cw, ch = size
        geo = qkhlabels.plot_geometry(self._plot_size())
        k, dpi = geo["k"], geo["dpi"]
        W, H = geo["width"], geo["height"]
        scale = min(cw / W, ch / H)
        off_x, off_y = (cw - W * scale) / 2, (ch - H * scale) / 2

        def canvas_xy(px, py):
            return off_x + px * scale, off_y + py * scale

        # 1.13 x 1.08 units (network.txt p4: xlim -0.065..1.065, ylim -0.04..1.04) at a fixed scale,
        # in the 78 % panel left of the legend. The margins are calibrated to the reference picture
        # a saved KH Coder network picture (node centres within 1 px); see KH_PANEL_MARGINS_K.
        legend_w = 0.22 * W
        panel_w = W - legend_w
        left_k, top_k, bottom_k = KH_PANEL_MARGINS_K
        unit = min((H - (top_k + bottom_k) * k) / 1.08, (panel_w - left_k * k) / 1.13)

        def pic(pos):
            return left_k * k + (pos[0] + 0.065) * unit, top_k * k + (1.04 - pos[1]) * unit

        net = self.kh["net"]
        names = self._vertex_names()
        n = len(names)
        positions = self._positions()
        coords = [pic(positions[v]) for v in range(n)]
        mode = self.kh_color.get()
        if self.kh.get("variables"):
            mode = "color"
        grey = bool(self.kh_gray.get())
        community = KH_COMMUNITY_CODES.get(mode)
        members = self._community_members(community) if community else [1] * n
        counts = Counter(members)
        levels = sorted({m for m in members if counts[m] > 1})
        centrality = self._centrality(KH_CENTRALITY_CODES[mode]) if mode in KH_CENTRALITY_CODES else None
        correlation = self._correlations() if mode == "Correlation" else None
        variable_flags = [names[v].startswith("<>") for v in range(n)]
        degree = [0] * n
        for vi, vj, _w in net.vertex_edges:
            degree[vi] += 1
            degree[vj] += 1
        if "mst" not in self.kh_pos_cache:
            try:
                self.kh_pos_cache["mst"] = list(qkhnet.mst_flags(net))
            except Exception as exc:
                LOGGER.exception("KH network MST failed")
                self.kh_pos_cache["mst"] = [False] * len(net.vertex_edges)
                self.status_note = f"MST failed: {exc}"
        mst = self.kh_pos_cache["mst"]
        edge_pct = self.kh_settings.get("edge_line_percent", 100) / 100.0
        node_pct = self.kh_settings.get("node_line_percent", 100) / 100.0
        transparent = bool(self.kh_settings.get("transparent", True))

        # word sizes (ggplot2 scale_size_area)
        small = bool(self.kh_smaller.get())
        bubble = bool(self.kh_bubble.get())
        bubble_pct = self.kh_settings.get("bubble_percent", 100)
        frequencies = [float(net.frequencies[net.nodes[v]]) for v in range(n)]
        word_ids = [v for v in range(n) if not variable_flags[v]]
        word_sizes = qkhdraw.word_sizes(
            [frequencies[v] for v in word_ids], bubble=bubble, bubble_percent=bubble_pct, small=small,
        )
        sizes = {v: word_sizes[i] for i, v in enumerate(word_ids)}
        vv = 6.2 if small else 20.0
        fmax = max((frequencies[v] for v in word_ids), default=0.0)

        # edges (geom_edges), in KH Coder's order: MST highlight, else darker lines, else colour
        weights = [w for _vi, _vj, w in net.vertex_edges] or [1.0]
        wmin, wmax = min(weights), max(weights)
        edge_colour = "#ADADAD" if small else "#8C8C8C"
        if mode == "None":
            edge_colour = "#666666"
        corr_edges = correlation[1] if correlation else None
        def edge_px(size):
            # ggplot2 size (mm) of a line in picture pixels, scaled to the window
            return size * qkhdraw.PT * (dpi / 96.0) * edge_pct * scale

        base_width = edge_px(0.4)
        for index, (vi, vj, weight) in enumerate(net.vertex_edges):
            x1, y1 = canvas_xy(*coords[vi])
            x2, y2 = canvas_xy(*coords[vj])
            frac = (weight - wmin) / (wmax - wmin) if wmax > wmin else 1.0
            width = base_width
            colour = edge_colour
            if corr_edges is not None:
                width = edge_px(0.6)
                value = corr_edges[index]
                if math.isnan(value):
                    colour = "#7F7F7F"
                else:
                    lo_e, hi_e = correlation[2]
                    palette = [qkhdraw.grey(1 - i / 99) for i in range(100)] if grey else qkhdraw.correlation_palette()
                    colour = qkhdraw.palette_colour(palette, value, lo_e, hi_e)
                if grey:
                    canvas.create_line(x1, y1, x2, y2, fill="#000000", width=max(0.5, edge_px(1.5)))
                    width = edge_px(1.0)
            elif self.kh_mst.get() and index < len(mst):
                colour = qkhdraw.blend("#1A1A1A", 1.0 if mst[index] else 0.3)
            elif self.kh_darker.get():
                colour = qkhdraw.blend("#1A1A1A", 0.2 + 0.8 * frac)
            dash = ()
            if community and members[vi] != members[vj]:
                dash = (max(1, round(2 * scale)), max(1, round(3 * scale)))
            canvas.create_line(x1, y1, x2, y2, fill=colour, width=max(0.5, width), dash=dash)

        # nodes: full disc (alpha 0.62), inner disc (size * 0.41, alpha 0.85), border (stroke 0.5)
        alpha_full = 0.62 if transparent else 1.0
        border_colour = "#333333" if transparent else "#666666"
        if mode == "None" or (correlation is not None and grey):
            border_colour = "#000000"
        border_width = max(0.5, 0.5 * node_pct * qkhdraw.STROKE_PX * (dpi / 96.0) * scale)
        if transparent:
            border_colour = qkhdraw.blend(border_colour, alpha_full)
        cor_nodes = correlation[0] if correlation else None
        for v in range(n):
            x, y = canvas_xy(*coords[v])
            if variable_flags[v]:
                diam = qkhdraw.node_diameter_px(vv, 0.5, k) * scale
                side = 0.886227 * diam / 2
                fill = qkhdraw.blend("#FB8072", 0.8)
                canvas.create_rectangle(x - side, y - side, x + side, y + side, fill=fill, outline="#7F7F7F")
                self.kh_nodes_drawn[v] = (x, y, side)
                self._label(v, names[v], x, y, side, small)
                continue
            fill_colour = self._node_colour(v, members, counts, levels, centrality,
                                            (cor_nodes, correlation[1], correlation[2]) if correlation else None,
                                            degree, mode, grey)
            size = sizes[v]
            diam = qkhdraw.node_diameter_px(size, 0.5, k) * scale
            radius = diam / 2
            full = qkhdraw.blend(fill_colour, alpha_full) if fill_colour != "#FFFFFF" else "#FFFFFF"
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, fill=full, outline="")
            if fill_colour != "#FFFFFF":
                core_r = qkhdraw.node_diameter_px(qkhdraw.core_size(size), 0.5, k) * scale / 2
                core = qkhdraw.blend(fill_colour, 0.85, base=full)
                canvas.create_oval(x - core_r, y - core_r, x + core_r, y + core_r, fill=core, outline="")
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, outline=border_colour,
                               width=border_width, fill="")
            self.kh_nodes_drawn[v] = (x, y, radius)
            self._label(v, names[v], x, y, radius, small)

        self._draw_node_labels(scale, unit, k, small)
        if self.kh_show_coef.get():
            self._draw_coefficients(net, coords, canvas_xy, scale, k)
        word_freqs = [frequencies[v] for v in word_ids]
        legend_args = (W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, counts, levels,
                       centrality, correlation, word_freqs, bubble, wmin, wmax, grey)
        # long lists (many subgraphs) are squeezed so the legend stays inside the picture
        natural = self._draw_legends(*legend_args, dry=True)
        available = 0.96 * H
        squeeze = min(1.0, available / natural) if natural > 0 else 1.0
        self._draw_legends(*legend_args, squeeze=squeeze)

    # label and text helpers ---------------------------------------------
    @staticmethod
    def _font_family():
        import tkinter.font as tkfont

        available = set(tkfont.families())
        for family in ("Meiryo UI", "Yu Gothic UI", "Hiragino Sans", "Noto Sans CJK JP", "MS Gothic"):
            if family in available:
                return family
        return "TkDefaultFont"

    def _font(self, px_em, bold=False):
        """Tk font of a pixel em size (negative sizes are pixels)."""
        size = max(6, int(round(px_em)))
        return (self._font_family(), -size, "bold" if bold else "normal")

    def _label(self, index, text, x, y, radius, small):
        self.kh_labels[index] = {"text": text.replace("<>", "", 1) if text.startswith("<>") else text,
                                 "x": x, "y": y, "radius": radius, "small": small}

    def _draw_node_labels(self, scale, unit, k, small):
        font_percent = self.kh_settings.get("font_percent", 100) / 100.0
        em = 4 * font_percent * qkhdraw.PT * k * self.NODE_LABEL_FACTOR * scale
        font = self._font(em, bool(self.kh_settings.get("bold")))
        grey_box = bool(self.kh_gray.get()) and not small and self.kh_color.get() in (
            set(KH_COMMUNITY_CODES) | {"Correlation"})
        for index in sorted(self.kh_labels):
            item = self.kh_labels[index]
            # ggplot centres the glyph box on the node; Tk centres the line box, which sits about
            # 0.2 em lower for CJK text (measured against the reference picture)
            lift = 0.2 * em
            if item["small"]:
                x = item["x"] + 0.015 * unit * scale
                y = item["y"] - 0.01875 * unit * scale - lift
                anchor = "w"
            else:
                x, y, anchor = item["x"], item["y"] - lift, "center"
            if grey_box:
                import tkinter.font as tkfont

                measure = tkfont.Font(root=self, font=font)
                w, h = measure.measure(item["text"]), measure.metrics("linespace")
                self.canvas.create_rectangle(x - w / 2 - 2, y - h / 2, x + w / 2 + 2, y + h / 2,
                                             fill="#FFFFFF", outline="")
            self.canvas.create_text(x, y, text=item["text"], anchor=anchor, font=font, fill="#000000")

    def _draw_coefficients(self, net, coords, canvas_xy, scale, k):
        em = 3.5 * qkhdraw.PT * k * scale
        font = self._font(em)
        for vi, vj, weight in net.vertex_edges:
            x1, y1 = canvas_xy(*coords[vi])
            x2, y2 = canvas_xy(*coords[vj])
            self.canvas.create_text((x1 + x2) / 2, (y1 + y2) / 2, text=qkhdraw.coefficient_text(weight),
                                    fill="#000080", font=font)

    # legends (ggplot2 guides, right 22 %) -------------------------------
    def _draw_legends(self, W, H, panel_w, legend_w, k, scale, off_x, off_y, mode, members, counts, levels,
                      centrality, correlation, frequencies, bubble, wmin, wmax, grey, squeeze=1.0, dry=False):
        """Legends in KH Coder's order. ``dry`` returns the total height; ``squeeze`` shrinks rows and gaps
        so that a long list (many subgraphs) still fits the picture."""
        canvas = self.canvas
        title_px = 11 * k
        text_px = 11 * k
        blocks = []   # (height in picture px, draw function(top_y_picture))
        x_left = panel_w + 0.09 * legend_w
        col_gap = 0.052 * W

        def text(x, y, value, px, bold=False):
            canvas.create_text(off_x + x * scale, off_y + y * scale, text=value, anchor="w",
                               font=self._font(px * scale, bold), fill="#000000")

        row_h = 23 * k / 1.25 * squeeze
        if mode in KH_COMMUNITY_CODES and levels:
            palette = qkhdraw.community_grey(levels) if grey else qkhdraw.community_palette(levels)
            rows = (len(levels) + 1) // 2
            height = title_px * 1.4 + rows * row_h + 6 * k

            def draw_subgraph(top, palette=palette):
                text(x_left, top, "Subgraph:", title_px, bold=True)
                for index, number in enumerate(levels):
                    column, row = index // rows, index % rows
                    kx = x_left + column * col_gap
                    ky = top + title_px * 1.4 + row * row_h
                    side = 11.2 * k
                    canvas.create_rectangle(off_x + kx * scale, off_y + ky * scale,
                                            off_x + (kx + side) * scale, off_y + (ky + side) * scale,
                                            fill=palette[number], outline="#000000")
                    text(kx + side + 5 * k, ky, f"{number:02d}", text_px)
            blocks.append((height, draw_subgraph))
        if mode in KH_CENTRALITY_CODES and centrality:
            low, high = min(centrality), max(centrality)
            blocks.append(self._colour_block("Centrality:", centrality_palette_for(grey), low, high, title_px,
                                             text, k, x_left, scale, off_x, off_y, squeeze))
        if correlation is not None:
            lo_e, hi_e = correlation[2]
            palette = [qkhdraw.grey(1 - i / 99) for i in range(100)] if grey else qkhdraw.correlation_palette()
            blocks.append(self._colour_block("Correlation:", palette, lo_e, hi_e, title_px, text, k, x_left,
                                             scale, off_x, off_y, squeeze))
        if self.kh_darker.get():
            breaks = qkhdraw.legend_breaks(wmin, wmax)
            height = title_px * 1.4 + len(breaks) * row_h

            def draw_coefficient(top, breaks=breaks):
                text(x_left, top, "Coefficient:", title_px, bold=True)
                for index, value in enumerate(breaks):
                    ky = top + title_px * 1.4 + index * row_h
                    alpha = 0.2 + 0.8 * ((value - wmin) / (wmax - wmin) if wmax > wmin else 1.0)
                    colour = qkhdraw.blend("#1A1A1A", alpha)
                    canvas.create_line(off_x + x_left * scale, off_y + (ky + 6 * k) * scale,
                                       off_x + (x_left + 30 * k) * scale, off_y + (ky + 6 * k) * scale,
                                       fill=colour, width=max(0.5, 1.5 * scale))
                    text(x_left + 36 * k, ky, _format_break(value, breaks), text_px)
            blocks.append((height, draw_coefficient))
        elif self.kh_mst.get():
            height = title_px * 1.4 + 2 * row_h

            def draw_edge(top):
                text(x_left, top, "Edge:", title_px, bold=True)
                for index, (label, alpha) in enumerate((("MST", 1.0), ("non-MST", 0.3))):
                    ky = top + title_px * 1.4 + index * row_h
                    canvas.create_line(off_x + x_left * scale, off_y + (ky + 6 * k) * scale,
                                       off_x + (x_left + 30 * k) * scale, off_y + (ky + 6 * k) * scale,
                                       fill=qkhdraw.blend("#1A1A1A", alpha), width=max(0.5, 1.5 * scale))
                    text(x_left + 36 * k, ky, label, text_px)
            blocks.append((height, draw_edge))
        fmax = max(frequencies, default=0.0)
        if bubble and fmax > 0:
            breaks = qkhdraw.legend_breaks(min(frequencies), fmax)
            max_size = 30.0 * self.kh_settings.get("bubble_percent", 100) / 100.0
            diameters = [qkhdraw.node_diameter_px(max_size * math.sqrt(b / fmax), 0.5, k) * squeeze for b in breaks]
            heights = [max(row_h, d + 6 * k) for d in diameters]
            height = title_px * 1.4 + sum(heights)

            def draw_frequency(top, breaks=breaks, diameters=diameters, heights=heights):
                text(x_left, top, "Frequency:", title_px, bold=True)
                ky = top + title_px * 1.4
                for value, diam, h in zip(breaks, diameters, heights):
                    cx, cy = x_left + diam / 2, ky + h / 2
                    r = diam / 2
                    canvas.create_oval(off_x + (cx - r) * scale, off_y + (cy - r) * scale,
                                       off_x + (cx + r) * scale, off_y + (cy + r) * scale,
                                       outline="#000000", width=max(0.5, 0.886 * scale))
                    text(x_left + diam + 8 * k, cy - text_px / 2, _format_break(value, breaks), text_px)
                    ky += h
            blocks.append((height, draw_frequency))
        gap = 14 * k * squeeze
        total = sum(h for h, _f in blocks) + gap * max(0, len(blocks) - 1)
        if dry:
            return total
        top = (H - total) / 2
        for height, draw in blocks:
            draw(top)
            top += height + gap
        return total

    def _colour_block(self, title, palette, low, high, title_px, text, k, x_left, scale, off_x, off_y, squeeze=1.0):
        """Vertical colour bar with labels at the breaks inside the range."""
        bar_h = 5 * 16 * k * squeeze
        height = title_px * 1.4 + bar_h + 6 * k
        breaks = qkhdraw.legend_breaks(low, high)

        def draw(top):
            text(x_left, top, title, title_px, bold=True)
            y0 = top + title_px * 1.4
            bar_w = 18 * k
            steps = len(palette)
            for index, colour in enumerate(palette):
                y_a = y0 + bar_h * (steps - 1 - index) / steps
                y_b = y0 + bar_h * (steps - index) / steps
                canvas = self.canvas
                canvas.create_rectangle(off_x + x_left * scale, off_y + y_a * scale,
                                        off_x + (x_left + bar_w) * scale, off_y + (y_b + 0.5) * scale,
                                        fill=colour, outline=colour)
            for value in breaks:
                if high > low:
                    frac = (value - low) / (high - low)
                else:
                    frac = 0.5
                yy = y0 + bar_h * (1 - frac)
                text(x_left + bar_w + 4 * k, yy - title_px / 2, _format_break(value, breaks), title_px)

        return height, draw

    def _discard(self):
        """Close on the main thread and free the Tk variables now (see _discard_kh_window)."""
        _discard_kh_window(self, "_draw_after_id")

    def _on_canvas_click(self, event):
        best, best_dist = None, None
        for index, (x, y, radius) in self.kh_nodes_drawn.items():
            dist = math.hypot(event.x - x, event.y - y)
            if dist <= max(radius, 8) and (best_dist is None or dist < best_dist):
                best, best_dist = index, dist
        if best is not None:
            name = self._vertex_names()[best]
            self.show_node_examples(name)

    def visible_edges(self):
        return self.edges


def centrality_palette_for(grey):
    if grey:
        return [qkhdraw.grey(1 - 0.6 * i / 99) for i in range(100)]
    return qkhdraw.centrality_palette()


def _format_break(value, breaks):
    """ggplot2 label of a break: whole numbers without decimals, else the decimals of the step."""
    if all(float(b).is_integer() for b in breaks):
        return f"{int(round(value))}"
    step = breaks[1] - breaks[0] if len(breaks) > 1 else 1.0
    decimals = max(0, -int(math.floor(math.log10(abs(step))))) if step else 2
    return f"{value:.{decimals}f}"



class NodeExamplesWindow(tk.Toplevel):
    def __init__(self, parent, term, examples):
        super().__init__(parent)
        self.title(f"Node examples - {term}")
        qtheme.dialog_size(self, 1000, 760, 700, 320)
        qtheme.bind_keys(self, self.destroy)
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(toolbar, text=f"Examples for {term}").pack(side=tk.LEFT)
        columns = ("title", "author", "page", "snippet")
        tree = ttk.Treeview(self, columns=columns, show="headings")
        for column, label in zip(columns, ("Title", "Author", "Page", "Snippet")):
            tree.heading(column, text=label)
        tree.column("title", width=220, anchor=tk.W)
        tree.column("author", width=160, anchor=tk.W)
        tree.column("page", width=60, anchor=tk.E)
        tree.column("snippet", width=540, anchor=tk.W)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        if not examples:
            tree.insert("", tk.END, values=("", "", "", "No raw-text examples found for this term."))
        for row in examples:
            tree.insert("", tk.END, values=(row["title"], row["author"], row["page"], row["snippet"]))


class EdgeExamplesWindow(tk.Toplevel):
    def __init__(self, parent, edge, examples):
        super().__init__(parent)
        self.title(f"Edge examples - {edge.left} / {edge.right}")
        qtheme.dialog_size(self, 1000, 760, 700, 320)
        self.edge = edge
        self.examples = examples
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=f"{self.edge.left} / {self.edge.right} - {self.edge.metric}: {self.edge.score:.3f}",
        ).pack(side=tk.LEFT)

        columns = ("title", "author", "page", "snippet")
        tree = ttk.Treeview(self, columns=columns, show="headings")
        tree.heading("title", text="Title")
        tree.heading("author", text="Author")
        tree.heading("page", text="Page")
        tree.heading("snippet", text="Snippet")
        tree.column("title", width=220, anchor=tk.W)
        tree.column("author", width=160, anchor=tk.W)
        tree.column("page", width=60, anchor=tk.E)
        tree.column("snippet", width=540, anchor=tk.W)

        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))

        if not self.examples:
            tree.insert("", tk.END, values=("", "", "", "No raw-text examples found for this pair."))
            return
        for row in self.examples:
            tree.insert(
                "",
                tk.END,
                values=(row["title"], row["author"], row["page"], row["snippet"]),
            )


class TextSourceViewer(tk.Toplevel):
    def __init__(self, parent, row):
        super().__init__(parent)
        self.title(f"{row.get('title', Path(row['path']).name)} - text")
        qtheme.dialog_size(self, 1000, 760, 700, 400)
        self.row = row
        self._build_ui()
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)
        ttk.Label(
            toolbar,
            text=f"{self.row.get('title', '')}  |  unit {self.row.get('page', '')}  |  {self.row.get('keyword', '')}",
        ).pack(side=tk.LEFT)

        text = tk.Text(self, wrap=tk.WORD)
        scroll = ttk.Scrollbar(self, orient=tk.VERTICAL, command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 8))
        scroll.pack(side=tk.RIGHT, fill=tk.Y, padx=(0, 8), pady=(0, 8))
        content = f"{self.row.get('left', '')} {self.row.get('keyword', '')} {self.row.get('right', '')}".strip()
        text.insert("1.0", content)
        keyword = self.row.get("keyword", "")
        if keyword:
            start = "1.0"
            while True:
                pos = text.search(keyword, start, tk.END)
                if not pos:
                    break
                end = f"{pos}+{len(keyword)}c"
                text.tag_add("keyword", pos, end)
                start = end
            text.tag_configure("keyword", background="#ffe66d")
        text.configure(state=tk.DISABLED)


class PDFPageViewer(tk.Toplevel):
    def __init__(self, parent, pdf_path, page_number, keyword):
        super().__init__(parent)
        self.pdf_path = pdf_path
        self.page_number = page_number
        self.keyword = keyword
        self.zoom = 1.5
        self.photo = None
        self.page_count = self.get_page_count()
        self.translation_queue = queue.Queue()

        self.title(f"{pdf_path.name} - page {page_number} - {keyword}")
        qtheme.dialog_size(self, 1400, 860, 900, 480)
        self._build_ui()
        self.render_page()
        self.after(100, self.process_translation_queue)
        qtheme.bind_keys(self, self.destroy)

    def _build_ui(self):
        footer = qtheme.button_bar(self)
        ttk.Button(footer, text="Close", command=self.destroy).pack(side=tk.RIGHT)
        toolbar = ttk.Frame(self, padding=8)
        toolbar.pack(fill=tk.X)

        ttk.Button(toolbar, text="Previous", command=self.previous_page).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Next", command=self.next_page).pack(side=tk.LEFT, padx=(4, 10))
        ttk.Button(toolbar, text="-", width=3, command=self.zoom_out).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="+", width=3, command=self.zoom_in).pack(side=tk.LEFT, padx=(4, 10))
        self.page_label_var = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.page_label_var).pack(side=tk.LEFT)

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(fill=tk.BOTH, expand=True)

        pdf_frame = ttk.Frame(main)
        main.add(pdf_frame, weight=3)

        self.canvas = tk.Canvas(pdf_frame, background="#f2f2f2")
        y_scroll = ttk.Scrollbar(pdf_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        x_scroll = ttk.Scrollbar(pdf_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        pdf_frame.rowconfigure(0, weight=1)
        pdf_frame.columnconfigure(0, weight=1)

        text_frame = ttk.Frame(main)
        main.add(text_frame, weight=2)
        text_toolbar = ttk.Frame(text_frame)
        text_toolbar.pack(fill=tk.X, padx=8, pady=(0, 4))
        ttk.Label(text_toolbar, text="Selectable page text").pack(side=tk.LEFT)
        ttk.Button(text_toolbar, text="Translate selection", command=self.translate_selection).pack(side=tk.RIGHT)
        self.text = tk.Text(text_frame, height=12, width=40, wrap=tk.WORD, undo=False)
        text_scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        self.text.configure(yscrollcommand=text_scroll.set)
        self.text.pack(fill=tk.BOTH, expand=True, padx=(8, 0), pady=(0, 4))
        text_scroll.place(in_=self.text, relx=1.0, rely=0, relheight=1.0, anchor=tk.NE)

        ttk.Label(text_frame, text="Translation").pack(anchor=tk.W, padx=8)
        self.translation_text = tk.Text(text_frame, wrap=tk.WORD, height=5, width=40)
        translation_scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.translation_text.yview)
        self.translation_text.configure(yscrollcommand=translation_scroll.set)
        self.translation_text.pack(fill=tk.BOTH, expand=False, padx=(8, 0), pady=(0, 8))
        translation_scroll.place(in_=self.translation_text, relx=1.0, rely=0, relheight=1.0, anchor=tk.NE)

    def get_page_count(self):
        try:
            with fitz.open(self.pdf_path) as doc:
                return len(doc)
        except Exception:
            return max(1, self.page_number)

    def zoom_in(self):
        self.zoom = min(4.0, self.zoom + 0.25)
        self.render_page()

    def zoom_out(self):
        self.zoom = max(0.5, self.zoom - 0.25)
        self.render_page()

    def previous_page(self):
        if self.page_number <= 1:
            return
        self.page_number -= 1
        self.render_page()

    def next_page(self):
        if self.page_number >= self.page_count:
            return
        self.page_number += 1
        self.render_page()

    def render_page(self):
        try:
            image_bytes, highlight_count, page_text = render_pdf_page_with_highlights(
                self.pdf_path,
                self.page_number,
                self.keyword,
                self.zoom,
            )
        except Exception as exc:
            messagebox.showerror("PDF viewer error", str(exc), parent=self)
            return

        encoded = base64.b64encode(image_bytes).decode("ascii")
        self.photo = tk.PhotoImage(master=self, data=encoded)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, self.photo.width(), self.photo.height()))
        self.page_label_var.set(f"{self.pdf_path.name}  |  page {self.page_number}/{self.page_count}  |  {self.keyword}")
        self.title(f"{self.pdf_path.name} - page {self.page_number}/{self.page_count} - {self.keyword}")
        self.render_selectable_text(page_text)

        if highlight_count == 0:
            self.canvas.create_text(
                20,
                20,
                anchor=tk.NW,
                text="No PDF text-position highlight found on this page.",
                fill="#a00000",
                font=("TkDefaultFont", 14, "bold"),
            )

    def render_selectable_text(self, page_text):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", page_text or "")
        self.text.tag_delete("keyword")
        keyword = normalize_text(self.keyword)
        if keyword:
            start = "1.0"
            while True:
                pos = self.text.search(keyword, start, tk.END, nocase=True)
                if not pos:
                    break
                end = f"{pos}+{len(keyword)}c"
                self.text.tag_add("keyword", pos, end)
                start = end
            self.text.tag_configure("keyword", background="#ffe66d")
        self.text.configure(state=tk.NORMAL)

    def translate_selection(self):
        try:
            selected = self.text.get(tk.SEL_FIRST, tk.SEL_LAST).strip()
        except tk.TclError:
            messagebox.showwarning("No selection", "Select text in the page text pane first.", parent=self)
            return
        if not selected:
            messagebox.showwarning("No selection", "Select text in the page text pane first.", parent=self)
            return

        self.translation_text.configure(state=tk.NORMAL)
        self.translation_text.delete("1.0", tk.END)
        self.translation_text.insert("1.0", "Translating with Ollama qwen2.5:14b...")
        self.translation_text.configure(state=tk.DISABLED)
        thread = threading.Thread(target=self.translate_with_ollama_worker, args=(selected,), daemon=True)
        thread.start()

    def translate_with_ollama_worker(self, selected):
        try:
            translation = translate_with_ollama(selected)
            self.translation_queue.put(("ok", translation))
        except Exception as exc:
            self.translation_queue.put(("error", str(exc)))

    def process_translation_queue(self):
        try:
            while True:
                status, payload = self.translation_queue.get_nowait()
                self.translation_text.configure(state=tk.NORMAL)
                self.translation_text.delete("1.0", tk.END)
                if status == "ok":
                    self.translation_text.insert("1.0", payload)
                else:
                    self.translation_text.insert("1.0", f"Translation failed: {payload}")
                self.translation_text.configure(state=tk.NORMAL)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self.process_translation_queue)


def render_pdf_page_with_highlights(pdf_path, page_number, keyword, zoom):
    keyword = normalize_text(keyword)
    with fitz.open(pdf_path) as doc:
        page = doc.load_page(page_number - 1)
        page_text = page.get_text()
        quads = page.search_for(keyword, quads=True)

        if not quads:
            quads = page.search_for(keyword, quads=True, flags=fitz.TEXT_DEHYPHENATE)

        for quad in quads:
            annot = page.add_highlight_annot(quad)
            annot.set_colors(stroke=(1, 0.85, 0.05))
            annot.set_info({"title": "KWIC", "subject": keyword, "content": keyword})
            annot.update()

        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False, annots=True)
        return pixmap.tobytes("png"), len(quads), page_text


def translate_with_ollama(text, model="qwen2.5:14b"):
    prompt = (
        "Translate the following text into clear English. Preserve names, dates, and technical terms where useful. "
        "Return only the translation.\n\n"
        f"{text}"
    )
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError("Could not reach local Ollama at http://127.0.0.1:11434.") from exc
    translation = data.get("response", "").strip()
    if not translation:
        raise RuntimeError("Ollama returned an empty translation.")
    return translation


def open_file_with_system_viewer(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        subprocess.Popen(["xdg-open", str(path)])


def main():
    """Launch the QWIK desktop application."""
    verbose = any(argument in {"--verbose", "--debug"} for argument in sys.argv[1:])
    configure_logging(verbose=verbose)
    LOGGER.info("Starting QWIK python=%s tokenizer=%s", sys.executable, TOKENIZER_ENGINE)
    KWICApp().mainloop()


if __name__ == "__main__":
    main()
