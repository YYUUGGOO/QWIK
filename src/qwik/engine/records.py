"""Shared records, text helpers and constants of the QWIK corpus engine. No GUI imports."""

import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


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


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t\r\f\v\u3000]+", " ", text)
    text = re.sub(r"\n+", " ", text)
    return text.strip()


def compact_text(text):
    return "".join(char for char in normalize_text(text).casefold() if not char.isspace())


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


def json_dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def json_loads(value):
    try:
        return json.loads(value)
    except Exception:
        return {}
