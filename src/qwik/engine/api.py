"""QWIK's analysis as plain functions and one Corpus class: the API behind the window, the command line and
the MCP server. Everything here returns plain data; nothing imports Tk.

The window calls the same functions as the other front ends (search dispatch, code frequency, the KH Coder
network and its unknown-word pass), so a result is computed in one place only.
"""

from __future__ import annotations

import contextlib
import copy
import os
import shutil
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from qwik import coding as qcoding
from qwik import khnet as qkhnet
from qwik import khlabels as qkhlabels
from qwik import khmorph as qkhmorph
from qwik import khwords as qkhwords
from qwik.engine import tokens as _tokens
from qwik.engine.codes import _rules_japanese, code_term_hit_counter, coding_units, search_code_kwic, search_rule_kwic
from qwik.engine.concordance import (
    KWIC_SORT_KEYS, search_kwic, sentence_kwic, sorted_page_search, sort_kwic_rows, term_collocates, token_kwic,
    valid_sort_key,
)
from qwik.engine.frequency import document_term_matrix, frequency_rows
from qwik.engine.khunits import (
    KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, KH_METHOD_CODES, KH_NETWORK_DEFAULTS, KH_NETWORK_UNIT_TYPES,
    kh_word_source,
)
from qwik.engine.project import as_text_unit, load_project_db
from qwik.engine.records import DEFAULT_TERM_FREQUENCY_POS, LOGGER, normalize_text
from qwik.engine.sources import (
    _strict_shift_jis_text, decode_text_file, extract_pdf_pages, parse_xml_like_corpus, units_for_analysis,
)
from qwik.engine.tokens import (
    POS_CATEGORIES, get_fugashi_tagger, morphological_engine_name, normalize_join_rules, normalize_tokenizer_engine,
    normalize_tokenizer_language, normalize_wordlist, set_tokenizer_engine, tokenizer_unavailable_message,
)
from qwik import khdraw as qkhdraw
from qwik.engine import khplot as qkhplot
from qwik.engine.sources import normalize_txt_parse_settings

# One lock for the tokenizer globals: a Corpus call sets them and restores them afterwards.
TOKENIZER_LOCK = threading.RLock()


@contextlib.contextmanager
def tokenizer_scope(engine: str, language: str):
    """Run a block with the tokenizer engine and language set, then put back the previous ones."""
    with TOKENIZER_LOCK:
        previous = (_tokens.TOKENIZER_ENGINE, _tokens.TOKENIZER_LANGUAGE)
        set_tokenizer_engine(normalize_tokenizer_engine(engine), normalize_tokenizer_language(language))
        try:
            yield
        finally:
            set_tokenizer_engine(*previous)


def require_tokenizer_engine() -> str:
    """The morphological engine, or RuntimeError with the install hint."""
    engine = morphological_engine_name()
    if engine is None:
        raise RuntimeError(tokenizer_unavailable_message())
    return engine



# ---------------------------------------------------------------- KWIC search (the window's search dispatch)

def run_kwic(pages, mode, kwargs, *, codes=None, codebook_format=qcoding.LIST_FORMAT):
    """Search dispatch of the concordance page. ``mode`` "kwic" is the text search; anything else is a code
    search. Returns (rows, has_more, label). ``kwargs`` carries the page's settings (names as the window uses)."""
    codes = {} if codes is None else codes
    codebook_format = kwargs.get("codebook_format", codebook_format)
    context_chars = kwargs["context_chars"]
    search_pages = units_for_analysis(pages, kwargs.get("analysis_unit", "Page"))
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
        if kwargs["kwic_match_mode"] == "literal":
            # the window's default match mode: a Regex search keeps its regex; a literal one matches whole tokens
            token_mode = "Regex" if kwargs["kwic_mode"] == "Regex" else "Complete match"
        if kwargs["kwic_target"] != "raw text" or kwargs["context_mode"] == "Tokens" or kwargs["kwic_mode"] == "Lemma":
            rows, has_more = token_kwic(
                search_pages,
                kwargs["term"],
                context_tokens=context_chars,
                offset=kwargs["offset"],
                limit=kwargs["limit"],
                variant_dictionary=kwargs["variant_dictionary"],
                target=token_target,
                mode=token_mode,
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
    codes = kwargs.get("codes", codes)
    codebook_format = kwargs.get("codebook_format", codebook_format)
    if codebook_format == qcoding.RULES_FORMAT:
        rule_units = units_for_analysis(pages, kwargs.get("analysis_unit", "Page"))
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


# ---------------------------------------------------------------- code frequency (the window's worker)

def code_frequency_table(pages, codes, codebook_format, exclude_references=False, join_rules=None,
                         exclude_words=None, japanese=False):
    """(table, names) for the code frequency page; names are in codebook order."""
    names = list(codes)
    started = time.perf_counter()
    if codebook_format == qcoding.RULES_FORMAT:
        require_tokenizer_engine()
        compiled = qcoding.compile_codebook(codes, japanese=japanese)
        units = coding_units(pages, exclude_references, join_rules or [], exclude_words=exclude_words)
        hits_for = compiled.evaluate
    else:
        units = coding_units(pages, exclude_references, None, tokenize=False)
        hits_for = code_term_hit_counter(codes)
    table = qcoding.code_unit_table(units, names, hits_for)
    if codebook_format == qcoding.RULES_FORMAT:
        table.note = qcoding.unusable_word_message(qcoding.unusable_rule_words(compiled, units))
    LOGGER.info("Finished code frequency format=%s units=%d codes=%d elapsed=%.3fs", codebook_format,
                table.total_units, len(names), time.perf_counter() - started)
    return table, names


# ---------------------------------------------------------------- KH Coder network (the window's worker)

def kh_apply_unknown(units):
    """KH Coder's MeCab unknown-word type (未知語) for Japanese IPADIC records; network only."""
    if not _rules_japanese() or _tokens.TOKENIZER_ENGINE != "fugashi":
        return units
    tagger = get_fugashi_tagger()
    if tagger is None:
        raise RuntimeError("Fugashi/IPADIC is unavailable. Install it with: uv sync")
    return qkhwords.apply_unknown_words(units, qkhwords.make_unknown_checker(tagger))


class NetworkCancelled(Exception):
    """The user (or the caller's confirm callback) declined a network with too many words."""


def build_kh_network(settings, *, pages=(), exclude_words=None, join_rules=None, path=None,
                     confirm: Optional[Callable[[int], bool]] = None, apply_unknown=kh_apply_unknown):
    """The KH Coder-compatible network for ``settings`` (a dict like KH_NETWORK_DEFAULTS with the resolved
    values). ``settings["split_source"] == "kh"`` reads the KH Coder word-splitting file at ``path``; otherwise
    the pages are split with QWIK's tagger. ``confirm(word_count)`` is asked above 300 words; False raises
    NetworkCancelled. Returns the result dict the picture uses (net, names, matrix, layout, units, variables,
    settings, note, unit_count)."""
    started = time.perf_counter()
    file_mode = settings.get("split_source") == "kh"
    if not file_mode:
        require_tokenizer_engine()
    units, corpus = kh_word_source(
        file_mode, settings["unit"], exclude_words, pages=pages, join_rules=join_rules,
        apply_unknown=None if file_mode else apply_unknown,
        path=path or settings.get("morph_path"), signature=settings.get("morph_signature"),
    )
    variable_mode = settings["edge_type"] != "words - words"
    if variable_mode:
        units = qkhwords.drop_missing_units(units, settings["variable"])
    japanese = _rules_japanese()
    min_tf = settings["min_tf"]
    if min_tf is None:
        # KH Coder's automatic minimum: the same as the settings dialog's default
        probe = qkhwords.build_word_table(units, _pos_names(settings), 1, None, 1, None, corpus_tf=corpus)
        min_tf = qkhwords.default_min_tf(probe.tf.tolist(), japanese=japanese)
        settings = dict(settings, min_tf=min_tf)
    table = qkhwords.build_word_table(
        units, _pos_names(settings), min_tf, settings["max_tf"],
        settings["min_df"], settings["max_df"], japanese=japanese, corpus_tf=corpus,
    )
    if len(table.names) < 3:
        raise ValueError("Please select at least 3 words.")
    if len(table.names) > 300 and confirm is not None and not confirm(len(table.names)):
        raise NetworkCancelled("cancelled")
    matrix = table.matrix.astype(float)
    names = list(table.names)
    n_variables = 0
    if variable_mode:
        rows = qkhwords.variable_rows(units, settings["variable"])
        matrix = np.vstack([matrix, rows.matrix.astype(float)])
        names += rows.names
        n_variables = len(rows.names)
    net = qkhnet.build_network(
        matrix, names, doc_lengths=table.doc_lengths, method=KH_METHOD_CODES[settings["method"]],
        edges=settings["edges"], threshold=settings["threshold"] if settings["filter"] == "Coef" else None,
        mst_only=settings["mst_only"], n_variables=n_variables, standardize=settings["standardize"],
    )
    layout = np.asarray(qkhnet.layout(net), dtype=float)
    LOGGER.info("KH network built nodes=%d edges=%d elapsed=%.3fs",
                len(net.nodes), len(net.edges), time.perf_counter() - started)
    return {
        "net": net, "names": names, "matrix": matrix, "layout": layout, "units": units,
        "variables": variable_mode, "settings": settings, "note": "", "unit_count": len(units),
    }


def _pos_names(settings):
    names = settings.get("pos_names")
    return qkhwords.default_pos_names() if names is None else list(names)


def kh_network_picture(result, options: "qkhplot.PictureOptions", *, width_px: int = 0):
    """Lay out the picture for a result with no window: (PictureData, options) for khplot.draw_picture.
    Positions and MST are computed here with throwaway caches."""
    notes, warnings = [], []
    data = qkhplot.prepare_picture(result, options, {}, {}, notes, warnings)
    return data, notes, warnings


# ---------------------------------------------------------------- Corpus

ALLOWED_KH_OPTIONS = {k: v for k, v in KH_NETWORK_DEFAULTS.items()
                      if k not in ("analysis_level", "split_source", "morph_path", "morph_signature")}
COLOUR_CHOICES = tuple(KH_COMMUNITY_CODES) + tuple(KH_CENTRALITY_CODES) + ("None", "Correlation")
# The window's KWIC modes. Each mode name is the window's Search mode choice; target and match default to the
# window's defaults (raw text, literal), so a call with only ``mode`` answers as the window does by default.
KWIC_MODES = {
    "literal": {"kwic_mode": "Literal"},
    "regex": {"kwic_mode": "Regex"},
    "normalized": {"kwic_mode": "Normalized"},
    "lemma": {"kwic_mode": "Lemma"},
}
KWIC_TARGETS = ("raw text", "surface", "lemma", "normalized", "POS", "conjugation type", "conjugation form")
KWIC_MATCH_MODES = ("literal", "regex", "complete match", "partial match", "forward match", "backward match")
CONTEXT_UNITS = {"characters": "Characters", "tokens": "Tokens", "sentence": "Sentence"}
SORT_KEYS = KWIC_SORT_KEYS


def picture_options(settings: dict) -> "qkhplot.PictureOptions":
    """The picture's tick boxes as a window opened with these settings shows them."""
    choice = settings.get("color_mode", "None")
    if settings.get("correlation", "None") != "None":
        choice = "Correlation"
    return qkhplot.PictureOptions(
        choice=choice, show_coef=bool(settings.get("show_coef")), darker=bool(settings.get("darker_lines")),
        bubble=bool(settings.get("bubble")), small=bool(settings.get("smaller_nodes")),
        grey=bool(settings.get("grayscale")), mst_line=bool(settings.get("mst_highlight")),
        avoid_overlap=bool(settings.get("avoid_overlap", True)), font_family="Japanese",
    )


def network_info_line(result: dict) -> str:
    """KH Coder's information line of the drawn network (the window shows the same text)."""
    net = result["net"]
    shown_nodes, shown_edges = len(net.nodes), len(net.vertex_edges)
    # KH Coder: graph.density of the drawn graph (edges / possible pairs of its vertices)
    density = 2.0 * shown_edges / (shown_nodes * (shown_nodes - 1)) if shown_nodes > 1 else 0.0
    line = qkhdraw.info_line(shown_nodes, net.total_nodes, shown_edges, net.total_edges, density, net.threshold)
    if result["settings"].get("split_source") == "kh":
        line = f"Words: KH Coder word splitting: {Path(result['settings'].get('morph_path') or '').name}. {line}"
    return line


def network_vertex_names(result: dict) -> list:
    net = result["net"]
    return [result["names"][net.nodes[v]] for v in range(len(net.nodes))]


def _plain(value):
    """JSON-able copy of a value from the engine (paths, numpy numbers, tuples, sets)."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, float) and value != value:
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _error_list(options, valid):
    return ValueError(f"unknown option {options!r}; valid options: {', '.join(sorted(valid))}")


class Corpus:
    """A corpus to analyse: source files, a QWIK project (read only) or a KH Coder word-splitting file.

    Build one with ``Corpus.from_files``, ``Corpus.open_project`` or ``Corpus.from_kh_coder``. Every method
    returns plain JSON-able data. Calls on one Corpus run one after another (a lock), and the tokenizer
    engine and language are set for the length of a call only."""

    def __init__(self, *, kind, pages=None, sources=(), unit="Page", tokenizer_engine="fugashi",
                 tokenizer_language="ja", join_rules=None, exclude_words=None, variant_dictionary=None,
                 codes=None, codebook_format=qcoding.LIST_FORMAT, exclude_references=False,
                 kh_path=None, project_path=None):
        self.kind = kind
        self.pages = list(pages or [])
        self.sources = [str(s) for s in sources]
        self.unit = unit
        self.tokenizer_engine = normalize_tokenizer_engine(tokenizer_engine)
        self.tokenizer_language = normalize_tokenizer_language(tokenizer_language)
        self.join_rules = list(join_rules or [])
        self.exclude_words = normalize_wordlist(exclude_words or [])
        self.variant_dictionary = dict(variant_dictionary or {})
        self.codes = {name: list(terms) for name, terms in (codes or {}).items()}
        self.codebook_format = codebook_format or qcoding.LIST_FORMAT
        self.exclude_references = bool(exclude_references)
        self.kh_path = str(kh_path) if kh_path else None
        self.project_path = str(project_path) if project_path else None
        self._lock = threading.RLock()
        self._kh_cache = {}

    # ----------------------------------------------------------- constructors
    @classmethod
    def from_files(cls, paths, unit="Page", txt_settings=None, *, tokenizer_engine="fugashi",
                   tokenizer_language="ja", join_rules=None, exclude_words=None):
        """Index PDF and XML-like TXT files the way the Sources page does. ``unit`` is the analysis unit."""
        pages, sources = [], []
        for raw in paths:
            path = Path(raw)
            if not path.is_file():
                raise FileNotFoundError(f"source file not found: {path}")
            if path.suffix.casefold() == ".txt":
                settings = normalize_txt_parse_settings(txt_settings)
                found = parse_xml_like_corpus(path, settings)
            elif path.suffix.casefold() == ".pdf":
                found = extract_pdf_pages(path)
            else:
                raise ValueError(f"unsupported file type (use .pdf or .txt): {path.name}")
            if not found:
                LOGGER.warning("No text found in %s", path.name)
            pages.extend(found)
            sources.append(str(path.resolve()))
        return cls(kind="files", pages=pages, sources=sources, unit=unit, tokenizer_engine=tokenizer_engine,
                   tokenizer_language=tokenizer_language, join_rules=join_rules, exclude_words=exclude_words)

    @classmethod
    def open_project(cls, path, **overrides):
        """Read a QWIK project. The file is never written: the loader may migrate its copy, so it works on a
        temporary copy that is deleted afterwards. ``overrides`` replace settings the project stores."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"project file not found: {source}")
        scratch = Path(tempfile.mkdtemp(prefix="qwik-read-"))
        try:
            copy = scratch / source.name
            shutil.copyfile(source, copy)
            for suffix in ("-wal", "-shm"):
                sidecar = source.with_name(source.name + suffix)
                if sidecar.exists():
                    shutil.copyfile(sidecar, scratch / sidecar.name)
            data = load_project_db(copy)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        settings = {
            "unit": data.get("analysis_unit", "Page"),
            "tokenizer_engine": data.get("tokenizer_engine", "fugashi"),
            "tokenizer_language": data.get("tokenizer_language", "ja"),
            "join_rules": data.get("join_rules", []),
            "exclude_words": data.get("exclude_words", []),
            "variant_dictionary": data.get("variant_dictionary", {}),
            "codes": data.get("codes", {}),
            "codebook_format": data.get("codebook_format", qcoding.LIST_FORMAT),
            "exclude_references": data.get("exclude_references", False),
        }
        if "unit" in overrides:
            settings["unit"] = overrides.pop("unit")
        settings.update(overrides)
        return cls(kind="project", pages=data.get("pages", []), sources=data.get("pdf_paths", []),
                   project_path=path, **settings)

    @classmethod
    def from_kh_coder(cls, path, unit="Paragraph", exclude_words=None):
        """A KH Coder word-splitting file (config/khcN/khcN_ch.txt). Its units are read, and nothing else."""
        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"KH Coder file not found: {source}")
        if unit not in KH_NETWORK_UNIT_TYPES:
            raise ValueError(f"unit {unit!r} is not one of: {', '.join(KH_NETWORK_UNIT_TYPES)}")
        return cls(kind="kh_coder", kh_path=str(source.resolve()), sources=[str(source.resolve())], unit=unit,
                   exclude_words=exclude_words)

    # ----------------------------------------------------------- plumbing
    @contextlib.contextmanager
    def _call(self):
        with self._lock, tokenizer_scope(self.tokenizer_engine, self.tokenizer_language):
            yield

    def _require_text(self, method):
        if self.kind == "kh_coder":
            raise NotImplementedError(
                f"{method} needs QWIK text; a KH Coder file supports describe, word_frequency, "
                "kh_network and concordance only")

    def _kh_units(self):
        if "units" not in self._kh_cache:
            units, _corpus = kh_word_source(True, self.unit, self.exclude_words, path=self.kh_path)
            self._kh_cache["units"] = units
        return self._kh_cache["units"]

    def _search_pages(self):
        return units_for_analysis(self.pages, self.unit)

    def _pos_filter(self, pos):
        """The part-of-speech filter a call uses, and its label. ``None``/"default": the window's default
        (QWIK: DEFAULT_TERM_FREQUENCY_POS; KH Coder files: KH Coder's default parts of speech); "all": every
        part of speech; a list: those names (checked against the names of this kind of corpus)."""
        if self.kind == "kh_coder":
            every, default = list(qkhwords.KH_POS_ORDER), list(qkhwords.default_pos_names())
        else:
            every, default = list(POS_CATEGORIES), list(DEFAULT_TERM_FREQUENCY_POS)
        if pos is None or pos == "default":
            return list(default), "default"
        if pos == "all":
            return every, "all"
        if isinstance(pos, str):
            raise ValueError(f"pos must be a list of names, \"default\" or \"all\"; valid names: {', '.join(every)}")
        bad = [name for name in pos if name not in every]
        if bad:
            raise ValueError(f"unknown part of speech {bad[0]!r}; valid: {', '.join(every)}")
        return list(pos), "given"

    # ----------------------------------------------------------- describe
    def describe(self):
        """What the corpus holds: sources, units, documents and the settings it brings."""
        with self._call():
            if self.kind == "kh_coder":
                units = self._kh_units()
                documents = {unit.document for unit in units}
                return _plain({
                    "kind": self.kind, "file": Path(self.kh_path).name, "unit": self.unit,
                    "units": len(units), "documents": len(documents), "variables": sorted(
                        {key for unit in units for key in unit.variables}),
                })
            pages = self._search_pages()
            documents = {getattr(page, "document_id", None) or str(getattr(page, "path", "")) for page in pages}
            return _plain({
                "kind": self.kind,
                "sources": [Path(s).name for s in self.sources],
                "project": Path(self.project_path).name if self.project_path else None,
                "unit": self.unit,
                "units": len(pages),
                "documents": len(documents),
                "tokenizer": {"engine": self.tokenizer_engine, "language": self.tokenizer_language},
                "join_rules": len(self.join_rules),
                "exclude_words": len(self.exclude_words["words"]) if isinstance(self.exclude_words, dict)
                else len(self.exclude_words),
                "codes": {name: len(terms) for name, terms in self.codes.items()},
                "codebook_format": self.codebook_format,
            })

    # ----------------------------------------------------------- concordance
    def concordance(self, term, mode="literal", context=60, context_unit="characters", sort="document order",
                    offset=0, limit=50, target=None, match=None):
        """KWIC rows for ``term``, as the concordance window answers with the same settings.
        mode: literal | regex | normalized | lemma (the window's Search mode). target: the window's Search target
        (default "raw text"; KWIC_TARGETS). match: the window's Search mode (default "literal"; KWIC_MATCH_MODES).
        context_unit: characters | tokens | sentence. sort: one of SORT_KEYS; all hits are sorted before the page
        is taken. KH Coder corpora take mode literal|regex, context_unit characters and sort without title or
        author. Returns {rows, has_more, label, offset, limit}."""
        if mode not in KWIC_MODES:
            raise ValueError(f"mode must be one of: {', '.join(KWIC_MODES)}")
        if context_unit not in CONTEXT_UNITS:
            raise ValueError(f"context_unit must be one of: {', '.join(CONTEXT_UNITS)}")
        if sort not in SORT_KEYS:
            raise ValueError(f"sort must be one of: {', '.join(SORT_KEYS)}")
        if target is not None and target not in KWIC_TARGETS:
            raise ValueError(f"target must be one of: {', '.join(KWIC_TARGETS)}")
        if match is not None and match not in KWIC_MATCH_MODES:
            raise ValueError(f"match must be one of: {', '.join(KWIC_MATCH_MODES)}")
        limit = _limit(limit)
        offset = max(0, int(offset))
        with self._call():
            if self.kind == "kh_coder":
                if mode not in ("literal", "regex"):
                    raise ValueError("KH Coder corpora support the literal and regex modes only")
                if context_unit != "characters":
                    raise ValueError("KH Coder corpora take context in characters only")
                if sort in ("title", "author"):
                    raise ValueError(f"sort {sort!r} is not available for KH Coder corpora")
                rows, has_more = _kh_concordance(self._kh_units(), term, mode, int(context), offset, limit,
                                                 sort=sort)
                return _plain({"rows": rows, "has_more": has_more, "label": repr(term), "offset": offset, "limit": limit})
            kwargs = dict(KWIC_MODES[mode])
            kwargs.update(
                kwic_target=target or "raw text", kwic_match_mode=match or "literal",
                term=term, context_chars=max(1, int(context)), context_mode=CONTEXT_UNITS[context_unit],
                analysis_unit=self.unit, kwic_sort=sort, kwic_pos_filter=list(POS_CATEGORIES),
                variant_dictionary=self.variant_dictionary, join_rules=self.join_rules,
                exclude_words=self.exclude_words, exclude_references=self.exclude_references,
                offset=offset, limit=limit, japanese=_rules_japanese(),
            )
            rows, has_more, label = run_kwic(self.pages, "kwic", kwargs, codes=self.codes,
                                             codebook_format=self.codebook_format)
            rows = [_passage_row(row) for row in rows]
            return _plain({"rows": rows, "has_more": has_more, "label": label, "offset": offset, "limit": limit})

    def code_concordance(self, code, context=60, context_unit="characters", offset=0, limit=50, codebook=None,
                         codebook_format=None):
        """KWIC rows of the hits of one code. ``codebook`` (text or a file path) replaces the corpus's codes."""
        codes, fmt = self._codebook(codebook, codebook_format)
        if code not in codes:
            raise ValueError(f"unknown code {code!r}; codes: {', '.join(codes) or '(none)'}")
        if context_unit not in CONTEXT_UNITS:
            raise ValueError(f"context_unit must be one of: {', '.join(CONTEXT_UNITS)}")
        limit = _limit(limit)
        with self._call():
            kwargs = {
                "code_name": code, "context_chars": max(1, int(context)),
                "context_mode": CONTEXT_UNITS[context_unit], "analysis_unit": self.unit,
                "exclude_references": self.exclude_references, "offset": max(0, int(offset)), "limit": limit,
                "kwic_sort": "document order", "join_rules": self.join_rules, "exclude_words": self.exclude_words,
                "japanese": _rules_japanese(),
            }
            rows, has_more, label = run_kwic(self.pages, "code", kwargs, codes=codes, codebook_format=fmt)
            rows = [_passage_row(row) for row in rows]
            return _plain({"rows": rows, "has_more": has_more, "label": label, "codebook_format": fmt})

    # ----------------------------------------------------------- word frequency
    def word_frequency(self, top=50, pos="default", mode="term", contains=None, offset=0):
        """Words by frequency, as the Term frequency window counts them (its analysis unit, the exclude list, its
        part-of-speech filter). mode: term (occurrences) | document (documents or units containing the word).
        ``pos``: "default" (the window's default), "all", or a list of names. ``contains`` keeps the words
        containing that text. Returns {rows, total, has_more, pos_filter, pos_source}."""
        if mode not in ("term", "document"):
            raise ValueError("mode must be term or document")
        limit = _limit(top)
        offset = max(0, int(offset))
        pos_filter, pos_source = self._pos_filter(pos)
        with self._call():
            if self.kind == "kh_coder":
                counts = qkhwords.count_words(self._kh_units())
                rows = [(word, tf, "") for (word, part), tf in counts.most_common()
                        if part in pos_filter and (contains is None or contains in word)]
                total = len(rows)
                page = rows[offset:offset + limit]
                return _plain({"rows": [{"word": w, "frequency": tf} for w, tf, _ in page],
                               "total": total, "has_more": offset + limit < total,
                               "pos_filter": pos_filter, "pos_source": pos_source})
            engine_mode = "Document/unit frequency" if mode == "document" else "Term frequency"
            rows = frequency_rows(self._search_pages(), None, mode=engine_mode, pos_filter=pos_filter,
                                  excluded_words=self.exclude_words)
            if contains:
                rows = [row for row in rows if contains in str(row[0])]
            total = len(rows)
            page = rows[offset:offset + limit]
            return _plain({
                "rows": [{"word": word, "frequency": tf, "documents": df} for word, tf, df in page],
                "total": total, "has_more": offset + limit < total,
                "pos_filter": pos_filter, "pos_source": pos_source,
            })

    # ----------------------------------------------------------- collocates
    def collocates(self, term, window=5, limit=50, pos="default"):
        """Words near ``term`` within ``window`` tokens, as the Collocates action counts them (analysis unit,
        variant dictionary, exclude list, the term-frequency part-of-speech filter by default).
        Returns {term, target_count, rows: [{word, count}], pos_filter, pos_source}."""
        pos_filter, pos_source = self._pos_filter(pos)
        limit = _limit(limit)
        with self._call():
            self._require_text("collocates")
            target_count, rows = term_collocates(self._search_pages(), term, int(window), limit,
                                                 variant_dictionary=self.variant_dictionary, pos_filter=pos_filter,
                                                 excluded_words=self.exclude_words)
            return _plain({"term": term, "target_count": target_count,
                           "rows": [{"word": word, "count": count} for word, count in rows],
                           "pos_filter": pos_filter, "pos_source": pos_source})

    # ----------------------------------------------------------- codes
    def load_codebook(self, codebook, codebook_format=None):
        """Use this codebook (text or a file path) as the corpus's codes. The format is detected as the window's
        Load codes detects it unless ``codebook_format`` is given. Returns the format used."""
        codes, fmt = self._codebook(codebook, codebook_format)
        self.codes, self.codebook_format = codes, fmt
        return fmt

    def _codebook(self, codebook, codebook_format=None):
        """(codes, format). No codebook: the corpus's codes and format. A codebook as text or a file path is read
        as the window reads a codebook file (encoding, then qcoding.parse_codebook_file, which detects the list or
        the KH Coder rules format). ``codebook_format`` forces a format. Rules are compiled to check them."""
        if codebook is None:
            return dict(self.codes), self.codebook_format
        text = str(codebook)
        if "\n" not in text and Path(text).is_file():
            text = read_codebook_file(text, self.tokenizer_language)
        try:
            if codebook_format is None:
                book = qcoding.parse_codebook_file(text)
                fmt, codes = book.format, book.codes
            elif codebook_format == qcoding.RULES_FORMAT:
                fmt, codes = qcoding.RULES_FORMAT, qcoding.parse_rules_codebook(text)
            else:
                fmt, codes = qcoding.LIST_FORMAT, qcoding.parse_list_codebook(text)
            if fmt == qcoding.RULES_FORMAT:
                qcoding.compile_codebook(codes, japanese=_rules_japanese())
        except ValueError:
            raise
        except Exception as exc:  # a rule that does not compile, a bad file: named in one line
            raise ValueError(f"codebook: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}") from None
        return codes, fmt

    def code_frequency(self, codebook=None, unit=None, codebook_format=None):
        """Units, hits and documents per code. ``codebook``: list-format text or a file, or the project's codes."""
        codes, fmt = self._codebook(codebook, codebook_format)
        with self._call():
            self._require_text("code_frequency")
            pages = units_for_analysis(self.pages, unit or self.unit)
            table, names = code_frequency_table(pages, codes, fmt, self.exclude_references, self.join_rules,
                                                self.exclude_words, _rules_japanese())
            rows = [{"code": name, "units": table.unit_counts[name], "hits": table.hit_counts[name],
                     "percent": round(table.percent(table.unit_counts[name]), 2)} for name in names]
            return _plain({"total_units": table.total_units, "no_code_units": table.no_code_units,
                           "rows": rows, "note": table.note, "codebook_format": fmt})

    # ----------------------------------------------------------- KH Coder network
    def kh_network(self, **options):
        """KH Coder-compatible co-occurrence network. Options use KH Coder's names and defaults (KH_NETWORK_DEFAULTS):
        unit, min_tf (None = automatic), max_tf, min_df, max_df, pos (list of KH part-of-speech names),
        method (Jaccard|Dice|Simpson|Cosine|Euclid), edges (top N), threshold (Coef. >=, sets the filter to Coef),
        mst_only, edge_type (words - words|words - variables|headings), variable, bubble, colour (see COLOUR_CHOICES),
        correlation, plot_size, and the other picture settings. Returns the summary of the network."""
        settings = self.network_settings(**options)
        with self._call():
            result = self._build_network(settings)
        return _plain(network_summary(result))

    def network_settings(self, **options):
        """The validated settings a network call would use (KH Coder's names and defaults)."""
        settings = _network_settings(options, self.kind == "kh_coder")
        if self.kh_path and settings["split_source"] == "kh":
            settings["morph_path"] = self.kh_path
        return settings

    def _build_network(self, settings):
        pages = [] if settings["split_source"] == "kh" else self.pages
        if settings["split_source"] == "kh" and not self.kh_path:
            raise ValueError("split_source 'kh' needs a KH Coder file corpus")
        return build_kh_network(settings, pages=pages, exclude_words=self.exclude_words,
                                join_rules=self.join_rules, path=self.kh_path,
                                confirm=None)

    def save_kh_network(self, path, *, format=None, width=0, overwrite=False, **options):
        """Write the network picture to PNG, PDF or SVG (by extension, or ``format``)."""
        from qwik.engine import khimage

        settings = self.network_settings(**options)
        target = Path(path)
        kind = (format or target.suffix.lstrip(".")).casefold()
        if kind not in khimage.FORMATS:
            raise ValueError(f"image format must be one of: {', '.join(khimage.FORMATS)}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists; pass overwrite=True to replace it")
        with self._call():
            result = self._build_network(settings)
        data = khimage.picture_bytes(result, picture_options(settings), width=int(width), fmt=kind)
        target.write_bytes(data)
        return {"path": str(target), "nodes": len(result["net"].nodes), "edges": len(result["net"].vertex_edges)}

    def kh_network_image(self, *, width=800, fmt="png", **options):
        """(bytes, summary) of the network picture, for a client that shows images."""
        from qwik.engine import khimage

        settings = self.network_settings(**options)
        with self._call():
            result = self._build_network(settings)
            data = khimage.picture_bytes(result, picture_options(settings), width=int(width), fmt=fmt)
        return data, _plain(network_summary(result))


def read_codebook_file(path, language="ja"):
    """A codebook file's text, decoded as the window's Load codes does (Shift-JIS fallback for short Japanese)."""
    text, encoding = decode_text_file(path)
    if encoding == "GB18030" and not str(language or "").casefold().startswith("zh"):
        shift_jis = _strict_shift_jis_text(path)
        if shift_jis is not None:
            text = shift_jis
    return text


def _passage_row(row):
    """A KWIC row as every front end shows it: document, page, left, term, right (no file paths)."""
    if "keyword" not in row:
        return row
    return {"document": row.get("pdf") or row.get("title") or "", "page": row.get("page"),
            "left": row.get("left", ""), "term": row.get("keyword", ""), "right": row.get("right", "")}


def _limit(value, default=50, maximum=500):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"limit must be a whole number, got {value!r}") from None
    if number < 1:
        raise ValueError("limit must be at least 1")
    return min(number, maximum)


def _kh_concordance(units, term, mode, context, offset, limit, sort="document order"):
    """KWIC rows over KH Coder units: literal or regex on the unit text. Every hit is found and sorted first
    (when a sort is chosen), then the page is taken."""
    import re as _re

    if not term:
        raise ValueError("term is empty")
    pattern = _re.compile(term if mode == "regex" else _re.escape(term))
    every = []
    for unit in units:
        for found in pattern.finditer(unit.text):
            every.append({
                "document": unit.document, "unit": unit.number,
                "left": unit.text[max(0, found.start() - context):found.start()],
                "term": found.group(0), "keyword": found.group(0),
                "right": unit.text[found.end():found.end() + context],
            })
    ordered = sort_kwic_rows(every, valid_sort_key(sort))
    rows = ordered[offset:offset + limit]
    return rows, len(ordered) > offset + limit


def _network_settings(options, kh_file):
    """Validated network settings: KH_NETWORK_DEFAULTS with the options applied. Unknown names or values raise
    ValueError listing the valid choices. min_tf None (the default) is KH Coder's automatic minimum."""
    valid = set(ALLOWED_KH_OPTIONS) | {"pos", "colour"}
    for name in options:
        if name not in valid:
            raise _error_list(name, valid)
    settings = copy.deepcopy(KH_NETWORK_DEFAULTS)
    settings["min_tf"] = None
    settings["analysis_level"] = "Corpus"
    settings["split_source"] = "kh" if kh_file else "qwik"
    settings["morph_path"] = ""
    settings["morph_signature"] = None
    settings["pos_names"] = None
    if "pos" in options and options["pos"] is not None:
        bad = [p for p in options["pos"] if p not in qkhwords.KH_POS_ORDER]
        if bad:
            raise ValueError(f"unknown pos {bad[0]!r}; valid: {', '.join(qkhwords.KH_POS_ORDER)}")
        settings["pos_names"] = list(options["pos"])
    if "colour" in options:
        if options["colour"] not in COLOUR_CHOICES[:-1]:
            raise ValueError(f"unknown colour {options['colour']!r}; valid: {', '.join(COLOUR_CHOICES[:-1])}")
        settings["color_mode"] = options["colour"]
    for name, value in options.items():
        if name not in ("pos", "colour"):
            settings[name] = value
    if settings.get("threshold") is not None and "threshold" in options:
        settings["filter"] = "Coef"
    settings.setdefault("filter", "Top")
    if settings["unit"] not in KH_NETWORK_UNIT_TYPES:
        raise ValueError(f"unit {settings['unit']!r} is not one of: {', '.join(KH_NETWORK_UNIT_TYPES)}")
    if settings["method"] not in KH_METHOD_CODES:
        raise ValueError(f"method {settings['method']!r} is not one of: {', '.join(KH_METHOD_CODES)}")
    if settings["edge_type"] not in ("words - words", "words - variables", "headings"):
        raise ValueError("edge_type must be: words - words, words - variables or headings")
    if settings["edge_type"] != "words - words" and not settings.get("variable"):
        raise ValueError("variable is needed for edge_type words - variables or headings")
    if settings["color_mode"] not in COLOUR_CHOICES[:-1] and settings["color_mode"] != "None":
        raise ValueError(f"colour {settings['color_mode']!r} is not one of: {', '.join(COLOUR_CHOICES[:-1])}, None")
    for flag in ("mst_only", "standardize", "darker_lines", "show_coef", "bubble", "smaller_nodes",
                 "mst_highlight", "avoid_overlap", "transparent", "grayscale", "bold"):
        if not isinstance(settings.get(flag), bool):
            raise ValueError(f"{flag} must be true or false")
    raw = {
        "min_tf": 1 if settings["min_tf"] is None else settings["min_tf"],
        "max_tf": settings["max_tf"] or "", "min_df": settings["min_df"], "max_df": settings["max_df"] or "",
        "edges": settings["edges"],
        "threshold": settings["threshold"] if settings["filter"] == "Coef" else "",
        "size_percent": 100, "font_percent": settings["font_percent"],
        "line_percent": settings["edge_line_percent"], "plot_size": settings["plot_size"],
    }
    try:
        parsed = qkhwords.kh_network_settings(raw)
    except qkhwords.NetworkSettingsError as exc:
        raise ValueError(str(exc)) from None
    if settings["min_tf"] is not None:
        settings["min_tf"] = parsed["min_tf"]
    settings["max_tf"] = parsed["max_tf"]
    settings["min_df"] = parsed["min_df"]
    settings["max_df"] = parsed["max_df"]
    settings["edges"] = parsed["edges"]
    settings["plot_size"] = parsed["plot_size"]
    if parsed["threshold"] is not None:
        settings["threshold"] = parsed["threshold"]
    return settings


def network_summary(result: dict) -> dict:
    """The network as data: info line, nodes (word, frequency, group, centrality, x, y), edges, settings, warnings."""
    net = result["net"]
    settings = result["settings"]
    names = network_vertex_names(result)
    notes = []
    positions = qkhlabels.final_positions(result["layout"], names, int(settings["plot_size"]),
                                          avoid_overlap=bool(settings.get("avoid_overlap", True)))
    positions = np.asarray(positions[0] if isinstance(positions, tuple) else positions)
    colour = settings.get("color_mode", "None")
    group = [None] * len(names)
    if colour in KH_COMMUNITY_CODES:
        members = qkhnet.communities(net, KH_COMMUNITY_CODES[colour])
        group = [int(m) for m in members]
    centrality_code = KH_CENTRALITY_CODES.get(colour, "cnt-b")
    centrality = [float(v) for v in qkhnet.centrality(net, centrality_code)]
    nodes = [{"word": names[v], "frequency": int(net.frequencies[net.nodes[v]]), "group": group[v],
              "centrality": centrality[v], "x": float(positions[v][0]), "y": float(positions[v][1])}
             for v in range(len(names))]
    edges = [{"a": names[vi], "b": names[vj], "coefficient": float(w)} for vi, vj, w in net.vertex_edges]
    if len(names) > 300:
        notes.append("more than 300 words: the picture is slow to draw")
    if result.get("note"):
        notes.append(result["note"])
    return {
        "info": network_info_line(result), "words": len(names), "edges": len(edges), "nodes": nodes,
        "candidate_words": net.total_nodes, "candidate_edges": net.total_edges,
        "edges_list": edges, "settings": {k: v for k, v in settings.items() if k not in ("morph_signature",)},
        "centrality_measure": centrality_code, "warnings": notes,
    }
