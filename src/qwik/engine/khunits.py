"""KH Coder compatible units, forced words, KH network data and examples."""

import functools
import math
import re
from pathlib import Path
from qwik import coding as qcoding
from qwik import khdraw as qkhdraw
from qwik import khmorph as qkhmorph
from qwik import khwords as qkhwords

from qwik.engine.codes import _coding_flags, _merged_join_record, _rules_japanese
from qwik.engine.records import normalize_text, SENTENCE_PATTERN
from qwik.engine.sources import build_paragraph_units, build_sentence_units, decode_text_file
from qwik.engine.tokens import _exclusion_test, enrich_token_record, join_record_groups, normalize_join_rules, tokenize_text_records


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


def _kh_number(raw, label, minimum=1):
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise qkhwords.NetworkSettingsError(f"{label}: '{raw}' is not a number.") from exc
    if value < minimum:
        raise qkhwords.NetworkSettingsError(f"{label}: must be at least {minimum}.")
    return value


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
