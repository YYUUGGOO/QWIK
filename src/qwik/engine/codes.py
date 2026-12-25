"""Codebook coding units, rule and code KWIC, and code frequencies."""

import re
from collections import Counter, defaultdict
from bisect import bisect_right
from qwik import coding as qcoding

from qwik.engine.concordance import build_kwic_row, records_before, result_document_author, result_document_title, search_kwic, searchable_page_text
from qwik.engine.records import normalize_text, SENTENCE_PATTERN
from qwik.engine.tokens import _exclusion_test, enrich_token_record, join_record_groups, token_spans, unit_token_records
from qwik.engine import tokens as _tokens


def parse_codebook(text):
    return qcoding.parse_list_codebook(text)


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
    if _tokens.TOKENIZER_ENGINE == "fugashi":
        return True
    return _tokens.TOKENIZER_ENGINE == "stanford" and str(_tokens.TOKENIZER_LANGUAGE or "").strip().casefold() == "ja"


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
