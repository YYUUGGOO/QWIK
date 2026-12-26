"""KWIC search, collocates, compound candidates and citation helpers."""

import re
from collections import Counter, defaultdict
from pathlib import Path

from qwik.engine.records import CompoundCandidate, normalize_text, record_value, SENTENCE_PATTERN
from qwik.engine.tokens import _exclusion_test, expand_variants, is_unspaced_script, match_query, page_tokens, record_matches_pos_filter, records_adjacent, token_spans, unit_token_records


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


# The window's Sort choices (settings_windows.py and the API/CLI/MCP share this list).
KWIC_SORT_KEYS = (
    "document order", "title", "author", "keyword",
    "L1", "L2", "L3", "L4", "L5", "R1", "R2", "R3", "R4", "R5",
)


def valid_sort_key(sort_key):
    """The sort key if the window knows it; any other value (e.g. from an old or edited project) is document order."""
    return sort_key if sort_key in KWIC_SORT_KEYS else "document order"


def sort_kwic_rows(rows, sort_key):
    if sort_key in (None, "", "document order"):
        return rows
    if sort_key not in KWIC_SORT_KEYS:
        raise ValueError(f"unknown sort key {sort_key!r}; valid: {', '.join(KWIC_SORT_KEYS)}")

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
    sort_key = valid_sort_key(kwargs.get("kwic_sort"))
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
    rows = sort_kwic_rows(rows, valid_sort_key(sort_key))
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
