"""QWIK co-occurrence network functions."""

import math
import re
import time
from collections import Counter, defaultdict
from bisect import bisect_right

from qwik.engine.concordance import result_document_author, result_document_title
from qwik.engine.frequency import euclidean_similarity, term_frequencies
from qwik.engine.records import CooccurrenceEdge, DEFAULT_COOCCURRENCE_UNIT, LOGGER
from qwik.engine.sources import units_for_analysis
from qwik.engine.tokens import page_tokens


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
