"""Term frequencies, vocabulary, profiles, timelines, similarity and keyword comparison."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

from qwik.engine.concordance import result_document_author, result_document_title
from qwik.engine.records import normalize_text, VocabularyEntry
from qwik.engine.tokens import compile_wordlist_regexes, is_unspaced_script, joined_token_pairs, match_query, normalize_wordlist, page_tokens, record_matches_pos_filter, unit_token_records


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
