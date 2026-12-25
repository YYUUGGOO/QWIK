"""Tokenizer state, taggers, Stanford models, POS handling, token records, word lists, join rules and variants."""

import re
import shutil
import ssl
import subprocess
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from qwik.engine.records import DEFAULT_COOCCURRENCE_POS, LOGGER, normalize_text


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


def keep_token(token):
    """Reject only invalid tokenizer output, never user-selectable tokens.

    Length and stopword choices belong to analysis settings/POS filtering.  In
    particular this preserves one-character Japanese particles and auxiliaries
    when a user explicitly asks to inspect them.
    """
    return bool(normalize_text(token)) and not bool(re.fullmatch(r"[\W_]+", normalize_text(token)))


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


def tokenizer_unavailable_message():
    """The reason no morphological tokenizer is available, as shown to the user."""
    if TOKENIZER_ENGINE == "stanford":
        return (
            f"Stanford POS Tagger is unavailable for language '{TOKENIZER_LANGUAGE}'.\n\n"
            f"{stanford_install_help()}"
        )
    return (
        "No morphological tokenizer available.\n\n"
        "Install/configure fugashi+ipadic. Regex fallback is disabled."
    )
