"""BibTeX parsing and matching of bibliography entries to documents."""

import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from qwik.engine.records import BibEntry, compact_text, normalize_text
from qwik.engine.sources import decode_text_file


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
