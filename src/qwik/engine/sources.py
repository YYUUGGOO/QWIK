"""Reading corpora: text decoding, TXT/PDF/heading units, analysis units and the background jobs."""

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
try:  # PyMuPDF >= 1.24 ships as pymupdf; the fitz name is deprecated
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # PyMuPDF

from qwik.engine.concordance import result_document_author, result_document_title
from qwik.engine.records import compact_text, DEFAULT_TXT_PARSE_SETTINGS, normalize_text, SENTENCE_PATTERN, TextUnit


REFERENCE_HEADINGS = {
    "references",
    "bibliography",
    "works cited",
    "参考文献",
    "引用文献",
    "参照文献",
    "文献",
}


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


def _strict_shift_jis_text(path):
    """The file's text decoded strictly as Shift-JIS (cp932), or None when it is not valid cp932."""
    try:
        data = Path(path).read_bytes().decode("cp932")
    except UnicodeDecodeError:
        return None
    return data.replace("\r\n", "\n").replace("\r", "\n")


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
