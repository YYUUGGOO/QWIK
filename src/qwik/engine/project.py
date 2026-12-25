"""QWIK project database: schema, migration, save and load."""

import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from qwik import coding as qcoding

from qwik.engine.concordance import result_document_author, result_document_title
from qwik.engine.records import BibEntry, CODES_ORDER_GLOBAL, DEFAULT_COOCCURRENCE_POS, DEFAULT_COOCCURRENCE_UNIT, DEFAULT_TERM_FREQUENCY_POS, json_dumps, json_loads, PageText, TextUnit
from qwik.engine.sources import make_text_unit
from qwik.engine.tokens import enrich_token_record, normalize_join_rules, normalize_tokenizer_engine, normalize_tokenizer_language, normalize_wordlist, POS_CATEGORIES, tokenizer_signature
from qwik.engine import tokens as _tokens


def init_project_db(conn):
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pdf_paths (
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL UNIQUE,
            sort_order INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS codes (
            name TEXT NOT NULL,
            term TEXT NOT NULL,
            sort_order INTEGER NOT NULL,
            PRIMARY KEY (name, term)
        );
        CREATE TABLE IF NOT EXISTS bib_entries (
            key TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL DEFAULT '',
            year TEXT NOT NULL,
            source TEXT NOT NULL,
            fields_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS indexed_pages (
            path TEXT NOT NULL,
            display_name TEXT NOT NULL,
            page INTEGER NOT NULL,
            text TEXT NOT NULL,
            reference_start INTEGER,
            tokens_json TEXT,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL DEFAULT 'pdf',
            PRIMARY KEY (path, page)
        );
        CREATE TABLE IF NOT EXISTS document_metadata (
            path TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS text_units (
            unit_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            document_title TEXT NOT NULL DEFAULT '',
            document_author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT '',
            unit_type TEXT NOT NULL,
            unit_index INTEGER NOT NULL,
            page INTEGER,
            char_start INTEGER NOT NULL,
            char_end INTEGER NOT NULL,
            h1 TEXT NOT NULL DEFAULT '',
            h2 TEXT NOT NULL DEFAULT '',
            h3 TEXT NOT NULL DEFAULT '',
            h4 TEXT NOT NULL DEFAULT '',
            h5 TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            reference_start INTEGER,
            paragraph_starts TEXT,
            FOREIGN KEY(document_id) REFERENCES documents(document_id)
        );
        CREATE INDEX IF NOT EXISTS idx_text_units_document_id ON text_units(document_id);
        CREATE INDEX IF NOT EXISTS idx_text_units_type ON text_units(unit_type);
        CREATE TABLE IF NOT EXISTS tokens (
            token_id INTEGER PRIMARY KEY AUTOINCREMENT,
            unit_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            surface TEXT NOT NULL,
            lemma TEXT NOT NULL,
            normalized TEXT NOT NULL,
            pos_raw TEXT NOT NULL DEFAULT '',
            pos_kh TEXT NOT NULL DEFAULT '',
            conj_type TEXT NOT NULL DEFAULT '',
            conj_form TEXT NOT NULL DEFAULT '',
            FOREIGN KEY(unit_id) REFERENCES text_units(unit_id)
        );
        CREATE INDEX IF NOT EXISTS idx_tokens_unit_id ON tokens(unit_id);
        CREATE INDEX IF NOT EXISTS idx_tokens_lemma ON tokens(lemma);
        CREATE INDEX IF NOT EXISTS idx_tokens_surface ON tokens(surface);
        CREATE INDEX IF NOT EXISTS idx_tokens_normalized ON tokens(normalized);
        CREATE INDEX IF NOT EXISTS idx_tokens_pos_kh ON tokens(pos_kh);
        CREATE TABLE IF NOT EXISTS token_stats (
            term TEXT NOT NULL,
            pos_kh TEXT NOT NULL,
            term_frequency INTEGER NOT NULL,
            unit_frequency INTEGER NOT NULL,
            document_frequency INTEGER NOT NULL,
            PRIMARY KEY(term, pos_kh)
        );
        """
    )
    ensure_column(conn, "bib_entries", "author", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "title", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "author", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "indexed_pages", "source_type", "TEXT NOT NULL DEFAULT 'pdf'")
    ensure_column(conn, "documents", "document_date", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "text_units", "document_date", "TEXT NOT NULL DEFAULT ''")
    ensure_column(conn, "text_units", "paragraph_starts", "TEXT")
    migrate_documents_source_path_unique(conn)


def migrate_documents_source_path_unique(conn):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents'").fetchone()
    if not row or "source_path TEXT NOT NULL UNIQUE" not in (row[0] or ""):
        return
    conn.executescript(
        """
        ALTER TABLE documents RENAME TO documents_old;
        CREATE TABLE documents (
            document_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_name TEXT NOT NULL,
            source_type TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            author TEXT NOT NULL DEFAULT '',
            document_date TEXT NOT NULL DEFAULT ''
        );
        INSERT OR REPLACE INTO documents(document_id, source_path, source_name, source_type, title, author, document_date)
        SELECT document_id, source_path, source_name, source_type, title, author, document_date
        FROM documents_old;
        DROP TABLE documents_old;
        """
    )


def rebuild_token_stats(conn):
    conn.execute("DELETE FROM token_stats")
    conn.execute(
        """
        INSERT INTO token_stats(term, pos_kh, term_frequency, unit_frequency, document_frequency)
        SELECT
            tokens.normalized,
            tokens.pos_kh,
            COUNT(*) AS term_frequency,
            COUNT(DISTINCT tokens.unit_id) AS unit_frequency,
            COUNT(DISTINCT text_units.document_id) AS document_frequency
        FROM tokens
        JOIN text_units ON text_units.unit_id = tokens.unit_id
        GROUP BY tokens.normalized, tokens.pos_kh
        """
    )


def as_text_unit(page):
    if isinstance(page, TextUnit):
        return page
    return make_text_unit(
        page.path,
        page.source_type,
        "Page",
        page.page,
        page.text,
        page=page.page,
        title=page.title or page.pdf,
        author=page.author,
        reference_start=page.reference_start,
    )


def ensure_column(conn, table, column, definition):
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


PROJECT_SETTINGS_COLUMNS = {"key", "value"}
PROJECT_PDF_PATH_COLUMNS = {"path"}


def is_project_db(path):
    """True when ``path`` is a QWIK project database. Opened read-only, so nothing is written."""
    try:
        conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if not {"settings", "pdf_paths", "codes"} <= tables:
            return False
        settings_columns = {row[1] for row in conn.execute("PRAGMA table_info(settings)")}
        pdf_columns = {row[1] for row in conn.execute("PRAGMA table_info(pdf_paths)")}
        return PROJECT_SETTINGS_COLUMNS <= settings_columns and PROJECT_PDF_PATH_COLUMNS <= pdf_columns
    except sqlite3.DatabaseError:
        return False
    finally:
        conn.close()


def save_project_db(path, data):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0 and not is_project_db(path):
        raise ValueError(f"{path.name} is not a QWIK project; choose another file name.")
    with sqlite3.connect(path) as conn:
        init_project_db(conn)
        conn.execute("DELETE FROM settings")
        conn.execute("DELETE FROM pdf_paths")
        conn.execute("DELETE FROM codes")
        conn.execute("DELETE FROM bib_entries")
        conn.execute("DELETE FROM indexed_pages")
        conn.execute("DELETE FROM document_metadata")
        conn.execute("DELETE FROM tokens")
        conn.execute("DELETE FROM token_stats")
        conn.execute("DELETE FROM text_units")
        conn.execute("DELETE FROM documents")

        tokenizer_engine = normalize_tokenizer_engine(data.get("tokenizer_engine", "fugashi"))
        tokenizer_language = normalize_tokenizer_language(str(
            data.get("tokenizer_language", "ja" if tokenizer_engine == "fugashi" else _tokens.TOKENIZER_LANGUAGE)
        ).strip().casefold() or ("ja" if tokenizer_engine == "fugashi" else "en"))
        settings = {
            "version": "1",
            "tokenizer_engine": tokenizer_engine,
            "tokenizer_language": tokenizer_language,
            "tokenizer_signature": tokenizer_signature(tokenizer_engine, tokenizer_language),
            "search_term": data.get("search_term", ""),
            "context_chars": str(data.get("context_chars", 60)),
            "kwic_mode": data.get("kwic_mode", "Literal"),
            "context_mode": data.get("context_mode", "Characters"),
            "analysis_unit": data.get("analysis_unit", "Page"),
            "kwic_target": data.get("kwic_target", "raw text"),
            "kwic_match_mode": data.get("kwic_match_mode", "literal"),
            "kwic_sort": data.get("kwic_sort", "document order"),
            "kwic_pos_filter_json": json_dumps(data.get("kwic_pos_filter", POS_CATEGORIES)),
            "exclude_references": "1" if data.get("exclude_references") else "0",
            "analysis_level": data.get("analysis_level", "Corpus"),
            "top_terms": str(data.get("top_terms", 50)),
            "min_jaccard": str(data.get("min_jaccard", 0.05)),
            "cooc_metric": data.get("cooc_metric", "Jaccard"),
            "cooc_unit": data.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT),
            "cooc_window": str(data.get("cooc_window", 100)),
            "min_cooc": str(data.get("min_cooc", 2)),
            "min_term_count": str(data.get("min_term_count", 2)),
            "max_term_count": str(data.get("max_term_count", 0)),
            "min_unit_count": str(data.get("min_unit_count", 1)),
            "max_unit_count": str(data.get("max_unit_count", 0)),
            "ignore_top_terms": str(data.get("ignore_top_terms", 0)),
            "max_term_percent": str(data.get("max_term_percent", 80.0)),
            "top_edges": str(data.get("top_edges", 120)),
            "network_color_mode": data.get("network_color_mode", "Modularity communities"),
            "network_edge_width": "1" if data.get("network_edge_width") else "0",
            "network_edge_labels": "1" if data.get("network_edge_labels") else "0",
            "network_mst_highlight": "1" if data.get("network_mst_highlight", True) else "0",
            "network_mst_only": "1" if data.get("network_mst_only") else "0",
            "network_small_nodes": "1" if data.get("network_small_nodes") else "0",
            "cooc_pos_filter_json": json_dumps(data.get("cooc_pos_filter", DEFAULT_COOCCURRENCE_POS)),
            "termfreq_pos_filter_json": json_dumps(data.get("termfreq_pos_filter", DEFAULT_TERM_FREQUENCY_POS)),
            "frequency_mode": data.get("frequency_mode", "Term frequency"),
            "codebook_path": data.get("codebook_path", ""),
            "bibtex_path": data.get("bibtex_path", ""),
            "selected_code": data.get("selected_code", ""),
            "codebook_format": data.get("codebook_format", qcoding.LIST_FORMAT),
            "join_rules_path": data.get("join_rules_path", ""),
            "exclude_words_path": data.get("exclude_words_path", ""),
            "variant_dictionary_path": data.get("variant_dictionary_path", ""),
            "variant_dictionary_json": json_dumps(data.get("variant_dictionary", {})),
            "txt_parse_settings_json": json_dumps(data.get("txt_parse_settings", {})),
            "join_rules_json": json_dumps(data.get("join_rules", [])),
            "exclude_words_json": json_dumps(normalize_wordlist(data.get("exclude_words", []))),
            "codes_order": CODES_ORDER_GLOBAL,
        }
        conn.executemany("INSERT INTO settings(key, value) VALUES (?, ?)", settings.items())
        conn.executemany(
            "INSERT INTO pdf_paths(path, sort_order) VALUES (?, ?)",
            [(path_value, index) for index, path_value in enumerate(data.get("pdf_paths", []))],
        )

        # sort_order runs over all codes, so the codebook order can be read back.
        code_rows = []
        for code_name, terms in data.get("codes", {}).items():
            for term in terms:
                code_rows.append((code_name, term, len(code_rows)))
        conn.executemany("INSERT INTO codes(name, term, sort_order) VALUES (?, ?, ?)", code_rows)
        bib_rows = [
            (entry.key, entry.title, entry.author, entry.year, entry.source, json_dumps(entry.fields or {}))
            for entry in data.get("bib_entries", [])
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO bib_entries(key, title, author, year, source, fields_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            bib_rows,
        )
        pages = [as_text_unit(page) for page in data.get("pages", [])]
        page_rows = [
            (
                str(page.path.resolve()),
                page.pdf,
                page.page or page.unit_index,
                page.text,
                page.reference_start,
                json_dumps(page.tokens) if page.tokens is not None else "",
                page.title,
                page.author,
                page.source_type,
            )
            for page in pages
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO indexed_pages(path, display_name, page, text, reference_start, tokens_json, title, author, source_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            page_rows,
        )
        metadata_rows = [
            (path_value, values.get("title", ""), values.get("author", ""))
            for path_value, values in data.get("metadata", {}).items()
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO document_metadata(path, title, author) VALUES (?, ?, ?)",
            metadata_rows,
        )
        document_rows = {}
        text_unit_rows = []
        token_rows = []
        for page in pages:
            document_rows[page.document_id] = (
                page.document_id,
                str(page.path.resolve()),
                page.source_name,
                page.source_type,
                result_document_title(page),
                result_document_author(page),
                getattr(page, "document_date", ""),
            )
            text_unit_rows.append(
                (
                    page.unit_id,
                    page.document_id,
                    str(page.path.resolve()),
                    page.source_name,
                    page.source_type,
                    page.document_title,
                    page.document_author,
                    getattr(page, "document_date", ""),
                    page.unit_type,
                    page.unit_index,
                    page.page,
                    page.char_start,
                    page.char_end,
                    page.h1,
                    page.h2,
                    page.h3,
                    page.h4,
                    page.h5,
                    page.text,
                    page.reference_start,
                    json_dumps(page.paragraph_starts) if page.paragraph_starts is not None else None,
                )
            )
            records = getattr(page, "_token_records", None)
            if records is not None:
                for position, record in enumerate(records):
                    token_rows.append(
                        (
                            page.unit_id,
                            position,
                            record["surface"],
                            record["lemma"],
                            record["normalized"],
                            record["pos_raw"],
                            record["pos_kh"],
                            record["conj_type"],
                            record["conj_form"],
                        )
                    )
            elif page.token_pos is not None:
                for position, (surface, pos) in enumerate(page.token_pos):
                    token_rows.append((page.unit_id, position, surface, surface, surface, pos, pos, "", ""))

        conn.executemany(
            """
            INSERT OR REPLACE INTO documents(document_id, source_path, source_name, source_type, title, author, document_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            list(document_rows.values()),
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO text_units(
                unit_id, document_id, source_path, source_name, source_type, document_title, document_author, document_date,
                unit_type, unit_index, page, char_start, char_end, h1, h2, h3, h4, h5, text, reference_start, paragraph_starts
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            text_unit_rows,
        )
        conn.executemany(
            """
            INSERT INTO tokens(unit_id, position, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            token_rows,
        )
        rebuild_token_stats(conn)


def load_project_db(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Project file not found: {path}")
    if not is_project_db(path):
        raise ValueError("This file is not a QWIK project.")
    with sqlite3.connect(path) as conn:
        init_project_db(conn)
        settings = dict(conn.execute("SELECT key, value FROM settings"))
        pdf_paths = [
            row[0]
            for row in conn.execute("SELECT path FROM pdf_paths ORDER BY sort_order, id")
        ]
        codes = defaultdict(list)
        # Projects saved with the global codes order keep the codebook order; older ones (sort_order restarts
        # for each code) can only be read in name order.
        if settings.get("codes_order") == CODES_ORDER_GLOBAL:
            code_query = "SELECT name, term FROM codes ORDER BY sort_order, name"
        else:
            code_query = "SELECT name, term FROM codes ORDER BY name, sort_order"
        for name, term in conn.execute(code_query):
            codes[name].append(term)
        bib_entries = [
            BibEntry(
                key=key,
                title=title,
                year=year,
                author=author,
                source=source,
                fields=json_loads(fields_json),
            )
            for key, title, author, year, source, fields_json in conn.execute(
                "SELECT key, title, author, year, source, fields_json FROM bib_entries ORDER BY key"
            )
        ]
        page_rows = list(
            conn.execute(
                """
                SELECT path, display_name, page, text, reference_start, tokens_json, title, author, source_type
                FROM indexed_pages
                ORDER BY path, page
                """
            )
        )
        text_unit_rows = list(
            conn.execute(
                """
                SELECT unit_id, document_id, source_path, source_name, source_type, document_title, document_author, document_date,
                       unit_type, unit_index, page, char_start, char_end, h1, h2, h3, h4, h5, text, reference_start, paragraph_starts
                FROM text_units
                ORDER BY source_path, unit_index
                """
            )
        )
        token_rows = defaultdict(list)
        for row in conn.execute(
            """
            SELECT unit_id, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form
            FROM tokens ORDER BY unit_id, position
            """
        ):
            unit_id, surface, lemma, normalized, pos_raw, pos_kh, conj_type, conj_form = row
            token_rows[unit_id].append(
                {
                    "surface": surface,
                    "lemma": lemma,
                    "normalized": normalized.casefold(),
                    "pos_raw": pos_raw,
                    "pos_kh": pos_kh,
                    "conj_type": conj_type,
                    "conj_form": conj_form,
                }
            )
        for records in token_rows.values():
            for record in records:
                enrich_token_record(record)
        metadata = {
            path: {"title": title, "author": author}
            for path, title, author in conn.execute("SELECT path, title, author FROM document_metadata")
        }

    pages = [
        TextUnit(
            unit_id=unit_id,
            document_id=document_id,
            source_path=Path(source_path),
            source_name=source_name,
            source_type=source_type,
            document_title=document_title,
            document_author=document_author,
            document_date=document_date,
            unit_type=unit_type,
            unit_index=unit_index,
            page=page,
            char_start=char_start,
            char_end=char_end,
            h1=h1,
            h2=h2,
            h3=h3,
            h4=h4,
            h5=h5,
            text=text,
            reference_start=reference_start,
            paragraph_starts=json_loads(paragraph_starts_json) if paragraph_starts_json else None,
            tokens=[record["normalized"] for record in token_rows[unit_id]] if token_rows.get(unit_id) else None,
            token_pos=[(record["normalized"], record["pos_kh"]) for record in token_rows[unit_id]]
            if token_rows.get(unit_id)
            else None,
        )
        for (
            unit_id,
            document_id,
            source_path,
            source_name,
            source_type,
            document_title,
            document_author,
            document_date,
            unit_type,
            unit_index,
            page,
            char_start,
            char_end,
            h1,
            h2,
            h3,
            h4,
            h5,
            text,
            reference_start,
            paragraph_starts_json,
        ) in text_unit_rows
    ]
    raw_stored_engine = settings.get("tokenizer_engine", "fugashi")
    stored_engine = normalize_tokenizer_engine(raw_stored_engine)
    stored_language = normalize_tokenizer_language(str(
        settings.get("tokenizer_language", "ja" if stored_engine == "fugashi" else "en")
    ).strip().casefold() or ("ja" if stored_engine == "fugashi" else "en"))
    stored_signature = settings.get("tokenizer_signature", "")
    tokens_are_current = (
        stored_signature == tokenizer_signature(stored_engine, stored_language)
    )
    for page in pages:
        records = token_rows.get(page.unit_id)
        if records and tokens_are_current:
            page._token_records = records
        elif not tokens_are_current:
            page.tokens = None
            page.token_pos = None

    return {
        "pdf_paths": pdf_paths,
        "tokenizer_engine": stored_engine,
        "tokenizer_language": stored_language,
        "tokenizer_signature": stored_signature,
        "search_term": settings.get("search_term", ""),
        "context_chars": int(settings.get("context_chars", 60)),
        "kwic_mode": settings.get("kwic_mode", "Literal"),
        "context_mode": settings.get("context_mode", "Characters"),
        "analysis_unit": settings.get("analysis_unit", "Page"),
        "kwic_target": settings.get("kwic_target", "raw text"),
        "kwic_match_mode": settings.get("kwic_match_mode", "literal"),
        "kwic_sort": settings.get("kwic_sort", "document order"),
        "kwic_pos_filter": json_loads(settings.get("kwic_pos_filter_json", json_dumps(POS_CATEGORIES))),
        "exclude_references": settings.get("exclude_references", "0") == "1",
        "analysis_level": settings.get("analysis_level", "Corpus"),
        "top_terms": int(settings.get("top_terms", 50)),
        "min_jaccard": float(settings.get("min_jaccard", 0.05)),
        "cooc_metric": settings.get("cooc_metric", "Jaccard"),
        # Existing projects which explicitly saved Page keep that selection;
        # projects without this setting use the sentence-level default.
        "cooc_unit": settings.get("cooc_unit", DEFAULT_COOCCURRENCE_UNIT),
        "cooc_window": int(settings.get("cooc_window", 100)),
        "min_cooc": int(settings.get("min_cooc", 2)),
        "min_term_count": int(settings.get("min_term_count", 2)),
        "max_term_count": int(settings.get("max_term_count", 0)),
        "min_unit_count": int(settings.get("min_unit_count", 1)),
        "max_unit_count": int(settings.get("max_unit_count", 0)),
        "ignore_top_terms": int(settings.get("ignore_top_terms", 0)),
        "max_term_percent": float(settings.get("max_term_percent", 80.0)),
        "top_edges": int(settings.get("top_edges", 120)),
        "network_color_mode": settings.get("network_color_mode", "Modularity communities"),
        "network_edge_width": settings.get("network_edge_width", "0") == "1",
        "network_edge_labels": settings.get("network_edge_labels", "0") == "1",
        "network_mst_highlight": settings.get("network_mst_highlight", "1") == "1",
        "network_mst_only": settings.get("network_mst_only", "0") == "1",
        "network_small_nodes": settings.get("network_small_nodes", "0") == "1",
        "cooc_pos_filter": json_loads(settings.get("cooc_pos_filter_json", json_dumps(DEFAULT_COOCCURRENCE_POS))),
        "termfreq_pos_filter": json_loads(
            settings.get("termfreq_pos_filter_json", json_dumps(DEFAULT_TERM_FREQUENCY_POS))
        ),
        "frequency_mode": settings.get("frequency_mode", "Term frequency"),
        "codebook_path": settings.get("codebook_path", ""),
        "bibtex_path": settings.get("bibtex_path", ""),
        "selected_code": settings.get("selected_code", ""),
        "codebook_format": settings.get("codebook_format", qcoding.LIST_FORMAT) or qcoding.LIST_FORMAT,
        "join_rules_path": settings.get("join_rules_path", ""),
        "exclude_words_path": settings.get("exclude_words_path", ""),
        "variant_dictionary_path": settings.get("variant_dictionary_path", ""),
        "variant_dictionary": json_loads(settings.get("variant_dictionary_json", "{}")),
        "txt_parse_settings": json_loads(settings.get("txt_parse_settings_json", "{}")),
        "join_rules": normalize_join_rules(json_loads(settings.get("join_rules_json", "[]"))),
        "exclude_words": normalize_wordlist(json_loads(settings.get("exclude_words_json", "[]"))),
        "codes": dict(codes),
        "bib_entries": bib_entries,
        "metadata": metadata,
        "pages": pages
        or [
            as_text_unit(
                PageText(
                    path=Path(path),
                    pdf=display_name,
                    page=page,
                    text=text,
                    reference_start=reference_start,
                    tokens=json_loads(tokens_json) if tokens_json else None,
                    title=title,
                    author=author,
                    source_type=source_type,
                )
            )
            for path, display_name, page, text, reference_start, tokens_json, title, author, source_type in page_rows
        ],
    }
