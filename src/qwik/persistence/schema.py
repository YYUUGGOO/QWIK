"""SQLite schema and explicit, repeatable migrations."""

import sqlite3

SCHEMA_VERSION = 3


def enable_foreign_keys(connection: sqlite3.Connection) -> None:
    connection.execute("PRAGMA foreign_keys = ON")
    if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        raise RuntimeError("SQLite foreign-key enforcement could not be enabled")


def migrate(connection: sqlite3.Connection) -> int:
    """Migrate a database to the current schema and return its version."""
    enable_foreign_keys(connection)
    connection.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
    rows = connection.execute("SELECT version FROM schema_version").fetchall()
    version = rows[0][0] if rows else 0
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"database schema {version} is newer than supported {SCHEMA_VERSION}")
    with connection:
        if version < 1:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL,
                    source_path_kind TEXT NOT NULL DEFAULT 'absolute',
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    author TEXT NOT NULL DEFAULT '',
                    date TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS text_units (
                    unit_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    unit_type TEXT NOT NULL,
                    unit_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    source_path_kind TEXT NOT NULL DEFAULT 'absolute',
                    source_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    document_title TEXT NOT NULL DEFAULT '',
                    document_author TEXT NOT NULL DEFAULT '',
                    document_date TEXT NOT NULL DEFAULT '',
                    page INTEGER,
                    char_start INTEGER NOT NULL DEFAULT 0,
                    char_end INTEGER NOT NULL DEFAULT 0,
                    headings_json TEXT NOT NULL DEFAULT '[]',
                    reference_start INTEGER,
                    FOREIGN KEY(document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS tokens (
                    unit_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    surface TEXT NOT NULL,
                    lemma TEXT NOT NULL,
                    normalized TEXT NOT NULL,
                    pos_raw TEXT NOT NULL DEFAULT '',
                    pos TEXT NOT NULL DEFAULT '',
                    conjugation_type TEXT NOT NULL DEFAULT '',
                    conjugation_form TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(unit_id, position),
                    FOREIGN KEY(unit_id) REFERENCES text_units(unit_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_text_units_document ON text_units(document_id);
                CREATE INDEX IF NOT EXISTS idx_tokens_unit ON tokens(unit_id);
                """
            )
            # The legacy GUI schema predates this package.  Keep its populated
            # tables usable by adding only the canonical columns we need.
            _ensure_column(connection, "documents", "date", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(connection, "text_units", "headings_json", "TEXT NOT NULL DEFAULT '[]'")
            _ensure_column(connection, "tokens", "pos", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(connection, "tokens", "conjugation_type", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(connection, "tokens", "conjugation_form", "TEXT NOT NULL DEFAULT ''")
            if _has_column(connection, "documents", "document_date"):
                connection.execute("UPDATE documents SET date = document_date WHERE date = ''")
            if _has_column(connection, "tokens", "pos_kh"):
                connection.execute("UPDATE tokens SET pos = pos_kh WHERE pos = ''")
            if _has_column(connection, "tokens", "conj_type"):
                connection.execute("UPDATE tokens SET conjugation_type = conj_type WHERE conjugation_type = ''")
            if _has_column(connection, "tokens", "conj_form"):
                connection.execute("UPDATE tokens SET conjugation_form = conj_form WHERE conjugation_form = ''")
            connection.execute("INSERT INTO schema_version(version) VALUES (1)")
            version = 1
        if version < 2:
            # v2 makes path interpretation explicit, including for databases
            # created by an earlier implementation.
            for table in ("documents", "text_units"):
                columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                if "source_path_kind" not in columns:
                    connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN source_path_kind TEXT NOT NULL DEFAULT 'absolute'"
                    )
            connection.execute("UPDATE schema_version SET version = 2")
            version = 2
        if version < 3:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS variables (
                    variable_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    data_type TEXT NOT NULL DEFAULT 'text',
                    scope TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    is_builtin INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS variable_values (
                    variable_id INTEGER NOT NULL,
                    target_id TEXT NOT NULL,
                    text_value TEXT,
                    numeric_value REAL,
                    date_value TEXT,
                    PRIMARY KEY(variable_id, target_id),
                    FOREIGN KEY(variable_id) REFERENCES variables(variable_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS value_labels (
                    variable_id INTEGER NOT NULL,
                    raw_value TEXT NOT NULL,
                    display_label TEXT NOT NULL,
                    PRIMARY KEY(variable_id, raw_value),
                    FOREIGN KEY(variable_id) REFERENCES variables(variable_id) ON DELETE CASCADE
                );
                """
            )
            connection.execute("UPDATE schema_version SET version = 3")
            version = 3
    return version


def _has_column(connection: sqlite3.Connection, table: str, column: str) -> bool:
    return column in {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    if not _has_column(connection, table, column):
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
