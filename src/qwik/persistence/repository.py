"""Focused repositories for durable QWIK corpus data."""

from collections.abc import Iterable
import json
from pathlib import Path
import sqlite3
from typing import Protocol

from ..models import Document, HeadingPath, SourceLocation, TextUnit, Token
from .integrity import assert_integrity, check_integrity
from .backup import backup_database
from .paths import portable_source_path, resolve_source_path
from .schema import migrate


class DocumentRepository(Protocol):
    def save_document(self, document: Document) -> None: ...
    def get_document(self, document_id: str) -> Document | None: ...


class TextUnitRepository(Protocol):
    def save_units(self, units: Iterable[TextUnit]) -> None: ...
    def units_for_document(self, document_id: str) -> list[TextUnit]: ...


class ProjectRepository(Protocol):
    def close(self) -> None: ...
    def check_integrity(self): ...


class TokenRepository(Protocol):
    def units_for_document(self, document_id: str) -> list[TextUnit]: ...


class VariableRepository(Protocol):
    def save_variable(self, name: str, data_type: str, scope: str, description: str = "", is_builtin: bool = False) -> int: ...


class CodeRepository(Protocol):
    def save_codebook(self, name: str, values: Iterable[str]) -> None: ...


class SQLiteProjectRepository:
    """Repository backed by one SQLite project file.

    Relative source paths are anchored at the directory containing the database.
    Pass ``project_root`` when a project uses a different root.
    """

    def __init__(self, database: str | Path, project_root: str | Path | None = None):
        self.database = Path(database)
        self.project_root = Path(project_root or self.database.parent).expanduser().resolve()
        if self.database.exists() and self._needs_backup():
            backup_database(self.database)
        self.connection = sqlite3.connect(self.database)
        self.connection.row_factory = sqlite3.Row
        migrate(self.connection)

    def _needs_backup(self) -> bool:
        """Return whether an existing database has a schema version to upgrade."""
        try:
            connection = sqlite3.connect(self.database)
            row = connection.execute(
                "SELECT version FROM schema_version ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            connection.close()
            return row is not None and int(row[0]) < 3
        except sqlite3.DatabaseError:
            return True

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteProjectRepository":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def save_document(self, document: Document) -> None:
        stored = portable_source_path(document.source_path, self.project_root)
        kind = "relative" if not Path(stored).is_absolute() else "absolute"
        with self.connection:
            self.connection.execute(
                """INSERT INTO documents(document_id, source_path, source_path_kind, source_name, source_type, title, author, date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET source_path=excluded.source_path,
                source_path_kind=excluded.source_path_kind, source_name=excluded.source_name,
                source_type=excluded.source_type, title=excluded.title, author=excluded.author, date=excluded.date""",
                (document.document_id, stored, kind, Path(document.source_path).name, document.source_type,
                 document.title, document.author, document.date),
            )

    def get_document(self, document_id: str) -> Document | None:
        row = self.connection.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        if row is None:
            return None
        return Document(row["document_id"], resolve_source_path(row["source_path"], self.project_root, row["source_path_kind"]),
                        row["source_type"], row["title"], row["author"], row["date"])

    def save_units(self, units: Iterable[TextUnit]) -> None:
        with self.connection:
            for unit in units:
                self.save_document(Document(unit.document_id, unit.source_path, unit.source_type,
                                            unit.document_title, unit.document_author, unit.document_date))
                stored = portable_source_path(unit.source_path, self.project_root)
                kind = "relative" if not Path(stored).is_absolute() else "absolute"
                self.connection.execute("DELETE FROM tokens WHERE unit_id = ?", (unit.unit_id,))
                self.connection.execute("""INSERT INTO text_units(unit_id, document_id, unit_type, unit_index, text,
                    source_path, source_path_kind, source_name, source_type, document_title, document_author, document_date,
                    page, char_start, char_end, headings_json, reference_start)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (unit.unit_id, unit.document_id, unit.unit_type, unit.unit_index, unit.text, stored, kind,
                     unit.source_name, unit.source_type, unit.document_title, unit.document_author, unit.document_date,
                     unit.location.page, unit.location.char_start, unit.location.char_end,
                     json.dumps(unit.heading_path.levels), unit.reference_start))
                self.connection.executemany("""INSERT INTO tokens(unit_id, position, surface, lemma, normalized, pos_raw, pos,
                    conjugation_type, conjugation_form) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [(unit.unit_id, t.position, t.surface, t.lemma, t.normalized, t.pos_raw, t.pos,
                      t.conjugation_type, t.conjugation_form) for t in unit.tokens])

    def units_for_document(self, document_id: str) -> list[TextUnit]:
        rows = self.connection.execute("SELECT * FROM text_units WHERE document_id = ? ORDER BY unit_index", (document_id,)).fetchall()
        result = []
        for row in rows:
            tokens = self.connection.execute("SELECT * FROM tokens WHERE unit_id = ? ORDER BY position", (row["unit_id"],)).fetchall()
            result.append(TextUnit(row["unit_id"], row["document_id"], row["unit_type"], row["unit_index"], row["text"],
                resolve_source_path(row["source_path"], self.project_root, row["source_path_kind"]), row["source_name"], row["source_type"],
                row["document_title"], row["document_author"], row["document_date"],
                SourceLocation(row["page"], row["char_start"], row["char_end"]), HeadingPath(tuple(json.loads(row["headings_json"]))),
                tuple(Token(t["position"], t["surface"], t["lemma"], t["normalized"], t["pos_raw"], t["pos"],
                            t["conjugation_type"], t["conjugation_form"]) for t in tokens), row["reference_start"]))
        return result

    def check_integrity(self):
        return check_integrity(self.connection)

    def assert_integrity(self) -> None:
        assert_integrity(self.connection)
