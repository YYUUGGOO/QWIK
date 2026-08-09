import sqlite3
from pathlib import Path

from qwik.models import Document, HeadingPath, SourceLocation, TextUnit, Token
from qwik.persistence import SCHEMA_VERSION, SQLiteProjectRepository, check_integrity


def make_unit(path: Path) -> TextUnit:
    return TextUnit(
        "unit-1", "doc-1", "Page", 1, "Alpha text", path, path.name, "pdf",
        "A title", "An author", "2024", SourceLocation(2, 3, 13), HeadingPath(("Chapter",)),
        (Token(0, "Alpha", "alpha", "alpha", "名詞", "Noun", "type", "form"),), 4,
    )


def test_round_trip_uses_project_relative_paths_and_preserves_models(tmp_path):
    source = tmp_path / "sources" / "paper.pdf"
    database = tmp_path / "project.sqlite"
    unit = make_unit(source.resolve())
    with SQLiteProjectRepository(database) as repository:
        repository.save_units([unit])
        assert repository.get_document("doc-1") == Document("doc-1", source.resolve(), "pdf", "A title", "An author", "2024")
        assert repository.units_for_document("doc-1") == [unit]
        assert repository.connection.execute("SELECT source_path FROM documents").fetchone()[0] == "sources/paper.pdf"
        assert repository.connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert repository.check_integrity().ok
        assert repository.connection.execute("SELECT version FROM schema_version").fetchone()[0] == SCHEMA_VERSION


def test_foreign_keys_reject_orphan_tokens_and_integrity_report_is_actionable(tmp_path):
    with SQLiteProjectRepository(tmp_path / "project.sqlite") as repository:
        try:
            repository.connection.execute(
                "INSERT INTO tokens(unit_id, position, surface, lemma, normalized) VALUES ('missing', 0, 'x', 'x', 'x')"
            )
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("foreign keys must reject orphan tokens")
        assert check_integrity(repository.connection).ok
