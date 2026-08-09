"""Integrity diagnostics for project databases."""

from dataclasses import dataclass
import sqlite3


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    sqlite_ok: bool
    foreign_keys_ok: bool
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.sqlite_ok and self.foreign_keys_ok and not self.errors


def check_integrity(connection: sqlite3.Connection) -> IntegrityReport:
    errors: list[str] = []
    sqlite_rows = connection.execute("PRAGMA integrity_check").fetchall()
    sqlite_ok = len(sqlite_rows) == 1 and sqlite_rows[0][0] == "ok"
    if not sqlite_ok:
        errors.extend(str(row[0]) for row in sqlite_rows)
    foreign_rows = connection.execute("PRAGMA foreign_key_check").fetchall()
    foreign_keys_ok = not foreign_rows
    errors.extend(f"foreign key violation: {row!r}" for row in foreign_rows)
    return IntegrityReport(sqlite_ok, foreign_keys_ok, tuple(errors))


def assert_integrity(connection: sqlite3.Connection) -> None:
    report = check_integrity(connection)
    if not report.ok:
        raise sqlite3.DatabaseError("; ".join(report.errors) or "database integrity check failed")
