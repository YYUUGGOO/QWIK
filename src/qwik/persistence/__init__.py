"""Portable, SQLite-backed persistence for QWIK's core models."""

from .integrity import IntegrityReport, assert_integrity, check_integrity
from .backup import backup_database
from .paths import portable_source_path, resolve_source_path
from .repository import (CodeRepository, DocumentRepository, ProjectRepository,
                         SQLiteProjectRepository, TextUnitRepository, TokenRepository,
                         VariableRepository)
from .schema import SCHEMA_VERSION, enable_foreign_keys, migrate

__all__ = [
    "CodeRepository", "DocumentRepository", "IntegrityReport", "ProjectRepository",
    "SCHEMA_VERSION", "SQLiteProjectRepository", "TokenRepository", "VariableRepository",
    "backup_database", "TextUnitRepository", "assert_integrity", "check_integrity", "enable_foreign_keys",
    "migrate", "portable_source_path", "resolve_source_path",
]
