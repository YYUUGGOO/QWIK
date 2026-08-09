"""Application state independent from Tk variables and widgets."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ProjectState:
    project_path: Path | None = None
    source_paths: list[Path] = field(default_factory=list)
    selected_document_id: str | None = None
    tokenizer_name: str = "fugashi"
    tokenizer_version: str = ""
    codebook: dict[str, list[str]] = field(default_factory=dict)
    bibtex_metadata: list[Any] = field(default_factory=list)
    wordlists: dict[str, list[str]] = field(default_factory=dict)
    search_settings: dict[str, Any] = field(default_factory=dict)
    analysis_defaults: dict[str, Any] = field(default_factory=dict)
    dirty: bool = False

    @classmethod
    def new(cls) -> "ProjectState":
        return cls()

    def mark_dirty(self) -> None:
        self.dirty = True

    def mark_clean(self) -> None:
        self.dirty = False
