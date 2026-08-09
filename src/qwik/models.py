"""Canonical immutable data objects used by the pure QWIK core."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HeadingPath:
    """The ordered H1-H5 context of a unit."""

    levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "levels", tuple(self.levels))
        if len(self.levels) > 5:
            raise ValueError("heading paths support at most five levels")

    def __str__(self) -> str:
        return " / ".join(value for value in self.levels if value)


@dataclass(frozen=True, slots=True)
class SourceLocation:
    page: int | None = None
    char_start: int = 0
    char_end: int = 0

    def __post_init__(self) -> None:
        if self.page is not None and self.page < 1:
            raise ValueError("page numbers are one-based")
        if self.char_start < 0 or self.char_end < self.char_start:
            raise ValueError("invalid character range")


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    source_path: Path
    source_type: str
    title: str = ""
    author: str = ""
    date: str = ""

    @property
    def source_name(self) -> str:
        return self.source_path.name


@dataclass(frozen=True, slots=True)
class Source:
    """An imported corpus source, independent of its extracted text units."""

    source_id: str
    source_path: Path
    source_type: str
    source_name: str = ""
    title: str = ""
    author: str = ""
    date: str = ""

    def __post_init__(self) -> None:
        if not self.source_name:
            object.__setattr__(self, "source_name", self.source_path.name)


@dataclass(frozen=True, slots=True)
class Token:
    position: int
    surface: str
    lemma: str
    normalized: str
    pos_raw: str
    pos: str
    conjugation_type: str = ""
    conjugation_form: str = ""

    def __post_init__(self) -> None:
        if self.position < 0:
            raise ValueError("token positions are zero-based")


@dataclass(frozen=True, slots=True)
class TextUnit:
    unit_id: str
    document_id: str
    unit_type: str
    unit_index: int
    text: str
    source_path: Path
    source_name: str
    source_type: str
    document_title: str = ""
    document_author: str = ""
    document_date: str = ""
    location: SourceLocation = field(default_factory=SourceLocation)
    heading_path: HeadingPath = field(default_factory=HeadingPath)
    tokens: tuple[Token, ...] = ()
    reference_start: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tokens", tuple(self.tokens))
        if self.unit_index < 1:
            raise ValueError("unit indexes are one-based")
        if self.reference_start is not None and self.reference_start < 0:
            raise ValueError("reference_start must be non-negative")


# The canonical public name is TextUnit; Unit is a useful short alias for
# callers building analysis pipelines.
Unit = TextUnit
