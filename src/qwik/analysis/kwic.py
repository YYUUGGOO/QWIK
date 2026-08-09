"""Typed, filter-aware KWIC over canonical text units."""

from dataclasses import dataclass
from typing import Iterable

from .scope import AnalysisScope, select_units


@dataclass(frozen=True, slots=True)
class KWICQuery:
    term: str
    field: str = "normalized"
    context_tokens: int = 5
    limit: int | None = None


@dataclass(frozen=True, slots=True)
class KWICRow:
    term: str
    unit_id: str
    document_id: str
    position: int
    left: tuple[str, ...]
    right: tuple[str, ...]


def kwic(units: Iterable, query: KWICQuery, scope: AnalysisScope | None = None, resolver=None) -> list[KWICRow]:
    if query.context_tokens < 0:
        raise ValueError("context_tokens must be non-negative")
    rows: list[KWICRow] = []
    for unit in select_units(units, scope or AnalysisScope(), resolver):
        values = [str(getattr(token, query.field)) for token in unit.tokens]
        for index, value in enumerate(values):
            if value != query.term:
                continue
            start = max(0, index - query.context_tokens)
            end = min(len(values), index + query.context_tokens + 1)
            rows.append(KWICRow(value, unit.unit_id, unit.document_id, index, tuple(values[start:index]), tuple(values[index + 1:end])))
            if query.limit is not None and len(rows) >= query.limit:
                return rows
    return rows
