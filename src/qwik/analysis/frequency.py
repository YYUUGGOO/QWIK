"""Scope-aware token frequency analyses."""

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .scope import AnalysisScope, select_units


@dataclass(frozen=True, slots=True)
class FrequencyQuery:
    field: str = "normalized"
    minimum_frequency: int = 1
    limit: int | None = None


@dataclass(frozen=True, slots=True)
class FrequencyRow:
    term: str
    frequency: int
    document_frequency: int


def frequency(units: Iterable, query: FrequencyQuery = FrequencyQuery(), scope: AnalysisScope | None = None, resolver=None) -> list[FrequencyRow]:
    selected = select_units(units, scope or AnalysisScope(), resolver)
    counts: Counter[str] = Counter()
    documents: dict[str, set[str]] = {}
    for unit in selected:
        seen: set[str] = set()
        for token in unit.tokens:
            term = str(getattr(token, query.field))
            counts[term] += 1
            seen.add(term)
        for term in seen:
            documents.setdefault(term, set()).add(unit.document_id)
    rows = [FrequencyRow(term, count, len(documents[term])) for term, count in counts.items() if count >= query.minimum_frequency]
    rows.sort(key=lambda row: (-row.frequency, row.term))
    return rows[:query.limit] if query.limit is not None else rows
