"""Vocabulary summaries built from the shared frequency engine."""

from dataclasses import dataclass
from typing import Iterable

from .frequency import FrequencyQuery, FrequencyRow, frequency
from .scope import AnalysisScope


@dataclass(frozen=True, slots=True)
class VocabularyRow(FrequencyRow):
    relative_frequency: float


def vocabulary(units: Iterable, query: FrequencyQuery = FrequencyQuery(), scope: AnalysisScope | None = None, resolver=None) -> list[VocabularyRow]:
    rows = frequency(units, query, scope, resolver)
    total = sum(row.frequency for row in rows)
    return [VocabularyRow(row.term, row.frequency, row.document_frequency, row.frequency / total if total else 0.0) for row in rows]
