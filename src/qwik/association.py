"""Pure Word Association analysis over canonical text units."""

from dataclasses import dataclass
from math import sqrt
from typing import Iterable

from .metadata import MetadataResolver
from .models import TextUnit
from .scope import AnalysisScope, select_units


@dataclass(frozen=True, slots=True)
class WordAssociationQuery:
    condition: str
    target: str = "normalized"
    candidate_pos: frozenset[str] = frozenset()
    min_condition_frequency: int = 1
    min_total_frequency: int = 1


@dataclass(frozen=True, slots=True)
class AssociationResult:
    candidate: str
    conditional_frequency: int
    total_frequency: int
    conditional_probability: float
    baseline_probability: float
    differential: float
    lift: float
    jaccard: float
    ochiai: float
    evidence_unit_ids: tuple[str, ...] = ()


def word_association(units: Iterable[TextUnit], query: WordAssociationQuery, scope: AnalysisScope | None = None, resolver: MetadataResolver | None = None) -> list[AssociationResult]:
    selected = select_units(units, scope or AnalysisScope(), resolver)
    condition = [unit for unit in selected if any(getattr(token, query.target) == query.condition for token in unit.tokens)]
    candidates = {token.normalized for unit in selected for token in unit.tokens if not query.candidate_pos or token.pos in query.candidate_pos}
    total_units = len(selected)
    condition_count = len(condition)
    results = []
    for candidate in candidates:
        condition_units = sum(any(token.normalized == candidate for token in unit.tokens) for unit in condition)
        total_units_with_candidate = sum(any(token.normalized == candidate for token in unit.tokens) for unit in selected)
        total_frequency = sum(sum(token.normalized == candidate for token in unit.tokens) for unit in selected)
        if condition_units < query.min_condition_frequency or total_frequency < query.min_total_frequency:
            continue
        conditional_probability = condition_units / condition_count if condition_count else 0.0
        baseline_probability = total_units_with_candidate / total_units if total_units else 0.0
        differential = conditional_probability - baseline_probability
        lift = conditional_probability / baseline_probability if baseline_probability else 0.0
        union = condition_count + total_units_with_candidate - condition_units
        jaccard = condition_units / union if union else 0.0
        denominator = sqrt(condition_count * total_units_with_candidate)
        ochiai = condition_units / denominator if denominator else 0.0
        evidence = tuple(unit.unit_id for unit in condition if any(token.normalized == candidate for token in unit.tokens))
        results.append(AssociationResult(candidate, condition_units, total_frequency, conditional_probability,
                                         baseline_probability, differential, lift, jaccard, ochiai, evidence))
    return sorted(results, key=lambda row: (-row.differential, -row.conditional_frequency, row.candidate))
