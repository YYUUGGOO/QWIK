"""Immutable analysis selection shared by analysis services."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Iterable

from .filters import All, FilterExpression, filter_from_dict, filter_to_dict


@dataclass(frozen=True, slots=True)
class AnalysisScope:
    unit_type: str | None = None
    document_ids: frozenset[str] = field(default_factory=frozenset)
    filters: FilterExpression = field(default_factory=All)

    def __post_init__(self) -> None:
        object.__setattr__(self, "document_ids", frozenset(self.document_ids))

    def includes(self, unit: Any, resolver: Any) -> bool:
        return ((self.unit_type is None or getattr(unit, "unit_type", None) == self.unit_type)
                and (not self.document_ids or getattr(unit, "document_id", None) in self.document_ids)
                and self.filters.matches(unit, resolver))

    def to_dict(self) -> dict[str, Any]:
        return {"unit_type": self.unit_type, "document_ids": sorted(self.document_ids), "filters": filter_to_dict(self.filters)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisScope":
        return cls(data.get("unit_type"), frozenset(data.get("document_ids", ())), filter_from_dict(data["filters"]))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "AnalysisScope":
        return cls.from_dict(json.loads(payload))


def select_units(units: Iterable[Any], scope: AnalysisScope, resolver: Any = None) -> list[Any]:
    if resolver is None:
        from qwik.services.variables import VariableManager
        resolver = VariableManager.with_builtins()
    return [unit for unit in units if scope.includes(unit, resolver)]
