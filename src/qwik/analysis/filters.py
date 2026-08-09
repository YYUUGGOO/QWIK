"""Immutable, versioned filter expressions used by analysis services."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping, Protocol


FILTER_VERSION = 1


class ValueResolver(Protocol):
    def resolve(self, unit: Any, field: str) -> Any: ...


class FilterExpression(Protocol):
    def matches(self, unit: Any, resolver: ValueResolver) -> bool: ...
    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class All:
    expressions: tuple[FilterExpression, ...] = ()

    def matches(self, unit: Any, resolver: ValueResolver) -> bool:
        return all(item.matches(unit, resolver) for item in self.expressions)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "all", "expressions": [item.to_dict() for item in self.expressions]}


@dataclass(frozen=True, slots=True)
class Any:
    expressions: tuple[FilterExpression, ...] = ()

    def matches(self, unit: Any, resolver: ValueResolver) -> bool:
        return any(item.matches(unit, resolver) for item in self.expressions)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "any", "expressions": [item.to_dict() for item in self.expressions]}


@dataclass(frozen=True, slots=True)
class Not:
    expression: FilterExpression

    def matches(self, unit: Any, resolver: ValueResolver) -> bool:
        return not self.expression.matches(unit, resolver)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "not", "expression": self.expression.to_dict()}


@dataclass(frozen=True, slots=True)
class Predicate:
    field: str
    operator: str
    value: Any = None

    def matches(self, unit: Any, resolver: ValueResolver) -> bool:
        actual = resolver.resolve(unit, self.field)
        operator = self.operator.strip().replace(" ", "_").lower()
        if operator in {"equals", "eq", "is"}: return actual == self.value
        if operator in {"not_equals", "neq", "is_not"}: return actual != self.value
        if operator == "contains": return str(self.value) in str(actual or "")
        if operator == "regex": return re.search(str(self.value), str(actual or "")) is not None
        if operator in {"in", "in_list"}: return actual in self.value
        if operator in {"greater", "greater_than", "gt"}: return actual is not None and actual > self.value
        if operator in {"less", "less_than", "lt"}: return actual is not None and actual < self.value
        if operator in {"greater_or_equal", "gte"}: return actual is not None and actual >= self.value
        if operator in {"less_or_equal", "lte"}: return actual is not None and actual <= self.value
        if operator == "is_empty": return actual is None or actual == "" or actual == []
        if operator == "is_not_empty": return not (actual is None or actual == "" or actual == [])
        raise ValueError(f"unsupported filter operator: {self.operator}")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "predicate", "field": self.field, "operator": self.operator, "value": self.value}


def filter_to_dict(expression: FilterExpression) -> dict[str, Any]:
    return {"version": FILTER_VERSION, "expression": expression.to_dict()}


def filter_to_json(expression: FilterExpression) -> str:
    return json.dumps(filter_to_dict(expression), ensure_ascii=False, sort_keys=True)


def filter_from_dict(data: Mapping[str, Any]) -> FilterExpression:
    if data.get("version") != FILTER_VERSION:
        raise ValueError("unsupported filter version")

    def build(item: Mapping[str, Any]) -> FilterExpression:
        kind = item.get("type")
        if kind == "predicate": return Predicate(str(item["field"]), str(item["operator"]), item.get("value"))
        if kind == "all": return All(tuple(build(child) for child in item.get("expressions", ())))
        if kind == "any": return Any(tuple(build(child) for child in item.get("expressions", ())))
        if kind == "not": return Not(build(item["expression"]))
        raise ValueError(f"unsupported filter expression: {kind}")

    return build(data["expression"])


def filter_from_json(payload: str | Mapping[str, Any]) -> FilterExpression:
    return filter_from_dict(json.loads(payload) if isinstance(payload, str) else payload)
