"""Typed variable schemas, deterministic import keys, and value resolution."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping


BUILTIN_FIELDS: tuple[str, ...] = (
    "unit_id", "document_id", "unit_type", "unit_index", "text", "source_path", "source_name",
    "source_type", "document_title", "document_author", "document_date", "page", "char_start",
    "char_end", "heading_path", "h1", "h2", "h3", "h4", "h5",
)


def stable_key(document_id: str, unit_id: str) -> str:
    return f"{document_id}::{unit_id}"


@dataclass(frozen=True, slots=True)
class VariableSchema:
    key: str
    label: str
    value_type: str = "text"
    built_in: bool = False

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_.-]*", self.key):
            raise ValueError(f"invalid variable key: {self.key!r}")


def builtin_schemas() -> tuple[VariableSchema, ...]:
    return tuple(VariableSchema(name, name.replace("_", " ").title(), built_in=True) for name in BUILTIN_FIELDS)


@dataclass(frozen=True, slots=True)
class VariableManager:
    schemas: tuple[VariableSchema, ...] = ()
    values: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        schema_keys = {schema.key for schema in self.schemas}
        if len(schema_keys) != len(self.schemas):
            raise ValueError("variable schema keys must be unique")
        normalized = {key: MappingProxyType(dict(value_map)) for key, value_map in self.values.items()}
        object.__setattr__(self, "schemas", tuple(self.schemas))
        object.__setattr__(self, "values", MappingProxyType(normalized))

    @classmethod
    def with_builtins(cls, schemas: Iterable[VariableSchema] = ()) -> "VariableManager":
        return cls(builtin_schemas() + tuple(schemas))

    def add_schema(self, schema: VariableSchema) -> "VariableManager":
        if any(item.key == schema.key for item in self.schemas):
            raise ValueError(f"variable already exists: {schema.key}")
        return VariableManager(self.schemas + (schema,), self.values)

    def import_rows(self, rows: Iterable[Mapping[str, Any]], *, key_field: str = "unit_id") -> "VariableManager":
        rows = tuple(rows)
        if not rows: return self
        existing = {schema.key for schema in self.schemas}
        additions = []
        for source in rows[0]:
            key = normalize_key(source)
            if source != key_field and key not in existing:
                additions.append((source, key))
        manager = self
        for source, key in additions:
            manager = manager.add_schema(VariableSchema(key, str(source)))
        value_maps = {key: dict(manager.values.get(key, {})) for _, key in additions}
        for row in rows:
            unit_id = str(row.get(key_field, ""))
            if not unit_id: continue
            document_id = str(row.get("document_id", ""))
            match_key = stable_key(document_id, unit_id) if document_id else unit_id
            for source, key in additions:
                value_maps[key][match_key] = row.get(source)
        merged = dict(manager.values)
        merged.update(value_maps)
        return VariableManager(manager.schemas, merged)

    def resolve(self, unit: Any, field: str) -> Any:
        if field in self.values:
            keys = (stable_key(str(unit.document_id), str(unit.unit_id)), str(unit.unit_id), str(unit.document_id))
            mapping = self.values[field]
            return next((mapping[key] for key in keys if key in mapping), None)
        return builtin_value(unit, field)

    def to_dict(self) -> dict[str, Any]:
        return {"version": 1, "schemas": [schema.__dict__ if hasattr(schema, "__dict__") else {"key": schema.key, "label": schema.label, "value_type": schema.value_type, "built_in": schema.built_in} for schema in self.schemas], "values": {key: dict(values) for key, values in self.values.items()}}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VariableManager":
        if data.get("version") != 1:
            raise ValueError("unsupported variable version")
        schemas = tuple(VariableSchema(str(item["key"]), str(item["label"]), str(item.get("value_type", "text")), bool(item.get("built_in", False))) for item in data.get("schemas", ()))
        return cls(schemas, data.get("values", {}))

    @classmethod
    def from_json(cls, payload: str) -> "VariableManager":
        return cls.from_dict(json.loads(payload))


def normalize_key(label: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_") or "variable"
    return key if key[0].isalpha() else f"v_{key}"


def builtin_value(unit: Any, field: str) -> Any:
    if field == "page": return getattr(getattr(unit, "location", None), "page", None)
    if field == "char_start": return getattr(getattr(unit, "location", None), "char_start", None)
    if field == "char_end": return getattr(getattr(unit, "location", None), "char_end", None)
    if field == "heading_path": return str(getattr(unit, "heading_path", ""))
    if re.fullmatch(r"h[1-5]", field):
        levels = getattr(getattr(unit, "heading_path", None), "levels", ())
        return levels[int(field[1:]) - 1] if len(levels) >= int(field[1:]) else ""
    return getattr(unit, field, None)


def import_csv(manager: VariableManager, payload: str, *, key_field: str = "unit_id") -> VariableManager:
    return manager.import_rows(csv.DictReader(io.StringIO(payload)), key_field=key_field)
