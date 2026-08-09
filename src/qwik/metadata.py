"""Resolution of imported variables and built-in document/unit metadata."""

from collections.abc import Mapping
from typing import Any


BUILTIN_FIELDS = {
    "unit_id": "unit_id", "unit_type": "unit_type", "unit_index": "unit_index",
    "document_id": "document_id", "source_path": "source_path", "source_name": "source_name",
    "source_type": "source_type", "page": "location.page", "char_start": "location.char_start",
    "char_end": "location.char_end", "text": "text", "heading_path": "heading_path",
    "document_title": "document_title", "document_author": "document_author", "document_date": "document_date",
    "h1": "heading_path.0", "h2": "heading_path.1", "h3": "heading_path.2", "h4": "heading_path.3", "h5": "heading_path.4",
}


class MetadataResolver:
    """Resolve a field consistently for predicates and future analysis services."""

    def __init__(self, variables: Mapping[str, Mapping[str, Any]] | None = None, document_metadata: Mapping[str, Mapping[str, Any]] | None = None):
        self._variables = variables or {}
        self._document_metadata = document_metadata or {}

    def resolve(self, unit: Any, field: str) -> Any:
        if field in self._variables:
            values = self._variables[field]
            return values.get(unit.unit_id, values.get(unit.document_id))
        path = BUILTIN_FIELDS.get(field, field)
        if path in self._document_metadata.get(unit.document_id, {}):
            return self._document_metadata[unit.document_id][path]
        value: Any = unit
        for part in path.split("."):
            if part.isdigit():
                try: value = value.levels[int(part)]
                except (AttributeError, IndexError): return ""
            else:
                value = getattr(value, part, "")
        return str(value) if field == "heading_path" and value else value
