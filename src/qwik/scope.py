"""Backward-compatible import surface for the canonical analysis scope."""

from collections.abc import Iterable
from typing import Any

from .analysis.scope import AnalysisScope
from .metadata import MetadataResolver


def select_units(
    units: Iterable[Any],
    scope: AnalysisScope,
    resolver: Any | None = None,
) -> list[Any]:
    return [unit for unit in units if scope.includes(unit, resolver or MetadataResolver())]


__all__ = ["AnalysisScope", "select_units"]
