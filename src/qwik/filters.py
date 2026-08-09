"""Backward-compatible import surface for the canonical filter engine.

New code should import from :mod:`qwik.analysis.filters`; this module remains
so existing callers do not create a second expression implementation.
"""

from .analysis.filters import (
    All,
    Any,
    FILTER_VERSION,
    FilterExpression,
    Not,
    Predicate,
    filter_from_dict,
    filter_from_json,
    filter_to_dict,
    filter_to_json,
)

__all__ = [
    "All", "Any", "FILTER_VERSION", "FilterExpression", "Not", "Predicate",
    "filter_from_dict", "filter_from_json", "filter_to_dict", "filter_to_json",
]
