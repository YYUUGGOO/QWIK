from math import sqrt
from pathlib import Path

from qwik import All, AnalysisScope, Any, MetadataResolver, Predicate, TextUnit, Token, filter_from_json
from qwik.association import WordAssociationQuery, word_association
from qwik.filters import filter_to_json
from qwik.models import HeadingPath, SourceLocation


def unit(unit_id, text, tokens, *, title="Synthetic", page=1, kind="Page"):
    return TextUnit(
        unit_id=unit_id, document_id="doc-1", unit_type=kind, unit_index=int(unit_id[-1]),
        text=text, source_path=Path("synthetic.pdf"), source_name="synthetic.pdf", source_type="pdf",
        document_title=title, document_author="Test Author", document_date="2024",
        location=SourceLocation(page=page, char_end=len(text)), heading_path=HeadingPath(("2024", title)), tokens=tuple(tokens),
    )


def tok(position, normalized, pos="Noun"):
    return Token(position, normalized, normalized, normalized, "名詞", pos)


def test_models_are_frozen_and_filter_round_trip_resolves_builtins_and_variables():
    first = unit("u-1", "Alpha Okinawa", [tok(0, "alpha"), tok(1, "okinawa")])
    second = unit("u-2", "Beta Okinawa", [tok(0, "beta"), tok(1, "okinawa")], title="Other")
    expression = All((Predicate("document_title", "equals", "Synthetic"), Predicate("region", "equals", "south")))
    restored = filter_from_json(filter_to_json(expression))
    resolver = MetadataResolver({"region": {"doc-1": "south"}})
    assert restored.matches(first, resolver)
    assert not restored.matches(second, resolver)
    try:
        first.text = "changed"
    except AttributeError:
        pass
    else:
        raise AssertionError("canonical models must be immutable")


def test_boolean_filters_support_regex_and_heading_metadata():
    first = unit("u-1", "Alpha", [tok(0, "alpha")])
    resolver = MetadataResolver()
    expression = Any((Predicate("h1", "regex", r"20\d\d"), Predicate("text", "contains", "missing")))
    assert expression.matches(first, resolver)


def test_word_association_returns_manually_checkable_metrics():
    units = [
        unit("u-1", "condition c", [tok(0, "condition"), tok(1, "c")]),
        unit("u-2", "condition c", [tok(0, "condition"), tok(1, "c")]),
        unit("u-3", "other c", [tok(0, "other"), tok(1, "c")]),
    ]
    rows = word_association(units, WordAssociationQuery("condition"), AnalysisScope())
    result = next(row for row in rows if row.candidate == "c")
    assert result.conditional_frequency == 2
    assert result.total_frequency == 3
    assert result.conditional_probability == 1.0
    assert result.baseline_probability == 1.0
    assert result.differential == 0.0
    assert result.jaccard == 2 / 3
    assert result.ochiai == 2 / sqrt(6)
