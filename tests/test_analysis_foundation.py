from pathlib import Path

from qwik.analysis.filters import All, Any, Not, Predicate, filter_from_json, filter_to_json
from qwik.analysis.scope import AnalysisScope, select_units
from qwik.models import HeadingPath, SourceLocation, TextUnit
from qwik.services.variables import VariableManager, VariableSchema, import_csv, stable_key


def make_unit(unit_id="u-1", document_id="doc-1", unit_type="Page"):
    return TextUnit(unit_id, document_id, unit_type, 1, "Alpha text", Path("a.pdf"), "a.pdf", "pdf",
                    document_title="A title", location=SourceLocation(page=2), heading_path=HeadingPath(("H1", "H2")))


def test_filter_tree_is_immutable_and_versioned():
    expression = All((Predicate("document_title", "equals", "A title"),
                      Any((Predicate("tag", "equals", "yes"), Not(Predicate("unit_type", "equals", "Token"))))))
    restored = filter_from_json(filter_to_json(expression))
    manager = VariableManager.with_builtins((VariableSchema("tag", "Tag"),))
    manager = manager.import_rows([{"unit_id": "u-1", "document_id": "doc-1", "tag": "yes"}])
    assert restored.matches(make_unit(), manager)
    assert filter_to_json(restored).startswith('{"expression":')
    try:
        expression.expressions = ()
    except AttributeError:
        pass
    else:
        raise AssertionError("filter nodes must be immutable")


def test_scope_selects_by_document_unit_type_and_filter():
    units = [make_unit("u-1", "doc-1", "Page"), make_unit("u-2", "doc-2", "Page"), make_unit("u-3", "doc-1", "Token")]
    scope = AnalysisScope("Page", frozenset({"doc-1"}), Predicate("page", "equals", 2))
    assert [unit.unit_id for unit in select_units(units, scope, VariableManager.with_builtins())] == ["u-1"]


def test_variable_import_uses_stable_keys_and_builtin_fields():
    manager = VariableManager.with_builtins()
    manager = import_csv(manager, "unit_id,document_id,region\nu-1,doc-1,south\n")
    unit = make_unit()
    assert stable_key("doc-1", "u-1") in manager.values["region"]
    assert manager.resolve(unit, "region") == "south"
    assert manager.resolve(unit, "document_title") == "A title"
    assert manager.resolve(unit, "page") == 2
    assert manager.to_dict()["version"] == 1
