"""The split layout: the engine imports without Tk, imports form no cycles, shared tokenizer state has one
owner, and the background job functions can be started in a spawned worker process."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import qwik

SRC = Path(qwik.__file__).resolve().parents[1]
ENGINE = sorted(
    f"qwik.engine.{path.stem}"
    for path in (SRC / "qwik" / "engine").glob("*.py")
    if path.name != "__init__.py"
)
UI = sorted(
    f"qwik.ui.{path.stem}"
    for path in (SRC / "qwik" / "ui").glob("*.py")
    if path.name != "__init__.py"
)


def _qwik_imports(module_name):
    path = SRC.joinpath(*module_name.split(".")).with_suffix(".py")
    if not path.exists():
        path = SRC.joinpath(*module_name.split("."), "__init__.py")
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == "kwic_pdf_gui" or node.module.startswith("qwik"):
                found.add(node.module)
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.startswith("qwik")}
    return found


def test_engine_modules_import_without_tkinter(tmp_path):
    names = ENGINE + ["qwik.engine"]
    code = (
        "import importlib, sys\n"
        f"for name in {names!r}:\n"
        "    importlib.import_module(name)\n"
        "assert 'tkinter' not in sys.modules, 'engine pulled in tkinter'\n"
        "assert 'kwic_pdf_gui' not in sys.modules\n"
    )
    # An unrelated working directory and only src on the path, as a packaged install would be.
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_imports_go_one_way_and_have_no_cycles():
    graph = {}
    for name in ENGINE + UI + ["kwic_pdf_gui"]:
        graph[name] = {m for m in _qwik_imports(name) if m in set(ENGINE + UI + ["kwic_pdf_gui"])}
    for name in ENGINE:
        assert not {m for m in graph[name] if not m.startswith("qwik.engine.")}, name
    for name in graph:
        assert "kwic_pdf_gui" not in graph[name] or name == "kwic_pdf_gui", name

    state = {}

    def visit(name, stack):
        if state.get(name) == "done":
            return
        assert name not in stack, f"import cycle: {' -> '.join(stack + [name])}"
        state[name] = "open"
        for dep in graph.get(name, ()):
            visit(dep, stack + [name])
        state[name] = "done"

    for name in graph:
        visit(name, [])


def test_no_star_imports():
    for name in ENGINE + UI:
        path = SRC.joinpath(*name.split(".")).with_suffix(".py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom):
                assert not any(a.name == "*" for a in node.names), name


def test_tokenizer_state_has_one_owner(monkeypatch):
    import kwic_pdf_gui
    from qwik.engine import tokens

    assert kwic_pdf_gui.TOKENIZER_ENGINE == tokens.TOKENIZER_ENGINE
    monkeypatch.setattr(tokens, "TOKENIZER_ENGINE", "stanford")
    assert kwic_pdf_gui.TOKENIZER_ENGINE == "stanford"
    assert kwic_pdf_gui._FUGASHI_THREAD is tokens._FUGASHI_THREAD
    assert kwic_pdf_gui.STANFORD_TAGGER_LOCK is tokens.STANFORD_TAGGER_LOCK
    assert kwic_pdf_gui.STANFORD_TAGGERS is tokens.STANFORD_TAGGERS


def test_packages_ship_their_modules():
    for package in ("qwik/engine", "qwik/ui"):
        assert (SRC / package / "__init__.py").exists(), package


def test_job_functions_run_in_a_spawned_worker(tmp_path):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from qwik.engine.sources import extract_text_corpus_pages_job

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("<H1>一</H1>\n<H2>題</H2>\n本文です。\n", encoding="utf8")
    expected = extract_text_corpus_pages_job(str(corpus), None)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        future = pool.submit(extract_text_corpus_pages_job, str(corpus), None)
        assert future.result(timeout=120) == expected
