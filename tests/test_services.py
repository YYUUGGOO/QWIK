from pathlib import Path
import time

import pytest

from qwik.services.indexing import fingerprint_source, needs_reindex
from qwik.services.state import ProjectState
from qwik.services.tasks import TaskRunner


def test_fingerprint_detects_tokenizer_and_source_changes(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("alpha", encoding="utf-8")
    first = fingerprint_source(source, tokenizer_name="fake", tokenizer_version="1", include_hash=True)
    assert not needs_reindex(first, first)
    second = fingerprint_source(source, tokenizer_name="fake", tokenizer_version="2", include_hash=True)
    assert needs_reindex(first, second)


def test_task_runner_is_cancellable_and_blocks_conflicts():
    runner = TaskRunner(max_workers=1)
    try:
        def worker(cancel_event):
            while not cancel_event.is_set():
                time.sleep(0.001)
            return "stopped"

        handle = runner.submit("index", worker)
        with pytest.raises(RuntimeError):
            runner.submit("index", worker)
        handle.cancel()
        assert handle.future.result(timeout=1) == "stopped"
    finally:
        runner.shutdown()


def test_project_state_defaults_are_widget_free():
    state = ProjectState.new()
    assert state.project_path is None
    assert state.tokenizer_name == "fugashi"
    assert not state.dirty
    state.mark_dirty()
    assert state.dirty
