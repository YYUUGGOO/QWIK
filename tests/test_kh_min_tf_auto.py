"""The settings window's automatic minimum TF: typed values win, stale results are dropped, and OK waits
for the automatic value while it is being calculated. The background job is replaced by a recorder so
the order of events is deterministic."""

from __future__ import annotations

import pytest

import kwic_pdf_gui as g
from tkinter import messagebox as tk_messagebox


@pytest.fixture()
def dialog(monkeypatch):
    tk = pytest.importorskip("tkinter")
    shown = []
    monkeypatch.setattr(tk_messagebox, "showerror", lambda *a, **k: shown.append(a))
    monkeypatch.setattr(tk_messagebox, "showwarning", lambda *a, **k: shown.append(a))
    jobs = []
    monkeypatch.setattr(g.KHNetworkSettingsWindow, "_start_background",
                        lambda self, job, done: jobs.append((job, done)))
    try:
        app = g.KWICApp()
    except tk.TclError:  # pragma: no cover - no display
        pytest.skip("Tk cannot start here")
    app.withdraw()
    started = []
    monkeypatch.setattr(app, "start_kh_network", lambda settings: started.append(settings))
    app.pages = ["an indexed source"]  # OK in QWIK mode needs sources; the job itself is replaced below
    win = g.KHNetworkSettingsWindow(app)
    win.after = lambda *_a, **_k: "0"  # no poll loop: the tests call _poll_check themselves
    yield app, win, jobs, started, shown
    win.destroy()
    app.destroy()


def _deliver(win, jobs, index, value):
    """Finish job ``index`` with ``value`` as the background thread would, then handle the queue."""
    _job, done = jobs[index]
    done(("ok", value))
    win._poll_check()


def test_an_automatic_result_fills_min_tf_when_nothing_was_typed(dialog):
    _app, win, jobs, _started, _shown = dialog
    _deliver(win, jobs, -1, 9)
    assert win.entries["min_tf"].get() == "9"


def test_a_typed_min_tf_survives_a_late_automatic_result(dialog):
    _app, win, jobs, _started, _shown = dialog
    win.entries["min_tf"].set("5")  # the user types while the job runs
    _deliver(win, jobs, -1, 9)
    assert win.entries["min_tf"].get() == "5"


def test_a_result_for_an_old_request_is_dropped(dialog):
    _app, win, jobs, _started, _shown = dialog
    win.refresh_default_tf()  # a newer request supersedes the first one
    _deliver(win, jobs, 0, 9)
    assert win.entries["min_tf"].get() != "9"
    _deliver(win, jobs, 1, 4)
    assert win.entries["min_tf"].get() == "4"


def test_a_result_for_changed_settings_is_dropped_and_asked_again(dialog):
    _app, win, jobs, _started, _shown = dialog
    other_unit = next(u for u in g.KH_NETWORK_UNIT_TYPES if u != win.unit_var.get())
    win.unit_var.set(other_unit)  # changed without a new request
    count = len(jobs)
    _deliver(win, jobs, 0, 9)
    assert win.entries["min_tf"].get() != "9"
    assert len(jobs) == count + 1  # a fresh request for the new unit
    _deliver(win, jobs, -1, 3)
    assert win.entries["min_tf"].get() == "3"


def test_ok_during_the_calculation_waits_and_uses_the_automatic_value(dialog):
    _app, win, jobs, started, shown = dialog
    win.ok()
    assert started == []  # not started with the start value
    assert win.ok_button.instate(["disabled"])
    assert win.calc_var.get()
    _deliver(win, jobs, -1, 7)
    assert shown == []
    assert len(started) == 1
    assert started[0]["min_tf"] == 7


def test_ok_uses_a_typed_min_tf_without_waiting(dialog):
    _app, win, _jobs, started, shown = dialog
    win.entries["min_tf"].set("6")
    win.ok()
    assert shown == []
    assert started and started[0]["min_tf"] == 6
