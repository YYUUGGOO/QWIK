"""Helpers shared by the Tk windows: tokenizer check, KH window teardown, app constants."""

import gc
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from qwik.engine.tokens import morphological_engine_name, tokenizer_unavailable_message


def require_tokenizer(parent=None):
    engine = morphological_engine_name()
    if engine is None:
        message = tokenizer_unavailable_message()
        if parent is not None:
            messagebox.showerror("Tokenizer unavailable", message, parent=parent)
        raise RuntimeError(message)
    return engine


APP_VERSION = "0.1.0"
# Main-window pages in sidebar order: (key, label).
MAIN_PAGES = (
    ("sources", "Sources"),
    ("words", "Words"),
    ("concordance", "Concordance"),
    ("codes", "Codes"),
    ("analysis", "Analysis"),
)


def _discard_kh_window(window, after_attr):
    """Destroy a KH window on the main thread and collect its cycles there.

    The windows hold Tk variables in reference cycles. If the cycle is freed by a garbage collection that
    runs in a worker thread, Tk refuses the call ("main thread is not in main loop"). So the pending
    poll is cancelled, the window destroyed, and the collection runs on the main thread after this event."""
    pending = getattr(window, after_attr, None)
    if pending:
        try:
            window.after_cancel(pending)
        except tk.TclError:
            pass
    master = window.master
    window.destroy()
    if master is not None:
        master.after_idle(gc.collect)
    else:  # pragma: no cover - a window always has a master here
        gc.collect()
