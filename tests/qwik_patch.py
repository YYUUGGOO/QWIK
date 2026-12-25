"""Patch a module-level name where the code reads it.

The Tk app and the engine were split into several modules. A name that the old single module read as a
global is now bound in each module that uses it, so the patch goes to every loaded QWIK module that binds it
(the entry point included). Tokenizer state is bound only in qwik.engine.tokens, which is the one owner.
"""

import sys


def patch_global(monkeypatch, name, value, raising=True):
    hits = 0
    for module_name, module in list(sys.modules.items()):
        if module is None or not (module_name == "kwic_pdf_gui" or module_name.startswith("qwik.")):
            continue
        if name in vars(module):
            monkeypatch.setattr(module, name, value)
            hits += 1
    assert hits or not raising, f"no QWIK module binds {name!r}"
    return hits
