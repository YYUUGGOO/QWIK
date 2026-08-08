# Contributing to QWIK

Contributions are welcome through focused pull requests.

## Before opening a pull request

- Keep changes scoped and explain the user-visible behavior or documentation change.
- Do not commit PDFs, corpora, project databases, BibTeX files, reports, model files, secrets, or generated outputs. Test fixtures may be committed under `tests/fixtures/` when they are small, redistributable, and necessary.
- Install the package in a virtual environment and run `python -m pytest` when the environment has the required dependencies and Tkinter support. If the GUI or dependencies cannot run locally, say so in the pull request instead of presenting the check as passed.

The CI workflow runs the automated test suite on supported Python versions. Keep public documentation and the `qwik` package command in sync with `pyproject.toml`.

## Pull requests

Describe what changed, how it was checked, and any known limitations. Avoid unrelated formatting or source-data changes. Reviewers may ask for additional tests, fixture provenance, or documentation updates.
