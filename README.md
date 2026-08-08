# QWIK

QWIK is a local desktop application for searching and analyzing text in PDF and TXT sources. It provides a visual keyword-in-context (KWIC) workflow with PDF page previews and highlights, document metadata, tokenization options, frequency and co-occurrence views, BibTeX matching, coding tools, and locally saved project databases.

QWIK supports macOS and Windows. It uses Python’s Tkinter desktop UI and PyMuPDF for PDF access. It is a desktop GUI, not a hosted service.

## Default installation and features

The normal installation includes the core QWIK GUI and these runtime dependencies: PyMuPDF, NetworkX, fugashi/ipadic, and SudachiPy with its core dictionary.

The default GUI provides:

- PDF and TXT source loading, folder loading, indexing, and PDF page previews.
- KWIC search with Literal, Regex, Normalized, and Lemma modes.
- Character, token, or sentence context, with page as the default analysis unit.
- A default fugashi tokenizer; esupar is an optional tokenizer path.
- Metadata editing, BibTeX loading/matching, codebooks, variants, join words, and exclude-word lists.
- Term-frequency, collocate, subcorpus-keyword, co-occurrence, and analysis-dashboard views.
- CSV and GraphML exports, plus local project save/reopen.

Semantic embeddings and semantic search are experimental. They are not installed by default; install the optional `semantic` extra only to evaluate them:

```bash
python -m pip install -e ".[semantic]"
```

Ollama translation is also experimental. It requires a local Ollama installation, the `qwen2.5:14b` model (or the model configured by the application), and a locally reachable Ollama server at `http://127.0.0.1:11434`. Selected text is sent only to that local endpoint. QWIK does not provide or install Ollama models.

## Requirements

- macOS or Windows.
- Python 3.10 or newer.
- Tkinter. Official Python installers for macOS and Windows normally include it. If `import tkinter` fails, install or repair Python with Tcl/Tk support before installing QWIK.

Linux is not a supported desktop target in this release. The automated checks run on Ubuntu and may not reproduce every macOS or Windows GUI behavior.

## Install

From the repository directory, create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS:

```bash
source .venv/bin/activate
python -m pip install -e .
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e .
```

If PowerShell blocks activation, use the Python executable in `.venv` directly or adjust the execution policy for your user account according to your organization’s policy.

## Run

After installation, launch QWIK through the package command:

```bash
qwik
```

On Windows PowerShell, the same command is:

```powershell
qwik
```

Use **New Project** or **Open Project**, add PDF/TXT sources, select **Index Sources**, and then use the Analysis tab. The command starts the Tkinter GUI; it does not start a web server.

## Local user data

Source PDFs and TXT corpora, project databases, BibTeX files, reports, CSV/GraphML exports, annotated PDFs, caches, downloaded model files, and other generated outputs are local user data. They may contain private or copyrighted research material and are intentionally excluded from the public repository by `.gitignore`. Keep backups of anything you need; ignored files are not versioned or published by this project.

## Contributing and security

Please read [the contribution guide](.github/CONTRIBUTING.md) before opening a pull request. Report suspected vulnerabilities using [the security policy](.github/SECURITY.md), not a public issue.

## License

QWIK is released under the [MIT License](LICENSE).
