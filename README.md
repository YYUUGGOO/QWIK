# QWIK

QWIK is a local desktop application for searching and analyzing text in PDF and TXT sources. It provides a visual keyword-in-context (KWIC) workflow with PDF page previews and highlights, document metadata, tokenization options, frequency and co-occurrence views, BibTeX matching, coding tools, and locally saved project databases.

The project is mainly aimed at Japanese and European-language texts. Japanese
analysis uses fugashi/IPADIC; the multilingual POS path uses the Stanford POS
Tagger for English, Arabic, Chinese, French, German, and Spanish.

QWIK supports macOS and Windows. It uses Python’s Tkinter desktop UI and PyMuPDF for PDF access. It is a desktop GUI, not a hosted service.

## Default installation and features

The normal installation includes the core QWIK GUI and these runtime dependencies: PyMuPDF and fugashi/ipadic. The Stanford POS Tagger is a separate Java runtime bundle downloaded from its **Stanford POS Models** window.

The default GUI provides:

- PDF and TXT source loading, folder loading, indexing, and PDF page previews.
- KWIC search with Literal, Regex, Normalized, and Lemma modes.
- Character, token, or sentence context, with page as the default analysis unit.
- A fugashi/IPADIC tokenizer for Japanese morphological analysis.
- Stanford POS Tagger integration for English, Arabic, Chinese, French, German, and Spanish.
- Metadata editing, BibTeX loading/matching, codebooks, variants, join words, and exclude-word lists.
- Term-frequency, collocate, subcorpus-keyword, co-occurrence, and analysis-dashboard views.
- CSV and GraphML exports, plus local project save/reopen.

Semantic embeddings and semantic search are experimental. They are not installed by default; install the optional `semantic` extra only to evaluate them:

```bash
uv sync --extra semantic
```

The Stanford POS Tagger requires Java 8 or newer. Use the **Stanford POS
Models** button inside QWIK to download its approximately 75 MB model bundle.
The application keeps a local Java tagger server alive and reuses it across
text units, so the model is loaded only once. Japanese projects should
continue using fugashi/IPADIC. Stanford’s current bundle provides trained
models for English, Arabic, Chinese, French, German, and Spanish; other
languages remain unsupported unless a compatible model is supplied.

Ollama translation is also experimental. It requires a local Ollama installation, the `qwen2.5:14b` model (or the model configured by the application), and a locally reachable Ollama server at `http://127.0.0.1:11434`. Selected text is sent only to that local endpoint. QWIK does not provide or install Ollama models.

## Requirements

- macOS or Windows.
- Python 3.10 or newer.
- Tkinter. Official Python installers for macOS and Windows normally include it. If `import tkinter` fails, install or repair Python with Tcl/Tk support before installing QWIK.

Linux is not a supported desktop target in this release. The automated checks run on Ubuntu and may not reproduce every macOS or Windows GUI behavior.

## Install

QWIK uses [uv](https://docs.astral.sh/uv/) for environments, dependencies, and
the locked development workflow. Download the source or clone the repo. Then from the repo directory:

```bash
# Use a Python build with Tcl/Tk support for the desktop GUI.
uv venv --python /Library/Frameworks/Python.framework/Versions/3.12/bin/python3
uv sync
```

On other systems, replace the interpreter path with a Tk-enabled Python 3.12
executable. Minimal Python builds without Tcl/Tk can run core tests but cannot
launch the desktop window.

Install the development tools when running the test suite:

```bash
uv sync --extra dev
uv run pytest -q
```

Run the application through the managed environment:

```powershell
uv run qwik
```

QWIK writes lifecycle and worker progress to the terminal. For detailed
diagnostics, use either of these forms:

```bash
uv run qwik --verbose
QWIK_LOG_LEVEL=DEBUG uv run qwik
```

## Run

After syncing QWIK through uv, launch it with:

```bash
uv run qwik
```

Use `uv run qwik --verbose` when diagnosing slow indexing, tokenization, or
network analysis. The co-occurrence calculation and Stanford server startup
run in background workers so the Tkinter window remains responsive.

On Windows PowerShell, the same command is:

```powershell
uv run qwik
```

Use **New Project** or **Open Project**, add PDF/TXT sources, select **Index Sources**, and then use the Analysis tab. The command starts the Tkinter GUI; it does not start a web server.

## Local user data

Source PDFs and TXT corpora, project databases, BibTeX files, reports, CSV/GraphML exports, annotated PDFs, caches, downloaded model files, and other generated outputs are local user data. They may contain private or copyrighted research material and are intentionally excluded from the public repository by `.gitignore`. Keep backups of anything you need; ignored files are not versioned or published by this project.

## Contributing and security

Please read [the contribution guide](.github/CONTRIBUTING.md) before opening a pull request. Report suspected vulnerabilities using [the security policy](.github/SECURITY.md), not a public issue.

## License

QWIK is released under the [MIT License](LICENSE).

## Acknowledgments

QWIK came mainly into existence because MacOS Support for the text-mining tool [KhCoder](https://github.com/ko-ichi-h/khcoder) is commercial and the source code itself was closed. My aim was to create somewhat of an interoperability between the two toolsets thus QWIK and KhCoder share a significant amount of core ideas.
