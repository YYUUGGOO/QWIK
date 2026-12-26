# QWIK

QWIK is a local desktop application for searching and analyzing text in PDF and TXT sources. It provides a visual keyword-in-context (KWIC) workflow with PDF page previews and highlights, document metadata, tokenization options, frequency and co-occurrence views, BibTeX matching, coding tools, and locally saved project databases.

The project is mainly aimed at Japanese and European-language texts. Japanese
analysis uses fugashi/IPADIC; the multilingual POS path uses the Stanford POS
Tagger for English, Arabic, Chinese, French, German, and Spanish.

QWIK supports macOS and Windows. It uses Python’s Tkinter desktop UI and PyMuPDF for PDF access. It is a desktop GUI, not a hosted service.

## Default installation and features

The normal installation includes the core QWIK GUI and these runtime dependencies: PyMuPDF, fugashi/ipadic, jieba, networkx and numpy. The Stanford POS Tagger is a separate Java runtime bundle downloaded from its **Stanford POS Models** window.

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
models…** button (Words page) inside QWIK to download its approximately 75 MB model bundle.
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

QWIK opens on the **Sources** page. Use **File > New project** or **File > Open project…** (Cmd/Ctrl+N, Cmd/Ctrl+O), add PDF, text-corpus or folder sources with **Add…**, and select **Index sources**. Then work through the sidebar pages in order:

1. **Sources**: index sources, remove all, and load BibTeX, metadata and Crossref details.
2. **Words**: choose the tokenizer and language, load join words, exclude words and variants, run pre-processing, find compounds and search words.
3. **Concordance (KWIC)**: type a term, choose the match mode, context and unit, search, and page through the hits. Export CSV saves them.
4. **Codes**: load a codebook, then show a code in the concordance or count its frequency.
5. **Analysis**: term frequency, co-occurrence networks (QWIK and KH Coder compatible), collocates, subcorpus keywords and the analysis dashboard.

Controls that cannot work yet are disabled, and the reason is written next to them and in their tooltip. The sidebar entries, the **View** menu and Cmd/Ctrl+1 to 5 switch pages; Cmd/Ctrl+F goes to the search field. The status bar at the bottom shows the result of the last action and a progress bar while work is running. The window opens at 1280 x 820 and works at 1024 x 640.

The command starts the Tkinter GUI; it does not start a web server.

## TXT corpus structure

QWIK accepts KH Coder–style, XML-like heading markup in TXT corpora. This is
heading markup rather than a strict XML schema: QWIK recognizes paired
`H1`–`H5` tags, case-insensitively, and treats the text between headings as
content. Lower-level heading context is cleared when a higher-level heading
starts.

For newspaper-style material, a typical hierarchy is year → month → article:

```text
<H1>2025</H1>
<H2>dec</H2>
<H3>（現場へ！）全国方言サバイバル２：１　混ざり合うウチナーグチ</H3>
「遅れてるのかなあ」「めっちゃ……」。沖縄県宜野湾市のバス停にいると、
女子高校生たちの会話が聞こえた。

<H3>「鹿児島弁トランプ」、方言の魅力を再発見　児童文学作家が作製　／佐賀県</H3>
すべてのカードに鹿児島弁の言葉が書かれた「鹿児島弁トランプ」をつくった。
```

The sample is illustrative; headings and content can use different values and
additional levels. When importing TXT files, QWIK lets you choose the date
tag, title tag, and body tags. The defaults are `H1` for date, `H2` for title,
and `H2`–`H5` for body content. To treat each article in the hierarchy above
as a document, select `H1` as the date tag, `H3` as the title tag, and include
`H3` (and any deeper levels) as body tags.

UTF-8 is recommended for TXT files. QWIK also detects Shift-JIS, EUC-JP, UTF-16,
Windows-1252 and GB18030 files, and shows the detected encoding in the import
window; files that are not UTF-8 are listed in the indexing status so you can
check them. Text before the first heading is kept as its own unit, titled with
the file name, rather than being dropped.

## Coding rules

QWIK reads two codebook formats. The word-list format (`# name` or `* name` headers, comma-separated terms) is unchanged. The **rules** format follows KH Coder: a code is a condition that is evaluated against each unit of text, so one code can say "友人 or 友達" (either word), "near 先生", or "in the second chapter". The rules format is derived from KH Coder (GPL version 2 or later); QWIK is GPL-3.0-or-later.

### File format

```
# comments start with # at the start of a line
*Friends
友人 or 友達
*Named place
'New York' | 東京-->地名
*Not guilty
! 有罪
```

- `*Name` (or the full-width `＊Name`) starts a code. Names may contain spaces. Codes keep the order of the file, and the first code is selected.
- The lines after a `*` line, up to the next `*` line, are joined with spaces to make one condition. Blank lines are ignored.
- A file with a `*` line is read as rules when it contains rule notation (below), or when it has no commas and no code spans several lines. Otherwise it is read as a word list.
- Save the file as UTF-8 or Shift-JIS (KH Coder's usual encoding). A Shift-JIS file without any kana can be detected as GB18030; QWIK then tries strict Shift-JIS, unless the tokenizer language is Chinese. The status line shows the encoding when it is not UTF-8.

### Notation

Examples are made up. Words are matched by lemma, ignoring case, so write English words as they appear in the text (QWIK's Stanford path does not lemmatise).

| Notation | Meaning | Example |
|---|---|---|
| `word` | number of usable tokens with this lemma | `ferry` |
| `word-->POS` | the same, with this POS | `旅行-->サ変名詞` |
| `word->Conj` | the same, with this conjugation form | `書く->連用形` |
| `word=>Surface` | the same, with this exact surface form (case-sensitive) | `書く=>書い` |
| `a+b` | phrase: number of starts where `b` directly follows `a` (overlapping starts count; punctuation between them breaks it) | `東京+駅` |
| `near(a-b-c)[n]` | number of starts from which all members are found, in any order, each within `n` tokens of the last newly found member; default n = 10, `[0]` no limit | `near(友人-友達)[15]` |
| `seq(a-b-c)[n]` | the same in this order, greedy (the first occurrence of the next member is taken) | `seq(卒業-論文)[3]` |
| `[b]`, `[d]` | members must share a sentence (`[b]`) or a paragraph (`[d]`); add a number, or `0` for no distance limit | `near(a-b)[b0]` |
| `'text'`, `‘text’` | number of sentences that contain the string (case-insensitive; it never spans two sentences; in Japanese text a space matches any whitespace) | `'New York'` |
| `<*Code name>` or `<＊Code name>` | 1 when that code applies, otherwise 0 (also when its result is NULL) | `<*Places>` |
| `<>Heading1-->Introduction` | 1 when a variable equals the value; an unquoted value is one word | `<>Title-->Lost` |
| `"<>Heading1->Chapter I"` | the whole variable condition in quotes, for a value with spaces | `"<>Heading1->Chapter I"` |
| `No.`, `lw`, `lc` | unit number, number of tokens, number of characters | `lw >= 3` |
| `"and"`, `"or"` | a word that would otherwise be an operator | `"not"` |
| `\|`, `or` / `&`, `and` / `!`, `not` | OR, AND, NOT (`and not` = `&!`, `or not` = `\|!`) | `友人 or 友達`, `! 先生` |
| `+ - * /`, `> < >= <= ==` | arithmetic and comparison (1 or 0) | `lw / 2 > 5` |
| `( )` | grouping | `(友人 or 友達) & ! 先生` |

Precedence, high to low: a bare `!`, `* /`, `+ -`, comparisons, `not` (and `&!`, `|!`), `and`, `or`. This is KH Coder's order, because KH Coder passes the condition to MySQL. `! mail >= 2` is `(! mail) >= 2`, while `not mail >= 2` is `not (mail >= 2)`. Operators are left-associative. Use spaces around operators: `mail >= 2`, not `mail>=2`. A word that really contains `| & < > =` must be in double quotes, such as `"R&D"`; an unquoted word with one of these is an error.

A variable value without quotes is one word, so a value with spaces needs the whole condition in double quotes, `"<>Heading1->Chapter I"`.

`lw` and `lc` count tokens and characters. `lw` counts every token that is not on the exclude list, punctuation included (each punctuation character counts, before the first token and after the last one too). `lc` counts the characters of those tokens; whitespace is not counted. Positions for `near`, `seq` and `+` count punctuation as well, so `東京。駅` is not a phrase match for `東京+駅`.

Division by zero gives NULL, as in SQL: comparisons and arithmetic with NULL give NULL, `NULL and 0` is 0, `NULL or 1` is 1, and otherwise NULL. A code whose result is NULL does not apply.

Use half-width operators. A full-width `｜`, `＆`, `！`, `（`, `）`, `＋` or `＞` is reported as an error.

### Which words are used

As in KH Coder, a token whose POS is `その他` (`OTHER`) is not used in word, POS, phrase, `near` or `seq` conditions. Every IPADIC class that is not in KH Coder's table is `その他`: 助詞 (all particles), 助動詞 (other than `ない`, `まい`, `ぬ`, `ん`), 接続詞, 連体詞, 接頭詞, 代名詞, 数, 接尾, 非自立 and 記号. Words on the exclude list are not used either. Such tokens still take their positions, so they break phrases and count in `near` distances. The POS part applies to IPADIC and Penn-tagged tokens; jieba tokens have no POS table. `否定助動詞` (such as `ない`) is used. Joined words (join rules) are `タグ` and are always used unless they are excluded, so `word-->タグ` matches them.

When a rule word occurs in the analysed text only as tokens that are not used, Code Frequency and Code KWIC say so in the status line, for example `Not counted, as in KH Coder: これ (function words or excluded)`. At most five words are listed.

POS names follow KH Coder: `名詞`, `サ変名詞`, `動詞B`, `形容詞（非自立）`, `否定助動詞`, `タグ`, and so on (地名, 人名, 組織名, 固有名詞, 形容動詞, ナイ形容, 名詞B, 名詞C, 副詞可能, 未知語, 感動詞, 動詞, 形容詞, 形容詞B, 副詞, 副詞B), plus the English names `Noun`, `Verb`, `ProperNoun`, `Adj`, `Adv`. `名詞` matches only ordinary nouns, not サ変名詞. `その他` is the name of every other class.

Code Frequency lists the codes in codebook order, with a percentage of two decimals (the CSV has the number only), a `#no code` row and an `N of units` row. Code KWIC shows one row per match, and one context-only row for a code that applies without a positive match, such as `! 有罪`.

### Known differences

- Headings are not counted as sentences or as words in QWIK. KH Coder counts them.
- English words must be written as they appear, because QWIK's Stanford path does not lemmatise.
- A unit is what the Unit setting selects (Page, Sentence, Paragraph, and so on). Code KWIC works on the whole corpus at that unit, while Code Frequency also follows the analysis scope.
- Variables come from the source only: `Heading1`-`Heading5`, `Title`, `Author`, `Date` and `Filename`. Imported variables are not available yet.
- A phrase does not continue into the next unit. KH Coder's phrase check follows token ids across sentence boundaries.
- In the rules format a line starting with `#` is a comment. In the word-list format `# name` starts a code.

## KH Coder co-occurrence network

Analysis > Co-occurrence network (KH Coder compatible) opens a settings window that follows KH Coder's
"Co-occurrence Network" dialog: the same units, word selection, coefficients and
drawing options, with KH Coder's defaults. It works from a KH Coder file without
indexed sources. The QWIK network is opened from Analysis > Co-occurrence network (QWIK)
(also reachable from its settings window's "QWIK's own network…" button).

What is the same as KH Coder:

- Units: Sentence, Paragraph, H1 to H5, Page and Document. Japanese sentences
  end after 。 and at line ends only; ！ and ？ do not split. Paragraphs are lines,
  but a heading is in no paragraph, and neither is text after a heading on the
  heading's own line (KH Coder gives both dan 0). A heading is its own sentence.
  Heading text is counted once, in the unit it belongs to.
- Join rules act as KH Coder's forced words: a Japanese rule whose joined text is
  its parts written together is cut out of the text first, longest word first.
  The exclude list acts as KH Coder's ignored words, and like KH Coder it matches
  the base form: excluding 行く also excludes 行っ, and excluding 行っ does not.
- Words: Min./Max. TF count the word in the whole text, headings included, as KH
  Coder's word count does; DF counts the units. Min./Max. TF and DF, the part-of-speech list and its defaults, and the
  default Min. TF (75 Japanese words, 120 otherwise, at least 2). Words on the
  exclude list are never used. Unknown Japanese words (未知語) are typed the way
  MeCab's unknown-word setting types them.
- Edges: Jaccard, Dice, Simpson, Cosine and Euclid coefficients; words - words,
  words - variables and headings; Top N or coefficient threshold.
- Network: communities (betweenness, random walks, modularity), centrality
  (betweenness, degree, eigenvector), the minimum spanning tree, and the picture
  as KH Coder draws it: word sizes by frequency, Subgraph/Centrality/Correlation
  colours, dotted lines between subgraphs, coefficient and frequency legends with
  the same breaks.
- Avoid overlap is KH Coder's label step: it moves the nodes (wordlayout), with
  the same start angles. On KH Coder's saved network (32 words) the positions
  are the saved ones.
- Exports (CSV, GraphML, Pajek, HTML) contain the edges that are drawn.

### Word splitting from a KH Coder project

Word splitting can also come from KH Coder itself. In the settings window choose
"KH Coder project file" under "Word splitting", then "Choose…". The file is the
word-splitting file of the KH Coder project, `config/khcN/khcN_ch.txt` inside the
project folder (N is the project number). KH Coder writes it in UTF-8, Shift-JIS
or EUC-JP, one token per line, with `EOS` after each text line.

With that file the network uses KH Coder's own words, POS names, unknown words
(未知語) and forced words, and the units follow KH Coder's rules for lines,
sentences and headings. QWIK's tagger is not used, so the words, the co-occurrence
matrix and the layout are those of the KH Coder network. Checked against a saved
KH Coder network: the same words in the same order, the same document lengths and
the saved node positions.

In this mode:

- Ignored words must be on QWIK's exclude list; the file does not contain KH
  Coder's ignored-word list. The list is matched on the base form, as in KH Coder.
- Join rules do not apply, because the forced words are already in the file.
- The analysis level is disabled: the file is the whole text.
- Examples for a node or an edge come from the text of the units in the file, not
  from the indexed sources, so they show no page numbers.
- A file that changes after it was chosen is refused; choose it again.

Limits:

- Random sampling of documents is not supported.
- Imported variables are not supported; only variables that QWIK has (headings,
  title, author, date).
- ChaSen, MeCab with other dictionaries, Stanford and other tokenizers can count
  words differently from KH Coder.
- The picture is drawn with Tk, not ggplot2. Edges show through transparent
  discs in KH Coder but not here, and the Japanese font is the one installed on
  the computer, so glyph shapes differ. On KH Coder's saved network the four
  node centres checked are within 1 px of the saved picture.
- The margins around the picture are calibrated to KH Coder's saved picture
  rather than derived from ggplot2's layout, and the word-label size factor (1.28)
  is measured from that picture. Degree colours for two-mode networks and the
  default colour of variable networks are not checked against KH Coder.
- In some networks (often ones with separate parts or a symmetric structure)
  several starting positions for the layout are equally valid, and QWIK may not
  pick the same one as KH Coder. The picture can then be arranged differently
  although the words, edges, coefficients and groups are the same.
- Document-level counts follow QWIK's text files: each source file is one
  document, and text under H1 is only kept when the TXT heading settings include
  H1 in the body tags.

## Without the window: Python API, command line and MCP server

The same analysis runs without the desktop window, through three front ends that share one implementation
(`src/qwik/engine/`): a Python API (`qwik.engine.api.Corpus`), a command line (`qwik-cli`, also
`python -m qwik.cli`) and an MCP server (`qwik-mcp`, also `python -m qwik.mcp_server`). None of them imports Tk.

What it does: opens source files (PDF, XML-like TXT), a QWIK project (read only: the file is never written) or
a KH Coder word-splitting file (`khcN_ch.txt`); searches concordances; counts words, code frequency and
collocates; builds KH Coder-compatible co-occurrence networks and writes them as PNG, PDF or SVG.

```python
from qwik.engine.api import Corpus

corpus = Corpus.open_project("study.kwicdb")          # read only
corpus.describe()
corpus.concordance("海", mode="literal", context=40, limit=20)
# mode: literal | regex | normalized | lemma (the window's Search mode); target and match default to the
# window's defaults ("raw text", "literal"). sort: "document order", "title", "author", "keyword", "L1".."L5",
# "R1".."R5"; every hit is sorted before the page is taken. KH Coder corpora: literal or regex, characters, and
# sort without title or author.
corpus.word_frequency(top=30, pos=["Noun"])
corpus.kh_network(unit="H3", min_tf=251, method="Jaccard", edges=60, mst_only=True, plot_size=800)
corpus.save_kh_network("/absolute/path/network.png", unit="H3", min_tf=251, width=800)
```

### Command line

```sh
qwik-cli describe --project study.kwicdb
qwik-cli concordance 海 --files a.pdf b.txt --context 40 --limit 20 --json
qwik-cli words --kh-file khcN_ch.txt --unit H3 --exclude 説明 --top 30
qwik-cli collocates 海 --project study.kwicdb --window 5 --limit 20
qwik-cli codes --project study.kwicdb --codes codebook.txt
qwik-cli network --kh-file khcN_ch.txt --unit H3 --min-tf 251 --mst-only --plot-size 800 --out net.png
```

Choose one corpus with `--project`, `--files` or `--kh-file`. `--json` prints JSON; `--out FILE` writes csv or
json by extension (the network also writes png, pdf, svg). An existing file is never overwritten without
`--force`. Errors print one line on stderr and exit with status 1.

### MCP server

`qwik-mcp` speaks the Model Context Protocol over stdio (JSON-RPC, one message per line), with no extra
library. It starts only with at least one folder it may use:

```sh
python -m qwik.mcp_server --root /path/to/corpus            # read only, below /path/to/corpus
python -m qwik.mcp_server --root /path/to/corpus --counts-only
python -m qwik.mcp_server --root /path/to/corpus --allow-write   # may also save results there
```

- `--root DIR` (repeatable, required): files are read and written only below these folders. Paths are
  resolved, symlinks too; `..`, relative paths and symlinks leading out are refused.
- `--counts-only`: no text passages leave the server. The concordance tools are not offered, so passages
  are never sent to the model. This hides passages only: word lists, collocates, code counts and networks are
  still sent, and they reveal parts of the text too (a rare word can be nearly a passage fragment).
- `--allow-write`: offers `export_result`, the only tool that writes files. It never overwrites unless told to.

The concordance sort keys are the window's Sort choices: `document order`, `title`, `author`, `keyword`, `L1`..`L5`,
`R1`..`R5`. Any other sort is refused.

Arguments are checked against each tool's schema: an unknown name, a wrong type, a value outside the choices or
range, or a missing required argument gives an error result that names the argument and the valid ones.

`word_frequency` and `collocates` count the window's default parts of speech (content words; for KH Coder files,
KH Coder's defaults) unless `pos` is given; `pos: "all"` counts every part of speech. The result says which
filter was used (`pos_source`). A codebook (`codebook_format` omitted) is read in the format the window detects:
list or KH Coder rules; the result says which format was used (`codebook_format`).

Tools: `open_corpus` (returns a `corpus_id`), `describe_corpus`, `close_corpus`, `search_concordance`,
`code_concordance`, `word_frequency`, `collocates`, `code_frequency`, `kh_cooccurrence_network` (`image: true`
adds a PNG), and with `--allow-write` `export_result`. Each tool's parameters are in its `inputSchema`.
Results are short text plus `structuredContent`; rows are capped at 500 and text at 12,000 characters, and a
cut result says what was cut and how to get the next part (`offset`).

Add it to Claude Code (replace the placeholders with your Python and folder):

```sh
claude mcp add qwik -- /path/to/python -m qwik.mcp_server --root /path/to/corpus
```

Or add it to the Claude desktop app's configuration file (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "qwik": {
      "command": "/path/to/python",
      "args": ["-m", "qwik.mcp_server", "--root", "/path/to/corpus"]
    }
  }
}
```

Privacy: passages the tools return (concordance lines) are text from your sources and are sent to Anthropic
when Claude reads them. Use `--counts-only` to keep passages on your machine. It hides passages only: word lists, counts and networks still reveal parts of the text (a rare word or a small network can be nearly a passage fragment).

## Windows and dialogs

- **Esc** closes every window and dialog. Settings dialogs run their main action on **Return** (for example "Show frequency" or "Create network"); Return does nothing inside a multi-line text box.
- Result windows put their exports under one **Export…** menu, or under separate buttons when there are two. **Close** is in the footer of every window.
- Windows are sized to the screen, not to the main window: large plots (co-occurrence, KH Coder network, dashboard, PDF page) open at their preferred size and shrink on small screens. Content that does not fit scrolls with the mouse wheel over it.
- Before **New project**, **Open project**, **Remove all sources** or **Quit** discards work, QWIK asks "Discard the current project?" (default **No**) and says what would be lost. Nothing is asked when the project is saved or unchanged.

## Local user data

Source PDFs and TXT corpora, project databases, BibTeX files, reports, CSV/GraphML exports, annotated PDFs, caches, downloaded model files, and other generated outputs are local user data. They may contain private or copyrighted research material and are intentionally excluded from the public repository by `.gitignore`. Keep backups of anything you need; ignored files are not versioned or published by this project.

## Contributing and security

Please read [the contribution guide](.github/CONTRIBUTING.md) before opening a pull request. Report suspected vulnerabilities using [the security policy](.github/SECURITY.md), not a public issue.

## License

QWIK is free software under the [GNU General Public License](LICENSE), version 3 or (at your option) any later version. It includes code derived from KH Coder. See [NOTICE.md](NOTICE.md) for KH Coder's copyright, the earlier MIT-licensed code and PyMuPDF's own licence.

## Acknowledgments

QWIK was inspired broadly by the text-mining tool [KH Coder](https://github.com/ko-ichi-h/khcoder), including its hierarchical heading-marked text model and structured analysis workflows. The project came into existence partly because macOS support for KH Coder is commercial and its source code is closed.

A central aim is interoperability between QWIK and KH Coder. Where full
interoperability is not yet possible, QWIK aims to remain compatible with KH
Coder's conventions, especially its TXT corpus structuring and coding system. QWIK is an independent
project and is not affiliated with KH Coder.
