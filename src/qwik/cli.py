"""Command line for QWIK: ``qwik-cli`` or ``python -m qwik.cli``. It uses the same Corpus API as the window.

Examples::

    qwik-cli describe --project corpus.kwicdb
    qwik-cli concordance 海 --files a.pdf b.txt --context 40 --limit 20
    qwik-cli words --kh-file khcN_ch.txt --unit H3 --top 30 --json
    qwik-cli network --kh-file khcN_ch.txt --unit H3 --min-tf 251 --mst-only --plot-size 800 --out net.png

Errors print one line on stderr and exit with status 1. ``--out`` writes csv or json (rows) by extension; the
network also writes png, pdf and svg. An existing file is not overwritten without ``--force``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

from qwik.engine.api import Corpus, KWIC_MODES, CONTEXT_UNITS, SORT_KEYS, COLOUR_CHOICES
from qwik.engine.khunits import KH_METHOD_CODES, KH_NETWORK_UNIT_TYPES
from qwik import khwords as qkhwords

IMAGE_FORMATS = ("png", "pdf", "svg")


class CliError(Exception):
    """A message for the user; the command ends with status 1."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # one line, status 1 (argparse would print usage and exit 2)
        raise CliError(message)


def _sources(parser):
    group = parser.add_argument_group("corpus (choose one)")
    group.add_argument("--project", metavar="FILE", help="a QWIK project (.kwicdb); it is only read")
    group.add_argument("--files", metavar="FILE", nargs="+", help="PDF or XML-like TXT source files")
    group.add_argument("--kh-file", metavar="FILE", help="KH Coder word-splitting file (khcN_ch.txt)")
    group.add_argument("--unit", help="analysis unit (Page, Paragraph, Sentence, Document, H1..H5)")
    group.add_argument("--exclude", metavar="WORD", nargs="+", help="words to leave out of every analysis")
    group.add_argument("--codes", metavar="FILE",
                       help="codebook file for the corpus: list or KH Coder rules format, detected as the window "
                            "detects it")


def build_parser():
    parser = _Parser(prog="qwik-cli", description="QWIK corpus analysis from the command line.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    def command(name, help_text):
        p = sub.add_parser(name, help=help_text)
        _sources(p)
        p.add_argument("--json", action="store_true", help="print JSON instead of a table")
        p.add_argument("--out", metavar="FILE", help="write the result: .csv or .json (network: also .png .pdf .svg)")
        p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
        return p

    p = command("describe", "what the corpus holds")
    p = command("concordance", "KWIC lines for a term")
    p.add_argument("term")
    p.add_argument("--mode", choices=sorted(KWIC_MODES), default="literal")
    p.add_argument("--context", type=int, default=60, help="characters or tokens on each side")
    p.add_argument("--context-unit", choices=sorted(CONTEXT_UNITS), default="characters")
    p.add_argument("--sort", choices=list(SORT_KEYS), default="document order")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=50)

    p = command("words", "word frequency")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--pos", nargs="+",
                   help="part-of-speech names to keep; \"all\" for every part of speech; default: the window's "
                        "default (content words; KH Coder files: KH Coder's default)")
    p.add_argument("--by", choices=("term", "document"), default="term", dest="mode",
                   help="count occurrences (term) or documents (document)")
    p.add_argument("--contains", help="keep only words containing this text")
    p.add_argument("--offset", type=int, default=0)

    p = command("collocates", "words near a term")
    p.add_argument("term")
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--pos", nargs="+", help="as for words (default: the window's default)")

    p = command("codes", "code frequency for the codebook")
    p.add_argument("--codebook-format", choices=("list", "rules"), default=None,
                   help="omit to detect the format (list or KH Coder rules), as the window does")

    p = command("network", "KH Coder-compatible co-occurrence network")
    p.add_argument("--min-tf", type=int, default=None, help="default: KH Coder's automatic value")
    p.add_argument("--max-tf", type=int, default=None)
    p.add_argument("--min-df", type=int, default=1)
    p.add_argument("--max-df", type=int, default=None)
    p.add_argument("--pos", nargs="+", help="KH Coder part-of-speech names")
    p.add_argument("--method", choices=sorted(KH_METHOD_CODES), default="Jaccard")
    p.add_argument("--edges", type=int, default=60, help="keep the top N edges")
    p.add_argument("--threshold", type=float, default=None, help="keep edges with coefficient >= this")
    p.add_argument("--mst-only", action="store_true")
    p.add_argument("--edge-type", choices=("words - words", "words - variables", "headings"), default="words - words")
    p.add_argument("--variable", help="variable for words - variables or headings")
    p.add_argument("--colour", choices=[c for c in COLOUR_CHOICES if c not in ("Correlation",)], default=None)
    p.add_argument("--correlation", default="None", help="None, Position or a numeric heading")
    p.add_argument("--bubble", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--plot-size", type=int, default=640)
    p.add_argument("--width", type=int, default=0, help="image width in pixels (image output)")
    return parser


def _corpus(args):
    chosen = [name for name in ("project", "files", "kh_file") if getattr(args, name)]
    if len(chosen) != 1:
        raise CliError("choose one corpus: --project, --files or --kh-file")
    exclude = args.exclude
    if args.project:
        overrides = {"exclude_words": exclude} if exclude else {}
        corpus = Corpus.open_project(args.project, **overrides)
    elif args.files:
        corpus = Corpus.from_files(args.files, unit=args.unit or "Page", exclude_words=exclude)
    else:
        corpus = Corpus.from_kh_coder(args.kh_file, unit=args.unit or "Paragraph", exclude_words=exclude)
    if getattr(args, "codes", None):
        corpus.load_codebook(args.codes, getattr(args, "codebook_format", None))
    return corpus


def _pos_option(values):
    """--pos: names, or the single word "all" (every part of speech) or "default" (the window's default)."""
    if not values:
        return "default"
    if values in (["all"], ["default"]):
        return values[0]
    return values


def _table(rows, columns):
    """A readable table; CJK characters take two columns."""
    def width(text):
        return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)

    cells = [[("" if row.get(c) is None else str(row.get(c))) for c in columns] for row in rows]
    widths = [max([width(c)] + [width(r[i]) for r in cells]) for i, c in enumerate(columns)]

    def line(values):
        return "  ".join(v + " " * (w - width(v)) for v, w in zip(values, widths)).rstrip()

    out = [line(columns), line(["-" * w for w in widths])]
    out += [line(r) for r in cells]
    return "\n".join(out)


def _write_rows(path, rows, force, as_json):
    target = Path(path)
    if target.exists() and not force:
        raise CliError(f"{target} exists; use --force to overwrite it")
    kind = target.suffix.lstrip(".").casefold()
    if kind == "json":
        target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    elif kind == "csv":
        columns = list(rows[0]) if rows else []
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise CliError("--out must end in .csv or .json for this command (images are for network)")
    return target


def _emit(args, data, columns, rows):
    if args.out:
        if args.out and Path(args.out).suffix.casefold() == ".json":
            _write_rows(args.out, data, args.force, True)
        else:
            _write_rows(args.out, rows, args.force, False)
        print(f"wrote {args.out}")
        return
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(_table(rows, columns) if rows else "(no rows)")


def run(args) -> int:
    corpus = _corpus(args)
    if args.command == "describe":
        data = corpus.describe()
        rows = [{"item": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}
                for k, v in data.items()]
        return _emit_or_print(args, data, ["item", "value"], rows)
    if args.command == "concordance":
        data = corpus.concordance(args.term, mode=args.mode, context=args.context, context_unit=args.context_unit,
                                  sort=args.sort, offset=args.offset, limit=args.limit)
        return _emit_or_print(args, data, ["document", "left", "term", "right"], data["rows"])
    if args.command == "words":
        data = corpus.word_frequency(top=args.top, pos=_pos_option(args.pos), mode=args.mode, contains=args.contains,
                                     offset=args.offset)
        columns = ["word", "frequency", "documents"] if args.mode == "document" or "documents" in (data["rows"][0] if data["rows"] else {}) else ["word", "frequency"]
        return _emit_or_print(args, data, columns, data["rows"])
    if args.command == "collocates":
        data = corpus.collocates(args.term, window=args.window, limit=args.limit, pos=_pos_option(args.pos))
        return _emit_or_print(args, data, ["word", "count"], data["rows"])
    if args.command == "codes":
        data = corpus.code_frequency(codebook=args.codes, unit=args.unit, codebook_format=args.codebook_format)
        return _emit_or_print(args, data, ["code", "units", "hits", "percent"], data["rows"])
    if args.command == "network":
        return _network(args, corpus)
    raise CliError(f"unknown command {args.command}")


def _emit_or_print(args, data, columns, rows):
    _emit(args, data, columns, rows)
    return 0


def _network(args, corpus):
    options = {"plot_size": args.plot_size, "edges": args.edges, "method": args.method,
               "mst_only": bool(args.mst_only), "edge_type": args.edge_type, "min_df": args.min_df}
    if args.unit:
        options["unit"] = args.unit
    elif args.kh_file:
        options["unit"] = "Paragraph"
    if args.min_tf is not None:
        options["min_tf"] = args.min_tf
    if args.max_tf is not None:
        options["max_tf"] = args.max_tf
    if args.max_df is not None:
        options["max_df"] = args.max_df
    if args.pos:
        options["pos"] = args.pos
    if args.threshold is not None:
        options["threshold"] = args.threshold
    if args.variable:
        options["variable"] = args.variable
    if args.colour:
        options["colour"] = args.colour
    if args.correlation != "None":
        options["correlation"] = args.correlation
    if args.bubble is not None:
        options["bubble"] = args.bubble
    if args.out and Path(args.out).suffix.casefold().lstrip(".") in IMAGE_FORMATS:
        if args.out and not args.force and Path(args.out).exists():
            raise CliError(f"{args.out} exists; use --force to overwrite it")
        saved = corpus.save_kh_network(args.out, width=args.width, overwrite=True, **options)
        print(f"wrote {saved['path']} ({saved['nodes']} words, {saved['edges']} edges)")
        return 0
    data = corpus.kh_network(**options)
    if not args.out and not args.json:
        print(data["info"])
        for warning in data["warnings"]:
            print("warning:", warning)
        print(_table(data["nodes"], ["word", "frequency", "group", "centrality", "x", "y"]))
        return 0
    if args.out and Path(args.out).suffix.casefold() == ".csv":
        _write_rows(args.out, data["nodes"], args.force, False)
        print(f"wrote {args.out} (nodes)")
        return 0
    if args.out:
        _write_rows(args.out, data, args.force, True)
        print(f"wrote {args.out}")
        return 0
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def main(argv=None) -> int:
    try:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        parser = build_parser()
        args = parser.parse_args(argv)
        return run(args)
    except CliError as exc:
        print(f"qwik-cli: {exc}", file=sys.stderr)
        return 1
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError, NotImplementedError, OSError) as exc:
        print(f"qwik-cli: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}", file=sys.stderr)
        return 1
    except Exception as exc:  # any other failure is still one line
        print(f"qwik-cli: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else 'failed'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
