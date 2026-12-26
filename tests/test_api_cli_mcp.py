"""QWIK without windows: the Python API, the command line and the MCP server.

The MCP server and the command line run as subprocesses (stdio), with a small JSON-RPC client written here.
Corpora are small synthetic text files, so nothing private is needed. The KH Coder acceptance run uses a real
file and lives outside the repository."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
PY_ENV = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1")

TEXT = (
    "<H1>第1章</H1>\n"
    "<H2>記事1</H2>\n"
    "海を見て島の人が歌う。沖縄県の海は広い。\n"
    "母は海へ行った。\n"
    "<H2>記事2</H2>\n"
    "月が出た。島の夜は静かだ。\n"
    "島の人は海で働く。\n"
)


@pytest.fixture()
def corpus_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


# ---------------------------------------------------------------- the API

def test_api_corpus_from_files_answers_plain_data(corpus_file):
    from qwik.engine.api import Corpus

    corpus = Corpus.from_files([corpus_file], unit="Page")
    described = corpus.describe()
    assert described["documents"] == 2 and described["units"] >= 2
    rows = corpus.word_frequency(top=5)["rows"]
    assert rows and all(set(row) == {"word", "frequency", "documents"} for row in rows)
    hits = corpus.concordance("海", limit=10)
    assert hits["rows"] and all(row["term"] == "海" for row in hits["rows"])
    json.dumps(hits, ensure_ascii=False)  # plain data


def test_api_matches_the_engine_functions(corpus_file):
    from qwik.engine.api import Corpus
    from qwik.engine.frequency import frequency_rows
    from qwik.engine.sources import units_for_analysis
    from qwik.engine.concordance import search_kwic

    from qwik.engine.records import DEFAULT_TERM_FREQUENCY_POS

    corpus = Corpus.from_files([corpus_file], unit="Page")
    everything = frequency_rows(units_for_analysis(corpus.pages, "Page"), None, mode="Term frequency",
                                excluded_words=corpus.exclude_words)
    api_all = corpus.word_frequency(top=500, pos="all")
    assert [(r["word"], r["frequency"], r["documents"]) for r in api_all["rows"]] == everything
    assert api_all["pos_source"] == "all"
    # the default is the window's default part-of-speech filter (content words)
    content = frequency_rows(units_for_analysis(corpus.pages, "Page"), None, mode="Term frequency",
                             pos_filter=list(DEFAULT_TERM_FREQUENCY_POS), excluded_words=corpus.exclude_words)
    api_default = corpus.word_frequency(top=500)
    assert [(r["word"], r["frequency"], r["documents"]) for r in api_default["rows"]] == content
    assert api_default["pos_source"] == "default" and api_default["pos_filter"] == list(DEFAULT_TERM_FREQUENCY_POS)
    rows, _more = search_kwic(units_for_analysis(corpus.pages, "Page"), "海", 60, False, offset=0, limit=None)
    assert corpus.concordance("海", context=60, limit=500)["rows"] and len(rows) == len(
        corpus.concordance("海", context=60, limit=500)["rows"])


def test_api_refuses_unknown_options_and_values(corpus_file):
    from qwik.engine.api import Corpus

    corpus = Corpus.from_files([corpus_file])
    with pytest.raises(ValueError, match="valid options"):
        corpus.kh_network(no_such_option=1)
    with pytest.raises(ValueError, match="method"):
        corpus.kh_network(method="Nonsense")
    with pytest.raises(ValueError, match="mode must be one of"):
        corpus.concordance("海", mode="fuzzy")


def test_project_file_is_byte_identical_after_open(tmp_path, corpus_file):
    from qwik.engine.api import Corpus
    from qwik.engine.project import save_project_db

    corpus = Corpus.from_files([corpus_file])
    project = tmp_path / "study.kwicdb"
    save_project_db(str(project), {"version": 1, "pdf_paths": [str(corpus_file)], "pages": corpus.pages,
                                   "join_rules": [], "exclude_words": [], "codes": {}})
    before = hashlib.sha256(project.read_bytes()).hexdigest()
    opened = Corpus.open_project(project)
    assert opened.describe()["units"] >= 2
    assert hashlib.sha256(project.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["sample.txt", "study.kwicdb"])


def test_code_frequency_and_collocates_through_the_api(corpus_file):
    from qwik.engine.api import Corpus

    corpus = Corpus.from_files([corpus_file])
    table = corpus.code_frequency(codebook="# sea\n海, 海岸\n# island\n島\n", unit="Page")
    names = [row["code"] for row in table["rows"]]
    assert names == ["sea", "island"]
    assert table["rows"][0]["units"] >= 1
    collocated = corpus.collocates("海", window=5, limit=10)
    assert collocated["target_count"] >= 2 and collocated["rows"]


def test_kh_network_and_image_from_a_text_corpus(corpus_file):
    from qwik.engine.api import Corpus

    corpus = Corpus.from_files([corpus_file], unit="Sentence")
    summary = corpus.kh_network(unit="Sentence", min_tf=1, edges=10, plot_size=400, pos=None)
    assert summary["words"] >= 3 and summary["nodes"]
    assert set(summary["nodes"][0]) == {"word", "frequency", "group", "centrality", "x", "y"}
    data, _summary = corpus.kh_network_image(width=300, fmt="png", unit="Sentence", min_tf=1, edges=10,
                                             plot_size=400)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pdf = corpus.save_kh_network(corpus_file.with_name("net.pdf"), unit="Sentence", min_tf=1, edges=10,
                                 plot_size=400)
    assert Path(pdf["path"]).read_bytes()[:4] == b"%PDF"
    svg_bytes, _ = corpus.kh_network_image(width=300, fmt="svg", unit="Sentence", min_tf=1, edges=10, plot_size=400)
    assert svg_bytes.startswith(b"<?xml") or b"<svg" in svg_bytes[:400]


def test_tokenizer_globals_are_restored_after_a_call(corpus_file):
    from qwik.engine import tokens
    from qwik.engine.api import Corpus

    before = (tokens.TOKENIZER_ENGINE, tokens.TOKENIZER_LANGUAGE)
    Corpus.from_files([corpus_file], tokenizer_engine="fugashi", tokenizer_language="ja").describe()
    corpus = Corpus.from_files([corpus_file])
    corpus.tokenizer_engine, corpus.tokenizer_language = "fugashi", "ja"
    corpus.word_frequency(top=3)
    assert (tokens.TOKENIZER_ENGINE, tokens.TOKENIZER_LANGUAGE) == before


def test_kh_coder_corpus_refuses_what_it_does_not_support(tmp_path):
    from qwik.engine.api import Corpus

    fake = tmp_path / "khc_ch.txt"
    fake.write_text("x", encoding="utf-8")
    corpus = Corpus.from_kh_coder(fake, unit="H3")
    with pytest.raises(Exception):
        corpus.describe()  # the file is not a KH Coder file: the reader says so
    corpus2 = Corpus(kind="kh_coder", kh_path=str(fake))
    with pytest.raises(NotImplementedError, match="KH Coder file supports"):
        corpus2.code_frequency(codebook="# a\nb\n")


# ---------------------------------------------------------------- imports and boundaries

def test_api_cli_and_server_never_import_tkinter():
    code = ("import sys, qwik.engine.api, qwik.cli, qwik.mcp_server, qwik.mcp_tools, qwik.engine.khimage;"
            "print('tkinter' in sys.modules, 'qwik.ui' in ' '.join(sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], env=PY_ENV, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-2:] == ["False", "False"]


def test_imports_go_one_way_engine_never_imports_ui():
    engine = SRC / "qwik" / "engine"
    offenders = []
    for path in engine.glob("*.py"):
        if re.search(r"^\s*(from|import)\s+qwik\.ui", path.read_text(encoding="utf-8"), re.M):
            offenders.append(path.name)
    for name in ("api.py", "khimage.py", "khplot.py"):
        text = (engine / name).read_text(encoding="utf-8")
        if re.search(r"^\s*(from|import)\s+(tkinter|qwik\.ui)", text, re.M):
            offenders.append(name)
    for name in ("cli.py", "mcp_server.py", "mcp_tools.py"):
        text = (SRC / "qwik" / name).read_text(encoding="utf-8")
        if re.search(r"^\s*(from|import)\s+(tkinter|qwik\.ui)", text, re.M):
            offenders.append(name)
    assert offenders == []


def test_khplot_has_no_tk_import():
    text = (SRC / "qwik" / "engine" / "khplot.py").read_text(encoding="utf-8")
    assert "tkinter" not in text


# ---------------------------------------------------------------- the command line

def _cli(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "qwik.cli", *args], env=PY_ENV, capture_output=True, text=True,
                          encoding="utf-8", cwd=cwd)


def test_cli_table_and_json(corpus_file):
    out = _cli("words", "--files", str(corpus_file), "--top", "3")
    assert out.returncode == 0, out.stderr
    assert "word" in out.stdout and "frequency" in out.stdout
    as_json = _cli("concordance", "海", "--files", str(corpus_file), "--limit", "2", "--json")
    assert as_json.returncode == 0, as_json.stderr
    data = json.loads(as_json.stdout)
    assert len(data["rows"]) == 2 and data["rows"][0]["term"] == "海"


def test_cli_errors_are_one_line_with_status_1(corpus_file):
    out = _cli("concordance", "海", "--files", str(corpus_file.with_name("missing.txt")))
    assert out.returncode == 1
    assert out.stderr.strip().count("\n") == 0 and "Traceback" not in out.stderr
    bad = _cli("nonsense")
    assert bad.returncode == 1 and "Traceback" not in bad.stderr
    two = _cli("describe", "--files", str(corpus_file), "--project", str(corpus_file))
    assert two.returncode == 1 and "choose one corpus" in two.stderr


def test_cli_refuses_to_overwrite_without_force(tmp_path, corpus_file):
    target = tmp_path / "out.csv"
    first = _cli("words", "--files", str(corpus_file), "--out", str(target))
    assert first.returncode == 0, first.stderr
    again = _cli("words", "--files", str(corpus_file), "--out", str(target))
    assert again.returncode == 1 and "use --force" in again.stderr
    forced = _cli("words", "--files", str(corpus_file), "--out", str(target), "--force")
    assert forced.returncode == 0


def test_cli_network_writes_a_png(tmp_path, corpus_file):
    target = tmp_path / "net.png"
    out = _cli("network", "--files", str(corpus_file), "--unit", "Sentence", "--min-tf", "1", "--edges", "10",
               "--plot-size", "400", "--out", str(target))
    assert out.returncode == 0, out.stderr
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------- the MCP server (stdio)

class Client:
    """A minimal MCP client over stdio: one JSON message per line."""

    def __init__(self, *args):
        self.proc = subprocess.Popen([sys.executable, "-m", "qwik.mcp_server", *args], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=PY_ENV)
        self.next_id = 1
        self.lines = []

    def send(self, method, params=None, notify=False):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notify:
            message["id"] = self.next_id
            self.next_id += 1
        self.proc.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        return message.get("id")

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            return None
        self.lines.append(line)
        return json.loads(line.decode("utf-8"))  # every stdout line must be a JSON message

    def call(self, method, params=None):
        request = self.send(method, params)
        while True:
            message = self.read()
            if message is None:
                raise AssertionError("server closed: " + self.proc.stderr.read().decode("utf-8", "replace"))
            if message.get("id") == request:
                return message

    def tool(self, name, **arguments):
        return self.call("tools/call", {"name": name, "arguments": arguments})

    def handshake(self, version="2025-06-18"):
        reply = self.call("initialize", {"protocolVersion": version, "capabilities": {},
                                         "clientInfo": {"name": "test", "version": "1"}})
        self.send("notifications/initialized", notify=True)
        return reply

    def finish(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)
        return self.proc.returncode, self.proc.stderr.read().decode("utf-8", "replace")


def _text(reply):
    return reply["result"]["content"][0]["text"]


@pytest.fixture()
def server(tmp_path, corpus_file):
    client = Client("--root", str(tmp_path), "--allow-write")
    client.handshake()
    yield client
    if client.proc.poll() is None:
        client.finish()


def test_handshake_negotiates_the_protocol_version(tmp_path):
    client = Client("--root", str(tmp_path))
    reply = client.handshake("2025-06-18")
    assert reply["result"]["protocolVersion"] == "2025-06-18"
    assert reply["result"]["capabilities"]["tools"] is not None
    client.finish()
    other = Client("--root", str(tmp_path))
    assert other.handshake("1999-01-01")["result"]["protocolVersion"] == "2025-11-25"
    other.finish()


def test_tools_list_has_schemas_and_annotations(server):
    tools = {t["name"]: t for t in server.call("tools/list")["result"]["tools"]}
    assert {"open_corpus", "describe_corpus", "close_corpus", "search_concordance", "word_frequency",
            "collocates", "code_frequency", "kh_cooccurrence_network", "export_result"} <= set(tools)
    for tool in tools.values():
        assert tool["inputSchema"]["type"] == "object" and tool["description"]
        assert "readOnlyHint" in tool["annotations"]
    assert tools["export_result"]["annotations"]["readOnlyHint"] is False
    assert tools["word_frequency"]["annotations"]["readOnlyHint"] is True
    assert tools["word_frequency"]["inputSchema"]["properties"]["top"]["maximum"] == 500
    assert "quoted source text" in tools["search_concordance"]["description"]


def test_each_tool_answers_with_text_and_structured_content(server, corpus_file):
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)], unit="Page")
    corpus_id = opened["result"]["structuredContent"]["corpus_id"]
    described = server.tool("describe_corpus", corpus_id=corpus_id)
    assert described["result"]["structuredContent"]["documents"] == 2
    hits = server.tool("search_concordance", corpus_id=corpus_id, term="海", limit=2)
    assert "海" in _text(hits) and hits["result"]["structuredContent"]["rows"][0]["term"] == "海"
    words = server.tool("word_frequency", corpus_id=corpus_id, top=3)
    assert words["result"]["structuredContent"]["rows"]
    colloc = server.tool("collocates", corpus_id=corpus_id, term="海", limit=5)
    assert colloc["result"]["structuredContent"]["target_count"] >= 2
    codes = server.tool("code_frequency", corpus_id=corpus_id, codebook="# sea\n海\n")
    assert codes["result"]["structuredContent"]["rows"][0]["code"] == "sea"
    network = server.tool("kh_cooccurrence_network", corpus_id=corpus_id, unit="Sentence", min_tf=1, edges=10,
                          plot_size=400, image=True, width=300)
    kinds = [c["type"] for c in network["result"]["content"]]
    assert kinds[0] == "text" and "image" in kinds
    png = base64.b64decode(network["result"]["content"][-1]["data"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    closed = server.tool("close_corpus", corpus_id=corpus_id)
    assert closed["result"]["structuredContent"]["closed"] == corpus_id


def test_errors_use_json_rpc_codes_and_tool_failures_use_is_error(server, corpus_file):
    assert server.call("no/such")["error"]["code"] == -32601
    assert server.call("tools/call", {"name": "nope"})["error"]["code"] == -32602
    bad_limit = server.tool("word_frequency", corpus_id="x", top=9999)
    assert bad_limit["result"]["isError"] is True and "top" in _text(bad_limit)
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    too_big = server.tool("search_concordance", corpus_id=cid, term="海", limit=501)
    assert too_big["result"]["isError"] is True and "limit" in _text(too_big)
    missing = server.tool("search_concordance", corpus_id="unknown", term="海")
    assert missing["result"]["isError"] is True and "no open corpus" in _text(missing)
    server.proc.stdin.write(b"{not json\n")
    server.proc.stdin.flush()
    assert server.read()["error"]["code"] == -32700


def test_root_escape_is_refused(tmp_path, corpus_file):
    root = tmp_path / "root"
    root.mkdir()
    inside = root / "in.txt"
    inside.write_text(TEXT, encoding="utf-8")
    link = root / "link.txt"
    os.symlink(corpus_file, link)
    client = Client("--root", str(root), "--allow-write")
    client.handshake()
    for path in (str(corpus_file), str(root / ".." / corpus_file.name), str(link), "relative.txt"):
        reply = client.tool("open_corpus", kind="files", paths=[path])
        assert reply["result"]["isError"] is True, path
    ok = client.tool("open_corpus", kind="files", paths=[str(inside)])
    assert "corpus_id" in ok["result"]["structuredContent"]
    assert client.finish()[0] == 0


def test_no_root_refuses_to_start():
    proc = subprocess.run([sys.executable, "-m", "qwik.mcp_server"], env=PY_ENV, capture_output=True, text=True,
                          input="")
    assert proc.returncode != 0
    assert "--root" in proc.stderr and proc.stdout == ""


def test_counts_only_hides_passages_and_export_of_passages(tmp_path, corpus_file):
    client = Client("--root", str(tmp_path), "--counts-only", "--allow-write")
    client.handshake()
    names = {t["name"] for t in client.call("tools/list")["result"]["tools"]}
    assert "search_concordance" not in names and "code_concordance" not in names
    assert "word_frequency" in names and "kh_cooccurrence_network" in names and "export_result" in names
    reply = client.tool("search_concordance", corpus_id="x", term="海")
    assert reply["error"]["code"] == -32602
    client.finish()


def test_read_only_default_and_export_rules(tmp_path, corpus_file):
    read_only = Client("--root", str(tmp_path))
    read_only.handshake()
    names = {t["name"] for t in read_only.call("tools/list")["result"]["tools"]}
    assert "export_result" not in names
    read_only.finish()

    client = Client("--root", str(tmp_path), "--allow-write")
    client.handshake()
    opened = client.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    target = tmp_path / "words.csv"
    first = client.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={"top": 5},
                        path=str(target))
    assert not first["result"].get("isError"), first
    assert target.read_text(encoding="utf-8").startswith("word,frequency,documents")
    second = client.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={"top": 5},
                         path=str(target))
    assert second["result"]["isError"] is True and "overwrite" in _text(second)
    third = client.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={"top": 2},
                        path=str(target), overwrite=True)
    assert not third["result"].get("isError")
    outside = client.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={},
                          path=str(corpus_file.parent.parent / "elsewhere.csv"))
    assert outside["result"]["isError"] is True
    relative = client.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={},
                           path="words.csv")
    assert relative["result"]["isError"] is True
    client.finish()


def test_ping_is_answered_during_a_call_and_cancel_is_accepted(server, corpus_file):
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    first = server.send("tools/call", {"name": "kh_cooccurrence_network",
                                       "arguments": {"corpus_id": cid, "unit": "Sentence", "min_tf": 1,
                                                     "edges": 10, "plot_size": 400}})
    ping = server.send("ping")
    seen = []
    for _ in range(2):
        seen.append(server.read()["id"])
    assert set(seen) == {first, ping}
    cancelled = server.send("tools/call", {"name": "word_frequency", "arguments": {"corpus_id": cid}})
    server.send("notifications/cancelled", {"requestId": cancelled}, notify=True)
    assert server.call("ping")["result"] == {}


def test_unicode_survives_the_wire(server, corpus_file):
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    reply = server.tool("search_concordance", corpus_id=cid, term="沖縄県", limit=1)
    assert "沖縄県" in _text(reply)
    raw = b"".join(server.lines)
    assert "沖縄県".encode("utf-8") in raw   # raw UTF-8, not escaped


def test_unknown_and_mistyped_arguments_are_refused_by_name(server, corpus_file):
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    typo = server.tool("kh_cooccurrence_network", corpus_id=cid, edgez=3)
    assert typo["result"]["isError"] is True and "edgez" in _text(typo) and "edges" in _text(typo)
    wrong_type = server.tool("word_frequency", corpus_id=cid, top="ten")
    assert wrong_type["result"]["isError"] is True and "top" in _text(wrong_type)
    inner = server.tool("export_result", corpus_id=cid, tool="word_frequency", arguments={"topp": 3},
                        path=str(corpus_file.parent / "out.csv"))
    assert inner["result"]["isError"] is True and "topp" in _text(inner)


def test_word_frequency_reports_the_part_of_speech_filter(server, corpus_file):
    opened = server.tool("open_corpus", kind="files", paths=[str(corpus_file)])
    cid = opened["result"]["structuredContent"]["corpus_id"]
    data = server.tool("word_frequency", corpus_id=cid, top=500)["result"]["structuredContent"]
    assert data["pos_source"] == "default" and "は" not in {row["word"] for row in data["rows"]}
    everything = server.tool("word_frequency", corpus_id=cid, top=500, pos="all")
    assert everything["result"]["structuredContent"]["pos_source"] == "all"
