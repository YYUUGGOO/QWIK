"""MeCab's tagger is not thread-safe. Each thread must tokenise with its own tagger, so parallel
work gives exactly the serial result (two parallel jobs sharing one tagger gave wrong counts)."""

from __future__ import annotations

import threading

import pytest

import kwic_pdf_gui as g
from qwik_patch import patch_global

TEXTS = [
    "沖縄県立図書館で本を読んだ。子犬が寝て、小鳥が歌う。",
    "政府は新しい法律を決めた。東京の天気は今日も晴れだった。",
    "国際連合の総会で、気候変動に関する新たな合意が示された。各国の代表は、今後の対策を議論した。",
    "選挙管理委員会は投票所の運営について発表した。有権者は早めに投票に行くよう呼びかけられている。",
] * 60


@pytest.fixture()
def real_tagger(monkeypatch):
    pytest.importorskip("fugashi")
    pytest.importorskip("ipadic")
    patch_global(monkeypatch, "FUGASHI_TAGGER", None)
    if g.get_fugashi_tagger() is None:
        pytest.skip("fugashi/IPADIC unavailable")


def _words(tagger, text):
    return [(node.surface, node.feature[0] if node.feature else "") for node in tagger(text)]


def test_each_thread_gets_its_own_tagger_and_keeps_it(real_tagger):
    seen = {}

    def work(name):
        first = g.get_fugashi_tagger()
        second = g.get_fugashi_tagger()
        assert first is second  # one tagger per thread, reused
        seen[name] = first

    threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(seen) == 8
    assert len({id(tagger) for tagger in seen.values()}) == 8  # no tagger is shared between threads


def test_parallel_tokenising_equals_the_serial_result(real_tagger):
    serial = [_words(g.get_fugashi_tagger(), text) for text in TEXTS]
    results = {}

    def job(index):
        tagger = g.get_fugashi_tagger()
        results[index] = [_words(tagger, text) for text in TEXTS]

    threads = [threading.Thread(target=job, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for index, got in results.items():
        assert got == serial, f"thread {index} differs from the serial result"


def test_unavailable_and_patched_taggers_behave_as_before(monkeypatch):
    patch_global(monkeypatch, "FUGASHI_TAGGER", False)
    assert g.get_fugashi_tagger() is None
    sentinel = object()
    patch_global(monkeypatch, "FUGASHI_TAGGER", sentinel)
    assert g.get_fugashi_tagger() is sentinel


def test_parallel_word_tables_equal_the_serial_table(real_tagger, tmp_path):
    """The whole path a KH network worker takes (units, unknown words, word table), run in several threads."""
    from qwik import khwords as kw

    sentences = [
        "沖縄県立図書館で本を読んだ。子犬が寝て、小鳥が歌う。",
        "政府は新しい法律を決めた。東京の天気は今日も晴れだった。",
        "国際連合の総会で、気候変動に関する新たな合意が示された。各国の代表は、今後の対策を議論した。",
        "選挙管理委員会は投票所の運営について発表した。有権者は早めに投票に行くよう呼びかけられている。",
    ]
    body = "\n".join(
        f"<H1>第{i}章</H1>\n<H2>節{i}</H2>\n" + "".join(sentences[(i + j) % len(sentences)] for j in range(12))
        for i in range(120)
    )
    path = tmp_path / "corpus.txt"
    path.write_text(body, encoding="utf-8")
    pages = g.build_heading_units(path)

    def table():
        units = g.kh_network_units(pages, "H2", [], [])
        units = kw.apply_unknown_words(units, kw.make_unknown_checker(g.get_fugashi_tagger()))
        word_table = kw.build_word_table(units, kw.default_pos_names(), 1, None, 1, None)
        return list(word_table.names), word_table.tf.tolist()

    serial = table()
    assert serial[0]
    results = {}

    def job(index):
        results[index] = table()

    threads = [threading.Thread(target=job, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for index, got in results.items():
        assert got == serial, f"thread {index} differs from the serial table"
