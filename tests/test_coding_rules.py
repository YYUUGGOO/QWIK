"""KH Coder-compatible coding rules: codebook formats, the condition language,
unit model, GUI integration (code KWIC, code frequency, project round trip,
background events) and performance / brute-force checks."""

import itertools
import queue
import random
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import kwic_pdf_gui as gui
from qwik_patch import patch_global
from kwic_pdf_gui import KWICApp
from qwik import coding as qc
from qwik.coding import CodingRuleError, CodingUnit, compile_codebook, parse_codebook_file

RealCodeFrequencyWindow = gui.CodeFrequencyWindow


# ----------------------------------------------------------------- helpers


def w(surface, lemma=None, pos1="名詞", pos2="一般", pos3="", conj_form="", **extra):
    """A synthetic token record in the shape the GUI produces."""
    lemma = surface if lemma is None else lemma
    pos_raw = ",".join(part for part in (pos1, pos2, pos3) if part)
    record = {
        "surface": surface,
        "lemma": lemma,
        "normalized": lemma.casefold(),
        "pos1": pos1,
        "pos2": pos2,
        "pos3": pos3,
        "pos4": "",
        "pos_raw": pos_raw,
        "pos_kh": gui.normalize_pos(pos1, pos2),
        "conj_form": conj_form,
        "conj_type": "",
        "script": "other",
    }
    record.update(extra)
    return record


def unit_of(*items, number=1, **kwargs):
    """Build a CodingUnit from word records and literal text.

    A string item is literal text (punctuation or spaces). The item "。" starts a
    new sentence and "\\n\\n" a new paragraph, so sentence/paragraph ids can be tested.
    """
    text = ""
    records = []
    spans = []
    sentence = paragraph = 0
    sentence_ids = []
    paragraph_ids = []
    for item in items:
        if isinstance(item, str):
            text += item
            if item == "。":
                sentence += 1
            if item == "\n\n":
                paragraph += 1
                sentence += 1
            continue
        start = len(text)
        text += item["surface"]
        records.append(item)
        spans.append((start, len(text)))
        sentence_ids.append(sentence)
        paragraph_ids.append(paragraph)
    return CodingUnit(
        number=number,
        text=text,
        records=records,
        spans=spans,
        sentence_ids=sentence_ids,
        paragraph_ids=paragraph_ids,
        **kwargs,
    )


def value(condition, unit, extra=None):
    codes = {"X": [condition]}
    codes.update(extra or {})
    return compile_codebook(codes).evaluate(unit)["X"]


def letters_unit(sequence):
    """Single-letter records with one character each (spans are unique and adjacent)."""
    return unit_of(*[w(letter, letter) for letter in sequence])


def make_page(path, raw, *, unit_type="Page", page=1, headings=None, reference=True, title="Coding source"):
    text = gui.normalize_text(raw)
    return gui.make_text_unit(
        path,
        "pdf" if str(path).endswith(".pdf") else "txt",
        unit_type,
        page,
        text,
        page=page,
        headings=headings or {},
        title=title,
        reference_start=gui.find_reference_start(raw, text) if reference else None,
    )


class FakeVar:
    def __init__(self, value=""):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class FakeWidget:
    def configure(self, **_kwargs):
        pass


class FakeTree:
    def get_children(self):
        return ()

    def delete(self, *_items):
        pass


class StubApp:
    """Holds the state the codebook and search methods read; Tk variables are created on demand."""

    def __init__(self, pages=None):
        self.pages = list(pages or [])
        self.pdf_paths = []
        self.missing_paths = []
        self.project_generation = 0
        self.project_path = None
        self.results = []
        self.tree_result_indexes = {}
        self.codebook_path = None
        self.codes = {}
        self.codebook_format = "list"
        self.join_rules = []
        self.exclude_words = gui.normalize_wordlist([])
        self.variant_dictionary = {}
        self.bibtex_path = None
        self.bib_entries = []
        self.bib_matches = {}
        self.metadata_overrides = {}
        self.variant_dictionary_path = None
        self.txt_parse_settings = {}
        self.join_rules_path = None
        self.exclude_words_path = None
        self.kwic_pos_filter = list(gui.POS_CATEGORIES)
        self.cooc_pos_filter = list(gui.DEFAULT_COOCCURRENCE_POS)
        self.termfreq_pos_filter = list(gui.DEFAULT_TERM_FREQUENCY_POS)
        self.analysis_running = False
        self.indexing = False
        self.events = queue.Queue()
        self.code_combo = FakeWidget()
        self.tree = FakeTree()
        self.stop_calls = 0
        self.status_var = FakeVar()

    def __getattr__(self, name):
        if name.endswith("_var"):
            var = FakeVar(0 if name.endswith(("_size_var",)) else "")
            self.__dict__[name] = var
            return var
        raise AttributeError(name)

    def start_busy(self):
        pass

    def stop_busy(self):
        self.stop_calls += 1

    def after(self, _ms, _func):
        pass

    def analysis_pages(self):
        return list(self.pages)

    def analysis_title(self):
        return "Test analysis"


for _name in (
    "refresh_action_states",
    "_need_flags",
    "_state_fingerprint",
    "show_page",
    "apply_metadata_overrides",
    "_metadata_override_for",
    "apply_bib_matches",
    "_assign_bib_matches",
    "refresh_source_view",
    "document_metadata_rows",
    "clear_index",
    "_clear_results",
    "_add_paths",
    "perform_search",
    "load_codes_from_path",
    "add_vocabulary_word_to_codebook",
    "_code_frequency_worker",
    "_process_events",
    "new_project",
    "open_project",
    "save_project",
    "show_code_frequency",
    "run_code_search",
):
    setattr(StubApp, _name, getattr(KWICApp, _name))


def code_kwargs(code_name, **overrides):
    kwargs = {
        "code_name": code_name,
        "context_chars": 20,
        "context_mode": "Characters",
        "analysis_unit": "Page",
        "kwic_target": "raw text",
        "kwic_mode": "Literal",
        "kwic_match_mode": "literal",
        "kwic_sort": "document order",
        "exclude_references": False,
        "join_rules": [],
        "offset": 0,
        "limit": None,
    }
    kwargs.update(overrides)
    return kwargs


@pytest.fixture
def dialogs(monkeypatch):
    mock = MagicMock()
    mock.filedialog = MagicMock()  # the file dialog module the app sees; tests set its answers
    patch_global(monkeypatch, "messagebox", mock)
    patch_global(monkeypatch, "filedialog", mock.filedialog)
    patch_global(monkeypatch, "CodeFrequencyWindow", MagicMock())
    return mock


# ----------------------------------------------------------------- A. codebook formats


def test_rules_format_joins_lines_ignores_blank_and_comment_lines():
    text = "# a comment\n*Friends\n\n友人\n# inside a code\nor 友達\n*Name with spaces\n卒業論文\n"
    codebook = parse_codebook_file(text)
    assert codebook.format == "rules"
    assert codebook.codes == {"Friends": ["友人 or 友達"], "Name with spaces": ["卒業論文"]}


def test_whitespace_collapses_outside_quotes_only():
    text = "*A\n\"two  spaces\"   or   '  kept  '\n"
    assert parse_codebook_file(text).codes == {"A": ["\"two  spaces\" or '  kept  '"]}


def test_existing_list_format_example_is_still_a_list():
    text = "# location\n沖縄, 琉球\n* language\nJapanese\n"
    codebook = parse_codebook_file(text)
    assert codebook.format == "list"
    assert codebook.codes == {"location": ["沖縄", "琉球"], "language": ["Japanese"]}
    assert qc.detect_codebook_format("# only\n沖縄\n") == "list"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("*A\nJapanese\n", "rules"),  # one line, no comma, no notation
        ("*A\n友人 or 友達\n", "rules"),  # notation decides
        ("*A\n沖縄, 琉球\n", "list"),  # a comma and no notation
        ("*A\n沖縄, 琉球\n*B\n東京\n", "list"),  # comma without notation
        ("*A\n沖縄\n東京\n*B\n大阪\n", "list"),  # a code with more than one condition line
    ],
)
def test_detection(text, expected):
    assert qc.detect_codebook_format(text) == expected


def test_list_without_star_line_is_list():
    assert qc.detect_codebook_format("#A\n沖縄, 琉球\n") == "list"
    # Without a * line the file is the unchanged word-list format, whose own error is a ValueError.
    with pytest.raises(ValueError, match="Terms before first"):
        parse_codebook_file("友人\n")


def test_two_headers_with_the_same_name_are_rules_so_the_duplicate_is_reported():
    assert qc.detect_codebook_format("*A\n友人\n*A\n友達\n") == "rules"


@pytest.mark.parametrize(
    "text, fragments",
    [
        ("*\n友人\n", ["Line 1", "empty code name"]),
        ("*A\n友人\n*A\n友達\n", ["duplicate", "'A'", "Line 3"]),
        ("*A\n# only a comment\n*B\n友人\n", ["'A'", "no condition", "Line 1"]),
        ("*A\n友人 or\n", ["'A'", "Line 1", "end of condition"]),
        ("*A\n友人 友達\n", ["'A'", "Line 1", "missing operator", "友人", "友達"]),
    ],
)
def test_codebook_errors_name_code_and_line(text, fragments):
    with pytest.raises(CodingRuleError) as info:
        parse_codebook_file(text)
    assert isinstance(info.value, ValueError)
    for fragment in fragments:
        assert fragment in str(info.value)


def test_compile_reports_unknown_reference_and_cycles_with_code_name():
    with pytest.raises(CodingRuleError, match="'Alpha'.*'Ghost'"):
        compile_codebook({"Alpha": ["<*Ghost>"]})
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"A": ["<*B>"], "B": ["<*C>"], "C": ["<*A>"]})
    assert "'A'" in str(info.value) and "'B'" in str(info.value) and "'C'" in str(info.value)


def test_compile_reports_first_syntax_error_with_code_name():
    with pytest.raises(CodingRuleError, match="'Bad'"):
        compile_codebook({"Good": ["友人"], "Bad": ["友人 ｜ 友達"]})


# ----------------------------------------------------------------- B. condition language


def test_bars_and_words_are_operators_and_quotes_make_literal_words():
    unit = unit_of(w("友人"), "と", w("友達"), "が", w("and"))
    assert value("友人 or 友達", unit) == 1
    assert value("友人 | 友達", unit) == 1
    assert value("友人 & 友達", unit) == 1
    assert value('"and"', unit) == 1
    assert value('"or"', unit) == 0
    assert value("友人 and not 友達", unit) == 0
    assert value("友人 &! 友達", unit) == 0
    assert value("友人 |! 友達", unit) == 1
    assert value("友人 or not 友達", unit) == 1


def test_precedence_and_left_associativity():
    unit = unit_of(w("a", "a"), w("b", "b"))
    # and binds tighter than or: (a & c) | b -> true
    assert value("a & x | b", unit) == 1
    # "!" is SQL's high-precedence NOT: (! a) >= 2 compares the negation with 2
    assert value("! a >= 2", unit) == 0
    assert value("! a >= 1", unit) == 0
    # "not" is SQL's NOT, looser than comparisons: not (a >= 2)
    assert value("not a >= 2", unit) == 1
    assert value("not a >= 1", unit) == 0
    assert value("1 + 2 * 3 == 7", unit) == 1
    assert value("(1 + 2) * 3 == 9", unit) == 1
    assert value("10 - 4 - 3 == 3", unit) == 1  # left associative
    assert value("8 / 2 / 2 == 2", unit) == 1
    assert value("1 / 0", unit) is None  # division by zero is SQL NULL


def test_friend_or_friend_is_a_rule_with_the_real_tagger(tmp_path):
    text = "友人と話した。友達も来た。"
    page = make_page(tmp_path / "friends.pdf", text)
    units = gui.coding_units([page])
    assert len(units) == 1
    assert value("友人 or 友達", units[0]) == 1
    assert value("友人 or 先生", units[0]) == 1
    assert value("友達 & 先生", units[0]) == 0


def test_word_matching_ignores_case_but_surface_is_case_sensitive():
    unit = unit_of(w("Alpha", "Alpha"), "x", w("Beta", "beta"))
    assert value("alpha", unit) == 1
    assert value("ALPHA", unit) == 1
    assert value("beta", unit) == 1
    assert value("alpha=>Alpha", unit) == 1
    assert value("alpha=>alpha", unit) == 0


def test_pos_names_use_the_kh_table_with_the_real_tagger(tmp_path):
    page = make_page(tmp_path / "pos.pdf", "勉強した論文を読んだ。")
    unit = gui.coding_units([page])[0]
    records = {record["surface"]: record for record in unit.records}
    assert qc.kh_pos(records["勉強"]) == "サ変名詞"
    assert qc.kh_pos(records["論文"]) == "名詞"
    assert value("勉強-->サ変名詞", unit) == 1
    # 名詞 is exact: サ変名詞 is not part of it
    assert value("勉強-->名詞", unit) == 0
    assert value("論文-->名詞", unit) == 1
    assert value("論文-->Noun", unit) == 1  # English alias matches the KH Noun of Japanese nouns
    assert value("読ん-->動詞", unit) == 0


def test_pos_matching_table_and_fallbacks():
    assert qc.kh_pos(w("学校", pos1="名詞", pos2="一般", lemma="学校")) == "名詞"
    assert qc.kh_pos(w("ある", pos1="名詞", pos2="一般", lemma="ある")) == "名詞B"
    assert qc.kh_pos(w("の", pos1="名詞", pos2="一般", lemma="の")) == "名詞B"
    assert qc.kh_pos(w("山", pos1="名詞", pos2="固有名詞", pos3="地域")) == "地名"
    assert qc.kh_pos(w("田中", pos1="名詞", pos2="固有名詞", pos3="人名")) == "人名"
    assert qc.kh_pos(w("大学", pos1="名詞", pos2="固有名詞", pos3="組織")) == "組織名"
    assert qc.kh_pos(w("ない", pos1="助動詞", pos2="", lemma="ない")) == "否定助動詞"
    assert qc.kh_pos(w("えー", pos1="感動詞", pos2="")) == "感動詞"
    assert qc.kh_pos(w("書く", pos1="動詞", pos2="自立", lemma="書く")) == "動詞"
    assert qc.kh_pos(w("する", pos1="動詞", pos2="自立", lemma="する")) == "動詞B"
    assert qc.kh_pos(w("ゆく", pos1="動詞", pos2="自立", lemma="ゆく")) == "動詞B"
    assert qc.kh_pos(w("いる", pos1="形容詞", pos2="非自立", lemma="いる")) == "形容詞（非自立）"
    assert qc.kh_pos(w("ない", pos1="形容詞", pos2="自立", lemma="ない")) == "形容詞B"
    assert qc.kh_pos(w("そう", pos1="副詞", pos2="一般", lemma="そう")) == "副詞B"
    assert qc.kh_pos(w("x", pos1="記号", pos2="一般")) == "その他"
    # a name that is not a KH name falls back to the POS strings of the record
    record = w("x", pos1="記号", pos2="一般")
    assert qc.pos_matches(record, "記号")
    assert qc.pos_matches(record, "一般")
    assert not qc.pos_matches(record, "名詞")
    # half-width parentheses are accepted for 形容詞（非自立）
    assert qc.pos_matches(w("いる", pos1="形容詞", pos2="非自立", lemma="いる"), "形容詞(非自立)")
    # English tags
    assert qc.kh_pos({"pos1": "NNP"}) == "ProperNoun"
    assert qc.kh_pos({"pos1": "NNS"}) == "Noun"
    assert qc.kh_pos({"pos1": "WDT"}) == "W"


def test_conjugation_form_matches_exactly_on_form_or_raw_tag():
    unit = unit_of(w("書い", "書く", pos1="動詞", pos2="自立", conj_form="連用形"))
    assert value("書く->連用形", unit) == 1
    assert value("書く->連用", unit) == 0
    assert value("書く->動詞,自立", unit) == 1


def test_word_with_pos_conjugation_and_surface_combinations():
    unit = unit_of(w("書い", "書く", pos1="動詞", pos2="自立", conj_form="連用形"))
    assert value("書く-->動詞->連用形", unit) == 1
    assert value("書く-->動詞=>書い", unit) == 1
    assert value("書く-->動詞=>書く", unit) == 0
    assert value("書く-->動詞->連用形=>書い", unit) == 1


def test_quotes_spaces_strings_and_code_names_with_spaces():
    unit = unit_of(w("Chapter I", "Chapter I"), "。", "the cat said 'hello there' to me", w("x", "x"))
    assert value("'hello there'", unit) == 1
    assert value("'hello there' & 'to me'", unit) == 1
    assert value("'cat' | 'dog'", unit) == 1
    assert value('"a""b"', unit) == 0
    assert value('"x"', unit) == 1
    assert value("'the cat' + 1", unit) == 2  # string count plus number
    assert value("'xyz'", unit) == 0  # string must match exactly
    codes = {"Chapter one": ["'hello there'"]}
    assert value("<*Chapter one>", unit, extra=codes) == 1
    assert value("<*Chapter one> & 'nothere'", unit, extra=codes) == 0


def test_string_count_is_non_overlapping_and_case_insensitive():
    unit = unit_of("Aaa aa AA")
    # a string counts sentences that contain it, not occurrences
    assert value("'aa'", unit) == 1
    assert value("'AA' + 'aa'", unit) == 2


def test_variable_conditions_match_normalised_and_case_insensitively():
    unit = unit_of(w("x", "x"), variables={"Heading1": "Chapter I", "Heading2": "Methods", "Title": "Lost Paper"})
    assert value('"<>Heading1->chapter   i"', unit) == 1
    assert value('"<>見出し1->Chapter I"', unit) == 1
    assert value('"<>Heading1->Chapter II"', unit) == 0
    assert value('"<>Title->Lost Paper" & x', unit) == 1
    assert value("<>Heading2-->Methods", unit) == 1
    assert value('<>Heading2-->"Methods"', unit) == 1


def test_variable_conditions_with_spaces_stop_before_an_operator():
    unit = unit_of(w("x", "x"), variables={"Heading1": "Chapter I"})
    assert value('"<>Heading1->Chapter I" | 友人', unit) == 1
    assert value('"<>Heading1-->Chapter I" and x', unit) == 1
    assert value('<>Heading1-->"Chapter I" | 友人', unit) == 1


def test_unknown_variable_lists_available_names_at_compile_time():
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"V": ["<>Chapter-->Intro"]})
    assert "Chapter" in str(info.value)
    for name in ("Heading1", "Heading5", "Title", "Author", "Date", "Filename"):
        assert name in str(info.value)


def test_numbers_no_lw_lc():
    unit = unit_of(w("a", "a"), "、", w("b", "b"), number=7)
    assert value("No. == 7", unit) == 1
    # lw counts the tokens and the punctuation "、"; lc counts characters, without whitespace
    assert value("lw == 3", unit) == 1
    assert value("lc == 3", unit) == 1
    assert value("lc >= 3 & lw < 3", unit) == 0
    assert value("1", unit) == 1
    assert value("0", unit) == 0


def test_phrase_requires_consecutive_positions_and_punctuation_counts():
    unit = unit_of(w("graduation"), ", ", w("thesis"), " ", w("graduation"), " ", w("thesis"))
    assert value("graduation+thesis", unit) == 1
    assert value("graduation+thesis+graduation", unit) == 0
    tight = unit_of(w("graduation"), ",", w("thesis"))
    assert value("graduation+thesis", tight) == 0


def test_punctuation_counts_as_words_for_positions():
    unit = unit_of(w("a", "a"), "、、", w("b", "b"))
    assert unit.positions == [0, 3]
    gap_free = unit_of(w("a", "a"), " ", w("b", "b"))
    assert gap_free.positions == [0, 1]


def _near_unit(distance_between_a_and_b):
    """a at position 0, b after the given number of words."""
    items = [w("a", "a")] + [w(f"f{index}", f"f{index}") for index in range(distance_between_a_and_b - 1)]
    items.append(w("b", "b"))
    return unit_of(*items)


def test_near_default_distance_is_ten_exactly():
    assert value("near(a-b)", _near_unit(10)) == 1
    assert value("near(a-b)", _near_unit(11)) == 0
    assert value("near(a-b)[15]", _near_unit(15)) == 1
    assert value("near(a-b)[15]", _near_unit(16)) == 0
    assert value("near(a-b)[0]", _near_unit(200)) == 1


def test_near_any_order_and_three_members():
    unit = unit_of(w("c", "c"), w("x", "x"), w("b", "b"), w("a", "a"))
    assert value("near(a-b-c)", unit) == 1
    # distance is per step between newly found members: c-b is 2, b-a is 1
    assert value("near(a-b-c)[2]", unit) == 1
    assert value("near(a-b-c)[1]", unit) == 0
    assert value("near(a-b-c)[3]", unit) == 1
    assert value("seq(a-b-c)", unit) == 0  # wrong order
    ordered = unit_of(w("a", "a"), w("x", "x"), w("b", "b"), w("y", "y"), w("c", "c"))
    assert value("seq(a-b-c)", ordered) == 1
    assert value("seq(a-b-c)[1]", ordered) == 0
    assert value("seq(a-b-c)[2]", ordered) == 1


def test_seq_distance_is_per_link_and_seq_one_equals_phrase():
    chain = unit_of(*[w(letter, letter) for letter in "abcd"])
    assert value("seq(a-b-c-d)[1]", chain) == 1
    assert value("a+b+c+d", chain) == 1
    unit = unit_of(w("a", "a"), w("x", "x"), w("x2", "x2"), w("c", "c"))
    assert value("seq(a-c)[1]", unit) == 0
    assert value("seq(a-c)[3]", unit) == 1  # c is 3 positions after a
    assert value("seq(a-c)[2]", unit) == 0
    unit2 = unit_of(w("a", "a"), w("b", "b"))
    assert value("seq(a-b)[1]", unit2) == value("a+b", unit2) == 1


def test_seq_first_member_must_come_first():
    unit = unit_of(w("b", "b"), w("a", "a"))
    assert value("seq(a-b)", unit) == 0
    assert value("near(a-b)", unit) == 1


def test_near_and_seq_members_are_word_specs_and_checked_at_compile():
    with pytest.raises(CodingRuleError, match="at least two"):
        compile_codebook({"N": ["near(a)"]})
    with pytest.raises(CodingRuleError, match="appears twice"):
        compile_codebook({"N": ["near(a-a)"]})
    with pytest.raises(CodingRuleError, match="no spaces"):
        compile_codebook({"N": ["near(a - b)"]})
    with pytest.raises(CodingRuleError, match="bad option"):
        compile_codebook({"N": ["near(a-b)[xyz]"]})


def test_near_sentence_and_paragraph_scopes_with_real_tagger(tmp_path):
    page = make_page(tmp_path / "scope.pdf", "友人が来た。友達が帰った。友人と友達が話した。")
    unit = gui.coding_units([page])[0]
    # Starts at tokens 0, 1 and 2 each find the other word: 3. [b] keeps only the start in the
    # last sentence (友人 and 友達 are together there); [d] sees one paragraph, so it is 3 again.
    assert value("near(友人-友達)", unit) == 3
    assert value("near(友人-友達)[b]", unit) == 1
    assert value("near(友人-友達)[b0]", unit) == 1
    assert value("near(友人-友達)[d]", unit) == 3
    split = make_page(tmp_path / "scope2.pdf", "友人が来た。友達が帰った。")
    split_unit = gui.coding_units([split])[0]
    assert value("near(友人-友達)[b]", split_unit) == 0
    assert value("near(友人-友達)[b0]", split_unit) == 0
    assert value("near(友人-友達)[d]", split_unit) == 1


def test_paragraph_and_sentence_scopes_on_explicit_structure():
    same_sentence = unit_of(w("a", "a"), " ", w("b", "b"), "。")
    assert value("near(a-b)[b]", same_sentence) == 1
    split_sentence = unit_of(w("a", "a"), "。", w("b", "b"))
    assert value("near(a-b)[b]", split_sentence) == 0
    assert value("near(a-b)[b0]", split_sentence) == 0
    assert value("near(a-b)[d]", split_sentence) == 1  # same paragraph
    split_paragraph = unit_of(w("a", "a"), "\n\n", w("b", "b"))
    assert value("near(a-b)[d]", split_paragraph) == 0
    assert value("near(a-b)[d0]", split_paragraph) == 0
    assert value("near(a-b)", split_paragraph) == 1


def test_negation_and_matches_spans():
    text_unit = unit_of(w("友人"), "と", w("友達"), "が", w("先生"))
    book = compile_codebook({"Pos": ["友人 | 友達"], "Neg": ["! 先生"], "Mixed": ["友人 & ! 先生"]})
    assert book.matches("Pos", text_unit) == [(0, 2, "友人"), (3, 5, "友達")]
    assert book.matches("Neg", text_unit) == []
    assert book.matches("Mixed", text_unit) == []  # 先生 is present, so the negation fails
    no_teacher = unit_of(w("友人"), "と", w("友達"))
    assert book.matches("Mixed", no_teacher) == [(0, 2, "友人")]


def test_matches_follow_code_references_and_skip_negation():
    unit = unit_of(w("友人"), "、", w("友達"), "、", w("先生"))
    book = compile_codebook({"Friends": ["友人 | 友達"], "Teacher": ["先生"], "Ref": ["<*Friends> & ! <*Teacher>"], "RefPos": ["<*Friends>"]})
    assert book.matches("Ref", unit) == []  # the teacher is present, so the negation fails
    assert book.matches("RefPos", unit) == [(0, 2, "友人"), (3, 5, "友達")]
    assert book.applies(unit) == {"Friends", "Teacher", "RefPos"}


def test_matches_merge_overlaps_to_the_longest_and_sort():
    unit = unit_of(w("a", "a"), w("b", "b"), w("c", "c"))
    # a+b (0-2) contains b (1-2): the longer one is kept. seq(b-c)[1] adds c (2-3), which touches but does not overlap.
    book = compile_codebook({"M": ["a+b | b", "seq(b-c)[1]"]})
    assert book.matches("M", unit) == [(0, 2, "a+b"), (2, 3, "c")]


def test_matches_of_a_code_that_does_not_apply_is_empty():
    unit = unit_of(w("x", "x"))
    book = compile_codebook({"A": ["友人"]})
    assert book.matches("A", unit) == []
    with pytest.raises(KeyError):
        book.matches("Missing", unit)


def test_join_records_in_units_are_positions_consistent():
    unit = unit_of(w("graduation"), ", ", w("thesis"))
    assert unit.positions == [0, 2]


def test_thread_safety_same_result_from_several_threads():
    unit = unit_of(*[w(letter, letter) for letter in "abcab" * 40])
    book = compile_codebook({"N": ["near(a-b)[2]"], "S": ["seq(a-b-c)"], "P": ["a+b"]})
    expected = book.evaluate(unit)
    results = []

    def worker():
        results.append(book.evaluate(unit))

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [expected] * 6


def test_quote_rule_word_round_trips_through_the_parser():
    for word in ("and", "or", "not", "2020", "lw", "Chapter I", "A+B", "友人", "to-do"):
        quoted = qc.quote_rule_word(word)
        assert value(quoted, unit_of(w(word, word))) == 1, word


# ----------------------------------------------------------------- C. GUI: units, KWIC, frequency


def test_coding_units_cut_references_and_drop_empty_units(tmp_path):
    source = tmp_path / "paper.pdf"
    body = make_page(source, "友人と話した。")
    references = make_page(source, "参考文献\n友人の本")
    units = gui.coding_units([body, references], exclude_references=True)
    assert [unit.number for unit in units] == [1]
    assert "参考" not in units[0].text
    # With references included the second unit is kept.
    all_units = gui.coding_units([body, references], exclude_references=False)
    assert [unit.number for unit in all_units] == [1, 2]


def test_join_rules_merge_records_in_coding_units_and_keep_first_pos(tmp_path):
    page = make_page(tmp_path / "join.pdf", "新 聞を読んだ。新聞を買った。")
    rules = [(("新", "聞"), "新聞")]
    units = gui.coding_units([page], join_rules=rules)
    unit = units[0]
    joined = [record for record in unit.records if record["surface"] == "新聞"]
    assert joined and joined[0]["lemma"] == "新聞"
    span = unit.spans[unit.records.index(joined[0])]
    assert span is not None and unit.text[span[0] : span[1]] == "新 聞"
    # Both occurrences ("新 聞" and "新聞") are counted as the joined word.
    assert value("新聞", unit) == 2
    pairs = gui.joined_token_pairs(page, rules)
    assert [token for token, _pos in pairs].count("新聞") == 2


def test_join_rules_do_not_cross_punctuation(tmp_path):
    page = make_page(tmp_path / "join2.pdf", "新、聞です。")
    groups = gui.join_record_groups(page.text, gui.unit_token_records(page), [(("新", "聞"), "新聞")])
    assert all(joined is None for joined, _start, _end in groups)


def test_code_kwic_rows_for_positive_and_negative_only_codes(tmp_path):
    page = make_page(tmp_path / "kwic.pdf", "友人と話した。友達も来た。彼は無実だ。")
    app = StubApp(pages=[page])
    app.codes = {"Friends": ["友人 or 友達"], "NotGuilty": ["! 有罪"]}
    app.codebook_format = "rules"
    rows, has_more, label = KWICApp.perform_search(app, "code", code_kwargs("Friends", context_chars=3))
    assert has_more is False
    assert [row["keyword"] for row in rows] == ["友人", "友達"]
    assert all(row["code"] == "Friends" for row in rows)
    assert [row["search_term"] for row in rows] == ["友人", "友達"]
    assert rows[0]["left"] == "" and rows[0]["right"].startswith("と話")
    assert "Friends" in label

    rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("NotGuilty", context_chars=5))
    assert len(rows) == 1
    assert rows[0]["keyword"] == "" and rows[0]["left"] == ""
    assert rows[0]["right"] == "友人と話した"[:0] + rows[0]["right"]
    assert rows[0]["right"].startswith("友人と話")
    assert rows[0]["code"] == "NotGuilty"


def test_code_kwic_paging_and_sorting(tmp_path):
    page = make_page(tmp_path / "many.pdf", "友人。友人。友人。友人。友人。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    page_one, has_more, _ = KWICApp.perform_search(app, "code", code_kwargs("F", offset=0, limit=2))
    page_two, has_more_two, _ = KWICApp.perform_search(app, "code", code_kwargs("F", offset=2, limit=2))
    page_three, has_more_three, _ = KWICApp.perform_search(app, "code", code_kwargs("F", offset=4, limit=2))
    assert has_more is True and has_more_two is True and has_more_three is False
    assert len(page_one) == len(page_two) == 2 and len(page_three) == 1


def test_code_kwic_rules_exclude_references_and_join_rules(tmp_path):
    source = tmp_path / "refs.pdf"
    body = make_page(source, "友人と話した。")
    refs = make_page(source, "友人と話した。\n参考文献\n友人の本")
    app = StubApp(pages=[body, refs])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    everything, _, _ = KWICApp.perform_search(app, "code", code_kwargs("F", exclude_references=False))
    assert len(everything) == 3  # body, and the text before and after the reference heading
    rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("F", exclude_references=True))
    assert len(rows) == 2  # the hit after the reference heading is excluded


def test_code_frequency_table_units_percent_no_code_and_total(tmp_path):
    pages = [
        make_page(tmp_path / f"d{index}.pdf", text, title=f"Doc {index}")
        for index, text in enumerate(["友人。", "友達。", "何もない。"])
    ]
    units = gui.coding_units(pages)
    compiled = compile_codebook({"Friends": ["友人 | 友達"], "Rare": ["先生"]})
    table = qc.code_unit_table(units, ["Friends", "Rare"], compiled.evaluate)
    assert table.total_units == 3
    assert table.unit_counts["Friends"] == 2
    assert table.percent(table.unit_counts["Friends"]) == pytest.approx(200 / 3)
    assert table.unit_counts["Rare"] == 0
    assert table.no_code_units == 1
    assert table.percent(table.no_code_units) == pytest.approx(100 / 3)
    assert table.document_units[pages[0].pdf]["Friends"] == 1


def test_code_frequency_list_format_counts_hits_and_applies_on_any_hit(tmp_path):
    page = make_page(tmp_path / "lists.pdf", "沖縄県の沖縄。Alpha alpha.")
    units = gui.coding_units([page], tokenize=False)
    table = qc.code_unit_table(units, ["Place", "Word", "Nothing"], gui.code_term_hit_counter({"Place": ["沖縄"], "Word": ["alpha"], "Nothing": ["zzz"]}))
    assert table.unit_counts["Place"] == 1 and table.hit_counts["Place"] == 2
    assert table.hit_counts["Word"] == 2 and table.unit_counts["Word"] == 1
    assert table.no_code_units == 0 and table.unit_counts["Nothing"] == 0


def test_code_frequency_window_csv_and_rows(tmp_path, dialogs, monkeypatch):
    # The window needs Tk; check the pure export logic through a bare object with the same methods.
    table = qc.code_unit_table(
        [CodingUnit(number=1, text="友人", records=[], document="D")],
        ["A"],
        lambda unit: {"A": 1},
    )
    window = types.SimpleNamespace(
        table=table,
        code_names=["A"],
        codebook_format="rules",
        is_list=False,
        _sorted_codes=lambda: ["A"],
        _percent=lambda count: f"{table.percent(count):.2f}%",
        _percent_number=lambda count: f"{table.percent(count):.2f}",
        _document_counts=lambda document: table.document_units.get(document, {}),
    )
    written = []
    monkeypatch.setattr(dialogs.filedialog, "asksaveasfilename", MagicMock(return_value=str(tmp_path / "out.csv")), raising=False)
    RealCodeFrequencyWindow.export_totals_csv(window)
    text = (tmp_path / "out.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "code,units,percent"
    assert text.splitlines()[1] == "A,1,100.00"
    assert text.splitlines()[2] == "#no code,0,0.00"
    assert text.splitlines()[3] == "N of units,1,100.00"


def test_background_code_frequency_worker_event_and_stale_generation(tmp_path, dialogs):
    page = make_page(tmp_path / "bg.pdf", "友人と話した。")
    app = StubApp(pages=[page])
    app.project_generation = 3
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    app.analysis_running = True
    app._code_frequency_worker([page], "Title", {"F": ["友人"]}, "rules", False, [], 3)
    name, title, table, names, fmt, generation, error = app.events.get_nowait()
    assert (name, title, names, fmt, generation, error) == ("code_frequency_done", "Title", ["F"], "rules", 3, None)
    assert table.unit_counts["F"] == 1

    app.events.put(("code_frequency_done", "Title", table, names, fmt, 2, None))
    app._process_events()
    assert app.analysis_running is False
    assert app.stop_calls == 1
    assert "previous project" in app.status_var.get()
    gui.CodeFrequencyWindow.assert_not_called()

    app.analysis_running = True
    app.events.put(("code_frequency_done", "Title", table, names, fmt, 3, None))
    app._process_events()
    gui.CodeFrequencyWindow.assert_called_once()
    dialogs.showerror.assert_not_called()


def test_background_worker_reports_errors_to_the_dialog(tmp_path, dialogs):
    page = make_page(tmp_path / "bad.pdf", "友人")
    app = StubApp(pages=[page])
    app.project_generation = 1
    app.analysis_running = True
    app._code_frequency_worker([page], "T", {"Bad": ["友人 ｜ 友達"]}, "rules", False, [], 1)
    event = app.events.get_nowait()
    assert event[-1] is not None
    app.events.put(event)
    app._process_events()
    dialogs.showerror.assert_called_once()
    assert app.analysis_running is False


def test_background_word_list_worker_uses_no_tagger(tmp_path, dialogs):
    page = make_page(tmp_path / "list.pdf", "沖縄の海。")
    app = StubApp(pages=[page])
    app.project_generation = 1
    app._code_frequency_worker([page], "T", {"Sea": ["海"]}, "list", False, [], 1)
    _name, _title, table, names, fmt, _generation, error = app.events.get_nowait()
    assert error is None and fmt == "list" and table.unit_counts["Sea"] == 1


# ----------------------------------------------------------------- D. GUI: codebook loading and editing


def test_load_shift_jis_rules_file_compiles_and_reports_status(tmp_path, dialogs):
    path = tmp_path / "rules.txt"
    # Shift-JIS text with some kana: the shared decoder detects Shift-JIS from kana.
    path.write_bytes("*友人\n友人 or 友達 | とても\n".encode("cp932"))
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    dialogs.showerror.assert_not_called()
    assert app.codebook_format == "rules"
    assert app.codes == {"友人": ["友人 or 友達 | とても"]}
    assert "KH Coder rules" in app.code_status_var.get()


def test_load_word_list_reports_word_lists_and_error_keeps_previous_codebook(tmp_path, dialogs):
    good = tmp_path / "list.txt"
    good.write_text("# place\n沖縄, 琉球\n", encoding="utf-8")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(good)
    assert app.codes == {"place": ["沖縄", "琉球"]}
    assert "word lists" in app.code_status_var.get()

    bad = tmp_path / "bad.txt"
    bad.write_text("*A\n友人 or\n", encoding="utf-8")
    app.load_codes_from_path(bad)
    dialogs.showerror.assert_called_once()
    assert "'A'" in dialogs.showerror.call_args[0][1]
    assert app.codes == {"place": ["沖縄", "琉球"]}
    assert app.codebook_format == "list"

    unknown = tmp_path / "unknown.txt"
    unknown.write_text("*A\n<*Ghost>\n", encoding="utf-8")
    app.load_codes_from_path(unknown)
    assert app.codes == {"place": ["沖縄", "琉球"]}
    assert "Ghost" in dialogs.showerror.call_args[0][1]


def test_add_vocabulary_word_in_rules_mode_appends_and_quotes():
    app = StubApp()
    app.codebook_format = "rules"
    app.codes = {"F": ["友人"]}
    app.code_var = FakeVar("F")
    app.add_vocabulary_word_to_codebook("友達")
    assert app.codes == {"F": ["友人 | 友達"]}
    app.add_vocabulary_word_to_codebook("and")
    assert app.codes == {"F": ['友人 | 友達 | "and"']}
    app.code_var = FakeVar("New")
    app.add_vocabulary_word_to_codebook("two words")
    assert app.codes["New"] == ['"two words"']
    compile_codebook(app.codes)


def test_add_vocabulary_word_in_list_mode_is_unchanged():
    app = StubApp()
    app.codes = {"F": ["友人"]}
    app.code_var = FakeVar("F")
    app.add_vocabulary_word_to_codebook("友達")
    assert app.codes == {"F": ["友人", "友達"]}


def test_project_round_trip_keeps_the_format_and_old_projects_load_as_list(tmp_path, dialogs, monkeypatch):
    database = tmp_path / "project.qwik"
    app = StubApp()
    app.codes = {"F": ["友人 or 友達"]}
    app.codebook_format = "rules"
    app.code_var = FakeVar("F")
    monkeypatch.setattr(dialogs.filedialog, "asksaveasfilename", MagicMock(return_value=str(database)), raising=False)
    monkeypatch.setattr(dialogs.filedialog, "askopenfilename", MagicMock(return_value=str(database)))
    app.project_path = None
    gui.save_project_db(database, {"codes": app.codes, "codebook_format": "rules", "selected_code": "F"})
    data = gui.load_project_db(database)
    assert data["codebook_format"] == "rules"
    assert data["codes"] == {"F": ["友人 or 友達"]}

    # A project written before the format existed has no codebook_format setting.
    old = tmp_path / "old.qwik"
    gui.save_project_db(old, {"codes": {"F": ["友人 or 友達"]}})
    old_data = gui.load_project_db(old)
    assert old_data["codebook_format"] == "list"


def test_open_project_warns_for_old_project_with_rule_notation(tmp_path, dialogs, monkeypatch):
    database = tmp_path / "old_rules.qwik"
    gui.save_project_db(database, {"codes": {"F": ["友人 or 友達"]}})
    monkeypatch.setattr(dialogs.filedialog, "askopenfilename", MagicMock(return_value=str(database)))
    app = StubApp()
    app.code_var = FakeVar("")
    app.open_project()
    assert app.codebook_format == "list"
    assert app.code_status_var.get() == "Reload the codebook to use KH Coder rules"


def test_open_project_restores_rules_format(tmp_path, dialogs, monkeypatch):
    database = tmp_path / "rules.qwik"
    gui.save_project_db(database, {"codes": {"F": ["友人 or 友達"]}, "codebook_format": "rules", "selected_code": "F"})
    monkeypatch.setattr(dialogs.filedialog, "askopenfilename", MagicMock(return_value=str(database)))
    app = StubApp()
    app.code_var = FakeVar("")
    app.open_project()
    assert app.codebook_format == "rules"
    assert "Reload" not in app.code_status_var.get()
    assert app.codes == {"F": ["友人 or 友達"]}


def test_new_project_resets_the_format(dialogs):
    app = StubApp()
    app.codebook_format = "rules"
    app.code_var = FakeVar("")
    app.code_status_var = FakeVar("")
    app.new_project()
    assert app.codebook_format == "list"
    assert app.codes == {}


# ----------------------------------------------------------------- E. performance and brute force


def test_near_on_twenty_thousand_occurrences_each_is_fast():
    items = []
    for index in range(40_000):
        items.append(w("a", "a") if index % 2 == 0 else w("b", "b"))
    unit = unit_of(*items)
    started = time.perf_counter()
    book = compile_codebook({"N": ["near(a-b)[3]"], "S": ["seq(a-b)[1]"]})
    result = book.evaluate(unit)
    elapsed = time.perf_counter() - started
    # near counts every start that finds its members: 39,999 starts; seq starts on each a: 20,000
    assert result["N"] == 39999
    assert result["S"] == 20000
    assert elapsed < 1.0, f"near() on 40,000 occurrences took {elapsed:.2f}s"


def perl_near(rows, wlist, max_dist, scoped):
    """Literal transcription of KH Coder's atom/near.pm check (part 2).

    ``rows`` are (unit, position, word, group) in token order, as hyosobun rows.
    Returns (count, set of row indexes in successful runs).
    """
    result = 0
    used = set()
    rows_count = len(rows) - len(wlist)
    for n in range(0, rows_count + 1):
        if n + 1 < len(rows) and rows[n + 1][2] == rows[n][2]:
            continue
        w_count = 0
        w_count_chk = set()
        sn = n
        pos_hb = rows[n][1]
        pos_opt = rows[n][3]
        run = []
        while sn < len(rows) and rows[sn][0] == rows[n][0]:
            if max_dist > 0 and rows[sn][1] - pos_hb > max_dist:
                break
            if scoped and pos_opt != rows[sn][3]:
                break
            if rows[sn][2] not in w_count_chk:
                w_count_chk.add(rows[sn][2])
                w_count += 1
                pos_hb = rows[sn][1]
                run.append(sn)
                if w_count >= len(wlist):
                    result += 1
                    used.update(run)
                    break
            sn += 1
    return result, used


def perl_seq(rows, wlist, max_dist, scoped):
    """Literal transcription of KH Coder's atom/sequence.pm check."""
    result = 0
    used = set()
    rows_count = len(rows) - len(wlist)
    for n in range(0, rows_count + 1):
        if rows[n][2] != wlist[0]:
            continue
        if n + 1 < len(rows) and rows[n + 1][2] == rows[n][2]:
            continue
        w_count = 0
        w_count_chk = set()
        wn = 0
        sn = n
        pos_hb = rows[n][1]
        pos_opt = rows[n][3]
        run = []
        while sn < len(rows) and rows[sn][0] == rows[n][0]:
            if max_dist > 0 and rows[sn][1] - pos_hb > max_dist:
                break
            if scoped and pos_opt != rows[sn][3]:
                break
            if rows[sn][2] not in w_count_chk and rows[sn][2] == wlist[wn]:
                w_count_chk.add(rows[sn][2])
                w_count += 1
                wn += 1
                pos_hb = rows[sn][1]
                run.append(sn)
                if w_count >= len(wlist):
                    result += 1
                    used.update(run)
                    break
            sn += 1
    return result, used


def test_near_and_seq_match_the_perl_loops_on_random_sequences():
    rng = random.Random(20260)
    for _trial in range(250):
        members = list("abc")[: rng.randint(2, 3)]
        distance = rng.choice([0, 1, 2, 3, 5])
        scoped = rng.random() < 0.5
        items = []
        for _ in range(rng.randint(1, 16)):
            if rng.random() < 0.15:
                items.append("。")  # sentence break: a new sentence id
            else:
                letter = rng.choice("abcx")
                items.append(w(letter, letter))
        unit = unit_of(*items)
        # rows = KH Coder's hyosobun rows for the members: (unit, position, word, sentence, record)
        rows = [
            (1, unit.positions[index], record["lemma"], unit.sentence_ids[index], index)
            for index, record in enumerate(unit.records)
            if record["lemma"] in members
        ]
        suffix = f"[{'b' if scoped else ''}{distance}]"
        spelled = "-".join(members)
        book = compile_codebook({"N": [f"near({spelled}){suffix}"], "S": [f"seq({spelled}){suffix}"]})
        result = book.evaluate(unit)
        near_count, near_runs = perl_near(rows, members, distance, scoped)
        seq_count, seq_runs = perl_seq(rows, members, distance, scoped)
        context = (items, members, distance, scoped)
        assert result["N"] == near_count, context
        assert result["S"] == seq_count, context
        near_records = {rows[index][4] for index in near_runs}
        seq_records = {rows[index][4] for index in seq_runs}
        near_spans = {start for start, _end, _atom in book.matches("N", unit)}
        seq_spans = {start for start, _end, _atom in book.matches("S", unit)}
        assert near_spans == {unit.spans[index][0] for index in near_records}, context
        assert seq_spans == {unit.spans[index][0] for index in seq_records}, context


# ----------------------------------------------------------------- additional coverage of the notes


def test_ideographic_space_tab_and_curly_quotes_separate_or_quote():
    unit = unit_of(w("友人"), " ", w("友達"), "\t", w("先生"), "。", "the cat 'to me' ok")
    assert value("友人　or　友達", unit) == 1  # U+3000 is a separator
    assert value("友人\tand\t先生", unit) == 1
    assert value("‘to me’", unit) == 1
    assert value("‘to me’ & 先生", unit) == 1


def test_parentheses_are_split_when_stuck_to_words():
    unit = unit_of(w("友人"), "と", w("友達"))
    assert value("(友人 or 先生)", unit) == 1
    assert value("(友人 or 先生) & 友達", unit) == 1
    with pytest.raises(CodingRuleError, match="unmatched"):
        compile_codebook({"X": ["友人 or 友達)"]})
    with pytest.raises(CodingRuleError, match="missing '\\)'"):
        compile_codebook({"X": ["(友人 or 友達"]})


@pytest.mark.parametrize(
    "condition, symbol",
    [
        ("友人 ｜ 友達", "｜"),
        ("友人 ＆ 友達", "＆"),
        ("友人 ＋ 友達", "＋"),
        ("（友人 or 友達）", "（"),
        ("友人 or 友達）", "）"),
        ("友人＞2", "＞"),
        ("友人 ＝＝ 2", "＝"),
    ],
)
def test_fullwidth_operators_are_rejected_with_a_half_width_hint(condition, symbol):
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"Full": [condition]})
    message = str(info.value)
    assert "'Full'" in message and symbol in message and "half-width" in message


def test_missing_operator_between_two_operands_names_both():
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"M": ["友人 友達"]})
    assert "missing operator between '友人' and '友達'" in str(info.value)


def test_bad_operands_in_arithmetic_and_variables_are_reported():
    with pytest.raises(CodingRuleError, match="empty value"):
        compile_codebook({"V": ["<>Heading1-->"]})
    with pytest.raises(CodingRuleError, match="needs an arrow"):
        compile_codebook({"V": ["<>Heading1"]})
    with pytest.raises(CodingRuleError, match="empty word"):
        compile_codebook({"P": ["友人+"]})
    with pytest.raises(CodingRuleError, match="unterminated"):
        compile_codebook({"S": ["'open"]})


def test_coding_unit_index_is_built_once_and_reused():
    unit = unit_of(w("a", "a"), w("b", "b"))
    first = unit.index()
    assert unit.index() is first
    assert first.by_lemma == {"a": [0], "b": [1]}


def test_coding_units_keep_numbers_of_the_given_list_when_a_unit_is_dropped(tmp_path):
    references_only = make_page(tmp_path / "a.pdf", "参考文献\n友人の本")
    body = make_page(tmp_path / "b.pdf", "友人と話した。")
    units = gui.coding_units([references_only, body], exclude_references=True)
    assert [unit.number for unit in units] == [2]


def test_code_kwic_rows_have_the_same_fields_as_search_kwic(tmp_path):
    page = make_page(tmp_path / "fields.pdf", "友人と話した。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    code_rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("F", context_chars=4))
    plain_rows, _ = gui.search_kwic([page], "友人", 4)
    assert set(plain_rows[0]) <= set(code_rows[0])
    assert {"code", "search_term"} <= set(code_rows[0])
    assert code_rows[0]["keyword"] == plain_rows[0]["keyword"] == "友人"


def test_code_kwic_uses_join_rules_and_counts_the_joined_word(tmp_path):
    page = make_page(tmp_path / "join_kwic.pdf", "新 聞を読んだ。新聞を買った。")
    app = StubApp(pages=[page])
    app.codes = {"News": ["新聞"]}
    app.codebook_format = "rules"
    rows, _, _ = KWICApp.perform_search(
        app, "code", code_kwargs("News", context_chars=4, join_rules=[(("新", "聞"), "新聞")])
    )
    assert [row["keyword"] for row in rows] == ["新 聞", "新聞"]
    plain, _, _ = KWICApp.perform_search(app, "code", code_kwargs("News", context_chars=4, join_rules=[]))
    assert [row["keyword"] for row in plain] == ["新聞"]


def test_run_code_search_stops_before_searching_when_the_tokenizer_is_missing(tmp_path, monkeypatch, dialogs):
    app = StubApp(pages=[make_page(tmp_path / "none.pdf", "友人")])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    app.code_var = FakeVar("F")
    app.start_search_thread = MagicMock()
    patch_global(monkeypatch, "require_tokenizer", MagicMock(side_effect=RuntimeError("no tagger")))
    KWICApp.run_code_search(app)
    app.start_search_thread.assert_not_called()


def test_word_list_code_frequency_in_background_needs_no_tokenizer(tmp_path, dialogs, monkeypatch):
    patch_global(monkeypatch, "require_tokenizer", MagicMock(side_effect=RuntimeError("unused")))
    page = make_page(tmp_path / "wl.pdf", "沖縄の海。")
    app = StubApp(pages=[page])
    app.project_generation = 1
    app._code_frequency_worker([page], "T", {"Sea": ["海"]}, "list", False, [], 1)
    assert app.events.get_nowait()[2].unit_counts["Sea"] == 1


# ----------------------------------------------------------------- review fixes


def test_double_quoted_variable_condition_with_spaces_is_a_variable(tmp_path):
    unit = unit_of(w("x", "x"), variables={"Heading1": "Chapter I"})
    assert value('"<>Heading1->Chapter I"', unit) == 1
    assert value('"<>Heading1-->Chapter I"', unit) == 1
    assert value('"<>Heading1->Chapter II"', unit) == 0
    assert value('<>Heading1-->"Chapter I"', unit) == 1


def test_unquoted_variable_value_is_one_token_and_the_rest_is_a_missing_operator():
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"V": ["<>Heading1-->Chapter I friend"]})
    message = str(info.value)
    assert "missing operator" in message
    assert '"<>Heading1->Chapter I"' in message


def test_unquoted_variable_value_split_off_a_trailing_parenthesis():
    unit = unit_of(w("x", "x"), variables={"Heading1": "Intro"})
    assert value("(<>Heading1-->Intro)", unit) == 1


@pytest.mark.parametrize(
    "condition",
    ["mail==2", "mail>=2", "mail|zzz", "mail&friend", "a<b", "x|! y", "x&! y", "友人|友達"],
)
def test_unspaced_operator_in_an_unquoted_word_is_an_error(condition):
    with pytest.raises(CodingRuleError) as info:
        compile_codebook({"C": [condition]})
    assert "without spaces" in str(info.value)
    assert "double quotes" in str(info.value)


def test_quoted_symbol_words_and_marker_arrows_are_still_accepted():
    unit = unit_of(w("R&D", "R&D"), w("書い", "書く", conj_form="連用形"))
    assert value('"R&D"', unit) == 1
    assert value("書く->連用形", unit) == 1
    assert value('"R&D" | 書く', unit) == 1


def test_word_list_with_commas_and_and_or_is_not_rule_notation():
    assert qc.has_rule_notation("rock and roll, jazz") is False
    assert qc.has_rule_notation("a - b, c") is False
    assert qc.has_rule_notation("友人 or 友達, 彼女") is False
    assert qc.detect_codebook_format("* music\nrock and roll, jazz\n") == qc.LIST_FORMAT
    assert qc.has_rule_notation("友人 or 友達") is True
    assert qc.has_rule_notation("rock and roll") is True
    assert qc.has_rule_notation("rock, roll | jazz") is True


def test_saved_project_hint_ignores_word_list_lines_with_and_and_commas(tmp_path, dialogs):
    app = StubApp()
    app.codebook_format = "list"
    assert gui.has_saved_rule_notation({"music": ["rock and roll, jazz"]}) is False
    assert gui.has_saved_rule_notation({"F": ["友人 | 友達"]}) is True


def test_word_list_codebook_with_and_and_comma_loads_as_a_word_list(tmp_path, dialogs):
    path = tmp_path / "music.txt"
    path.write_text("* music\nrock and roll, jazz\n", encoding="utf-8")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    dialogs.showerror.assert_not_called()
    assert app.codebook_format == "list"
    assert app.codes == {"music": ["rock and roll", "jazz"]}


def test_shift_jis_without_kana_is_read_as_shift_jis_outside_chinese(tmp_path, dialogs, monkeypatch):
    path = tmp_path / "kanji_only.txt"
    path.write_bytes("*政治\n選挙 | 政党\n".encode("cp932"))
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "ja")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    dialogs.showerror.assert_not_called()
    assert app.codebook_format == "rules"
    assert app.codes == {"政治": ["選挙 | 政党"]}
    assert "KH Coder rules, Shift-JIS" in app.code_status_var.get()


def test_shift_jis_fallback_is_not_used_for_chinese_tokenizer(tmp_path, dialogs, monkeypatch):
    path = tmp_path / "kanji_only_zh.txt"
    path.write_bytes("*政治\n選挙 | 政党\n".encode("cp932"))
    patch_global(monkeypatch, "TOKENIZER_ENGINE", "stanford")
    patch_global(monkeypatch, "TOKENIZER_LANGUAGE", "zh")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    assert "Shift-JIS" not in app.code_status_var.get()


def test_utf8_codebook_status_does_not_name_an_encoding(tmp_path, dialogs):
    path = tmp_path / "utf8.txt"
    path.write_text("*友人\n友人 or 友達\n", encoding="utf-8")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    assert app.code_status_var.get().endswith("(KH Coder rules)")


def test_rule_kwic_units_agree_with_code_frequency_for_every_context_mode(tmp_path):
    pages = [
        make_page(tmp_path / "a.pdf", "友人です。\n\n有罪です。 友達も来た。"),
        make_page(tmp_path / "b.pdf", "無実だ。"),
    ]
    names = ["Friends", "NotGuilty"]
    codes = {"Friends": ["友人 | 友達"], "NotGuilty": ["! 有罪"]}
    compiled = compile_codebook(codes)
    table = qc.code_unit_table(gui.coding_units(pages), names, compiled.evaluate)
    app = StubApp(pages=pages)
    app.codes = codes
    app.codebook_format = "rules"
    for context_mode in ("Characters", "Tokens", "Sentence", "Paragraph"):
        kwargs = code_kwargs("NotGuilty", context_mode=context_mode, analysis_unit="Page")
        rows, _, _ = KWICApp.perform_search(app, "code", kwargs)
        assert len(rows) == table.unit_counts["NotGuilty"], context_mode
        friend_rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("Friends", context_mode=context_mode))
        assert len(friend_rows) == 2, context_mode


def test_paragraph_context_limits_the_displayed_text_to_the_match_paragraph(tmp_path):
    page = make_page(tmp_path / "para.pdf", "前の段落です。\n\n友人と話した。後の段落です。")
    text = page.text
    start = text.index("友人")
    page.paragraph_starts = [0, start]
    app = StubApp(pages=[page])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("F", context_mode="Paragraph", context_chars=100))
    assert len(rows) == 1
    assert "前の段落" not in rows[0]["left"] and rows[0]["left"] == ""
    assert rows[0]["right"].startswith("と話した")
    assert "後の段落" in rows[0]["right"]
    characters, _, _ = KWICApp.perform_search(app, "code", code_kwargs("F", context_mode="Characters", context_chars=100))
    assert characters[0]["left"].startswith("前の段落です")


def test_paragraph_context_without_match_shows_the_first_paragraph(tmp_path):
    page = make_page(tmp_path / "nomatch.pdf", "最初の段落。\n\n二番目の段落。")
    page.paragraph_starts = [0, page.text.index("二番")]
    app = StubApp(pages=[page])
    app.codes = {"NotGuilty": ["! 有罪"]}
    app.codebook_format = "rules"
    rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs("NotGuilty", context_mode="Paragraph", context_chars=100))
    assert len(rows) == 1
    assert rows[0]["right"].startswith("最初の段落")
    assert "二番目" not in rows[0]["right"]


def test_search_kwargs_snapshots_codes_and_format_for_the_worker(tmp_path):
    page = make_page(tmp_path / "snap.pdf", "友人と話した。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["友人"]}
    app.codebook_format = "rules"
    app.context_var = FakeVar("20")
    app.exclude_references_var = FakeVar(False)
    app.results_page = 0
    app.results_page_size = 50
    app.kwic_mode_var = FakeVar("Literal")
    app.context_mode_var = FakeVar("Characters")
    app.analysis_unit_var = FakeVar("Page")
    app.kwic_target_var = FakeVar("raw text")
    app.kwic_match_mode_var = FakeVar("literal")
    app.kwic_sort_var = FakeVar("document order")
    kwargs = KWICApp.search_kwargs(app, code_kwargs("F"))
    app.codes = {"F": ["zzz"]}
    app.codebook_format = "list"
    rows, _, _ = KWICApp.perform_search(app, "code", kwargs)
    assert len(rows) == 1 and rows[0]["keyword"] == "友人"


def test_code_search_uses_the_snapshot_for_word_lists_too(tmp_path):
    page = make_page(tmp_path / "list_snap.pdf", "友人と話した。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["zzz"]}
    app.codebook_format = "list"
    kwargs = code_kwargs("F", codes={"F": ["友人"]}, codebook_format="list")
    rows, _, _ = KWICApp.perform_search(app, "code", kwargs)
    assert len(rows) == 1 and rows[0]["keyword"] == "友人"


def test_add_word_already_a_top_level_alternative_is_not_appended_again():
    app = StubApp()
    app.codebook_format = "rules"
    app.codes = {"F": ["友人 | 友達"]}
    app.code_var = FakeVar("F")
    app.add_vocabulary_word_to_codebook("友達")
    assert app.codes == {"F": ["友人 | 友達"]}
    app.codes = {"F": ["友人 or 友達"]}
    app.add_vocabulary_word_to_codebook("友人")
    assert app.codes == {"F": ["友人 or 友達"]}
    app.add_vocabulary_word_to_codebook("先生")
    assert app.codes == {"F": ["友人 or 友達 | 先生"]}


def test_word_inside_an_and_expression_is_not_a_top_level_alternative():
    assert qc.condition_has_alternative("友人 & 友達", "友達") is False
    assert qc.condition_has_alternative("友人 | 友達", "友達") is True


def test_readme_coding_rules_wording_and_lw_punctuation_note():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "friend or friend" not in readme
    assert '"友人 or 友達" (either word)' in readme
    assert "`lw` and `lc` count tokens and characters" in readme
    assert "Positions for `near`, `seq` and `+` count punctuation as well" in readme
    assert "`! mail >= 2` is `(! mail) >= 2`" in readme
    assert "Not counted, as in KH Coder" in readme
    assert "Headings are not counted as sentences or as words in QWIK" in readme
    assert "GB18030" in readme



def test_negated_word_is_never_a_match_span_even_when_both_words_are_present(tmp_path):
    unit = unit_of(w("友人", "友人"), w("先生", "先生"))
    compiled = compile_codebook({"F": ["友人 or not 先生"]})
    applies, spans = compiled.match_result("F", unit)
    assert applies is True
    assert [atom for _, _, atom in spans] == ["友人"]
    assert compiled.matches("F", unit) == spans


def test_negated_word_inside_a_referenced_code_is_never_a_match_span(tmp_path):
    unit = unit_of(w("友人", "友人"), w("先生", "先生"))
    compiled = compile_codebook({"A": ["友人 or not 先生"], "B": ["<*A>"]})
    applies, spans = compiled.match_result("B", unit)
    assert applies is True
    assert [atom for _, _, atom in spans] == ["友人"]


def test_negated_word_is_not_highlighted_in_rule_kwic_rows(tmp_path):
    page = make_page(tmp_path / "neg.pdf", "友人と先生に会った。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["友人 or not 先生"], "G": ["<*F>"]}
    app.codebook_format = "rules"
    for code in ("F", "G"):
        rows, _, _ = KWICApp.perform_search(app, "code", code_kwargs(code, context_chars=20))
        assert [row["keyword"] for row in rows] == ["友人"], code
        assert all("先生" not in row["keyword"] for row in rows)


# ----------------------------------------------------------------- KH Coder port (review round 2)


def test_near_counts_every_start_that_finds_all_members():
    # a x b a b: starts at a(0) -> b(2), b(2) -> a(3), a(3) -> b(4): three runs
    unit = unit_of(w("a", "a"), w("x", "x"), w("b", "b"), w("a", "a"), w("b", "b"))
    assert value("near(a-b)", unit) == 3
    # distance is 2 from a(0) to b(2), so only the starts with a neighbour within 1 count
    assert value("near(a-b)[1]", unit) == 2
    assert value("near(a-b)[0]", unit) == 3


def test_near_and_seq_counts_are_numbers_not_truth_values():
    unit = unit_of(w("a", "a"), w("b", "b"), w("a", "a"), w("b", "b"))
    assert value("near(a-b)", unit) == 3
    assert value("seq(a-b)", unit) == 2
    assert value("near(a-b) > 2", unit) == 1
    assert value("near(a-b) > 3", unit) == 0


def test_near_and_seq_fast_with_a_rare_member_and_no_distance_limit():
    items = [w("a", "a") if index % 2 == 0 else w("b", "b") for index in range(40_000)]
    items.append(w("c", "c"))
    unit = unit_of(*items)
    started = time.perf_counter()
    book = compile_codebook({"N": ["near(a-b-c)[0]"], "S": ["seq(a-b-c)[0]"]})
    result = book.evaluate(unit)
    elapsed = time.perf_counter() - started
    assert result["N"] == 39999  # every start finds its b and the c at the end
    assert result["S"] == 20000  # seq starts on each of the 20,000 a's
    assert elapsed < 1.0, f"took {elapsed:.2f}s"
    # Consecutive occurrences of one member: KH Coder skips a start when the next token is the same member,
    # so only the last a before the c counts.
    run = [w("a", "a")] * 5 + [w("c", "c")]
    assert value("near(a-c)[0]", unit_of(*run)) == 1


def test_phrase_counts_overlapping_starts():
    unit = unit_of(w("a", "a"), w("a", "a"), w("a", "a"))
    assert value("a+a", unit) == 2
    # the two overlapping matches are highlighted as one span
    assert len(compile_codebook({"X": ["a+a"]}).matches("X", unit)) == 1


def test_string_counts_sentences_and_never_spans_a_sentence():
    assert value("'aa'", unit_of(w("aa", "aa"), "。", w("aa", "aa"))) == 2  # two sentences
    assert value("'aa'", unit_of(w("aa", "aa"), "。", w("bb", "bb"))) == 1
    # "B。C" crosses a sentence boundary: no match
    assert value("'B。C'", unit_of("A", w("B", "B"), "。", w("C", "C"))) == 0


def test_string_space_matches_any_whitespace_in_japanese_only():
    unit = unit_of(w("友"), "\u3000", w("達"))
    assert compile_codebook({"X": ["'友 達'"]}, japanese=True).evaluate(unit)["X"] == 1
    assert compile_codebook({"X": ["'友 達'"]}).evaluate(unit)["X"] == 0


def test_bare_not_binds_tighter_than_arithmetic_and_not_looser_than_comparisons():
    unit = unit_of(w("a", "a"), w("a", "a"))  # a occurs twice
    assert value("! a + 1 == 2", unit) == 0  # (! a) + 1 == 2 -> 0 + 1 == 2 is false
    assert value("not a + 1 == 2", unit) == 1  # not (a + 1 == 2) -> not false
    assert value("! a >= 2", unit) == 0  # (! a) >= 2
    assert value("not a >= 2", unit) == 0  # not (a >= 2) -> not true
    assert value("(! a) == 0", unit) == 1
    other = unit_of(w("b", "b"), w("a", "a"))
    assert value("! 先生", other) == 1
    assert value("! b", other) == 0


def test_and_not_and_or_not_bind_looser_than_comparisons():
    x_only = unit_of(w("x", "x"))
    y_too = unit_of(w("x", "x"), w("y", "y"), w("y", "y"))
    assert value("x &! y >= 1", x_only) == 1  # x and not (y >= 1)
    assert value("x &! y >= 1", y_too) == 0
    assert value("y |! x >= 1", unit_of(w("x", "x"))) == 0  # 0 or not (1 >= 1) = 0
    assert value("x |! y >= 1", unit_of(w("y", "y"), w("y", "y"))) == 0  # 0 or not (2 >= 1) = 0
    assert value("x |! y >= 1", unit_of(w("z", "z"))) == 1  # 0 or not (0 >= 1) = 1


def test_division_by_zero_is_null_with_three_valued_and_or():
    unit = unit_of(w("a", "a"))
    assert value("1 / 0 & 0", unit) == 0  # NULL and 0 = 0
    assert value("1 / 0 | 1", unit) == 1  # NULL or 1 = 1
    assert value("1 / 0 | 0", unit) is None  # NULL or 0 = NULL
    assert value("! (1 / 0)", unit) is None  # not NULL = NULL
    assert value("1 / 0 < 1", unit) is None  # comparison with NULL
    assert value("1 / 0 + 1", unit) is None  # arithmetic with NULL


def test_a_code_whose_result_is_null_does_not_apply():
    unit = unit_of(w("a", "a"))
    book = compile_codebook({"N": ["a / zero < 1"]})  # zero never occurs: a / 0 is NULL
    assert book.evaluate(unit)["N"] is None
    assert book.applies(unit) == set()
    assert book.match_result("N", unit) == (False, [])


def test_lw_and_lc_count_punctuation_and_skip_whitespace():
    unit = unit_of("（", w("a"), " ", w("b"), "）")
    assert value("lw", unit) == 4  # two tokens and the two brackets before and after
    assert value("lc", unit) == 4  # the characters of the tokens and the brackets; the space is not counted
    spaced = unit_of(w("ab"), " ", w("c"))
    assert value("lw", spaced) == 2
    assert value("lc", spaced) == 3


def test_lw_and_lc_leave_out_excluded_words_but_positions_still_count_them():
    unit = unit_of(w("a", "a", coding_excluded=True, coding_use=False), "、", w("b", "b"))
    assert value("lw", unit) == 2  # b and the 、 ; the excluded a is not counted
    assert value("lc", unit) == 2
    assert value("near(a-b)", unit) == 0  # a is not usable
    assert unit.positions == [0, 2]  # the excluded word still takes its position


def test_unusable_records_do_not_match_but_still_take_positions():
    unit = unit_of(w("友人"), dict(w("記", "記", pos1="記号"), coding_use=False), w("先生"))
    assert value("記", unit) == 0
    assert value("near(友人-先生)[1]", unit) == 0  # the unusable word between them takes a position
    adjacent = unit_of(w("友人"), w("先生"))
    assert value("near(友人-先生)[1]", adjacent) == 1
    assert value("lw", unit) == 3  # lw counts every token


def test_exclude_words_are_set_on_copies_and_the_page_records_are_not_changed(tmp_path):
    page = make_page(tmp_path / "copy.pdf", "友人と話した。")
    before = [dict(record) for record in gui.unit_token_records(page)]
    units = gui.coding_units([page], exclude_words=["友人"])
    after = [dict(record) for record in gui.unit_token_records(page)]
    assert before == after
    flags = [(record["surface"], record["coding_use"]) for record in units[0].records]
    assert ("友人", False) in flags


def test_unusable_rule_words_are_reported_only_when_nothing_usable_is_left():
    unit = unit_of(dict(w("これ", "これ", pos1="名詞", pos2="代名詞"), coding_use=False), w("友人"))
    compiled = compile_codebook({"F": ["これ | 友人", "先生"]})
    assert qc.unusable_rule_words(compiled, [unit]) == ["これ"]
    assert qc.unusable_rule_words(compiled, [unit], code_names=["F"]) == ["これ"]
    assert qc.unusable_word_message(["これ"]) == "Not counted, as in KH Coder: これ (function words or excluded)"
    assert qc.unusable_word_message([]) == ""
    usable_elsewhere = unit_of(w("これ", "これ"))
    assert qc.unusable_rule_words(compiled, [unit, usable_elsewhere]) == []


def test_unusable_rule_words_report_at_most_five_words():
    words = [f"w{index}" for index in range(7)]
    unit = unit_of(*[dict(w(word, word), coding_use=False) for word in words])
    compiled = compile_codebook({"F": [" | ".join(words)]})
    assert len(qc.unusable_rule_words(compiled, [unit])) == 5


def test_header_and_code_reference_with_the_full_width_asterisk():
    parsed = parse_codebook_file("＊友人\n友人 or 友達\n＊先生\n先生\n")
    assert parsed.format == qc.RULES_FORMAT
    assert parsed.codes == {"友人": ["友人 or 友達"], "先生": ["先生"]}
    assert qc.detect_codebook_format("＊友人\n友人 or 友達") == qc.RULES_FORMAT
    unit = unit_of(w("友人", "友人"))
    assert value("<＊A>", unit, {"A": ["友人"]}) == 1
    assert value("<*A>", unit, {"A": ["友人"]}) == 1


def test_codes_keep_codebook_order_for_selection_and_code_frequency():
    stub = types.SimpleNamespace(code_names=["Zeta", "Alpha"], table=None)
    assert RealCodeFrequencyWindow._sorted_codes(stub) == ["Zeta", "Alpha"]


def test_code_frequency_percent_has_two_decimals_and_a_percent_sign_in_the_window():
    table = types.SimpleNamespace(percent=lambda count: 100.0 * count / 6)
    stub = types.SimpleNamespace(table=table)
    assert RealCodeFrequencyWindow._percent(stub, 5) == "83.33%"
    assert RealCodeFrequencyWindow._percent_number(stub, 5) == "83.33"


def test_project_saves_codes_in_codebook_order_and_reads_them_back(tmp_path):
    database = tmp_path / "order.qwik"
    codes = {"Zeta": ["友人 or 友達", "先生"], "Alpha": ["先生"]}
    gui.save_project_db(database, {"codes": codes, "codebook_format": "rules"})
    data = gui.load_project_db(database)
    assert list(data["codes"]) == ["Zeta", "Alpha"]
    assert data["codes"]["Zeta"] == ["友人 or 友達", "先生"]


def test_old_project_without_the_global_order_loads_in_name_order(tmp_path):
    import sqlite3

    database = tmp_path / "old_order.qwik"
    gui.save_project_db(database, {"codes": {"Zeta": ["z1", "z2"], "Alpha": ["a1"]}, "codebook_format": "list"})
    with sqlite3.connect(database) as conn:
        # What an older QWIK wrote: sort_order restarts for each code and there is no codes_order setting.
        conn.execute("UPDATE codes SET sort_order = 0 WHERE term IN ('z1', 'a1')")
        conn.execute("UPDATE codes SET sort_order = 1 WHERE term = 'z2'")
        conn.execute("DELETE FROM settings WHERE key = 'codes_order'")
    data = gui.load_project_db(database)
    assert list(data["codes"]) == ["Alpha", "Zeta"]
    assert data["codes"]["Zeta"] == ["z1", "z2"]
    assert data["codes"]["Alpha"] == ["a1"]


def test_load_codebook_keeps_file_order_for_the_first_code(tmp_path, dialogs):
    path = tmp_path / "order_rules.txt"
    path.write_text("*Zeta\n友人 or 友達\n*Alpha\n先生\n", encoding="utf-8")
    app = StubApp()
    app.code_var = FakeVar("")
    app.load_codes_from_path(path)
    assert list(app.codes) == ["Zeta", "Alpha"]


def test_code_kwic_label_says_what_is_not_counted_and_code_frequency_keeps_the_note(tmp_path):
    page = make_page(tmp_path / "note.pdf", "これは友人です。")
    app = StubApp(pages=[page])
    app.codes = {"F": ["これ | 友人"]}
    app.codebook_format = "rules"
    rows, _, label = KWICApp.perform_search(app, "code", code_kwargs("F"))
    assert [row["keyword"] for row in rows] == ["友人"]
    assert label == "code 'F'. Not counted, as in KH Coder: これ (function words or excluded)"


def test_background_code_frequency_worker_attaches_the_not_counted_note(tmp_path, dialogs):
    page = make_page(tmp_path / "freq_note.pdf", "これは友人です。")
    app = StubApp(pages=[page])
    KWICApp._code_frequency_worker(app, [page], "T", {"F": ["これ | 友人"]}, "rules", False, [], 0)
    event = app.events.get_nowait()
    table = event[2]
    assert table.note == "Not counted, as in KH Coder: これ (function words or excluded)"
    assert table.unit_counts["F"] == 1


# IPADIC features (pos1, pos2, pos3, conjugation form, surface, lemma) and the KH Coder POS they must get.
# Classes not in KH Coder's table are その他, and その他 words are not used.
IPADIC_TABLE = [
    (("名詞", "一般", "", "", "東京", "東京"), "名詞"),
    (("名詞", "固有名詞", "地域", "", "東京", "東京"), "地名"),
    (("名詞", "固有名詞", "人名", "", "太郎", "太郎"), "人名"),
    (("名詞", "固有名詞", "組織", "", "学会", "学会"), "組織名"),
    (("名詞", "固有名詞", "一般", "", "川", "川"), "固有名詞"),
    (("名詞", "サ変接続", "", "", "勉強", "勉強"), "サ変名詞"),
    (("名詞", "形容動詞語幹", "", "", "静か", "静か"), "形容動詞"),
    (("名詞", "ナイ形容詞語幹", "", "", "な", "な"), "ナイ形容"),
    (("名詞", "副詞可能", "", "", "今日", "今日"), "副詞可能"),
    (("名詞", "一般", "", "", "こと", "こと"), "名詞B"),
    (("名詞", "一般", "", "", "会議", "会議"), "名詞"),
    (("名詞", "一般", "", "", "猫", "猫"), "名詞C"),
    (("名詞", "一般", "", "", "甲", "甲"), "名詞C"),
    (("動詞", "自立", "", "", "書く", "書く"), "動詞"),
    (("動詞", "自立", "", "", "ある", "ある"), "動詞B"),
    (("形容詞", "自立", "", "", "高い", "高い"), "形容詞"),
    (("形容詞", "自立", "", "", "ない", "ない"), "形容詞B"),
    (("形容詞", "非自立", "", "", "よい", "よい"), "形容詞（非自立）"),
    (("副詞", "一般", "", "", "とても", "とても"), "副詞B"),
    (("副詞", "一般", "", "", "全然", "全然"), "副詞"),
    (("感動詞", "", "", "", "ああ", "ああ"), "感動詞"),
    (("フィラー", "", "", "", "えーと", "えーと"), "感動詞"),
    (("未知語", "", "", "", "ぴょん", "ぴょん"), "未知語"),
    (("助動詞", "", "", "", "ない", "ない"), "否定助動詞"),
    (("助動詞", "", "", "", "た", "た"), "その他"),
    (("助詞", "係助詞", "", "", "は", "は"), "その他"),
    (("助詞", "格助詞", "", "", "を", "を"), "その他"),
    (("接続詞", "", "", "", "しかし", "しかし"), "その他"),
    (("連体詞", "", "", "", "その", "その"), "その他"),
    (("接頭詞", "名詞接続", "", "", "お", "お"), "その他"),
    (("名詞", "代名詞", "一般", "", "これ", "これ"), "代名詞"),
    (("名詞", "数", "", "", "一", "一"), "その他"),
    (("名詞", "接尾", "一般", "", "的", "的"), "その他"),
    (("名詞", "非自立", "一般", "", "こと", "こと"), "その他"),
    (("記号", "一般", "", "", "。", "。"), "その他"),
    (("動詞", "非自立", "", "", "いる", "いる"), "その他"),
]


@pytest.mark.parametrize("features, expected", IPADIC_TABLE, ids=[row[0][4] for row in IPADIC_TABLE])
def test_ipadic_features_map_to_the_kh_coder_table(features, expected):
    pos1, pos2, pos3, conj, surface, lemma = features
    record = w(surface, lemma, pos1=pos1, pos2=pos2, pos3=pos3, conj_form=conj)
    assert qc.kh_pos(record) == expected
    # 代名詞 (KH id 0) is switched off by default, like その他
    assert qc.pos_usable(record) == (expected not in ("その他", "代名詞"))


def test_kh_table_names_cover_every_listed_class_and_the_tag():
    listed = {expected for _features, expected in IPADIC_TABLE}
    for name in ["地名", "人名", "組織名", "固有名詞", "サ変名詞", "形容動詞", "ナイ形容", "名詞B", "名詞C",
                 "否定助動詞", "名詞", "副詞可能", "未知語", "感動詞", "動詞B", "動詞", "形容詞（非自立）",
                 "形容詞B", "形容詞", "副詞B", "副詞"]:
        assert name in listed or name in {"形容詞B", "副詞B"}, name
    assert "タグ" in qc._KH_NAMES_NFKC and "その他" in qc._KH_NAMES_NFKC
    assert "助詞" not in qc._KH_NAMES_NFKC and "代名詞" not in qc._KH_NAMES_NFKC


def test_penn_tags_and_jieba_records():
    assert qc.kh_pos(w("cat", "cat", pos1="NN", pos_raw="NN")) == "Noun"
    assert qc.kh_pos(w("#", "#", pos1="SYM", pos_raw="SYM")) == "OTHER"
    assert qc.pos_usable(w("#", "#", pos1="SYM", pos_raw="SYM")) is False
    assert qc.pos_usable(w("中国", "中国", pos1="n", pos_raw="n")) is True


def test_joined_words_are_tag_and_usable_unless_excluded():
    excluded = gui._exclusion_test(["友人"])
    flags = gui._coding_flags(dict(w("新聞", pos1="記号")), True, excluded)
    assert flags == {"coding_excluded": False, "coding_use": True, "coding_joined": True}
    assert gui._coding_flags(dict(w("友人")), True, excluded) == {
        "coding_excluded": True,
        "coding_use": False,
        "coding_joined": True,
    }
    assert gui._coding_flags(dict(w("記", pos1="記号")), False, excluded)["coding_use"] is False
    joined_unit = unit_of(dict(w("新聞", "新聞", pos1="記号"), coding_joined=True, coding_use=True))
    assert value("新聞-->タグ", joined_unit) == 1
    assert value("新聞-->その他", joined_unit) == 0


def test_rule_word_is_listed_when_its_pos_is_its_only_problem():
    unit = unit_of(dict(w("は", "は", pos1="助詞", pos2="係助詞"), coding_use=False), w("友人"))
    compiled = compile_codebook({"F": ["は-->助詞"]})
    assert qc.unusable_rule_words(compiled, [unit]) == ["は-->助詞"]
    assert qc.unusable_rule_words(compile_codebook({"F": ["は"]}), [unit]) == ["は"]
    assert value("は-->助詞", unit) == 0
    assert "は-->助詞" in qc.unusable_word_message(qc.unusable_rule_words(compiled, [unit]))


def test_code_reference_is_boolean_for_the_referring_condition():
    unit = unit_of(w("友人", "友人"), w("友人", "友人"), w("友人", "友人"), w("友人", "友人"), w("友人", "友人"))
    codes = {"D": ["友人"]}  # D applies, its value is 5
    assert value("<*D>", unit, codes) == 1
    assert value("<*D> >= 2", unit, codes) == 0
    assert value("<*D> >= 1", unit, codes) == 1
    assert compile_codebook({"D": ["友人"]}).evaluate(unit)["D"] == 5  # the code's own value is unchanged


def test_null_code_reference_is_false_so_its_negation_is_true():
    unit = unit_of(w("友人", "友人"))
    codes = {"N": ["1 / 0"]}
    assert value("! <*N>", unit, codes) == 1
    assert value("<*N>", unit, codes) == 0
    assert compile_codebook({"N": ["1 / 0"]}).evaluate(unit)["N"] is None
