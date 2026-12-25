"""Simple PDF KWIC browser GUI."""

import sys

from qwik.engine.bibliography import bib_filename_hints, BIB_PATH_SEPARATOR_PATTERN, clean_bib_path, clean_bib_value, match_bib_entry_to_document, match_bib_titles_to_pages, parse_bib_entry, parse_bibtex_file, read_bib_value, read_bibtex_path
from qwik.engine.codes import _coding_flags, _merged_join_record, _paragraph_bounds, _rules_japanese, _sentence_or_paragraph_id, code_frequencies, code_term_hit_counter, coding_units, has_saved_rule_notation, parse_codebook, search_code_kwic, search_rule_kwic
from qwik.engine.concordance import _kwic_side_tokens, build_kwic_row, compound_candidates, extract_citation_name_frequencies, join_compound_parts, kwic_row_for_token, likely_compound_parts, page_of_rows, records_before, reference_text_by_document, result_document_author, result_document_title, search_kwic, searchable_page_text, sentence_kwic, sort_kwic_rows, sorted_page_search, split_sentences, term_collocates, token_kwic
from qwik.engine.cooccurrence import cooccurrence_edge_examples, cooccurrence_network, page_token_windows, score_cooccurrence
from qwik.engine.frequency import _vocabulary_key, document_term_matrix, document_year, euclidean_similarity, frequency_rows, grouped_documents, keyword_comparison, log_likelihood, pos_profile_pairs, pos_profiles, script_category, script_profiles, search_vocabulary, similarity_points, term_frequencies, timeline_counts, vocabulary_entries, vocabulary_statistics, YEAR_IN_DATE_PATTERN
from qwik.engine.khunits import _format_break, _kh_body_raw, _kh_compare_form, _kh_doc_items, _kh_document_key, _kh_heading, _kh_is_forced_rule, _KH_JAPANESE_CHAR_RE, _kh_japanese_paragraphs, _kh_japanese_sentences, _kh_level, _kh_morph_checked, _kh_number, _kh_paragraph_segments, _kh_qwik_paragraphs, _kh_qwik_sentences, _kh_source_text, _kh_tokenise_forced, centrality_palette_for, KH_CENTRALITY_CODES, KH_COMMUNITY_CODES, kh_default_unit, kh_edge_examples, kh_forced_words, kh_initial_colour, KH_METHOD_CODES, kh_morph_units, KH_NETWORK_DEFAULTS, KH_NETWORK_UNIT_TYPES, kh_network_units, kh_numeric_variable, KH_PANEL_MARGINS_K, kh_unit_examples, kh_word_source
from qwik.engine.project import as_text_unit, ensure_column, init_project_db, is_project_db, load_project_db, migrate_documents_source_path_unique, PROJECT_PDF_PATH_COLUMNS, PROJECT_SETTINGS_COLUMNS, rebuild_token_stats, save_project_db
from qwik.engine.records import ANALYSIS_UNIT_TYPES, BibEntry, CODES_ORDER_GLOBAL, compact_text, CompoundCandidate, configure_logging, COOCCURRENCE_METRICS, CooccurrenceEdge, DEFAULT_COOCCURRENCE_POS, DEFAULT_COOCCURRENCE_UNIT, DEFAULT_TERM_FREQUENCY_POS, DEFAULT_TXT_PARSE_SETTINGS, json_dumps, json_loads, LOGGER, NETWORK_COLOR_MODES, normalize_text, PageText, record_value, SENTENCE_PATTERN, TextUnit, VocabularyEntry
from qwik.engine.sources import _best_strict_decode, _decode_text_bytes, _derived_text_unit, _strict_shift_jis_text, _unrecognised_encoding, build_document_unit, build_heading_units, build_page_units_from_pdf, build_paragraph_units, build_sentence_units, build_units_for_source, decode_text_file, document_name, extract_pdf_pages, extract_pdf_pages_job, extract_text_corpus_pages_job, find_reference_start, HAN_PATTERN, heading_matches, join_paragraphs, KANA_PATTERN, leading_text_before_headings, legacy_document_id, make_text_unit, merge_pdf_block_parts, normalize_txt_parse_settings, pages_for_scope, PARAGRAPH_END_PATTERN, parse_xml_like_corpus, pdf_page_paragraph_starts, REFERENCE_HEADINGS, reference_start_within, source_document_id, TAG_PATTERN, txt_corpus_samples, units_for_analysis, UTF16_BOMS, UTF8_BOM
from qwik.engine.tokens import _exclusion_test, _folded_join_key, _FUGASHI_THREAD, apply_join_rules, apply_join_rules_with_pos, compile_wordlist_regexes, dictionary, download_stanford_bundle, enrich_token_record, expand_variants, GenericTagger, get_fugashi_tagger, get_stanford_tagger, get_sudachi_tokenizer, ipadic, is_default_content_record, is_hiragana_only, is_unspaced_script, join_record_groups, joined_token_pairs, keep_token, match_query, MIN_TOKEN_LEN, morphological_engine_name, normalize_join_rules, normalize_pos, normalize_tokenizer_engine, normalize_tokenizer_language, normalize_wordlist, page_tokens, parse_join_rules, parse_variant_dictionary, parse_wordlist, POS_CATEGORIES, record_matches_pos_filter, records_adjacent, set_tokenizer_engine, SplitMode, stanford_install_help, STANFORD_LANGUAGE_OPTIONS, STANFORD_MODEL_FILES, stanford_model_path, stanford_model_status, stanford_tagger_home, STANFORD_TAGGER_LOCK, STANFORD_TAGGER_URL, STANFORD_TAGGERS, StanfordPOSTagger, STOPWORDS, sudachi_pos, sudachi_surface, Tagger, token_feature_parts, token_pos, token_spans, token_surface, TOKENIZATION_SCHEMA_VERSION, tokenize_text, tokenize_text_records, tokenize_text_with_pos, tokenizer_signature, tokenizer_unavailable_message, unit_token_records, UNSPACED_SCRIPT_PATTERN, uses_default_content_filter, wordlist_words
from qwik.ui.analysis_page import AnalysisPageMixin
from qwik.ui.app import KWICApp
from qwik.ui.codes_page import CodesPageMixin
from qwik.ui.common import _discard_kh_window, APP_VERSION, MAIN_PAGES, require_tokenizer
from qwik.ui.concordance_page import ConcordancePageMixin
from qwik.ui.dashboard import AnalysisDashboardWindow
from qwik.ui.kh_network_window import KHNetworkWindow
from qwik.ui.kh_settings_window import KHNetworkSettingsWindow
from qwik.ui.menus import MenusMixin
from qwik.ui.metadata_windows import CrossrefWindow, MetadataWindow
from qwik.ui.network_window import CooccurrenceWindow, EdgeExamplesWindow, NodeExamplesWindow
from qwik.ui.result_windows import CodeFrequencyWindow, CollocateWindow, FrequencyWindow, KeywordComparisonWindow
from qwik.ui.settings_windows import CooccurrenceSettingsWindow, KWICSettingsWindow, StanfordModelManagerWindow, TermFrequencySettingsWindow, TXTImportSettingsWindow
from qwik.ui.sources_page import SourcesPageMixin
from qwik.ui.viewers import open_file_with_system_viewer, PDFPageViewer, render_pdf_page_with_highlights, TextSourceViewer, translate_with_ollama
from qwik.ui.word_windows import CompoundCandidateWindow, VocabularySearchWindow, VocabularyStatsWindow
from qwik.ui.words_page import WordsPageMixin
from qwik.engine import tokens as _tokens


def main():
    """Launch the QWIK desktop application."""
    verbose = any(argument in {"--verbose", "--debug"} for argument in sys.argv[1:])
    configure_logging(verbose=verbose)
    LOGGER.info("Starting QWIK python=%s tokenizer=%s", sys.executable, _tokens.TOKENIZER_ENGINE)
    KWICApp().mainloop()


if __name__ == "__main__":
    main()


def __getattr__(name):
    """The tokenizer state lives in qwik.engine.tokens; read it there so it is never stale."""
    if name in ("FUGASHI_TAGGER", "SUDACHI_TOKENIZER", "TOKENIZER_ENGINE", "TOKENIZER_LANGUAGE"):
        return getattr(_tokens, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
