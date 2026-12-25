"""Pure token contracts and optional morphological tokenizer adapters.

The GUI historically represented tokens as mutable dictionaries.  The core
uses :class:`~qwik.models.Token` instead; adapters in this module translate
third-party tokenizer objects into that stable representation without making
the core depend on a particular engine.
"""

from __future__ import annotations

import re
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import unicodedata
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .models import Token

LOGGER = logging.getLogger("qwik.tokenization")


class Tokenizer(Protocol):
    """Structural contract implemented by every tokenizer engine."""

    def tokenize(self, text: str) -> tuple[Token, ...]: ...


TokenizerFactory = Callable[[], Tokenizer]


class TokenizerRegistry:
    """Named tokenizer factories with deterministic replacement semantics."""

    def __init__(self) -> None:
        self._factories: dict[str, TokenizerFactory] = {}

    def register(self, name: str, factory: TokenizerFactory, *, replace: bool = False) -> None:
        key = _validate_name(name)
        if key in self._factories and not replace:
            raise ValueError(f"tokenizer already registered: {name}")
        self._factories[key] = factory

    def unregister(self, name: str) -> None:
        self._factories.pop(_validate_name(name), None)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))

    def create(self, name: str) -> Tokenizer:
        key = _validate_name(name)
        try:
            return self._factories[key]()
        except KeyError as exc:
            raise KeyError(f"unknown tokenizer: {name}") from exc


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("tokenizer name must be a non-empty string")
    return name.strip().casefold()


def normalize_text(text: str) -> str:
    """Apply the same NFKC and whitespace normalization used by QWIK."""
    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def normalize_token(lemma: str) -> str:
    return normalize_text(lemma).casefold()


def is_ascii(text: str) -> bool:
    return all(ord(char) < 128 for char in text)


def normalize_pos(pos1: Any, pos2: Any = "") -> str:
    pos1, pos2 = str(pos1), str(pos2)
    categories = {
        "PROPN": "Proper noun", "NOUN": "Noun", "名詞": "Noun",
        "NN": "Noun", "NNS": "Noun", "NNP": "Proper noun", "NNPS": "Proper noun",
        "NR": "Noun", "NT": "Noun", "FW": "Noun",
        "VERB": "Verb", "動詞": "Verb", "ADJ": "Adjective", "形容詞": "Adjective", "形状詞": "Adjective",
        "VB": "Verb", "VBD": "Verb", "VBG": "Verb", "VBN": "Verb", "VBP": "Verb", "VBZ": "Verb",
        "JJ": "Adjective", "JJR": "Adjective", "JJS": "Adjective",
        "ADV": "Adverb", "副詞": "Adverb", "連体詞": "Adnominal",
        "RB": "Adverb", "RBR": "Adverb", "RBS": "Adverb", "WRB": "Adverb",
        "CCONJ": "Conjunction", "SCONJ": "Conjunction", "接続詞": "Conjunction",
        "CC": "Conjunction",
        "INTJ": "Interjection", "感動詞": "Interjection", "接頭辞": "Prefix", "接尾辞": "Suffix",
        "UH": "Interjection",
        "ADP": "Particle", "PART": "Particle", "助詞": "Particle", "AUX": "Auxiliary", "助動詞": "Auxiliary",
        "IN": "Particle", "TO": "Particle", "RP": "Particle", "MD": "Auxiliary",
    }
    if pos1 in {"PROPN"} or (pos1 in {"名詞", "NOUN"} and pos2 in {"固有名詞", "Proper noun", "PROPN"}):
        return "Proper noun"
    if pos1 in categories:
        return categories[pos1]
    if pos1.startswith(("NN", "DTNN", "NR", "NT")):
        return "Noun"
    if pos1.startswith(("VB", "PV", "IV", "CV")) or pos1.endswith(("_SUBJ", "_OBJ")):
        return "Verb"
    if pos1.startswith("JJ"):
        return "Adjective"
    if pos1.startswith(("RB", "AD")):
        return "Adverb"
    if pos1 in {"VV", "VC"}:
        return "Verb"
    if pos1 == "VA":
        return "Adjective"
    return categories.get(pos1, "Other")


def keep_token(token: str, *, minimum_length: int = 2, stopwords: frozenset[str] = frozenset()) -> bool:
    value = normalize_text(token)
    return bool(value) and len(value) >= minimum_length and value.casefold() not in stopwords and not re.fullmatch(r"[\W_]+|\d+", value)


def token_records(tokens: Iterable[Token]) -> tuple[dict[str, Any], ...]:
    """Return legacy-shaped records for adapters at an integration boundary."""
    return tuple({"surface": t.surface, "lemma": t.lemma, "normalized": t.normalized,
                  "pos_raw": t.pos_raw, "pos_kh": t.pos, "conj_type": t.conjugation_type,
                  "conj_form": t.conjugation_form} for t in tokens)


@runtime_checkable
class TokenizerCallable(Protocol):
    def __call__(self, text: str) -> tuple[Token, ...]: ...


DEFAULT_TOKENIZERS = TokenizerRegistry()


class FugashiTokenizer:
    """Fugashi/IPADIC adapter producing QWIK's canonical token objects."""

    name = "fugashi"

    def __init__(self) -> None:
        try:
            from fugashi import GenericTagger
            import ipadic
        except ImportError as exc:
            raise RuntimeError(
                "FugashiTokenizer requires fugashi and ipadic. "
                "Install them with: uv sync"
            ) from exc

        self._GenericTagger = GenericTagger
        self._mecab_args = ipadic.MECAB_ARGS
        # MeCab's tagger is not thread-safe: each thread gets its own (see _tagger).
        self._local = threading.local()
        _ = self._tagger  # build the calling thread's tagger now so setup errors surface here

    @property
    def _tagger(self):
        tagger = getattr(self._local, "tagger", None)
        if tagger is None:
            try:
                tagger = self._GenericTagger(self._mecab_args)
            except Exception as exc:
                raise RuntimeError(
                    "Could not initialize fugashi with the bundled IPADIC dictionary. "
                    "Check that fugashi and ipadic are installed."
                ) from exc
            self._local.tagger = tagger
        return tagger

    def tokenize(self, text: str) -> tuple[Token, ...]:
        """Return fugashi tokens, retaining POS and inflection metadata."""
        if not text:
            return ()

        tokens: list[Token] = []
        for token in self._tagger(str(text)):
            surface = normalize_text(getattr(token, "surface", ""))
            feature = getattr(token, "feature", ())
            if not isinstance(feature, (tuple, list)):
                feature = (
                    getattr(feature, "pos1", ""),
                    getattr(feature, "pos2", ""),
                    getattr(feature, "pos3", ""),
                    getattr(feature, "pos4", ""),
                    getattr(feature, "cType", ""),
                    getattr(feature, "cForm", ""),
                    getattr(feature, "lemma", ""),
                )
            feature = [str(value) if value and value != "*" else "" for value in feature]
            if surface:
                pos_parts = [part for part in feature[:4] if part and part != "*"]
                pos1 = pos_parts[0] if pos_parts else ""
                pos2 = pos_parts[1] if len(pos_parts) > 1 else ""
                lemma = feature[6] if len(feature) > 6 and feature[6] != "*" else surface
                lemma = normalize_text(lemma)
                tokens.append(
                    Token(
                        position=len(tokens),
                        surface=surface,
                        lemma=lemma,
                        normalized=normalize_token(lemma),
                        pos_raw=",".join(pos_parts),
                        pos=normalize_pos(pos1, pos2),
                        conjugation_type=(feature[4] if len(feature) > 4 and feature[4] != "*" else ""),
                        conjugation_form=(feature[5] if len(feature) > 5 and feature[5] != "*" else ""),
                    )
                )
        return tuple(tokens)


STANFORD_TAGGER_VERSION = "4.2.0"
STANFORD_TAGGER_URL = "https://nlp.stanford.edu/software/stanford-tagger-4.2.0.zip"
STANFORD_MODEL_FILES = {
    "en": "models/english-left3words-distsim.tagger",
    "ar": "models/arabic.tagger",
    "zh": "models/chinese-distsim.tagger",
    "fr": "models/french-ud.tagger",
    "de": "models/german-ud.tagger",
    "es": "models/spanish-ud.tagger",
}
STANFORD_PRETOKENIZED_LANGUAGES = {"fr", "de", "es", "zh"}


def stanford_tagger_home() -> Path:
    configured = os.environ.get("QWIK_STANFORD_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".qwik" / f"stanford-postagger-full-{STANFORD_TAGGER_VERSION}"


def stanford_model_path(language: str, home: str | Path | None = None) -> Path:
    language = str(language).strip().casefold() or "en"
    relative = STANFORD_MODEL_FILES.get(language)
    if relative is None:
        raise ValueError(f"Stanford POS Tagger does not provide a bundled model for '{language}'.")
    return Path(home or stanford_tagger_home()) / relative


class StanfordPOSTagger:
    """Persistent Java Stanford Maxent POS tagger adapter.

    The Stanford distribution is intentionally kept outside the Python
    environment. A single local Java server is reused for all text units so
    the model is loaded once rather than once per page.
    """

    name = "stanford"

    def __init__(
        self,
        language: str = "en",
        *,
        home: str | Path | None = None,
        java_command: str | None = None,
        model: str | Path | None = None,
    ) -> None:
        self.language = str(language).strip().casefold() or "en"
        self.home = Path(home or stanford_tagger_home()).expanduser()
        self.jar = self.home / "stanford-postagger.jar"
        self.model_path = Path(model).expanduser() if model else stanford_model_path(self.language, self.home)
        self.java_command = java_command or shutil.which("java")
        if not self.java_command:
            raise RuntimeError("Stanford POS Tagger requires Java 8 or newer. Install Java and retry.")
        if not self.jar.is_file() or not self.model_path.is_file():
            raise RuntimeError(
                "Stanford POS Tagger files are missing. "
                "Download the Stanford POS model bundle from QWIK's Stanford POS Models window."
            )

        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._start_server()

    def _start_server(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        command = [
            self.java_command,
            f"-Xmx{os.environ.get('QWIK_STANFORD_JAVA_HEAP', '1024m' if self.language == 'de' else '300m')}",
            "-cp",
            str(self.jar),
            "edu.stanford.nlp.tagger.maxent.MaxentTaggerServer",
            "-model",
            str(self.model_path),
            "-port",
            str(port),
            "-encoding",
            "utf-8",
        ]
        if self.language in STANFORD_PRETOKENIZED_LANGUAGES:
            command.extend(["-tokenize", "false"])
        LOGGER.info("Starting Stanford POS server language=%s model=%s", self.language, self.model_path.name)
        try:
            self._process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    raise RuntimeError("The Stanford POS Tagger Java process exited during startup.")
                try:
                    # Readiness probe: connect and close at once. Each request then uses its own connection.
                    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                        pass
                except OSError:
                    time.sleep(0.1)
                    continue
                self._port = port
                LOGGER.info("Stanford POS server ready language=%s", self.language)
                return
            raise RuntimeError("Timed out waiting for the Stanford POS Tagger server.")
        except Exception:
            self.close()
            raise

    def tokenize(self, text: str) -> tuple[Token, ...]:
        """Tag raw text and translate Stanford's ``word_TAG`` output."""
        if not text:
            return ()
        started = time.perf_counter()
        request_text = _pretokenize_text(text, self.language) if self.language in STANFORD_PRETOKENIZED_LANGUAGES else str(text)
        # One request is one line: any line break inside the text would start a second request.
        line = " ".join(request_text.split())
        if not line:
            return ()
        with self._lock:
            output = self._request(line)

        tokens: list[Token] = []
        for tagged in output.split():
            separator = next((candidate for candidate in ("_", "/", "#") if candidate in tagged), "")
            if not separator:
                continue
            surface, tag = tagged.rsplit(separator, 1)
            surface = normalize_text(surface)
            tag = normalize_text(tag)
            if not surface or _is_punctuation(surface):
                continue
            tokens.append(
                Token(
                    position=len(tokens),
                    surface=surface,
                    lemma=surface,
                    normalized=normalize_token(surface),
                    pos_raw=tag,
                    pos=normalize_pos(tag),
                )
            )
        LOGGER.debug(
            "Stanford POS tagged language=%s chars=%d tokens=%d elapsed=%.3fs",
            self.language,
            len(text),
            len(tokens),
            time.perf_counter() - started,
        )
        return tuple(tokens)

    def _request(self, line: str) -> str:
        """Send one line on a fresh connection and read the reply up to end-of-file.

        MaxentTaggerServer ends a session when its input ends, so half-closing the
        write side marks the end of the request and the reply ends when the server
        closes. The Java process stays alive between requests.
        """
        if self._port is None or self._process is None or self._process.poll() is not None:
            raise RuntimeError("The Stanford POS Tagger server is not running.")
        try:
            with socket.create_connection(("127.0.0.1", self._port), timeout=120) as connection:
                connection.sendall((line + "\n").encode("utf-8"))
                connection.shutdown(socket.SHUT_WR)
                chunks = bytearray()
                while True:
                    chunk = connection.recv(65536)
                    if not chunk:
                        break
                    chunks.extend(chunk)
            output = bytes(chunks).decode("utf-8", errors="replace").strip()
        except (OSError, UnicodeError) as exc:
            raise RuntimeError("The Stanford POS Tagger server stopped responding.") from exc
        if not output:
            raise RuntimeError("The Stanford POS Tagger server stopped responding.")
        return output

    def close(self) -> None:
        process = self._process
        self._process = None
        self._port = None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _is_punctuation(value: str) -> bool:
    return bool(value) and all(unicodedata.category(character).startswith("P") for character in value)


_HAN_RUN = re.compile(r"[\u3400-\u9fff\u3005-\u3007\uf900-\ufaff\U00020000-\U0003ffff]+")
_PRETOKEN_PIECE = re.compile(
    r"[\u3400-\u9fff\u3005-\u3007\uf900-\ufaff\U00020000-\U0003ffff]+|\w+|[^\w\s]",
    flags=re.UNICODE,
)
_CHINESE_SEGMENTER: Any = None
_CHINESE_SEGMENTER_LOCK = threading.Lock()


def _chinese_segmenter() -> Any:
    """Return a lazily created, cached jieba tokenizer for Chinese text."""
    global _CHINESE_SEGMENTER
    with _CHINESE_SEGMENTER_LOCK:
        if _CHINESE_SEGMENTER is None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    warnings.simplefilter("ignore", DeprecationWarning)
                    import jieba

                jieba.setLogLevel(logging.WARNING)
                _CHINESE_SEGMENTER = jieba.Tokenizer()
            except ImportError as exc:
                raise RuntimeError(
                    "Chinese word segmentation requires jieba. Install it with: uv sync"
                ) from exc
        return _CHINESE_SEGMENTER


def _pretokenize_text(value: str, language: str) -> str:
    """Provide whitespace tokenization for Stanford's UD model variants.

    For Chinese, Han runs are split into words with jieba (the tagger model
    expects word-segmented input); other word characters and punctuation are
    kept as separate pieces so accented Latin words stay whole.
    """
    if language != "zh":
        pieces = re.findall(r"\w+|[^\w\s]", str(value), flags=re.UNICODE)
        return " ".join(pieces)
    segmenter = _chinese_segmenter()
    pieces: list[str] = []
    for piece in _PRETOKEN_PIECE.findall(str(value)):
        if _HAN_RUN.fullmatch(piece):
            pieces.extend(word for word in segmenter.cut(piece) if word.strip())
        elif piece.strip():
            pieces.append(piece)
    return " ".join(pieces)


DEFAULT_TOKENIZERS.register("fugashi", FugashiTokenizer)
DEFAULT_TOKENIZERS.register("stanford", StanfordPOSTagger)
