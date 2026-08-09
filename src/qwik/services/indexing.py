"""Source fingerprints used to skip unchanged indexing work."""

from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass(frozen=True, slots=True)
class IndexFingerprint:
    source_path: str
    size: int
    modified_ns: int
    content_hash: str = ""
    tokenizer_name: str = ""
    tokenizer_version: str = ""
    parsing_settings: str = ""


def fingerprint_source(path: str | Path, *, tokenizer_name: str = "", tokenizer_version: str = "", parsing_settings: str = "", include_hash: bool = False) -> IndexFingerprint:
    source = Path(path).expanduser().resolve()
    stat = source.stat()
    digest = ""
    if include_hash:
        hasher = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
    return IndexFingerprint(str(source), stat.st_size, stat.st_mtime_ns, digest, tokenizer_name, tokenizer_version, parsing_settings)


def needs_reindex(previous: IndexFingerprint | None, current: IndexFingerprint) -> bool:
    return previous != current
