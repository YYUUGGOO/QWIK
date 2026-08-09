"""Project-relative source path handling."""

from pathlib import Path


def portable_source_path(path: str | Path, project_root: str | Path) -> str:
    """Return a stable path for storage, relative to *project_root* when possible."""
    root = Path(project_root).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        # An external source cannot be made portable without changing its meaning.
        return candidate.as_posix()


def resolve_source_path(stored_path: str, project_root: str | Path, path_kind: str = "relative") -> Path:
    """Resolve a stored source path without depending on the process cwd."""
    path = Path(stored_path)
    if path_kind == "relative" and not path.is_absolute():
        return (Path(project_root).expanduser().resolve() / path).resolve()
    return path.expanduser().resolve()

