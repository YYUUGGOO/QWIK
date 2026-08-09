"""Recoverable project backups used before schema upgrades."""

from datetime import datetime, timezone
from pathlib import Path
import shutil


def backup_database(path: str | Path) -> Path:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = source.with_name(f"{source.name}.before-migration.{stamp}.bak")
    shutil.copy2(source, destination)
    return destination
