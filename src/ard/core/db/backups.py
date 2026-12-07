"""Database backups (`<db>.bak-<YYYYMMDD-HHMMSS>`); LLD §4.6."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from ard.core import platform

__all__ = ["KEEP_BACKUPS", "create_backup"]

KEEP_BACKUPS = 3


def _backup_pattern(db_path: Path) -> re.Pattern[str]:
    return re.compile(re.escape(db_path.name) + r"\.bak-(\d{8}-\d{6})(?:-(\d+))?")


def _remove_orphans(db_path: Path) -> None:
    """Delete leftovers of a backup that was killed before its rename (full-size copies)."""
    pattern = re.compile(
        re.escape(db_path.name) + r"\.bak-\d{8}-\d{6}(?:-\d+)?\.tmp(?:-wal|-shm|-journal)?"
    )
    for entry in db_path.parent.iterdir():
        if pattern.fullmatch(entry.name):
            with contextlib.suppress(OSError):
                entry.unlink()


def _prune(db_path: Path) -> None:
    pattern = _backup_pattern(db_path)
    found: list[tuple[tuple[str, int], Path]] = []
    for entry in db_path.parent.iterdir():
        match = pattern.fullmatch(entry.name)
        if match:
            found.append(((match.group(1), int(match.group(2) or 0)), entry))
    found.sort(reverse=True)
    for _, old in found[KEEP_BACKUPS:]:
        with contextlib.suppress(OSError):
            old.unlink()


def create_backup(conn: sqlite3.Connection, db_path: Path) -> Path:
    """Copy the database next to it with ``conn.backup``; keep the 3 newest backups.

    The copy is a rollback-journal file, so it opens read-only without -wal/-shm files.
    The name uses local time; a taken name gets ``-<n>``.
    """
    _remove_orphans(db_path)
    base = f"{db_path.name}.bak-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    target = db_path.with_name(base)
    n = 1
    while target.exists():
        target = db_path.with_name(f"{base}-{n}")
        n += 1
    tmp = target.with_name(target.name + ".tmp")
    try:
        with contextlib.closing(sqlite3.connect(tmp, isolation_level=None)) as copy:
            conn.backup(copy)
            copy.execute("PRAGMA journal_mode = DELETE")
        platform.current().atomic_replace(tmp, target)  # retries on Windows file locks
    except BaseException:
        for suffix in ("", "-journal", "-wal", "-shm"):
            leftover = tmp.with_name(tmp.name + suffix)
            with contextlib.suppress(OSError):
                leftover.unlink(missing_ok=True)
        raise
    _prune(db_path)
    return target
