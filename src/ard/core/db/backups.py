"""Database backups (`<db>.bak-<YYYYMMDD-HHMMSS>`); LLD §4.6."""

from __future__ import annotations

import contextlib
import errno
import re
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from ard.core import platform

__all__ = ["KEEP_BACKUPS", "copy_db", "create_backup", "remove_db"]

KEEP_BACKUPS = 3
_STEP_PAGES = 1000  # 4 MB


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


def copy_db(
    conn: sqlite3.Connection, target: Path, *, check: Callable[[], None] | None = None
) -> None:
    """One consistent copy of an open database as the new file ``target``.

    The copy is a rollback-journal file, so it opens read-only without -wal/-shm files.
    A failed copy leaves nothing behind. ``check`` is called every few MB and may raise to
    stop; the copy then needs a read transaction of its own to stay one snapshot.
    """
    if target.exists():
        raise FileExistsError(errno.EEXIST, "the target of a copy exists", str(target))
    try:
        with contextlib.closing(sqlite3.connect(target, isolation_level=None)) as copy:
            if check is None:
                conn.backup(copy)
            else:
                _copy_in_steps(conn, copy, check)
            copy.execute("PRAGMA journal_mode = DELETE")
    except BaseException:
        remove_db(target)
        raise


def _copy_in_steps(
    conn: sqlite3.Connection, copy: sqlite3.Connection, check: Callable[[], None]
) -> None:
    conn.execute("BEGIN")
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()  # takes the snapshot
        conn.backup(copy, pages=_STEP_PAGES, progress=lambda *_: check())
    finally:
        conn.execute("ROLLBACK")


def remove_db(path: Path) -> None:
    """Delete a closed database file and what SQLite keeps next to it."""
    for suffix in ("", "-journal", "-wal", "-shm"):
        with contextlib.suppress(OSError):
            path.with_name(path.name + suffix).unlink(missing_ok=True)


def create_backup(conn: sqlite3.Connection, db_path: Path) -> Path:
    """Copy the database next to it with ``conn.backup``; keep the 3 newest backups.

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
    copy_db(conn, tmp)
    try:
        platform.current().atomic_replace(tmp, target)  # retries on Windows file locks
    except BaseException:
        remove_db(tmp)
        raise
    _prune(db_path)
    return target
