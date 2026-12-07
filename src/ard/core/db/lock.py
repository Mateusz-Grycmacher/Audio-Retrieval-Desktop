"""Database lock: an OS-level lock on ``<real path of the database>.lock``; LLD §4.2."""

from __future__ import annotations

import errno
import os
from pathlib import Path

from ard.core import platform
from ard.core.errors import DbLocked
from ard.core.platform import FileLock

__all__ = ["lock_db", "lock_path"]


def lock_path(db_path: Path) -> Path:
    """The lock file of a database: its real path (symlinks and ``..`` resolved) plus ``.lock``."""
    real = Path(os.path.realpath(db_path))
    return real.with_name(real.name + ".lock")


def lock_db(db_path: Path, *, create: bool = False) -> FileLock:
    """Take the exclusive lock of a database; raises ``DbLocked(path=str(db_path))`` if held.

    Without ``create`` a missing database raises ``FileNotFoundError`` and nothing is created
    (like ``open_db``); with it, a missing parent directory is created.
    """
    real = Path(os.path.realpath(db_path))
    path = real.with_name(real.name + ".lock")
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not real.is_file():
        raise FileNotFoundError(errno.ENOENT, "database not found", str(db_path))
    try:
        return platform.current().lock_file(path)
    except DbLocked as exc:
        raise DbLocked(f"database locked by another process: {db_path}", path=str(db_path)) from exc
