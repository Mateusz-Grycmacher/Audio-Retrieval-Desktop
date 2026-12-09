"""Forward schema migrations; LLD §4.3 and the db-migration skill.

Each step is a module ``v<NNNN>_<name>.py`` with ``upgrade(conn)``, registered by hand in
``MIGRATIONS`` (no module discovery: it is fragile in a PyInstaller bundle).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from ard.core.db import schema

__all__ = ["MIGRATIONS", "Migration", "migrate"]


@dataclass(frozen=True)
class Migration:
    version: int  # the schema_version it produces
    name: str
    upgrade: Callable[[sqlite3.Connection], None]
    # True for a table rebuild (create new, copy, DROP old, rename): with foreign keys on,
    # DROP TABLE would cascade-delete the children. Checked with foreign_key_check instead.
    foreign_keys_off: bool = False


from ard.core.db.migrations import (  # noqa: E402
    v0002_app_versions_chunking_params,
    v0003_fts_fold_diacritics,
)

MIGRATIONS: tuple[Migration, ...] = (  # versions 2..CURRENT_SCHEMA_VERSION, in order
    Migration(2, "app_versions_chunking_params", v0002_app_versions_chunking_params.upgrade),
    Migration(3, "fts_fold_diacritics", v0003_fts_fold_diacritics.upgrade),
)

_SET_META = (
    "INSERT INTO meta (key, value) VALUES (?, ?) "
    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
)


def _run_step(conn: sqlite3.Connection, step: Migration) -> bool:
    """One step in its own transaction; False when another connection applied it meanwhile."""
    from ard.core.db.connection import transaction  # connection imports this module

    with transaction(conn):
        if schema.schema_version(conn) >= step.version:  # re-read under the write lock
            return False
        step.upgrade(conn)
        if not conn.in_transaction:
            # e.g. executescript() COMMITs: the step was not atomic
            raise RuntimeError(f"migration {step.version} ended the transaction itself")
        if step.foreign_keys_off and conn.execute("PRAGMA foreign_key_check").fetchone():
            raise sqlite3.IntegrityError(f"migration {step.version} broke foreign keys")
        conn.executemany(
            _SET_META,
            [
                ("schema_version", str(step.version)),
                ("updated_at", schema.utc_now()),
                ("app_version", schema.app_version()),
            ],
        )
    return True


def migrate(conn: sqlite3.Connection) -> list[int]:
    """Run every migration above the stored version, each in its own transaction.

    A failing step rolls back and propagates; earlier steps stay. Makes no backup
    (``open_db`` does that first). Returns the versions applied.
    """
    stored = schema.schema_version(conn)
    applied: list[int] = []
    for step in MIGRATIONS:
        if step.version <= stored or step.version > schema.CURRENT_SCHEMA_VERSION:
            continue
        if not step.foreign_keys_off:
            if _run_step(conn, step):
                applied.append(step.version)
            continue
        # PRAGMA foreign_keys is a no-op inside a transaction: switch it around the step.
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            if _run_step(conn, step):
                applied.append(step.version)
        finally:
            conn.execute("PRAGMA foreign_keys = ON")
    return applied
