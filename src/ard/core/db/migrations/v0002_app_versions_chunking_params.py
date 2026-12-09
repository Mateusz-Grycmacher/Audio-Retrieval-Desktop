"""Schema 2: per-recording app versions and chunking parameters (ADR-0025, ADR-0026; LLD §4.3).

Additive. Plain SQL only: a migration must not depend on application code that may change.
"""

from __future__ import annotations

import json
import sqlite3

_COLUMNS = ("asr_app_version", "index_app_version", "chunking_params")


def upgrade(conn: sqlite3.Connection) -> None:
    for column in _COLUMNS:
        conn.execute(f"ALTER TABLE recordings ADD COLUMN {column} TEXT")
    row = conn.execute("SELECT value FROM meta WHERE key = 'chunking_version'").fetchone()
    legacy = json.dumps(
        {"legacy_chunking_version": str(row[0]) if row is not None else "unknown"},
        ensure_ascii=False,
    )
    conn.execute(
        "UPDATE recordings SET chunking_params = ? "
        "WHERE id IN (SELECT DISTINCT recording_id FROM chunks)",
        (legacy,),
    )
    conn.execute("DELETE FROM meta WHERE key = 'chunking_version'")
