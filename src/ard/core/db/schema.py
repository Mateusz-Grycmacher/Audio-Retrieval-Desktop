"""Schema DDL, meta access and schema_version; LLD §4.3."""

from __future__ import annotations

import importlib.metadata
import re
import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime

from ard.core.errors import NotAnArdDatabase

__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "DDL",
    "app_version",
    "read_meta",
    "schema_version",
    "statements",
    "utc_now",
]

CURRENT_SCHEMA_VERSION = 3

DDL = """
CREATE TABLE meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE sessions (
  id    INTEGER PRIMARY KEY,
  name  TEXT NOT NULL UNIQUE
);

CREATE TABLE recordings (
  id            INTEGER PRIMARY KEY,
  session_id    INTEGER NOT NULL REFERENCES sessions(id),
  rel_path      TEXT NOT NULL UNIQUE,
  file_size     INTEGER NOT NULL,
  file_mtime    REAL NOT NULL,
  fingerprint   TEXT NOT NULL,
  duration_s    REAL,
  container     TEXT,
  video_codec   TEXT,
  audio_codec   TEXT,
  seek_warning  INTEGER NOT NULL DEFAULT 0,
  status        TEXT NOT NULL CHECK (status IN ('pending', 'transcribed', 'done', 'error')),
  error_msg     TEXT,
  asr_model     TEXT,
  glossary_hash TEXT,
  processed_at  TEXT,
  origin_host   TEXT,
  origin_db_id  TEXT,
  asr_app_version   TEXT,
  index_app_version TEXT,
  chunking_params   TEXT
);
CREATE INDEX ix_recordings_session ON recordings(session_id);

CREATE TABLE segments (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  text          TEXT NOT NULL,
  words_json    TEXT
);
CREATE INDEX ix_segments_rec ON segments(recording_id, idx);

CREATE TABLE chunks (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  seg_from      INTEGER NOT NULL,
  seg_to        INTEGER NOT NULL,
  text          TEXT NOT NULL,
  text_stem     TEXT NOT NULL
);
CREATE INDEX ix_chunks_rec ON chunks(recording_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text_stem, content='chunks', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE chunks_vec USING vec0(
  chunk_id   INTEGER PRIMARY KEY,
  session_id INTEGER,
  embedding  float[1024] distance_metric=cosine
);
"""

# ASCII digits only, no sign, spaces or leading zero; at most 9 digits.
_VERSION = re.compile(r"[1-9][0-9]{0,8}")


def statements(script: str) -> Iterator[str]:
    """Split a script into complete statements, so they run inside one transaction.

    ``executescript`` would COMMIT a pending transaction first.
    """
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer.strip()
            buffer = ""
    if buffer.strip():
        yield buffer.strip()


def utc_now() -> str:
    """UTC ISO-8601 with microseconds and a trailing ``Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def app_version() -> str:
    try:
        return importlib.metadata.version("ard")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0+unknown"


def read_meta(conn: sqlite3.Connection) -> dict[str, str]:
    return {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM meta")}


def schema_version(conn: sqlite3.Connection) -> int:
    """The stored schema_version; NotAnArdDatabase when missing or not a positive integer."""
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
    ).fetchone()
    if has_meta is None:
        raise NotAnArdDatabase("no meta table")
    # Only a bounded prefix is read: the file may be untrusted (an import).
    row = conn.execute(
        "SELECT typeof(value), substr(value, 1, 16) FROM meta WHERE key = 'schema_version'"
    ).fetchone()
    if row is None:
        raise NotAnArdDatabase("no schema_version in meta")
    kind, value = row
    if kind != "text" or not _VERSION.fullmatch(value):
        raise NotAnArdDatabase(f"invalid schema_version {str(value)[:16]!r}")
    return int(value)
