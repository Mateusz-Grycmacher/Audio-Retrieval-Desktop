"""Repositories and stage transactions; LLD §4.4.

Every write function is one transaction of its own; the current status is checked
inside it, so the check and the write are atomic.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Collection, Iterable, Sequence
from typing import Any, cast

from ard.core.db.connection import transaction
from ard.core.db.types import (
    FileInfo,
    MediaInfo,
    RecordingRow,
    SegmentIn,
    SegmentRow,
    SessionRow,
    Status,
    Word,
)
from ard.core.errors import InvalidRelPath, InvalidTransition
from ard.core.paths import RelPath, normalize_rel, session_of

__all__ = [
    "ERROR_MSG_MAX",
    "add_recording",
    "commit_transcription",
    "delete_recording",
    "find_recording",
    "get_recording",
    "list_recordings",
    "list_segments",
    "list_sessions",
    "mark_error",
    "move_recording",
    "reset_to_pending",
    "reset_to_transcribed",
]

ERROR_MSG_MAX = 2000

_ANY: frozenset[Status] = frozenset({"pending", "transcribed", "done", "error"})

_SELECT_RECORDINGS = (
    "SELECT id, session_id, rel_path, file_size, file_mtime, fingerprint, duration_s, container, "
    "video_codec, audio_codec, seek_warning, status, error_msg, asr_model, glossary_hash, "
    "processed_at, origin_host, origin_db_id FROM recordings"
)


# --- reads ------------------------------------------------------------------------------


def _recording(row: tuple[Any, ...]) -> RecordingRow:
    values = list(row)
    values[10] = bool(values[10])
    return RecordingRow(*values)


def list_sessions(conn: sqlite3.Connection) -> list[SessionRow]:
    rows = conn.execute("SELECT id, name FROM sessions ORDER BY name").fetchall()
    return [SessionRow(*row) for row in rows]


def get_recording(conn: sqlite3.Connection, recording_id: int) -> RecordingRow | None:
    row = conn.execute(_SELECT_RECORDINGS + " WHERE id = ?", (recording_id,)).fetchone()
    return None if row is None else _recording(row)


def find_recording(conn: sqlite3.Connection, rel: RelPath) -> RecordingRow | None:
    row = conn.execute(_SELECT_RECORDINGS + " WHERE rel_path = ?", (rel,)).fetchone()
    return None if row is None else _recording(row)


def list_recordings(
    conn: sqlite3.Connection,
    *,
    statuses: Iterable[Status] | None = None,
    session_ids: Iterable[int] | None = None,
) -> list[RecordingRow]:
    where: list[str] = []
    params: list[Any] = []
    for column, values in (("status", statuses), ("session_id", session_ids)):
        if values is None:
            continue
        items = list(values)
        if not items:
            return []
        where.append(f"{column} IN ({', '.join('?' * len(items))})")
        params.extend(items)
    # Only fixed column names and "?" placeholders are joined in; every value is bound.
    sql = _SELECT_RECORDINGS
    if where:
        sql += " WHERE " + " AND ".join(where)
    rows = conn.execute(sql + " ORDER BY rel_path", params).fetchall()
    return [_recording(row) for row in rows]


def list_segments(conn: sqlite3.Connection, recording_id: int) -> list[SegmentRow]:
    rows = conn.execute(
        "SELECT id, recording_id, idx, start_s, end_s, text, words_json FROM segments "
        "WHERE recording_id = ? ORDER BY idx",
        (recording_id,),
    ).fetchall()
    return [
        SegmentRow(row[0], row[1], row[2], row[3], row[4], row[5], _load_words(row[6]))
        for row in rows
    ]


def _load_words(raw: str | None) -> tuple[Word, ...] | None:
    if raw is None:
        return None
    return tuple(Word(*item) for item in json.loads(raw))


def _dump_words(words: tuple[Word, ...] | None) -> str | None:
    if words is None:
        return None
    items = [[w.text, w.start_s, w.end_s, w.prob] for w in words]
    return json.dumps(items, ensure_ascii=False, allow_nan=False)


# --- helpers for writes -----------------------------------------------------------------


def _require(
    conn: sqlite3.Connection,
    recording_id: int,
    allowed: Collection[Status],
    fingerprint: str | None = None,
) -> None:
    """Raise InvalidTransition unless the recording exists in an allowed status and, for a
    stage write, still has the fingerprint its job was built with (ids are reused and a
    reset may keep the status, so the status alone does not identify the job)."""
    row = conn.execute(
        "SELECT status, fingerprint FROM recordings WHERE id = ?", (recording_id,)
    ).fetchone()
    status = "missing" if row is None else cast(str, row[0])
    if status not in allowed:
        raise InvalidTransition(
            f"recording {recording_id} is {status}, expected one of {sorted(allowed)}",
            recording_id=recording_id,
            status=status,
        )
    if fingerprint is not None and row[1] != fingerprint:
        raise InvalidTransition(
            f"recording {recording_id} was replaced (fingerprint changed) since the job started",
            recording_id=recording_id,
            status=status,
        )


def _checked_rel(rel: RelPath) -> RelPath:
    """A RelPath must already be normalized (NFC, "/", <session>/<file>); NewType is not checked."""
    if normalize_rel(rel) != rel:
        raise InvalidRelPath(f"not a normalized relative path: {rel!r}")
    return rel


def _session_for(conn: sqlite3.Connection, rel: RelPath) -> int:
    name = session_of(rel)
    conn.execute("INSERT INTO sessions(name) VALUES (?) ON CONFLICT(name) DO NOTHING", (name,))
    row = conn.execute("SELECT id FROM sessions WHERE name = ?", (name,)).fetchone()
    return cast(int, row[0])


def _prune_session(conn: sqlite3.Connection, session_id: int) -> None:
    conn.execute(
        "DELETE FROM sessions WHERE id = ? "
        "AND NOT EXISTS (SELECT 1 FROM recordings WHERE session_id = ?)",
        (session_id, session_id),
    )


def _session_of_recording(conn: sqlite3.Connection, recording_id: int) -> int:
    row = conn.execute("SELECT session_id FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    return cast(int, row[0])


def _delete_chunks(conn: sqlite3.Connection, recording_id: int) -> None:
    """Chunks with their FTS rows (external content: explicit 'delete') and vectors."""
    conn.execute(
        "INSERT INTO chunks_fts(chunks_fts, rowid, text_stem) "
        "SELECT 'delete', id, text_stem FROM chunks WHERE recording_id = ?",
        (recording_id,),
    )
    conn.execute(
        "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE recording_id = ?)",
        (recording_id,),
    )
    conn.execute("DELETE FROM chunks WHERE recording_id = ?", (recording_id,))


def _delete_derived(conn: sqlite3.Connection, recording_id: int) -> None:
    _delete_chunks(conn, recording_id)
    conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))


def _check_span(what: str, start: float, end: float) -> None:
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"{what}: time is not finite ({start}, {end})")
    if not 0 <= start <= end:
        raise ValueError(f"{what}: needs 0 <= start <= end, got ({start}, {end})")


def _validate(segments: Sequence[SegmentIn]) -> None:
    previous = 0.0
    for i, seg in enumerate(segments):
        _check_span(f"segment {i}", seg.start_s, seg.end_s)
        if seg.start_s < previous:
            raise ValueError(f"segment {i}: start {seg.start_s} before the previous {previous}")
        previous = seg.start_s
        for j, word in enumerate(seg.words or ()):
            _check_span(f"segment {i} word {j}", word.start_s, word.end_s)
            if not 0 <= word.prob <= 1:  # also rejects NaN
                raise ValueError(f"segment {i} word {j}: prob {word.prob} outside [0, 1]")


# --- writes -----------------------------------------------------------------------------


def add_recording(conn: sqlite3.Connection, rel: RelPath, info: FileInfo) -> int:
    rel = _checked_rel(rel)
    with transaction(conn):
        session_id = _session_for(conn, rel)
        cur = conn.execute(
            "INSERT INTO recordings(session_id, rel_path, file_size, file_mtime, fingerprint, "
            "status) VALUES (?, ?, ?, ?, ?, 'pending')",
            (session_id, rel, info.file_size, info.file_mtime, info.fingerprint),
        )
        return cast(int, cur.lastrowid)


def move_recording(conn: sqlite3.Connection, recording_id: int, new_rel: RelPath) -> None:
    new_rel = _checked_rel(new_rel)
    with transaction(conn):
        _require(conn, recording_id, _ANY)
        old_session = _session_of_recording(conn, recording_id)
        new_session = _session_for(conn, new_rel)
        conn.execute(
            "UPDATE recordings SET rel_path = ?, session_id = ? WHERE id = ?",
            (new_rel, new_session, recording_id),
        )
        conn.execute(
            "UPDATE chunks_vec SET session_id = ? "
            "WHERE chunk_id IN (SELECT id FROM chunks WHERE recording_id = ?)",
            (new_session, recording_id),
        )
        if old_session != new_session:
            _prune_session(conn, old_session)


def delete_recording(conn: sqlite3.Connection, recording_id: int) -> None:
    with transaction(conn):
        _require(conn, recording_id, _ANY)
        session_id = _session_of_recording(conn, recording_id)
        _delete_derived(conn, recording_id)
        conn.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
        _prune_session(conn, session_id)


def reset_to_pending(
    conn: sqlite3.Connection, recording_id: int, info: FileInfo | None = None
) -> None:
    with transaction(conn):
        _require(conn, recording_id, _ANY)
        _delete_derived(conn, recording_id)
        conn.execute(
            "UPDATE recordings SET status = 'pending', duration_s = NULL, container = NULL, "
            "video_codec = NULL, audio_codec = NULL, seek_warning = 0, error_msg = NULL, "
            "asr_model = NULL, glossary_hash = NULL, processed_at = NULL, origin_host = NULL, "
            "origin_db_id = NULL WHERE id = ?",
            (recording_id,),
        )
        if info is not None:
            conn.execute(
                "UPDATE recordings SET file_size = ?, file_mtime = ?, fingerprint = ? WHERE id = ?",
                (info.file_size, info.file_mtime, info.fingerprint, recording_id),
            )


def reset_to_transcribed(conn: sqlite3.Connection, recording_id: int) -> None:
    with transaction(conn):
        _require(conn, recording_id, {"done"})
        _delete_chunks(conn, recording_id)
        conn.execute(
            "UPDATE recordings SET status = 'transcribed', processed_at = NULL, "
            "origin_host = NULL, origin_db_id = NULL WHERE id = ?",
            (recording_id,),
        )


def commit_transcription(
    conn: sqlite3.Connection,
    recording_id: int,
    segments: Sequence[SegmentIn],
    *,
    fingerprint: str,
    media: MediaInfo,
    asr_model: str,
    glossary_hash: str | None,
) -> None:
    _validate(segments)
    rows = [
        (recording_id, idx, seg.start_s, seg.end_s, seg.text, _dump_words(seg.words))
        for idx, seg in enumerate(segments)
    ]
    with transaction(conn):
        _require(conn, recording_id, {"pending"}, fingerprint)
        _delete_derived(conn, recording_id)
        conn.executemany(
            "INSERT INTO segments(recording_id, idx, start_s, end_s, text, words_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.execute(
            "UPDATE recordings SET status = 'transcribed', duration_s = ?, container = ?, "
            "video_codec = ?, audio_codec = ?, seek_warning = ?, asr_model = ?, "
            "glossary_hash = ?, error_msg = NULL WHERE id = ?",
            (
                media.duration_s,
                media.container,
                media.video_codec,
                media.audio_codec,
                int(media.seek_warning),
                asr_model,
                glossary_hash,
                recording_id,
            ),
        )


def mark_error(
    conn: sqlite3.Connection, recording_id: int, message: str, *, fingerprint: str
) -> None:
    with transaction(conn):
        _require(conn, recording_id, _ANY, fingerprint)
        conn.execute(
            "UPDATE recordings SET status = 'error', error_msg = ? WHERE id = ?",
            (message[:ERROR_MSG_MAX], recording_id),
        )
