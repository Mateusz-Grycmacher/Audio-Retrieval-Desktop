"""Repositories and stage transactions; LLD §4.4.

Every write function is one transaction of its own; the current status is checked
inside it, so the check and the write are atomic.
"""

from __future__ import annotations

import json
import math
import platform
import re
import sqlite3
from collections.abc import Collection, Iterable, Sequence
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from ard.core.db.connection import transaction
from ard.core.db.failures import ERROR_MSG_MAX, Failure, dump_failure
from ard.core.db.schema import read_meta, utc_now
from ard.core.db.types import (
    ChunkIn,
    FileInfo,
    IndexInfo,
    MediaInfo,
    RecordingRow,
    SegmentIn,
    SegmentRow,
    SessionRow,
    Status,
    Word,
)
from ard.core.errors import EmbeddingMismatch, InvalidRelPath, InvalidTransition
from ard.core.paths import RelPath, normalize_rel, session_of

__all__ = [
    "ERROR_MSG_MAX",
    "VEC_DIM",
    "add_recording",
    "check_embedding",
    "chunking_summary",
    "commit_index",
    "commit_transcription",
    "delete_recording",
    "find_recording",
    "get_recording",
    "list_chunks",
    "list_recordings",
    "list_segments",
    "list_sessions",
    "mark_error",
    "move_recording",
    "read_index_info",
    "refresh_file_info",
    "reset_failed",
    "reset_to_pending",
    "reset_to_transcribed",
]


VEC_DIM = 1024  # fixed by chunks_vec in the schema

_INDEX_KEYS = ("embedding_model", "embedding_model_revision", "embedding_dim")

_ANY: frozenset[Status] = frozenset({"pending", "transcribed", "done", "error"})

_SELECT_RECORDINGS = (
    "SELECT id, session_id, rel_path, file_size, file_mtime, fingerprint, duration_s, container, "
    "video_codec, audio_codec, seek_warning, status, error_msg, asr_model, glossary_hash, "
    "processed_at, origin_host, origin_db_id, asr_app_version, index_app_version, chunking_params "
    "FROM recordings"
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


def list_chunks(conn: sqlite3.Connection, recording_id: int) -> list[ChunkIn]:
    """The chunks of a recording, by idx."""
    rows = conn.execute(
        "SELECT start_s, end_s, seg_from, seg_to, text, text_stem FROM chunks "
        "WHERE recording_id = ? ORDER BY idx",
        (recording_id,),
    )
    return [ChunkIn(*row) for row in rows]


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


def _delete_index(conn: sqlite3.Connection, recording_id: int) -> None:
    """The chunks and the stage B results of a recording."""
    _delete_chunks(conn, recording_id)
    conn.execute(
        "UPDATE recordings SET processed_at = NULL, origin_host = NULL, origin_db_id = NULL, "
        "index_app_version = NULL, chunking_params = NULL WHERE id = ?",
        (recording_id,),
    )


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


def _clear_to_pending(conn: sqlite3.Connection, recording_id: int) -> None:
    _delete_index(conn, recording_id)
    conn.execute("DELETE FROM segments WHERE recording_id = ?", (recording_id,))
    conn.execute(
        "UPDATE recordings SET status = 'pending', duration_s = NULL, container = NULL, "
        "video_codec = NULL, audio_codec = NULL, seek_warning = 0, error_msg = NULL, "
        "asr_model = NULL, glossary_hash = NULL, asr_app_version = NULL WHERE id = ?",
        (recording_id,),
    )


def reset_to_pending(
    conn: sqlite3.Connection, recording_id: int, info: FileInfo | None = None
) -> None:
    with transaction(conn):
        _require(conn, recording_id, _ANY)
        _clear_to_pending(conn, recording_id)
        if info is not None:
            conn.execute(
                "UPDATE recordings SET file_size = ?, file_mtime = ?, fingerprint = ? WHERE id = ?",
                (info.file_size, info.file_mtime, info.fingerprint, recording_id),
            )


def refresh_file_info(conn: sqlite3.Connection, recording_id: int, info: FileInfo) -> None:
    with transaction(conn):
        _require(conn, recording_id, _ANY)
        conn.execute(
            "UPDATE recordings SET file_size = ?, file_mtime = ?, fingerprint = ? WHERE id = ?",
            (info.file_size, info.file_mtime, info.fingerprint, recording_id),
        )


def reset_to_transcribed(conn: sqlite3.Connection, recording_id: int) -> None:
    with transaction(conn):
        _require(conn, recording_id, {"done"})
        _delete_index(conn, recording_id)
        conn.execute("UPDATE recordings SET status = 'transcribed' WHERE id = ?", (recording_id,))


def commit_transcription(
    conn: sqlite3.Connection,
    recording_id: int,
    segments: Sequence[SegmentIn],
    *,
    fingerprint: str,
    media: MediaInfo,
    asr_model: str,
    glossary_hash: str | None,
    app_version: str,
) -> None:
    _check_app_version(app_version)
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
            "glossary_hash = ?, asr_app_version = ?, error_msg = NULL WHERE id = ?",
            (
                media.duration_s,
                media.container,
                media.video_codec,
                media.audio_codec,
                int(media.seek_warning),
                asr_model,
                glossary_hash,
                app_version,
                recording_id,
            ),
        )


def chunking_summary(conn: sqlite3.Connection) -> dict[str, int]:
    """Done recordings per ``chunking_params`` (``""`` for none); LLD §4.4."""
    rows = conn.execute(
        "SELECT coalesce(chunking_params, ''), count(*) FROM recordings "
        "WHERE status = 'done' GROUP BY 1"
    )
    return {str(params): int(count) for params, count in rows}


def _check_app_version(app_version: str) -> None:
    if not app_version:
        raise ValueError("app_version must not be empty")


def _check_chunking_params(chunking_params: str) -> None:
    try:
        parsed = json.loads(chunking_params)
    except (TypeError, ValueError) as exc:
        raise ValueError("chunking_params is not JSON") from exc
    if not isinstance(parsed, dict):
        raise ValueError("chunking_params must be a JSON object")


def mark_error(
    conn: sqlite3.Connection, recording_id: int, failure: Failure, *, fingerprint: str
) -> None:
    """Status ``error`` with the reason; chunks and vectors go, the transcription stays."""
    message = dump_failure(failure)
    with transaction(conn):
        _require(conn, recording_id, _ANY, fingerprint)
        _delete_index(conn, recording_id)
        conn.execute(
            "UPDATE recordings SET status = 'error', error_msg = ? WHERE id = ?",
            (message, recording_id),
        )


def reset_failed(conn: sqlite3.Connection, recording_id: int) -> Status:
    """Put a failed recording back before the stage that failed (ADR-0033)."""
    with transaction(conn):
        _require(conn, recording_id, {"error"})
        (asr_model,) = conn.execute(
            "SELECT asr_model FROM recordings WHERE id = ?", (recording_id,)
        ).fetchone()
        if asr_model is None:
            _clear_to_pending(conn, recording_id)
            return "pending"
        _delete_index(conn, recording_id)
        conn.execute(
            "UPDATE recordings SET status = 'transcribed', error_msg = NULL WHERE id = ?",
            (recording_id,),
        )
        return "transcribed"


# --- stage B and the index meta keys ----------------------------------------------------


_POSITIVE_INT = re.compile(r"[1-9][0-9]{0,8}")


def read_index_info(conn: sqlite3.Connection) -> IndexInfo | None:
    """The stored index keys; None when any is missing or a number is not canonical."""
    meta = read_meta(conn)
    if not all(key in meta for key in _INDEX_KEYS):
        return None
    if not _POSITIVE_INT.fullmatch(meta["embedding_dim"]):
        return None
    return IndexInfo(
        embedding_model=meta["embedding_model"],
        embedding_model_revision=meta["embedding_model_revision"],
        embedding_dim=int(meta["embedding_dim"]),
    )


def _describe(info: IndexInfo | None) -> str:
    if info is None:
        return "unknown"
    return f"{info.embedding_model}@{info.embedding_model_revision} ({info.embedding_dim})"


def _has_chunks(conn: sqlite3.Connection) -> bool:
    return bool(conn.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0])


def check_embedding(conn: sqlite3.Connection, local: IndexInfo) -> None:
    """EmbeddingMismatch when chunks exist and their embedding differs from ``local`` or is
    unknown (no valid index keys)."""
    if not _has_chunks(conn):
        return
    stored = read_index_info(conn)
    if stored != local:
        raise EmbeddingMismatch(
            "database vectors come from another embedding model",
            local=_describe(local),
            other=_describe(stored),
        )


def _validate_index(
    chunks: Sequence[ChunkIn], vectors: npt.NDArray[Any], index: IndexInfo
) -> npt.NDArray[np.float32]:
    if index.embedding_dim != VEC_DIM:
        raise ValueError(f"embedding_dim {index.embedding_dim} != {VEC_DIM} (schema)")
    if vectors.ndim != 2 or vectors.shape != (len(chunks), VEC_DIM):
        raise ValueError(f"vectors shape {vectors.shape} != ({len(chunks)}, {VEC_DIM})")
    if not np.issubdtype(vectors.dtype, np.floating):
        raise ValueError(f"vectors must be a real floating-point array, got {vectors.dtype}")
    limit = float(np.finfo(np.float32).max)
    if not (np.isfinite(vectors).all() and (vectors.size == 0 or np.abs(vectors).max() <= limit)):
        raise ValueError("vectors contain values that are not finite float32")
    out = np.ascontiguousarray(vectors, dtype="<f4")
    previous = 0.0
    for i, chunk in enumerate(chunks):
        _check_span(f"chunk {i}", chunk.start_s, chunk.end_s)
        if chunk.start_s < previous:
            raise ValueError(f"chunk {i}: start {chunk.start_s} before the previous {previous}")
        previous = chunk.start_s
        if not 0 <= chunk.seg_from <= chunk.seg_to:
            raise ValueError(f"chunk {i}: needs 0 <= seg_from <= seg_to")
    return out


def _write_index_meta(conn: sqlite3.Connection, index: IndexInfo) -> None:
    values = (
        index.embedding_model,
        index.embedding_model_revision,
        str(index.embedding_dim),
    )
    conn.executemany(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        list(zip(_INDEX_KEYS, values, strict=True)),
    )


def commit_index(
    conn: sqlite3.Connection,
    recording_id: int,
    chunks: Sequence[ChunkIn],
    vectors: npt.NDArray[Any],
    *,
    fingerprint: str,
    index: IndexInfo,
    chunking_params: str,
    app_version: str,
) -> None:
    _check_chunking_params(chunking_params)
    _check_app_version(app_version)
    rows = _validate_index(chunks, vectors, index)
    with transaction(conn):
        _require(conn, recording_id, {"transcribed"}, fingerprint)
        segment_count = conn.execute(
            "SELECT count(*) FROM segments WHERE recording_id = ?", (recording_id,)
        ).fetchone()[0]
        for i, chunk in enumerate(chunks):
            if chunk.seg_to >= segment_count:
                raise ValueError(f"chunk {i}: seg_to {chunk.seg_to} >= {segment_count} segments")
        _delete_chunks(conn, recording_id)
        stored = read_index_info(conn)
        if not _has_chunks(conn):
            if stored != index:
                _write_index_meta(conn, index)
        elif stored != index:
            raise EmbeddingMismatch(
                "chunks of this database were made with another embedding model",
                local=_describe(index),
                other=_describe(stored),
            )
        session_id = _session_of_recording(conn, recording_id)
        for idx, (chunk, vector) in enumerate(zip(chunks, rows, strict=True)):
            cur = conn.execute(
                "INSERT INTO chunks(recording_id, idx, start_s, end_s, seg_from, seg_to, text, "
                "text_stem) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    recording_id,
                    idx,
                    chunk.start_s,
                    chunk.end_s,
                    chunk.seg_from,
                    chunk.seg_to,
                    chunk.text,
                    chunk.text_stem,
                ),
            )
            chunk_id = cur.lastrowid
            conn.execute(
                "INSERT INTO chunks_fts(rowid, text_stem) VALUES (?, ?)",
                (chunk_id, chunk.text_stem),
            )
            conn.execute(
                "INSERT INTO chunks_vec(chunk_id, session_id, embedding) VALUES (?, ?, ?)",
                (chunk_id, session_id, vector.tobytes()),
            )
        db_id = read_meta(conn).get("db_id")
        conn.execute(
            "UPDATE recordings SET status = 'done', processed_at = ?, origin_host = ?, "
            "origin_db_id = ?, index_app_version = ?, chunking_params = ? WHERE id = ?",
            (utc_now(), platform.node(), db_id, app_version, chunking_params, recording_id),
        )
