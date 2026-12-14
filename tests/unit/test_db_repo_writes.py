"""Repository writes: stage transactions and status transitions (LLD §4.4, §4.7, HLD §2.2).

A real database from `open_db(create=True)` in tmp_path. Chunks, FTS rows and vectors
(stage B, not part of this slice) are inserted by raw SQL (`dbdata`). Synthetic names only.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ard.core.db import failures, repo
from ard.core.db.connection import open_db, transaction
from ard.core.db.types import (
    ChunkIn,
    FileInfo,
    IndexInfo,
    MediaInfo,
    RecordingRow,
    SegmentIn,
    Status,
    Word,
)
from ard.core.errors import DbError, InvalidRelPath, InvalidTransition
from ard.core.paths import RelPath
from dbdata import (
    check_fts_integrity,
    chunk_count,
    fill_stage_results,
    fill_versions,
    force_status,
    fts_rowids,
    insert_chunks,
    insert_segments,
    rel,
    segment_count,
    session_id,
    session_names,
    snapshot,
    unit_vectors,
    vec_sessions,
)

STATUSES: list[Status] = ["pending", "transcribed", "done", "error"]
INFO = FileInfo(file_size=123456, file_mtime=1700000000.5, fingerprint="fp-a")
MEDIA = MediaInfo(
    duration_s=3601.25,
    container="avi",
    video_codec="mpeg4",
    audio_codec="mp3",
    seek_warning=True,
)
SEG = SegmentIn(0.0, 1.0, "tekst")

Op = Callable[[sqlite3.Connection, int], None]


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


def _info(n: int) -> FileInfo:
    return FileInfo(file_size=1000 + n, file_mtime=1700000000.25 + n, fingerprint=f"fp-{n}")


def _row(conn: sqlite3.Connection, rid: int) -> RecordingRow:
    row = repo.get_recording(conn, rid)
    assert row is not None
    return row


def _fp(conn: sqlite3.Connection, rid: int) -> str:
    """The stored fingerprint, i.e. what the worker's job was built with."""
    row = conn.execute("SELECT fingerprint FROM recordings WHERE id = ?", (rid,)).fetchone()
    return "fp-of-missing-recording" if row is None else str(row[0])


def _commit(
    conn: sqlite3.Connection,
    rid: int,
    segments: list[SegmentIn] | None = None,
    *,
    media: MediaInfo = MEDIA,
    asr_model: str = "asr-1",
    glossary_hash: str | None = "gh-1",
    fingerprint: str | None = None,
) -> None:
    repo.commit_transcription(
        conn,
        rid,
        [SEG] if segments is None else segments,
        fingerprint=_fp(conn, rid) if fingerprint is None else fingerprint,
        media=media,
        asr_model=asr_model,
        glossary_hash=glossary_hash,
        app_version="0.2.0-test",
    )


def _done(conn: sqlite3.Connection, raw: str, token: str, n: int = 1) -> tuple[int, list[int]]:
    """A recording in status done with segments, chunks, FTS rows and vectors."""
    rid = repo.add_recording(conn, rel(raw), _info(n))
    insert_segments(conn, rid, ["jeden", "dwa", "trzy"])
    chunk_ids = insert_chunks(conn, rid, token)
    fill_stage_results(conn, rid)
    conn.execute("UPDATE recordings SET error_msg = NULL WHERE id = ?", (rid,))
    force_status(conn, rid, "done")
    return rid, chunk_ids


def _failure(detail: str) -> Any:
    return failures.Failure(stage="embedding", code="ingest.embedding", params={}, detail=detail)


def _in_status(conn: sqlite3.Connection, status: Status) -> tuple[int, list[int]]:
    """A recording in `status` with the derived data that status has (chunk ids returned)."""
    rid, chunk_ids = _done(conn, "s1/a.avi", "alfa")
    if status in ("pending", "transcribed"):
        _strip_chunks(conn, rid)
        chunk_ids = []
    if status == "pending":
        conn.execute("DELETE FROM segments WHERE recording_id = ?", (rid,))
    force_status(conn, rid, status)
    return rid, chunk_ids


def _strip_chunks(conn: sqlite3.Connection, rid: int) -> None:
    """Removes chunks, FTS rows and vectors by raw SQL (not through the repository)."""
    conn.execute(
        "INSERT INTO chunks_fts (chunks_fts, rowid, text_stem) "
        "SELECT 'delete', id, text_stem FROM chunks WHERE recording_id = ?",
        (rid,),
    )
    conn.execute(
        "DELETE FROM chunks_vec WHERE chunk_id IN (SELECT id FROM chunks WHERE recording_id = ?)",
        (rid,),
    )
    conn.execute("DELETE FROM chunks WHERE recording_id = ?", (rid,))


def _other_state(conn: sqlite3.Connection, rid: int, chunk_ids: list[int]) -> object:
    """Everything owned by one recording, to check it is untouched."""
    return (
        repo.get_recording(conn, rid),
        repo.list_segments(conn, rid),
        conn.execute("SELECT * FROM chunks WHERE recording_id = ? ORDER BY id", (rid,)).fetchall(),
        fts_rowids(conn, "beta"),
        vec_sessions(conn, chunk_ids),
    )


# --- commit_transcription: happy path ----------------------------------------------------


def test_commit_transcription_sets_status_transcribed(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid)
    assert _row(conn, rid).status == "transcribed"
    assert not conn.in_transaction


def test_commit_transcription_stores_segments_with_idx_and_words(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    words = (Word("zażółć", 0.0, 0.4, 0.9), Word("gęślą", 0.5, 1.0, 0.75))
    segments = [
        SegmentIn(0.0, 1.0, "zażółć gęślą", words),
        SegmentIn(1.0, 2.5, "bez słów"),
        SegmentIn(2.5, 2.5, "zero", ()),
    ]
    _commit(conn, rid, segments)
    rows = repo.list_segments(conn, rid)
    assert [(r.recording_id, r.idx, r.start_s, r.end_s, r.text, r.words) for r in rows] == [
        (rid, 0, 0.0, 1.0, "zażółć gęślą", words),
        (rid, 1, 1.0, 2.5, "bez słów", None),
        (rid, 2, 2.5, 2.5, "zero", ()),
    ]


def test_commit_transcription_words_json_keeps_diacritics_literal(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, [SegmentIn(0.0, 1.0, "łąka", (Word("łąka", 0.0, 1.0, 0.5),))])
    (raw,) = conn.execute(
        "SELECT words_json FROM segments WHERE recording_id = ?", (rid,)
    ).fetchone()
    assert "ł" in raw
    assert json.loads(raw) == [["łąka", 0.0, 1.0, 0.5]]


def test_commit_transcription_none_words_stored_as_null(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, [SegmentIn(0.0, 1.0, "x")])
    assert conn.execute("SELECT words_json FROM segments").fetchall() == [(None,)]


def test_commit_transcription_stores_media_info(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid)
    row = _row(conn, rid)
    assert (row.duration_s, row.container, row.video_codec, row.audio_codec) == (
        3601.25,
        "avi",
        "mpeg4",
        "mp3",
    )
    assert row.seek_warning is True


def test_commit_transcription_stores_null_media_fields(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, media=MediaInfo(12.0, None, None, None, False))
    row = _row(conn, rid)
    assert (row.duration_s, row.container, row.video_codec, row.audio_codec) == (
        12.0,
        None,
        None,
        None,
    )
    assert row.seek_warning is False


@pytest.mark.parametrize("glossary_hash", ["gh-1", None])
def test_commit_transcription_stores_asr_model_and_glossary_hash(
    conn: sqlite3.Connection, glossary_hash: str | None
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, asr_model="asr-large", glossary_hash=glossary_hash)
    row = _row(conn, rid)
    assert (row.asr_model, row.glossary_hash) == ("asr-large", glossary_hash)


def test_commit_transcription_clears_error_msg(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    conn.execute("UPDATE recordings SET error_msg = 'previous failure' WHERE id = ?", (rid,))
    _commit(conn, rid)
    assert _row(conn, rid).error_msg is None


def test_commit_transcription_keeps_file_columns_and_rel_path(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    before = _row(conn, rid)
    _commit(conn, rid)
    after = _row(conn, rid)
    assert (after.rel_path, after.session_id, after.file_size, after.file_mtime) == (
        before.rel_path,
        before.session_id,
        before.file_size,
        before.file_mtime,
    )
    assert after.fingerprint == before.fingerprint


def test_commit_transcription_empty_segments_is_valid(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, [])
    assert _row(conn, rid).status == "transcribed"
    assert repo.list_segments(conn, rid) == []


def test_commit_transcription_replaces_previous_segments(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    insert_segments(conn, rid, ["stary 1", "stary 2", "stary 3"])
    _commit(conn, rid, [SegmentIn(0.0, 1.0, "nowy")])
    assert [(s.idx, s.text) for s in repo.list_segments(conn, rid)] == [(0, "nowy")]


def test_commit_transcription_leaves_other_recording_untouched(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    other, other_chunks = _done(conn, "s1/b.avi", "beta", 2)
    before = _other_state(conn, other, other_chunks)
    _commit(conn, rid)
    assert _other_state(conn, other, other_chunks) == before


def test_commit_transcription_boundary_values_are_valid(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    words = (Word("a", 0.0, 0.0, 0.0), Word("b", 1.0, 1.0, 1.0))
    _commit(conn, rid, [SegmentIn(0.0, 1.0, "a b", words), SegmentIn(0.0, 0.0, "c")])
    assert _row(conn, rid).status == "transcribed"
    assert len(repo.list_segments(conn, rid)) == 2


# --- commit_transcription: validation -------------------------------------------------------

NAN = math.nan
INF = math.inf


def _w(start: float = 0.0, end: float = 0.5, prob: float = 0.5) -> tuple[Word, ...]:
    return (Word("x", start, end, prob),)


INVALID_SEGMENTS: list[tuple[str, list[SegmentIn]]] = [
    ("segment_start_nan", [SegmentIn(NAN, 1.0, "x")]),
    ("segment_end_nan", [SegmentIn(0.0, NAN, "x")]),
    ("segment_end_inf", [SegmentIn(0.0, INF, "x")]),
    ("segment_start_neg_inf", [SegmentIn(-INF, 1.0, "x")]),
    ("segment_start_negative", [SegmentIn(-0.5, 1.0, "x")]),
    ("segment_start_after_end", [SegmentIn(2.0, 1.0, "x")]),
    ("segment_start_decreases", [SegmentIn(5.0, 6.0, "a"), SegmentIn(4.0, 7.0, "b")]),
    ("later_segment_invalid", [SEG, SegmentIn(1.0, 2.0, "y"), SegmentIn(3.0, NAN, "z")]),
    ("word_start_nan", [SegmentIn(0.0, 1.0, "x", _w(start=NAN))]),
    ("word_end_inf", [SegmentIn(0.0, 1.0, "x", _w(end=INF))]),
    ("word_start_negative", [SegmentIn(0.0, 1.0, "x", _w(start=-0.1))]),
    ("word_start_after_end", [SegmentIn(0.0, 1.0, "x", _w(start=0.6, end=0.5))]),
    ("word_prob_negative", [SegmentIn(0.0, 1.0, "x", _w(prob=-0.01))]),
    ("word_prob_above_one", [SegmentIn(0.0, 1.0, "x", _w(prob=1.01))]),
    ("word_prob_nan", [SegmentIn(0.0, 1.0, "x", _w(prob=NAN))]),
]


@pytest.mark.parametrize(
    "segments", [c[1] for c in INVALID_SEGMENTS], ids=[c[0] for c in INVALID_SEGMENTS]
)
def test_commit_transcription_invalid_input_raises_value_error_and_writes_nothing(
    conn: sqlite3.Connection, segments: list[SegmentIn]
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    insert_segments(conn, rid, ["stary"])
    before = snapshot(conn)
    with pytest.raises(ValueError):
        _commit(conn, rid, segments)
    assert snapshot(conn) == before
    assert _row(conn, rid).status == "pending"
    assert not conn.in_transaction


# --- strict transitions: InvalidTransition ----------------------------------------------------


def _assert_invalid(conn: sqlite3.Connection, op: Op, rid: int, expected_status: str) -> None:
    before = snapshot(conn)
    with pytest.raises(InvalidTransition) as info:
        op(conn, rid)
    assert info.value.params["recording_id"] == rid
    assert info.value.params["status"] == expected_status
    assert snapshot(conn) == before
    assert not conn.in_transaction


def test_invalid_transition_is_db_error_with_code() -> None:
    assert issubclass(InvalidTransition, DbError)
    assert InvalidTransition.code == "db.invalid_transition"


def _op_commit(conn: sqlite3.Connection, rid: int) -> None:
    _commit(conn, rid)


def _op_index(conn: sqlite3.Connection, rid: int) -> None:
    repo.commit_index(
        conn,
        rid,
        [ChunkIn(start_s=0.0, end_s=1.0, seg_from=0, seg_to=0, text="x", text_stem="x")],
        unit_vectors(1, 0),
        fingerprint=_fp(conn, rid),
        index=IndexInfo(
            embedding_model="emb-1", embedding_model_revision="rev-1", embedding_dim=1024
        ),
        chunking_params='{"chunk_words": 180}',
        app_version="0.2.0-test",
    )


def _op_reset_to_transcribed(conn: sqlite3.Connection, rid: int) -> None:
    repo.reset_to_transcribed(conn, rid)


def _op_reset_to_pending(conn: sqlite3.Connection, rid: int) -> None:
    repo.reset_to_pending(conn, rid)


def _op_mark_error(conn: sqlite3.Connection, rid: int) -> None:
    repo.mark_error(conn, rid, _failure("failure detail"), fingerprint=_fp(conn, rid))


def _op_reset_failed(conn: sqlite3.Connection, rid: int) -> None:
    repo.reset_failed(conn, rid)


def _op_move(conn: sqlite3.Connection, rid: int) -> None:
    repo.move_recording(conn, rid, rel("s9/moved.avi"))


def _op_delete(conn: sqlite3.Connection, rid: int) -> None:
    repo.delete_recording(conn, rid)


@pytest.mark.parametrize("status", ["transcribed", "done", "error"])
def test_commit_transcription_from_non_pending_raises_invalid_transition(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    _assert_invalid(conn, _op_commit, rid, status)


@pytest.mark.parametrize("status", ["pending", "transcribed", "error"])
def test_reset_to_transcribed_from_non_done_raises_invalid_transition(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    _assert_invalid(conn, _op_reset_to_transcribed, rid, status)


MISSING_OPS: list[tuple[str, Op]] = [
    ("commit_transcription", _op_commit),
    ("commit_index", _op_index),
    ("reset_to_transcribed", _op_reset_to_transcribed),
    ("reset_to_pending", _op_reset_to_pending),
    ("mark_error", _op_mark_error),
    ("reset_failed", _op_reset_failed),
    ("move_recording", _op_move),
    ("delete_recording", _op_delete),
]


@pytest.mark.parametrize("op", [o[1] for o in MISSING_OPS], ids=[o[0] for o in MISSING_OPS])
def test_write_on_missing_recording_raises_invalid_transition(
    conn: sqlite3.Connection, op: Op
) -> None:
    _done(conn, "s1/a.avi", "alfa")
    _assert_invalid(conn, op, 999, "missing")


@pytest.mark.parametrize("op", [o[1] for o in MISSING_OPS], ids=[o[0] for o in MISSING_OPS])
def test_write_on_deleted_recording_raises_invalid_transition(
    conn: sqlite3.Connection, op: Op
) -> None:
    keep, _ = _done(conn, "s1/a.avi", "alfa")
    gone = repo.add_recording(conn, rel("s1/b.avi"), _info(2))
    repo.delete_recording(conn, gone)
    assert repo.get_recording(conn, keep) is not None
    _assert_invalid(conn, op, gone, "missing")


# --- allowed "any" transitions -------------------------------------------------------------------


@pytest.mark.parametrize("status", STATUSES)
def test_mark_error_allowed_from_every_status(conn: sqlite3.Connection, status: Status) -> None:
    rid, _ = _in_status(conn, status)
    repo.mark_error(conn, rid, _failure("decode failed"), fingerprint=_fp(conn, rid))
    row = _row(conn, rid)
    assert row.status == "error"
    assert failures.load_failure(row.error_msg) == _failure("decode failed")


@pytest.mark.parametrize("status", STATUSES)
def test_reset_to_pending_allowed_from_every_status(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    repo.reset_to_pending(conn, rid)
    assert _row(conn, rid).status == "pending"


@pytest.mark.parametrize("status", STATUSES)
def test_move_recording_allowed_from_every_status_and_keeps_it(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    repo.move_recording(conn, rid, rel("s1/renamed.avi"))
    row = _row(conn, rid)
    assert (row.rel_path, row.status) == ("s1/renamed.avi", status)


@pytest.mark.parametrize("status", STATUSES)
def test_delete_recording_allowed_from_every_status(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    repo.delete_recording(conn, rid)
    assert repo.get_recording(conn, rid) is None


# --- reset_to_pending ----------------------------------------------------------------------------


@pytest.fixture
def two_done(conn: sqlite3.Connection) -> tuple[int, list[int], int, list[int]]:
    """Recording `a` (token alfa) and `b` (token beta), both done with derived data."""
    a, a_chunks = _done(conn, "s1/a.avi", "alfa", 1)
    b, b_chunks = _done(conn, "s1/b.avi", "beta", 2)
    return a, a_chunks, b, b_chunks


TwoDone = tuple[int, list[int], int, list[int]]


def test_reset_to_pending_deletes_segments(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    repo.reset_to_pending(conn, a)
    assert segment_count(conn, a) == 0
    assert repo.list_segments(conn, a) == []


def test_reset_to_pending_deletes_chunks(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    repo.reset_to_pending(conn, a)
    assert chunk_count(conn, a) == 0


def test_reset_to_pending_deletes_fts_rows(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    repo.reset_to_pending(conn, a)
    assert fts_rowids(conn, "alfa") == set()
    check_fts_integrity(conn)


def test_reset_to_pending_deletes_vectors(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a, a_chunks = two_done[0], two_done[1]
    repo.reset_to_pending(conn, a)
    assert vec_sessions(conn, a_chunks) == {}


def test_reset_to_pending_clears_stage_results(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    conn.execute("UPDATE recordings SET error_msg = 'stale' WHERE id = ?", (a,))
    repo.reset_to_pending(conn, a)
    row = _row(conn, a)
    assert (
        row.duration_s,
        row.container,
        row.video_codec,
        row.audio_codec,
        row.error_msg,
        row.asr_model,
        row.glossary_hash,
        row.processed_at,
        row.origin_host,
        row.origin_db_id,
    ) == (None,) * 10
    assert row.seek_warning is False


def test_reset_to_pending_without_info_keeps_file_columns(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    before = _row(conn, a)
    repo.reset_to_pending(conn, a)
    after = _row(conn, a)
    assert (after.file_size, after.file_mtime, after.fingerprint) == (
        before.file_size,
        before.file_mtime,
        before.fingerprint,
    )
    assert (after.rel_path, after.session_id) == (before.rel_path, before.session_id)


def test_reset_to_pending_with_info_replaces_file_columns(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    new = FileInfo(file_size=987654321, file_mtime=1800000000.75, fingerprint="fp-new")
    repo.reset_to_pending(conn, a, new)
    row = _row(conn, a)
    assert (row.file_size, row.file_mtime, row.fingerprint) == (987654321, 1800000000.75, "fp-new")


def test_reset_to_pending_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    before = _other_state(conn, b, b_chunks)
    repo.reset_to_pending(conn, a)
    assert _other_state(conn, b, b_chunks) == before
    assert len(fts_rowids(conn, "beta")) == len(b_chunks)


# --- reset_to_transcribed ------------------------------------------------------------------------


def test_reset_to_transcribed_sets_status(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    repo.reset_to_transcribed(conn, a)
    assert _row(conn, a).status == "transcribed"


def test_reset_to_transcribed_deletes_chunks_fts_and_vectors(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, a_chunks = two_done[0], two_done[1]
    repo.reset_to_transcribed(conn, a)
    assert chunk_count(conn, a) == 0
    assert fts_rowids(conn, "alfa") == set()
    assert vec_sessions(conn, a_chunks) == {}
    check_fts_integrity(conn)


def test_reset_to_transcribed_keeps_segments(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    before = repo.list_segments(conn, a)
    repo.reset_to_transcribed(conn, a)
    assert repo.list_segments(conn, a) == before
    assert len(before) == 3


def test_reset_to_transcribed_clears_processed_at_and_origin(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    repo.reset_to_transcribed(conn, a)
    row = _row(conn, a)
    assert (row.processed_at, row.origin_host, row.origin_db_id) == (None, None, None)


def test_reset_to_transcribed_keeps_stage_a_results(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    before = _row(conn, a)
    repo.reset_to_transcribed(conn, a)
    after = _row(conn, a)
    assert (after.duration_s, after.container, after.asr_model, after.glossary_hash) == (
        before.duration_s,
        before.container,
        before.asr_model,
        before.glossary_hash,
    )
    assert after.seek_warning is before.seek_warning


def test_reset_to_transcribed_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    before = _other_state(conn, b, b_chunks)
    repo.reset_to_transcribed(conn, a)
    assert _other_state(conn, b, b_chunks) == before


# --- mark_error ----------------------------------------------------------------------------------


def test_mark_error_keeps_segments_and_stage_a_results(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    fill_versions(conn, a)
    segments = repo.list_segments(conn, a)
    before = _row(conn, a)
    repo.mark_error(conn, a, _failure("late failure"), fingerprint=_fp(conn, a))
    assert len(segments) == 3
    assert repo.list_segments(conn, a) == segments
    assert _stage_a(_row(conn, a)) == _stage_a(before)


def test_mark_error_on_done_deletes_chunks_fts_and_vectors(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, a_chunks = two_done[0], two_done[1]
    repo.mark_error(conn, a, _failure("late failure"), fingerprint=_fp(conn, a))
    assert chunk_count(conn, a) == 0
    assert fts_rowids(conn, "alfa") == set()
    assert vec_sessions(conn, a_chunks) == {}
    check_fts_integrity(conn)


def test_mark_error_on_done_clears_stage_b_results(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    fill_versions(conn, a)
    repo.mark_error(conn, a, _failure("late failure"), fingerprint=_fp(conn, a))
    assert _stage_b(_row(conn, a)) == (None,) * 5


def test_mark_error_truncates_long_detail(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    detail = "ą" * (repo.ERROR_MSG_MAX + 50)
    repo.mark_error(conn, rid, _failure(detail), fingerprint=_fp(conn, rid))
    stored = failures.load_failure(_row(conn, rid).error_msg)
    assert stored == _failure(detail[: repo.ERROR_MSG_MAX])


def test_mark_error_detail_at_limit_stored_whole(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    detail = "e" * repo.ERROR_MSG_MAX
    repo.mark_error(conn, rid, _failure(detail), fingerprint=_fp(conn, rid))
    assert failures.load_failure(_row(conn, rid).error_msg).detail == detail


def test_error_msg_max_is_2000() -> None:
    assert repo.ERROR_MSG_MAX == 2000


def test_mark_error_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    before = _other_state(conn, b, b_chunks)
    repo.mark_error(conn, a, _failure("x"), fingerprint=_fp(conn, a))
    assert _other_state(conn, b, b_chunks) == before


# --- reset_failed (ADR-0033) ---------------------------------------------------------------------


def _stage_a(row: RecordingRow) -> tuple[object, ...]:
    return (
        row.duration_s,
        row.container,
        row.video_codec,
        row.audio_codec,
        row.seek_warning,
        row.asr_model,
        row.glossary_hash,
        row.asr_app_version,
    )


def _stage_b(row: RecordingRow) -> tuple[object, ...]:
    return (
        row.processed_at,
        row.origin_host,
        row.origin_db_id,
        row.index_app_version,
        row.chunking_params,
    )


def _fail(conn: sqlite3.Connection, rid: int) -> None:
    repo.mark_error(conn, rid, _failure("failed"), fingerprint=_fp(conn, rid))


def test_reset_failed_after_stage_b_failure_returns_to_transcribed(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, [SEG, SegmentIn(1.0, 2.0, "dalej")])
    before, segments = _row(conn, rid), repo.list_segments(conn, rid)
    _fail(conn, rid)
    assert repo.reset_failed(conn, rid) == "transcribed"
    assert _row(conn, rid) == before  # status, stage A results, no error_msg
    assert repo.list_segments(conn, rid) == segments
    assert len(segments) == 2


def test_reset_failed_with_transcription_of_silence_returns_to_transcribed(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    _commit(conn, rid, [])
    before = _row(conn, rid)
    _fail(conn, rid)
    assert repo.reset_failed(conn, rid) == "transcribed"
    assert _row(conn, rid) == before


def test_reset_failed_after_stage_a_failure_returns_to_pending(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    before = _row(conn, rid)
    _fail(conn, rid)
    assert repo.reset_failed(conn, rid) == "pending"
    assert _row(conn, rid) == before


def test_reset_failed_to_pending_leaves_no_old_segments(conn: sqlite3.Connection) -> None:
    # No asr_model: the transcription never finished, so any segments are not a transcript.
    rid, _ = _in_status(conn, "error")
    conn.execute("UPDATE recordings SET asr_model = NULL WHERE id = ?", (rid,))
    assert repo.reset_failed(conn, rid) == "pending"
    assert (segment_count(conn, rid), chunk_count(conn, rid)) == (0, 0)
    check_fts_integrity(conn)


@pytest.mark.parametrize("status", ["pending", "transcribed", "done"])
def test_reset_failed_from_non_error_raises_invalid_transition(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    _assert_invalid(conn, _op_reset_failed, rid, status)


def test_reset_failed_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    _fail(conn, a)
    before = _other_state(conn, b, b_chunks)
    repo.reset_failed(conn, a)
    assert _other_state(conn, b, b_chunks) == before


# --- delete_recording ----------------------------------------------------------------------------


def test_delete_recording_removes_row_and_derived_data(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, a_chunks = two_done[0], two_done[1]
    repo.delete_recording(conn, a)
    assert repo.get_recording(conn, a) is None
    assert segment_count(conn, a) == 0
    assert chunk_count(conn, a) == 0
    assert fts_rowids(conn, "alfa") == set()
    assert vec_sessions(conn, a_chunks) == {}
    check_fts_integrity(conn)


def test_delete_recording_deletes_session_left_empty(conn: sqlite3.Connection) -> None:
    a, _ = _done(conn, "s1/a.avi", "alfa", 1)
    _done(conn, "s2/b.avi", "beta", 2)
    repo.delete_recording(conn, a)
    assert session_names(conn) == ["s2"]
    assert [s.name for s in repo.list_sessions(conn)] == ["s2"]


def test_delete_recording_keeps_session_with_other_recordings(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    repo.delete_recording(conn, two_done[0])
    assert session_names(conn) == ["s1"]


def test_delete_recording_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    before = _other_state(conn, b, b_chunks)
    repo.delete_recording(conn, a)
    assert _other_state(conn, b, b_chunks) == before


# --- move_recording ------------------------------------------------------------------------------


def test_move_recording_updates_rel_path(conn: sqlite3.Connection, two_done: TwoDone) -> None:
    a = two_done[0]
    repo.move_recording(conn, a, rel("s1/sub/renamed.avi"))
    assert _row(conn, a).rel_path == "s1/sub/renamed.avi"
    assert repo.find_recording(conn, rel("s1/a.avi")) is None
    found = repo.find_recording(conn, rel("s1/sub/renamed.avi"))
    assert found is not None
    assert found.id == a


def test_move_recording_within_session_keeps_session(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    before = _row(conn, a).session_id
    repo.move_recording(conn, a, rel("s1/renamed.avi"))
    assert _row(conn, a).session_id == before
    assert session_names(conn) == ["s1"]


def test_move_recording_to_new_session_creates_it(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a = two_done[0]
    repo.move_recording(conn, a, rel("s2/a.avi"))
    new_sid = session_id(conn, "s2")
    assert new_sid is not None
    assert _row(conn, a).session_id == new_sid
    assert session_names(conn) == ["s1", "s2"]


def test_move_recording_to_existing_session_reuses_it(conn: sqlite3.Connection) -> None:
    a, _ = _done(conn, "s1/a.avi", "alfa", 1)
    _done(conn, "s2/b.avi", "beta", 2)
    s2 = session_id(conn, "s2")
    repo.move_recording(conn, a, rel("s2/a.avi"))
    assert _row(conn, a).session_id == s2


def test_move_recording_deletes_old_session_left_empty(conn: sqlite3.Connection) -> None:
    a, _ = _done(conn, "s1/a.avi", "alfa", 1)
    repo.move_recording(conn, a, rel("s2/a.avi"))
    assert session_names(conn) == ["s2"]
    assert [s.name for s in repo.list_sessions(conn)] == ["s2"]


def test_move_recording_keeps_status_and_derived_data(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, a_chunks = two_done[0], two_done[1]
    before = _row(conn, a)
    segments = repo.list_segments(conn, a)
    chunks = conn.execute(
        "SELECT * FROM chunks WHERE recording_id = ? ORDER BY id", (a,)
    ).fetchall()
    repo.move_recording(conn, a, rel("s2/a.avi"))
    after = _row(conn, a)
    assert after.status == before.status == "done"
    assert (after.processed_at, after.fingerprint, after.asr_model) == (
        before.processed_at,
        before.fingerprint,
        before.asr_model,
    )
    assert repo.list_segments(conn, a) == segments
    assert (
        conn.execute("SELECT * FROM chunks WHERE recording_id = ? ORDER BY id", (a,)).fetchall()
        == chunks
    )
    assert fts_rowids(conn, "alfa") == set(a_chunks)


def test_move_recording_updates_vector_session_id(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, a_chunks = two_done[0], two_done[1]
    repo.move_recording(conn, a, rel("s2/a.avi"))
    new_sid = session_id(conn, "s2")
    assert vec_sessions(conn, a_chunks) == dict.fromkeys(a_chunks, new_sid)


def test_move_recording_leaves_other_recording_untouched(
    conn: sqlite3.Connection, two_done: TwoDone
) -> None:
    a, _, b, b_chunks = two_done
    before = _other_state(conn, b, b_chunks)
    repo.move_recording(conn, a, rel("s2/a.avi"))
    assert _other_state(conn, b, b_chunks) == before


def test_move_recording_onto_existing_rel_path_raises_and_changes_nothing(
    conn: sqlite3.Connection,
) -> None:
    # a is the only recording of s1 (its session would be deleted), b lives in s2.
    a, a_chunks = _done(conn, "s1/a.avi", "alfa", 1)
    _done(conn, "s2/b.avi", "beta", 2)
    before = snapshot(conn)
    with pytest.raises(sqlite3.IntegrityError):
        repo.move_recording(conn, a, rel("s2/b.avi"))
    assert snapshot(conn) == before
    assert vec_sessions(conn, a_chunks) == dict.fromkeys(a_chunks, session_id(conn, "s1"))
    assert not conn.in_transaction


# --- every write is its own transaction ----------------------------------------------------------


def _op_add(conn: sqlite3.Connection, rid: int) -> None:
    repo.add_recording(conn, rel("s5/new.avi"), _info(5))


# (name, op, status the target recording is put into first, so only the nesting is wrong)
WRITE_OPS: list[tuple[str, Op, Status]] = [
    ("add_recording", _op_add, "pending"),
    ("commit_transcription", _op_commit, "pending"),
    ("commit_index", _op_index, "transcribed"),
    ("reset_to_transcribed", _op_reset_to_transcribed, "done"),
    ("reset_to_pending", _op_reset_to_pending, "done"),
    ("mark_error", _op_mark_error, "done"),
    ("reset_failed", _op_reset_failed, "error"),
    ("move_recording", _op_move, "done"),
    ("delete_recording", _op_delete, "done"),
]


@pytest.mark.parametrize(
    ("op", "status"), [(o[1], o[2]) for o in WRITE_OPS], ids=[o[0] for o in WRITE_OPS]
)
def test_write_inside_open_transaction_raises_runtime_error(
    conn: sqlite3.Connection, op: Op, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    before = snapshot(conn)
    with pytest.raises(ValueError, match="outer"), transaction(conn):
        with pytest.raises(RuntimeError) as info:
            op(conn, rid)
        # NotImplementedError is a RuntimeError subclass; it must not count as a refusal.
        assert not isinstance(info.value, NotImplementedError)
        raise ValueError("outer rollback")
    assert snapshot(conn) == before


# --- atomicity: a failure in the middle of a write rolls everything back -------------------------


_FAIL_RECORDINGS = (
    "CREATE TRIGGER t_fail_upd BEFORE UPDATE ON recordings "
    "BEGIN SELECT RAISE(ABORT, 'injected'); END",
    "CREATE TRIGGER t_fail_del BEFORE DELETE ON recordings "
    "BEGIN SELECT RAISE(ABORT, 'injected'); END",
)

# (name, op, status) for the writes that change the `recordings` row
ATOMIC_OPS: list[tuple[str, Op, Status]] = [
    ("commit_transcription", _op_commit, "pending"),
    ("commit_index", _op_index, "transcribed"),
    ("reset_to_transcribed", _op_reset_to_transcribed, "done"),
    ("reset_to_pending", _op_reset_to_pending, "done"),
    ("mark_error", _op_mark_error, "done"),
    ("reset_failed", _op_reset_failed, "error"),
    ("move_recording", _op_move, "done"),
    ("delete_recording", _op_delete, "done"),
]


@pytest.mark.parametrize(
    ("op", "status"), [(o[1], o[2]) for o in ATOMIC_OPS], ids=[o[0] for o in ATOMIC_OPS]
)
def test_write_failing_on_recordings_row_rolls_back_everything(
    conn: sqlite3.Connection, op: Op, status: Status
) -> None:
    rid, _ = _in_status(conn, status)
    if status == "pending":
        insert_segments(conn, rid, ["stary 1", "stary 2"])
    for sql in _FAIL_RECORDINGS:
        conn.execute(sql)
    before = snapshot(conn)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        op(conn, rid)
    assert snapshot(conn) == before
    assert not conn.in_transaction


def test_commit_transcription_failing_on_second_segment_rolls_back(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    insert_segments(conn, rid, ["stary 1", "stary 2"])
    conn.execute(
        "CREATE TRIGGER t_fail_seg BEFORE INSERT ON segments WHEN NEW.text = 'drugi' "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    before = snapshot(conn)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        _commit(conn, rid, [SegmentIn(0.0, 1.0, "pierwszy"), SegmentIn(1.0, 2.0, "drugi")])
    assert snapshot(conn) == before
    assert _row(conn, rid).status == "pending"


def test_move_recording_failing_on_old_session_delete_rolls_back(conn: sqlite3.Connection) -> None:
    # a is alone in s1: a partial move would create s2 and delete s1.
    a, a_chunks = _done(conn, "s1/a.avi", "alfa", 1)
    conn.execute(
        "CREATE TRIGGER t_fail_sess BEFORE DELETE ON sessions "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    before = snapshot(conn)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        repo.move_recording(conn, a, rel("s2/a.avi"))
    assert snapshot(conn) == before
    assert vec_sessions(conn, a_chunks) == dict.fromkeys(a_chunks, session_id(conn, "s1"))


# --- stale stage writes (a late write of an orphaned worker, HLD §2.2) ----------------------


def test_commit_transcription_with_other_fingerprint_raises_and_writes_nothing(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    before = snapshot(conn)
    with pytest.raises(InvalidTransition) as exc_info:
        _commit(conn, rid, fingerprint="fp-old")
    assert exc_info.value.params == {"recording_id": rid, "status": "pending"}
    assert snapshot(conn) == before


def test_stale_commit_after_reset_of_pending_recording_is_rejected(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    job_fingerprint = _fp(conn, rid)
    repo.reset_to_pending(conn, rid, _info(2))  # the file was replaced while the worker ran
    with pytest.raises(InvalidTransition):
        _commit(conn, rid, fingerprint=job_fingerprint)
    assert segment_count(conn, rid) == 0
    assert _row(conn, rid).status == "pending"


def test_stale_commit_after_delete_and_readd_with_reused_id_is_rejected(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    job_fingerprint = _fp(conn, rid)
    repo.delete_recording(conn, rid)
    new_id = repo.add_recording(conn, rel("s1/b.avi"), _info(2))
    if new_id != rid:
        pytest.skip("SQLite did not reuse the id")
    with pytest.raises(InvalidTransition):
        _commit(conn, rid, fingerprint=job_fingerprint)
    assert segment_count(conn, new_id) == 0


def test_stale_mark_error_after_reset_is_rejected(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    job_fingerprint = _fp(conn, rid)
    repo.reset_to_pending(conn, rid, _info(2))
    with pytest.raises(InvalidTransition) as exc_info:
        repo.mark_error(conn, rid, _failure("late failure"), fingerprint=job_fingerprint)
    assert exc_info.value.params == {"recording_id": rid, "status": "pending"}
    row = _row(conn, rid)
    assert (row.status, row.error_msg) == ("pending", None)


# --- rel_path must be normalized (HLD §4.2) -----------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    ["s1\\a.avi", "a.avi", "s1/e\u0301.avi", "/s1/a.avi", "s1/../a.avi", "s1//a.avi"],
)
def test_add_recording_rejects_unnormalized_rel_path(conn: sqlite3.Connection, raw: str) -> None:
    before = snapshot(conn)
    with pytest.raises(InvalidRelPath):
        repo.add_recording(conn, RelPath(raw), _info(1))
    assert snapshot(conn) == before


@pytest.mark.parametrize("raw", ["s2\\a.avi", "a.avi", "s2/e\u0301.avi"])
def test_move_recording_rejects_unnormalized_rel_path(conn: sqlite3.Connection, raw: str) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    before = snapshot(conn)
    with pytest.raises(InvalidRelPath):
        repo.move_recording(conn, rid, RelPath(raw))
    assert snapshot(conn) == before
