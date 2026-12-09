"""Stage B write `commit_index` and the index meta check (LLD §4.3, §4.4, §4.7, HLD §2.2, §6.6).

A real database from `open_db(create=True)` in tmp_path. Transcribed recordings come from
`commit_transcription`; states that only stage B or a foreign database produce are built by
raw SQL (`dbdata`). Vectors are seeded synthetic unit vectors. Synthetic names only.
"""

from __future__ import annotations

import math
import platform
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.schema import read_meta
from ard.core.db.types import ChunkIn, FileInfo, IndexInfo, MediaInfo, SegmentIn, Status
from ard.core.errors import DbError, EmbeddingMismatch, InvalidTransition
from dbdata import (
    DIM,
    check_fts_integrity,
    chunk_count,
    fill_stage_results,
    force_status,
    fts_rowids,
    insert_chunks,
    insert_segments,
    meta_rows,
    rel,
    session_id,
    snapshot,
    unit_vectors,
    vec_sessions,
    write_index_meta,
)

MEDIA = MediaInfo(
    duration_s=120.0, container="avi", video_codec="mpeg4", audio_codec="mp3", seek_warning=False
)
SEGMENTS = [
    SegmentIn(0.0, 10.0, "pierwszy"),
    SegmentIn(10.0, 20.0, "drugi"),
    SegmentIn(20.0, 30.0, "trzeci"),
]
# Index keys as (model, revision, dim); `IndexInfo` is built at call time by `_ii`, since
# schema 2 drops its `chunking_version` field (ADR-0026).
Idx = tuple[str, str, int]
INDEX: Idx = ("emb-model-a", "rev-1", 1024)
UTC_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")
NAN = math.nan
INF = math.inf

Vectors = npt.NDArray[Any]
CHUNKING_PARAMS = '{"chunk_words": 180}'
APP_VERSION = "0.2.0-test"


def _ii(index: Idx) -> IndexInfo:
    model, revision, dim = index
    return IndexInfo(embedding_model=model, embedding_model_revision=revision, embedding_dim=dim)


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


def _info(n: int) -> FileInfo:
    return FileInfo(file_size=1000 + n, file_mtime=1700000000.25 + n, fingerprint=f"fp-{n}")


def _fp(conn: sqlite3.Connection, rid: int) -> str:
    """The stored fingerprint, i.e. what the worker's job was built with."""
    row = conn.execute("SELECT fingerprint FROM recordings WHERE id = ?", (rid,)).fetchone()
    return "fp-of-missing-recording" if row is None else str(row[0])


def _chunk(
    start: float, end: float, seg_from: int = 0, seg_to: int = 0, stem: str = "slowo"
) -> ChunkIn:
    return ChunkIn(
        start_s=start,
        end_s=end,
        seg_from=seg_from,
        seg_to=seg_to,
        text=f"Tekst {stem}.",
        text_stem=stem,
    )


def _chunks(token: str, n: int = 2) -> list[ChunkIn]:
    """`n` valid overlapping chunks over the 3 segments of `SEGMENTS`, stems `<token> wN`."""
    return [_chunk(10.0 * i, 10.0 * i + 15.0, i, min(i + 1, 2), f"{token} w{i}") for i in range(n)]


def _transcribed(conn: sqlite3.Connection, raw: str, n: int = 1) -> int:
    """A recording in status transcribed with the 3 segments of `SEGMENTS`."""
    rid = repo.add_recording(conn, rel(raw), _info(n))
    repo.commit_transcription(
        conn,
        rid,
        SEGMENTS,
        fingerprint=_fp(conn, rid),
        media=MEDIA,
        asr_model="asr-1",
        glossary_hash=None,
        app_version=APP_VERSION,
    )
    return rid


def _index(
    conn: sqlite3.Connection,
    rid: int,
    chunks: list[ChunkIn],
    vectors: Vectors | None = None,
    *,
    index: Idx = INDEX,
    fingerprint: str | None = None,
) -> None:
    repo.commit_index(
        conn,
        rid,
        chunks,
        unit_vectors(len(chunks), rid) if vectors is None else vectors,
        fingerprint=_fp(conn, rid) if fingerprint is None else fingerprint,
        index=_ii(index),
        chunking_params=CHUNKING_PARAMS,
        app_version=APP_VERSION,
    )


def _status(conn: sqlite3.Connection, rid: int) -> Status:
    row = repo.get_recording(conn, rid)
    assert row is not None
    return row.status


def _state(conn: sqlite3.Connection) -> object:
    """Every row a write may touch, `meta` included."""
    return (snapshot(conn), meta_rows(conn))


def _chunk_rows(conn: sqlite3.Connection, rid: int) -> list[tuple[Any, ...]]:
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT idx, start_s, end_s, seg_from, seg_to, text, text_stem FROM chunks "
            "WHERE recording_id = ? ORDER BY idx",
            (rid,),
        )
    ]


def _chunk_ids(conn: sqlite3.Connection, rid: int) -> list[int]:
    return [
        int(r[0])
        for r in conn.execute("SELECT id FROM chunks WHERE recording_id = ? ORDER BY idx", (rid,))
    ]


def _vec_count(conn: sqlite3.Connection) -> int:
    (n,) = conn.execute("SELECT count(*) FROM chunks_vec").fetchone()
    return int(n)


def _f32(vector: Vectors) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def _fmt(index: Idx) -> str:
    """`EmbeddingMismatch` params: "<model>@<revision> (<dim>)" (schema 2, no chunking)."""
    model, revision, dim = index
    return f"{model}@{revision} ({dim})"


# --- constants and types -----------------------------------------------------------------------


def test_vec_dim_is_1024() -> None:
    assert repo.VEC_DIM == 1024 == DIM


def test_embedding_mismatch_is_db_error_with_code() -> None:
    assert issubclass(EmbeddingMismatch, DbError)
    assert EmbeddingMismatch.code == "db.embedding_mismatch"


# --- commit_index: happy path --------------------------------------------------------------------


def test_commit_index_sets_status_done(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    assert _status(conn, rid) == "done"
    assert not conn.in_transaction


def test_commit_index_stores_chunks_with_idx_and_fields(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    chunks = [
        _chunk(0.0, 15.0, 0, 1, "zazolc gesla"),
        _chunk(5.0, 30.0, 1, 2, "jazn"),
        _chunk(30.0, 30.0, 2, 2, "koniec"),
    ]
    _index(conn, rid, chunks)
    assert _chunk_rows(conn, rid) == [
        (0, 0.0, 15.0, 0, 1, "Tekst zazolc gesla.", "zazolc gesla"),
        (1, 5.0, 30.0, 1, 2, "Tekst jazn.", "jazn"),
        (2, 30.0, 30.0, 2, 2, "Tekst koniec.", "koniec"),
    ]


def test_commit_index_writes_one_fts_row_per_chunk(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, [_chunk(0.0, 10.0, 0, 0, "alfa wspolne"), _chunk(10.0, 20.0, 1, 1, "beta")])
    first, second = _chunk_ids(conn, rid)
    assert fts_rowids(conn, "alfa") == {first}
    assert fts_rowids(conn, "beta") == {second}
    assert fts_rowids(conn, "wspolne") == {first}
    check_fts_integrity(conn)


def test_commit_index_writes_one_vector_per_chunk_with_session_id(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa", 3))
    ids = _chunk_ids(conn, rid)
    assert vec_sessions(conn, ids) == dict.fromkeys(ids, session_id(conn, "s1"))
    assert _vec_count(conn) == 3


def test_commit_index_stores_vectors_as_float32(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    vectors = unit_vectors(2, 7)
    _index(conn, rid, _chunks("alfa"), vectors)
    stored = [
        conn.execute("SELECT embedding FROM chunks_vec WHERE chunk_id = ?", (cid,)).fetchone()[0]
        for cid in _chunk_ids(conn, rid)
    ]
    assert stored == [_f32(vectors[0]), _f32(vectors[1])]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_commit_index_knn_with_stored_vector_returns_its_chunk(
    conn: sqlite3.Connection, position: int
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    vectors = unit_vectors(3, 11)
    _index(conn, rid, _chunks("alfa", 3), vectors)
    rows = conn.execute(
        "SELECT chunk_id FROM chunks_vec WHERE embedding MATCH ? AND k = 1",
        (_f32(vectors[position]),),
    ).fetchall()
    assert rows == [(_chunk_ids(conn, rid)[position],)]


def test_commit_index_accepts_float64_vectors(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    vectors = unit_vectors(2, 3).astype(np.float64)
    _index(conn, rid, _chunks("alfa"), vectors)
    assert _status(conn, rid) == "done"
    (stored,) = conn.execute(
        "SELECT embedding FROM chunks_vec WHERE chunk_id = ?", (_chunk_ids(conn, rid)[0],)
    ).fetchone()
    assert stored == _f32(vectors[0].astype(np.float32))


def test_commit_index_sets_processed_at_and_origin(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert row.processed_at is not None
    assert UTC_ISO.match(row.processed_at)
    assert row.origin_host == platform.node()
    assert row.origin_db_id == read_meta(conn)["db_id"]


def test_commit_index_keeps_segments_and_stage_a_results(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    segments_before = repo.list_segments(conn, rid)
    row_before = repo.get_recording(conn, rid)
    assert row_before is not None
    _index(conn, rid, _chunks("alfa"))
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert repo.list_segments(conn, rid) == segments_before
    assert (row.duration_s, row.container, row.asr_model, row.fingerprint, row.rel_path) == (
        row_before.duration_s,
        row_before.container,
        row_before.asr_model,
        row_before.fingerprint,
        row_before.rel_path,
    )


def test_commit_index_leaves_other_recording_untouched(conn: sqlite3.Connection) -> None:
    other = _transcribed(conn, "s2/b.avi", 2)
    _index(conn, other, _chunks("beta"))
    other_ids = _chunk_ids(conn, other)
    before = (
        repo.get_recording(conn, other),
        repo.list_segments(conn, other),
        _chunk_rows(conn, other),
        fts_rowids(conn, "beta"),
        vec_sessions(conn, other_ids),
    )
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    after = (
        repo.get_recording(conn, other),
        repo.list_segments(conn, other),
        _chunk_rows(conn, other),
        fts_rowids(conn, "beta"),
        vec_sessions(conn, other_ids),
    )
    assert after == before
    check_fts_integrity(conn)


def test_commit_index_last_chunk_may_end_at_last_segment(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, [_chunk(0.0, 30.0, 0, 2, "calosc")])
    assert _status(conn, rid) == "done"


def test_commit_index_empty_chunks_is_valid(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, [], np.zeros((0, DIM), dtype=np.float32))
    assert _status(conn, rid) == "done"
    assert chunk_count(conn, rid) == 0
    assert _vec_count(conn) == 0
    check_fts_integrity(conn)


# --- commit_index: replaces previous chunks ------------------------------------------------------


def test_commit_index_replaces_previous_chunks_fts_and_vectors(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    write_index_meta(conn, "emb-model-a", "rev-1", 1024)
    insert_chunks(conn, rid, "starytoken", count=3)  # leftovers by raw SQL
    _index(conn, rid, _chunks("nowytoken"))
    assert fts_rowids(conn, "starytoken") == set()
    assert fts_rowids(conn, "nowytoken") == set(_chunk_ids(conn, rid))
    assert [r[6] for r in _chunk_rows(conn, rid)] == ["nowytoken w0", "nowytoken w1"]
    assert _vec_count(conn) == 2
    check_fts_integrity(conn)


# --- index meta ----------------------------------------------------------------------------------


def test_read_index_info_is_none_on_new_database(conn: sqlite3.Connection) -> None:
    assert repo.read_index_info(conn) is None


def test_first_commit_index_writes_index_meta_as_text(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"), index=("emb-model-a", "rev-1", 1024))
    meta = read_meta(conn)
    assert {
        k: meta[k] for k in ("embedding_model", "embedding_model_revision", "embedding_dim")
    } == {
        "embedding_model": "emb-model-a",
        "embedding_model_revision": "rev-1",
        "embedding_dim": "1024",
    }
    assert "chunking_version" not in meta


def test_read_index_info_returns_stored_index(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    index: Idx = ("emb-model-a", "rev-7", 1024)
    _index(conn, rid, _chunks("alfa"), index=index)
    assert repo.read_index_info(conn) == _ii(index)


def test_commit_index_with_empty_chunks_writes_index_meta(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, [], np.zeros((0, DIM), dtype=np.float32))
    assert repo.read_index_info(conn) == _ii(INDEX)


def test_commit_index_with_same_index_on_second_recording_succeeds(
    conn: sqlite3.Connection,
) -> None:
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, _chunks("alfa"))
    meta_before = meta_rows(conn)
    _index(conn, b, _chunks("beta"))
    assert _status(conn, b) == "done"
    assert meta_rows(conn) == meta_before


# The dimension is pinned to VEC_DIM by validation; a stored other dim is tested below.
MISMATCHES: list[tuple[str, Idx]] = [
    ("model", ("emb-model-b", "rev-1", 1024)),
    ("revision", ("emb-model-a", "rev-2", 1024)),
]


@pytest.mark.parametrize("other", [m[1] for m in MISMATCHES], ids=[m[0] for m in MISMATCHES])
def test_commit_index_with_different_index_while_chunks_exist_raises_and_writes_nothing(
    conn: sqlite3.Connection, other: Idx
) -> None:
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, _chunks("alfa"))
    before = _state(conn)
    with pytest.raises(EmbeddingMismatch) as exc_info:
        _index(conn, b, _chunks("beta"), index=other)
    assert exc_info.value.params == {
        "local": _fmt(other),
        "other": _fmt(INDEX),
    }
    assert _state(conn) == before
    assert _status(conn, b) == "transcribed"
    assert not conn.in_transaction


def test_commit_index_with_stored_dim_different_while_chunks_exist_raises(
    conn: sqlite3.Connection,
) -> None:
    # Only a foreign or older database can hold another dimension; ours must be VEC_DIM.
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, _chunks("alfa"))
    write_index_meta(conn, "emb-model-a", "rev-1", 768)
    before = _state(conn)
    with pytest.raises(EmbeddingMismatch) as exc_info:
        _index(conn, b, _chunks("beta"))
    assert exc_info.value.params == {
        "local": "emb-model-a@rev-1 (1024)",
        "other": "emb-model-a@rev-1 (768)",
    }
    assert _state(conn) == before
    assert _status(conn, b) == "transcribed"


def test_commit_index_after_reset_of_only_done_recording_replaces_index_meta(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    repo.reset_to_transcribed(conn, rid)  # re-embedding: no chunks left in the database
    new: Idx = ("emb-model-b", "rev-9", 1024)
    _index(conn, rid, _chunks("alfa"), index=new)
    assert _status(conn, rid) == "done"
    assert repo.read_index_info(conn) == _ii(new)


def test_commit_index_when_meta_set_but_no_chunks_replaces_index_meta(
    conn: sqlite3.Connection,
) -> None:
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, [], np.zeros((0, DIM), dtype=np.float32))  # meta written, zero chunks
    new: Idx = ("emb-model-b", "rev-9", 1024)
    _index(conn, b, _chunks("beta"), index=new)
    assert _status(conn, b) == "done"
    assert repo.read_index_info(conn) == _ii(new)


# --- check_embedding -----------------------------------------------------------------------------


def test_check_embedding_without_meta_passes(conn: sqlite3.Connection) -> None:
    repo.check_embedding(conn, _ii(INDEX))


def test_check_embedding_with_same_index_passes(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    repo.check_embedding(conn, _ii(INDEX))


EMBEDDING_MISMATCHES: list[tuple[str, Idx]] = [
    ("model", ("emb-model-b", "rev-1", 1024)),
    ("revision", ("emb-model-a", "rev-2", 1024)),
    ("dim", ("emb-model-a", "rev-1", 768)),
]


@pytest.mark.parametrize(
    "local", [m[1] for m in EMBEDDING_MISMATCHES], ids=[m[0] for m in EMBEDDING_MISMATCHES]
)
def test_check_embedding_with_different_embedding_and_chunks_raises(
    conn: sqlite3.Connection, local: Idx
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    before = _state(conn)
    with pytest.raises(EmbeddingMismatch) as exc_info:
        repo.check_embedding(conn, _ii(local))
    assert exc_info.value.params == {
        "local": _fmt(local),
        "other": _fmt(INDEX),
    }
    assert _state(conn) == before


@pytest.mark.parametrize(
    "local", [m[1] for m in EMBEDDING_MISMATCHES], ids=[m[0] for m in EMBEDDING_MISMATCHES]
)
def test_check_embedding_with_different_embedding_but_no_chunks_passes(
    conn: sqlite3.Connection, local: Idx
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    repo.reset_to_transcribed(conn, rid)
    repo.check_embedding(conn, _ii(local))


def test_check_embedding_ignores_chunking_params(conn: sqlite3.Connection) -> None:
    # Schema 2: chunking is per recording (ADR-0026) and never part of the embedding check.
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, _chunks("alfa"))
    conn.execute(
        'UPDATE recordings SET chunking_params = \'{"legacy_chunking_version": "1"}\' WHERE id = ?',
        (rid,),
    )
    repo.check_embedding(conn, _ii(INDEX))


# --- strict transitions --------------------------------------------------------------------------


def _assert_invalid(
    conn: sqlite3.Connection, rid: int, expected_status: str, fingerprint: str | None = None
) -> None:
    before = _state(conn)
    with pytest.raises(InvalidTransition) as exc_info:
        _index(conn, rid, _chunks("nowy"), fingerprint=fingerprint)
    assert exc_info.value.params == {"recording_id": rid, "status": expected_status}
    assert _state(conn) == before
    assert not conn.in_transaction


@pytest.mark.parametrize("status", ["pending", "done", "error"])
def test_commit_index_from_non_transcribed_raises_invalid_transition(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    insert_segments(conn, rid, ["jeden", "dwa", "trzy"])
    if status == "done":
        insert_chunks(conn, rid, "stary")
        fill_stage_results(conn, rid)
        write_index_meta(conn, "emb-model-a", "rev-1", 1024)
    force_status(conn, rid, status)
    _assert_invalid(conn, rid, status)


def test_commit_index_on_missing_recording_raises_invalid_transition(
    conn: sqlite3.Connection,
) -> None:
    _transcribed(conn, "s1/a.avi")
    _assert_invalid(conn, 999, "missing")


def test_commit_index_with_other_fingerprint_raises_invalid_transition(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _assert_invalid(conn, rid, "transcribed", fingerprint="fp-old")


def test_stale_commit_index_after_reprocess_with_new_file_is_rejected(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi", 1)
    job_fingerprint = _fp(conn, rid)
    repo.reset_to_pending(conn, rid, _info(2))  # the file was replaced while the worker ran
    repo.commit_transcription(
        conn,
        rid,
        SEGMENTS,
        fingerprint=_fp(conn, rid),
        media=MEDIA,
        asr_model="asr-1",
        glossary_hash=None,
        app_version=APP_VERSION,
    )
    _assert_invalid(conn, rid, "transcribed", fingerprint=job_fingerprint)


# --- validation ----------------------------------------------------------------------------------


def _one(chunk: ChunkIn) -> tuple[list[ChunkIn], Vectors, Idx]:
    return [chunk], unit_vectors(1, 1), INDEX


def _vec_with(value: float) -> Vectors:
    vectors: Vectors = unit_vectors(2, 1)
    vectors[1, 5] = value
    return vectors


Case = tuple[list[ChunkIn], Vectors, Idx]
TWO = _chunks("x")

INVALID_INPUTS: list[tuple[str, Case]] = [
    (
        "index_dim_not_vec_dim",
        (TWO, unit_vectors(2, 1, dim=768), ("emb-model-a", "rev-1", 768)),
    ),
    ("index_dim_differs_from_vectors", (TWO, unit_vectors(2, 1), ("m", "r", 768))),
    ("vectors_1d", ([TWO[0]], unit_vectors(1, 1)[0], INDEX)),
    ("vectors_3d", (TWO, unit_vectors(2, 1).reshape(2, 1, DIM), INDEX)),
    ("more_rows_than_chunks", ([TWO[0]], unit_vectors(2, 1), INDEX)),
    ("fewer_rows_than_chunks", (TWO, unit_vectors(1, 1), INDEX)),
    ("no_rows_for_chunks", (TWO, np.zeros((0, DIM), dtype=np.float32), INDEX)),
    ("rows_without_chunks", ([], unit_vectors(1, 1), INDEX)),
    ("empty_chunks_vectors_1d", ([], np.zeros((0,), dtype=np.float32), INDEX)),
    ("empty_chunks_wrong_columns", ([], np.zeros((0, 768), dtype=np.float32), INDEX)),
    ("columns_768", (TWO, unit_vectors(2, 1, dim=768), INDEX)),
    ("vector_nan", (TWO, _vec_with(NAN), INDEX)),
    ("vector_inf", (TWO, _vec_with(INF), INDEX)),
    ("vector_neg_inf", (TWO, _vec_with(-INF), INDEX)),
    ("chunk_start_nan", _one(_chunk(NAN, 1.0))),
    ("chunk_end_nan", _one(_chunk(0.0, NAN))),
    ("chunk_end_inf", _one(_chunk(0.0, INF))),
    ("chunk_start_neg_inf", _one(_chunk(-INF, 1.0))),
    ("chunk_start_negative", _one(_chunk(-0.5, 1.0))),
    ("chunk_start_after_end", _one(_chunk(2.0, 1.0))),
    (
        "chunk_start_decreases",
        ([_chunk(10.0, 20.0, 1, 1), _chunk(5.0, 25.0, 1, 2)], unit_vectors(2, 1), INDEX),
    ),
    (
        "later_chunk_invalid",
        ([_chunk(0.0, 10.0), _chunk(10.0, NAN, 1, 1)], unit_vectors(2, 1), INDEX),
    ),
    ("seg_from_after_seg_to", _one(_chunk(0.0, 10.0, 2, 1))),
    ("seg_from_negative", _one(_chunk(0.0, 10.0, -1, 0))),
    ("seg_to_equals_segment_count", _one(_chunk(0.0, 30.0, 0, 3))),
    ("seg_to_beyond_segment_count", _one(_chunk(0.0, 30.0, 2, 10))),
]


@pytest.mark.parametrize("case", [c[1] for c in INVALID_INPUTS], ids=[c[0] for c in INVALID_INPUTS])
def test_commit_index_invalid_input_raises_value_error_and_writes_nothing(
    conn: sqlite3.Connection, case: Case
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    chunks, vectors, index = case
    before = _state(conn)
    with pytest.raises(ValueError):
        _index(conn, rid, chunks, vectors, index=index)
    assert _state(conn) == before
    assert _status(conn, rid) == "transcribed"
    assert not conn.in_transaction


def test_commit_index_seg_to_check_uses_this_recordings_segments(
    conn: sqlite3.Connection,
) -> None:
    # Another recording has more segments; seg_to=3 is still out of range for this one.
    other = repo.add_recording(conn, rel("s1/b.avi"), _info(2))
    insert_segments(conn, other, ["a", "b", "c", "d", "e"])
    rid = _transcribed(conn, "s1/a.avi")
    before = _state(conn)
    with pytest.raises(ValueError):
        _index(conn, rid, [_chunk(0.0, 30.0, 0, 3)])
    assert _state(conn) == before


# --- atomicity -----------------------------------------------------------------------------------


def test_commit_index_failing_on_second_chunk_rolls_back_everything(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    conn.execute(
        "CREATE TRIGGER t_fail_chunk BEFORE INSERT ON chunks WHEN NEW.idx = 1 "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    before = _state(conn)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        _index(conn, rid, _chunks("alfa"))
    assert _state(conn) == before
    assert repo.read_index_info(conn) is None
    assert _status(conn, rid) == "transcribed"
    assert not conn.in_transaction


def test_commit_index_failing_on_recordings_row_keeps_previous_chunks(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    write_index_meta(conn, "emb-model-a", "rev-1", 1024)
    insert_chunks(conn, rid, "starytoken")
    conn.execute(
        "CREATE TRIGGER t_fail_upd BEFORE UPDATE ON recordings "
        "BEGIN SELECT RAISE(ABORT, 'injected'); END"
    )
    before = _state(conn)
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        _index(conn, rid, _chunks("nowytoken"))
    assert _state(conn) == before
    assert fts_rowids(conn, "nowytoken") == set()
    check_fts_integrity(conn)


def test_commit_index_with_chunks_but_no_index_meta_raises_and_writes_nothing(
    conn: sqlite3.Connection,
) -> None:
    """Chunks of unknown origin (e.g. a foreign database) are never labelled with our model."""
    a = _transcribed(conn, "s1/a.avi")
    insert_chunks(conn, a, "alfa")
    b = _transcribed(conn, "s1/b.avi")
    before = _state(conn)
    with pytest.raises(EmbeddingMismatch) as exc_info:
        _index(conn, b, _chunks("beta"))
    assert exc_info.value.params["other"] == "unknown"
    assert _state(conn) == before
    assert repo.read_index_info(conn) is None


def test_check_embedding_with_chunks_but_no_index_meta_raises(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    insert_chunks(conn, rid, "alfa")
    with pytest.raises(EmbeddingMismatch) as exc_info:
        repo.check_embedding(conn, _ii(INDEX))
    assert exc_info.value.params["other"] == "unknown"


@pytest.mark.parametrize("dim", ["x", "", "01024", "-1", "1024 ", "1.5"])
def test_read_index_info_with_damaged_dim_is_none(conn: sqlite3.Connection, dim: str) -> None:
    for key, value in (
        ("embedding_model", "emb-1"),
        ("embedding_model_revision", "rev-1"),
        ("embedding_dim", dim),
    ):
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
    assert repo.read_index_info(conn) is None


def test_read_index_info_with_partial_keys_is_none(conn: sqlite3.Connection) -> None:
    conn.execute("INSERT INTO meta (key, value) VALUES ('embedding_model', 'emb-1')")
    assert repo.read_index_info(conn) is None


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "vectors",
    [
        np.full((1, DIM), 1e39, dtype=np.float64),  # finite in float64, inf in float32
        np.ones((1, DIM), dtype=np.complex64),
        np.ones((1, DIM), dtype=np.int32),
    ],
    ids=["float32-overflow", "complex", "integer"],
)
def test_commit_index_rejects_vectors_not_representable_as_float32(
    conn: sqlite3.Connection, vectors: npt.NDArray[Any]
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    before = _state(conn)
    with pytest.raises(ValueError):
        repo.commit_index(
            conn,
            rid,
            _chunks("alfa")[:1],
            vectors,
            fingerprint=_fp(conn, rid),
            index=_ii(INDEX),
            chunking_params=CHUNKING_PARAMS,
            app_version=APP_VERSION,
        )
    assert _state(conn) == before
