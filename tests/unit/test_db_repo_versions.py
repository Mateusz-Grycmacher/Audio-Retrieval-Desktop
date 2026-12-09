"""Schema-2 repository behaviour: app versions, chunking parameters, `chunking_summary`
(LLD §4.3, §4.4; ADR-0025, ADR-0026).

A real database from `open_db(create=True)` in tmp_path. Recordings reach `done` either
through `commit_transcription` + `commit_index` or by raw SQL (`dbdata`). `IndexInfo` is
built inside the tests (its fields change with schema 2). Synthetic data only.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.schema import read_meta
from ard.core.db.types import (
    ChunkIn,
    FileInfo,
    IndexInfo,
    MediaInfo,
    RecordingRow,
    SegmentIn,
    Status,
)
from dbdata import (
    fill_stage_results,
    fill_versions,
    force_status,
    insert_chunks,
    insert_segments,
    meta_rows,
    rel,
    snapshot,
    unit_vectors,
)

MEDIA = MediaInfo(
    duration_s=30.0, container="avi", video_codec="mpeg4", audio_codec="mp3", seek_warning=False
)
SEGMENTS = [
    SegmentIn(0.0, 10.0, "pierwszy"),
    SegmentIn(10.0, 20.0, "drugi"),
    SegmentIn(20.0, 30.0, "trzeci"),
]
PARAMS_A = '{"chunk_words": 180, "overlap_s": 10.0}'
PARAMS_B = '{"chunk_words": 120, "overlap_s": 5.0, "uwagi": "zażółć"}'
ASR_VERSION = "0.2.0"
INDEX_VERSION = "0.3.0+dev"


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


def _index_info(model: str = "emb-model-a", revision: str = "rev-1", dim: int = 1024) -> IndexInfo:
    return IndexInfo(embedding_model=model, embedding_model_revision=revision, embedding_dim=dim)


def _info(n: int) -> FileInfo:
    return FileInfo(file_size=1000 + n, file_mtime=1700000000.25 + n, fingerprint=f"fp-{n}")


def _fp(conn: sqlite3.Connection, rid: int) -> str:
    row = conn.execute("SELECT fingerprint FROM recordings WHERE id = ?", (rid,)).fetchone()
    return "fp-of-missing-recording" if row is None else str(row[0])


def _row(conn: sqlite3.Connection, rid: int) -> RecordingRow:
    row = repo.get_recording(conn, rid)
    assert row is not None
    return row


def _versions(conn: sqlite3.Connection, rid: int) -> tuple[Any, ...]:
    return tuple(
        conn.execute(
            "SELECT asr_app_version, index_app_version, chunking_params FROM recordings "
            "WHERE id = ?",
            (rid,),
        ).fetchone()
    )


def _state(conn: sqlite3.Connection) -> object:
    return (snapshot(conn), meta_rows(conn))


def _transcribe(conn: sqlite3.Connection, rid: int, app_version: str = ASR_VERSION) -> None:
    repo.commit_transcription(
        conn,
        rid,
        SEGMENTS,
        fingerprint=_fp(conn, rid),
        media=MEDIA,
        asr_model="asr-1",
        glossary_hash=None,
        app_version=app_version,
    )


def _transcribed(conn: sqlite3.Connection, raw: str, n: int = 1) -> int:
    rid = repo.add_recording(conn, rel(raw), _info(n))
    _transcribe(conn, rid)
    return rid


def _chunks(token: str) -> list[ChunkIn]:
    return [
        ChunkIn(0.0, 15.0, 0, 1, f"Tekst {token} 0.", f"{token} w0"),
        ChunkIn(10.0, 30.0, 1, 2, f"Tekst {token} 1.", f"{token} w1"),
    ]


def _index(
    conn: sqlite3.Connection,
    rid: int,
    *,
    chunking_params: str = PARAMS_A,
    app_version: str = INDEX_VERSION,
    stem: str = "alfa",
) -> None:
    repo.commit_index(
        conn,
        rid,
        _chunks(stem),
        unit_vectors(2, rid),
        fingerprint=_fp(conn, rid),
        index=_index_info(),
        chunking_params=chunking_params,
        app_version=app_version,
    )


def _raw(conn: sqlite3.Connection, raw: str, n: int, status: Status, params: str | None) -> int:
    """A recording in `status` built by raw SQL, with `chunking_params` = `params`."""
    rid = repo.add_recording(conn, rel(raw), _info(n))
    insert_segments(conn, rid, ["jeden", "dwa"])
    if status == "done":
        insert_chunks(conn, rid, f"tok{n}")
        fill_stage_results(conn, rid)
    fill_versions(conn, rid, chunking_params=params)
    force_status(conn, rid, status)
    return rid


# --- types ------------------------------------------------------------------------------------


def test_index_info_has_only_the_three_embedding_fields() -> None:
    assert [f.name for f in dataclasses.fields(IndexInfo)] == [
        "embedding_model",
        "embedding_model_revision",
        "embedding_dim",
    ]


def test_recording_row_ends_with_schema_2_fields_in_order() -> None:
    names = [f.name for f in dataclasses.fields(RecordingRow)]
    assert names[-4:] == ["origin_db_id", "asr_app_version", "index_app_version", "chunking_params"]


def test_add_recording_leaves_schema_2_fields_none(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    row = _row(conn, rid)
    assert (row.asr_app_version, row.index_app_version, row.chunking_params) == (
        None,
        None,
        None,
    )


# --- commit_transcription: app_version --------------------------------------------------------


def test_commit_transcription_stores_asr_app_version(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    assert _row(conn, rid).asr_app_version == ASR_VERSION


def test_commit_transcription_leaves_index_columns_null(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    assert _versions(conn, rid) == (ASR_VERSION, None, None)


def test_commit_transcription_empty_app_version_raises_value_error_and_writes_nothing(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    before = _state(conn)
    with pytest.raises(ValueError):
        _transcribe(conn, rid, app_version="")
    assert _state(conn) == before
    assert _row(conn, rid).status == "pending"
    assert not conn.in_transaction


def test_commit_transcription_without_app_version_raises_type_error(
    conn: sqlite3.Connection,
) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    before = _state(conn)
    with pytest.raises(TypeError):
        repo.commit_transcription(
            conn,
            rid,
            SEGMENTS,
            fingerprint=_fp(conn, rid),
            media=MEDIA,
            asr_model="asr-1",
            glossary_hash=None,
        )
    assert _state(conn) == before


# --- commit_index: app_version and chunking_params --------------------------------------------


def test_commit_index_stores_index_app_version(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid)
    assert _row(conn, rid).index_app_version == INDEX_VERSION


def test_commit_index_stores_chunking_params_text_as_given(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, chunking_params=PARAMS_B)
    assert _row(conn, rid).chunking_params == PARAMS_B


def test_commit_index_keeps_asr_app_version(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid)
    assert _versions(conn, rid) == (ASR_VERSION, INDEX_VERSION, PARAMS_A)


def test_commit_index_writes_no_chunking_version_meta(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid)
    meta = read_meta(conn)
    assert "chunking_version" not in meta
    assert {
        k: meta[k] for k in ("embedding_model", "embedding_model_revision", "embedding_dim")
    } == {
        "embedding_model": "emb-model-a",
        "embedding_model_revision": "rev-1",
        "embedding_dim": "1024",
    }


def test_commit_index_with_different_chunking_params_on_second_recording_succeeds(
    conn: sqlite3.Connection,
) -> None:
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, chunking_params=PARAMS_A, stem="alfa")
    meta_before = meta_rows(conn)
    _index(conn, b, chunking_params=PARAMS_B, stem="beta")
    assert (_row(conn, a).status, _row(conn, b).status) == ("done", "done")
    assert _versions(conn, a)[2] == PARAMS_A
    assert _versions(conn, b)[2] == PARAMS_B
    assert meta_rows(conn) == meta_before


INVALID_PARAMS = [
    ("empty", ""),
    ("not_json", "nie json"),
    ("truncated_object", '{"chunk_words": 180'),
    ("list", "[1, 2]"),
    ("empty_list", "[]"),
    ("integer", "5"),
    ("float", "1.5"),
    ("string", '"tekst"'),
    ("null", "null"),
    ("true", "true"),
]


@pytest.mark.parametrize(
    "params", [p[1] for p in INVALID_PARAMS], ids=[p[0] for p in INVALID_PARAMS]
)
def test_commit_index_chunking_params_not_a_json_object_raises_value_error_and_writes_nothing(
    conn: sqlite3.Connection, params: str
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    before = _state(conn)
    with pytest.raises(ValueError):
        _index(conn, rid, chunking_params=params)
    assert _state(conn) == before
    assert _row(conn, rid).status == "transcribed"
    assert not conn.in_transaction


def test_commit_index_empty_object_chunking_params_is_valid(conn: sqlite3.Connection) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid, chunking_params="{}")
    assert _versions(conn, rid)[2] == "{}"


def test_commit_index_empty_app_version_raises_value_error_and_writes_nothing(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    before = _state(conn)
    with pytest.raises(ValueError):
        _index(conn, rid, app_version="")
    assert _state(conn) == before
    assert _row(conn, rid).status == "transcribed"
    assert not conn.in_transaction


@pytest.mark.parametrize("missing", ["chunking_params", "app_version"])
def test_commit_index_without_required_keyword_raises_type_error(
    conn: sqlite3.Connection, missing: str
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    kwargs: dict[str, Any] = {
        "fingerprint": _fp(conn, rid),
        "index": _index_info(),
        "chunking_params": PARAMS_A,
        "app_version": INDEX_VERSION,
    }
    del kwargs[missing]
    before = _state(conn)
    with pytest.raises(TypeError):
        repo.commit_index(conn, rid, _chunks("alfa"), unit_vectors(2, rid), **kwargs)
    assert _state(conn) == before


# --- index meta with three keys ---------------------------------------------------------------


def test_read_index_info_with_three_keys_returns_index_info(conn: sqlite3.Connection) -> None:
    for key, value in (
        ("embedding_model", "emb-1"),
        ("embedding_model_revision", "rev-7"),
        ("embedding_dim", "1024"),
    ):
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, value))
    assert repo.read_index_info(conn) == _index_info("emb-1", "rev-7", 1024)


def test_read_index_info_ignores_leftover_chunking_version_key(conn: sqlite3.Connection) -> None:
    for key, value in (
        ("embedding_model", "emb-1"),
        ("embedding_model_revision", "rev-7"),
        ("embedding_dim", "1024"),
        ("chunking_version", "v-zepsuta"),
    ):
        conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (key, value))
    assert repo.read_index_info(conn) == _index_info("emb-1", "rev-7", 1024)


# --- resets -----------------------------------------------------------------------------------


def test_reset_to_pending_clears_app_versions_and_chunking_params(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid)
    repo.reset_to_pending(conn, rid)
    assert _versions(conn, rid) == (None, None, None)


def test_reset_to_pending_from_transcribed_clears_asr_app_version(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    repo.reset_to_pending(conn, rid)
    assert _versions(conn, rid) == (None, None, None)


def test_reset_to_transcribed_clears_index_columns_and_keeps_asr_app_version(
    conn: sqlite3.Connection,
) -> None:
    rid = _transcribed(conn, "s1/a.avi")
    _index(conn, rid)
    repo.reset_to_transcribed(conn, rid)
    assert _versions(conn, rid) == (ASR_VERSION, None, None)


def test_reset_to_transcribed_leaves_other_recordings_versions(conn: sqlite3.Connection) -> None:
    a = _transcribed(conn, "s1/a.avi", 1)
    b = _transcribed(conn, "s1/b.avi", 2)
    _index(conn, a, stem="alfa")
    _index(conn, b, chunking_params=PARAMS_B, stem="beta")
    repo.reset_to_transcribed(conn, a)
    assert _versions(conn, b) == (ASR_VERSION, INDEX_VERSION, PARAMS_B)


# --- chunking_summary -------------------------------------------------------------------------


def test_chunking_summary_empty_database_is_empty_dict(conn: sqlite3.Connection) -> None:
    assert repo.chunking_summary(conn) == {}


def test_chunking_summary_counts_done_recordings_per_params(conn: sqlite3.Connection) -> None:
    for n, params in enumerate((PARAMS_A, PARAMS_B, PARAMS_A), start=1):
        rid = _transcribed(conn, f"s1/n{n}.avi", n)
        _index(conn, rid, chunking_params=params, stem=f"tok{n}")
    assert repo.chunking_summary(conn) == {PARAMS_A: 2, PARAMS_B: 1}


@pytest.mark.parametrize("status", ["pending", "transcribed", "error"])
def test_chunking_summary_ignores_recordings_not_done(
    conn: sqlite3.Connection, status: Status
) -> None:
    _raw(conn, "s1/done.avi", 1, "done", PARAMS_A)
    _raw(conn, "s1/other.avi", 2, status, PARAMS_B)
    assert repo.chunking_summary(conn) == {PARAMS_A: 1}


def test_chunking_summary_done_without_params_counts_under_empty_key(
    conn: sqlite3.Connection,
) -> None:
    _raw(conn, "s1/a.avi", 1, "done", None)
    _raw(conn, "s1/b.avi", 2, "done", None)
    _raw(conn, "s2/c.avi", 3, "done", PARAMS_B)
    assert repo.chunking_summary(conn) == {"": 2, PARAMS_B: 1}


def test_chunking_summary_only_not_done_recordings_is_empty(conn: sqlite3.Connection) -> None:
    _raw(conn, "s1/a.avi", 1, "transcribed", PARAMS_A)
    _raw(conn, "s1/b.avi", 2, "error", None)
    assert repo.chunking_summary(conn) == {}


def test_chunking_summary_writes_nothing(conn: sqlite3.Connection) -> None:
    _raw(conn, "s1/a.avi", 1, "done", PARAMS_A)
    before = _state(conn)
    repo.chunking_summary(conn)
    assert _state(conn) == before
    assert not conn.in_transaction
