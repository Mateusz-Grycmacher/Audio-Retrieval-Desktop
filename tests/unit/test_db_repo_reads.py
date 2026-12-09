"""Repository: add_recording, reads and listing (LLD §4.4, §3.1).

A real database from `open_db(create=True)` in tmp_path; synthetic names only.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo, RecordingRow, SegmentRow, SessionRow, Status, Word
from dbdata import force_status, rel, session_id, session_names, snapshot


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


INFO = FileInfo(file_size=123456, file_mtime=1700000000.5, fingerprint="fp-a")


def _info(n: int) -> FileInfo:
    return FileInfo(file_size=1000 + n, file_mtime=1700000000.25 + n, fingerprint=f"fp-{n}")


# --- add_recording ---------------------------------------------------------------------


def test_add_recording_returns_int_id(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    assert isinstance(rid, int)
    assert conn.execute("SELECT id FROM recordings").fetchall() == [(rid,)]


def test_add_recording_row_round_trips_as_pending(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    sid = session_id(conn, "s1")
    assert sid is not None
    assert repo.get_recording(conn, rid) == RecordingRow(
        id=rid,
        session_id=sid,
        rel_path=rel("s1/a.avi"),
        file_size=123456,
        file_mtime=1700000000.5,
        fingerprint="fp-a",
        duration_s=None,
        container=None,
        video_codec=None,
        audio_codec=None,
        seek_warning=False,
        status="pending",
        error_msg=None,
        asr_model=None,
        glossary_hash=None,
        processed_at=None,
        origin_host=None,
        origin_db_id=None,
        asr_app_version=None,
        index_app_version=None,
        chunking_params=None,
    )


def test_get_recording_returns_python_types(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert type(row.seek_warning) is bool
    assert type(row.rel_path) is str
    assert type(row.file_mtime) is float


def test_add_recording_creates_session_from_first_segment(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/sub/deeper/a.avi"), INFO)
    sid = session_id(conn, "s1")
    assert session_names(conn) == ["s1"]
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert row.session_id == sid


def test_add_recording_reuses_existing_session(conn: sqlite3.Connection) -> None:
    first = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    second = repo.add_recording(conn, rel("s1/b.avi"), _info(2))
    a = repo.get_recording(conn, first)
    b = repo.get_recording(conn, second)
    assert a is not None
    assert b is not None
    assert a.session_id == b.session_id
    assert session_names(conn) == ["s1"]


def test_add_recording_polish_session_name_is_stored_nfc(conn: sqlite3.Connection) -> None:
    repo.add_recording(conn, rel("Sesja żółta/a.avi"), INFO)  # NFD "ż" in the input
    assert session_names(conn) == ["Sesja żółta"]


def test_add_recording_duplicate_rel_path_raises_and_writes_nothing(
    conn: sqlite3.Connection,
) -> None:
    repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    before = snapshot(conn)
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_recording(conn, rel("s1/a.avi"), _info(2))
    assert snapshot(conn) == before
    assert not conn.in_transaction


# --- get_recording / find_recording -------------------------------------------------------


def test_get_recording_missing_returns_none(conn: sqlite3.Connection) -> None:
    assert repo.get_recording(conn, 999) is None


def test_find_recording_returns_same_row_as_get(conn: sqlite3.Connection) -> None:
    repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    rid = repo.add_recording(conn, rel("s2/b.avi"), _info(2))
    found = repo.find_recording(conn, rel("s2/b.avi"))
    assert found is not None
    assert found == repo.get_recording(conn, rid)


def test_find_recording_missing_returns_none(conn: sqlite3.Connection) -> None:
    repo.add_recording(conn, rel("s1/a.avi"), INFO)
    assert repo.find_recording(conn, rel("s1/other.avi")) is None


# --- list_recordings ------------------------------------------------------------------------


@pytest.fixture
def three(conn: sqlite3.Connection) -> dict[str, int]:
    """s2/a.avi (pending), s1/b.avi (done), s1/a.avi (error); inserted out of order."""
    ids = {
        "s2/a.avi": repo.add_recording(conn, rel("s2/a.avi"), _info(1)),
        "s1/b.avi": repo.add_recording(conn, rel("s1/b.avi"), _info(2)),
        "s1/a.avi": repo.add_recording(conn, rel("s1/a.avi"), _info(3)),
    }
    force_status(conn, ids["s1/b.avi"], "done")
    force_status(conn, ids["s1/a.avi"], "error")
    return ids


def _rels(rows: list[RecordingRow]) -> list[str]:
    return [r.rel_path for r in rows]


def test_list_recordings_all_sorted_by_rel_path(
    conn: sqlite3.Connection, three: dict[str, int]
) -> None:
    rows = repo.list_recordings(conn)
    assert _rels(rows) == ["s1/a.avi", "s1/b.avi", "s2/a.avi"]
    assert all(isinstance(r, RecordingRow) for r in rows)


def test_list_recordings_empty_database_returns_empty_list(conn: sqlite3.Connection) -> None:
    assert repo.list_recordings(conn) == []


def test_list_recordings_filters_by_statuses(
    conn: sqlite3.Connection, three: dict[str, int]
) -> None:
    rows = repo.list_recordings(conn, statuses=["pending", "error"])
    assert _rels(rows) == ["s1/a.avi", "s2/a.avi"]


def test_list_recordings_accepts_single_pass_iterable(
    conn: sqlite3.Connection, three: dict[str, int]
) -> None:
    wanted: list[Status] = ["done"]
    rows = repo.list_recordings(conn, statuses=(s for s in wanted))
    assert _rels(rows) == ["s1/b.avi"]


def test_list_recordings_filters_by_session_ids(
    conn: sqlite3.Connection, three: dict[str, int]
) -> None:
    sid = session_id(conn, "s1")
    assert sid is not None
    rows = repo.list_recordings(conn, session_ids=[sid])
    assert _rels(rows) == ["s1/a.avi", "s1/b.avi"]


def test_list_recordings_filters_by_statuses_and_session_ids(
    conn: sqlite3.Connection, three: dict[str, int]
) -> None:
    s1 = session_id(conn, "s1")
    s2 = session_id(conn, "s2")
    assert s1 is not None
    assert s2 is not None
    rows = repo.list_recordings(conn, statuses=["pending", "done"], session_ids=[s1])
    assert _rels(rows) == ["s1/b.avi"]
    rows = repo.list_recordings(conn, statuses=["done"], session_ids=[s2])
    assert rows == []


@pytest.mark.parametrize("which", ["statuses", "session_ids"])
def test_list_recordings_empty_filter_returns_empty_list(
    conn: sqlite3.Connection, three: dict[str, int], which: str
) -> None:
    if which == "statuses":
        assert repo.list_recordings(conn, statuses=[]) == []
    else:
        assert repo.list_recordings(conn, session_ids=[]) == []


# --- list_sessions ----------------------------------------------------------------------------


def test_list_sessions_sorted_by_name(conn: sqlite3.Connection) -> None:
    repo.add_recording(conn, rel("s2/a.avi"), _info(1))
    repo.add_recording(conn, rel("s1/a.avi"), _info(2))
    repo.add_recording(conn, rel("s3/a.avi"), _info(3))
    sessions = repo.list_sessions(conn)
    assert [s.name for s in sessions] == ["s1", "s2", "s3"]
    s1 = session_id(conn, "s1")
    assert s1 is not None
    assert sessions[0] == SessionRow(id=s1, name="s1")


def test_list_sessions_empty_database_returns_empty_list(conn: sqlite3.Connection) -> None:
    assert repo.list_sessions(conn) == []


# --- list_segments ------------------------------------------------------------------------------


def test_list_segments_ordered_by_idx_with_null_words(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    for idx in (2, 0, 1):
        conn.execute(
            "INSERT INTO segments (recording_id, idx, start_s, end_s, text, words_json) "
            "VALUES (?, ?, ?, ?, ?, NULL)",
            (rid, idx, float(idx), float(idx) + 0.5, f"t{idx}"),
        )
    rows = repo.list_segments(conn, rid)
    assert [(r.recording_id, r.idx, r.start_s, r.end_s, r.text, r.words) for r in rows] == [
        (rid, 0, 0.0, 0.5, "t0", None),
        (rid, 1, 1.0, 1.5, "t1", None),
        (rid, 2, 2.0, 2.5, "t2", None),
    ]
    assert all(isinstance(r, SegmentRow) for r in rows)


def test_list_segments_parses_words_json(conn: sqlite3.Connection) -> None:
    rid = repo.add_recording(conn, rel("s1/a.avi"), INFO)
    conn.execute(
        "INSERT INTO segments (recording_id, idx, start_s, end_s, text, words_json) "
        "VALUES (?, 0, 0.0, 1.0, 'źdźbło trawy', ?)",
        (rid, '[["źdźbło", 0.0, 0.4, 0.9], ["trawy", 0.5, 1.0, 1.0]]'),
    )
    (row,) = repo.list_segments(conn, rid)
    assert row.words == (Word("źdźbło", 0.0, 0.4, 0.9), Word("trawy", 0.5, 1.0, 1.0))


def test_list_segments_only_of_the_given_recording(conn: sqlite3.Connection) -> None:
    a = repo.add_recording(conn, rel("s1/a.avi"), _info(1))
    b = repo.add_recording(conn, rel("s1/b.avi"), _info(2))
    conn.execute(
        "INSERT INTO segments (recording_id, idx, start_s, end_s, text) "
        "VALUES (?, 0, 0.0, 1.0, 'x'), (?, 0, 0.0, 1.0, 'y')",
        (a, b),
    )
    assert [s.text for s in repo.list_segments(conn, b)] == ["y"]
