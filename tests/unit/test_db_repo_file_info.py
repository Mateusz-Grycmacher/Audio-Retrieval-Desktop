"""Repository: `refresh_file_info` (LLD §4.4, §6.2 Scan, ADR-0025, ADR-0029).

The scan stores new file information (size, mtime, fingerprint) for a recording whose
content is unchanged, or whose content changed while it was still `pending`. Any status
is allowed; the status, the stage results and the derived data stay. A real database
from `open_db(create=True)` in tmp_path; derived data is inserted by raw SQL
(`dbdata`). Synthetic names only.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db, transaction
from ard.core.db.types import FileInfo, RecordingRow, Status
from ard.core.errors import InvalidTransition
from dbdata import (
    fill_stage_results,
    fill_versions,
    force_status,
    insert_chunks,
    insert_segments,
    meta_rows,
    rel,
    snapshot,
)

STATUSES: list[Status] = ["pending", "transcribed", "done", "error"]
OLD = FileInfo(file_size=4096, file_mtime=1700000000.25, fingerprint="0f1e2d3c4b5a")
NEW = FileInfo(file_size=8192, file_mtime=1700000123.5, fingerprint="fp2:" + "ab" * 32)


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


def _row(conn: sqlite3.Connection, rid: int) -> RecordingRow:
    row = repo.get_recording(conn, rid)
    assert row is not None
    return row


def _with_derived(conn: sqlite3.Connection, status: Status) -> int:
    """A recording in `status` with segments, chunks, FTS rows, vectors and stage results."""
    rid = repo.add_recording(conn, rel("Sesja Ćwiczenia/nagranie żółte.avi"), OLD)
    insert_segments(conn, rid, ["pierwszy", "drugi"])
    insert_chunks(conn, rid, "pomidor")
    fill_stage_results(conn, rid)
    fill_versions(conn, rid)
    force_status(conn, rid, status)
    return rid


def _without_file_columns(snap: dict[str, list[tuple[object, ...]]]) -> object:
    """The snapshot with the three file columns of `recordings` blanked out."""
    out = dict(snap)
    # recordings columns: id, session_id, rel_path, file_size, file_mtime, fingerprint, ...
    out["recordings"] = [(*r[:3], None, None, None, *r[6:]) for r in snap["recordings"]]
    return out


@pytest.mark.parametrize("status", STATUSES)
def test_refresh_file_info_stores_size_mtime_and_fingerprint_in_every_status(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid = _with_derived(conn, status)
    repo.refresh_file_info(conn, rid, NEW)
    row = _row(conn, rid)
    assert (row.file_size, row.file_mtime, row.fingerprint) == (
        NEW.file_size,
        NEW.file_mtime,
        NEW.fingerprint,
    )


@pytest.mark.parametrize("status", STATUSES)
def test_refresh_file_info_keeps_status_and_every_other_column(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid = _with_derived(conn, status)
    before = _row(conn, rid)
    repo.refresh_file_info(conn, rid, NEW)
    expected = dataclasses.replace(
        before,
        file_size=NEW.file_size,
        file_mtime=NEW.file_mtime,
        fingerprint=NEW.fingerprint,
    )
    assert _row(conn, rid) == expected


@pytest.mark.parametrize("status", STATUSES)
def test_refresh_file_info_keeps_derived_data_and_sessions(
    conn: sqlite3.Connection, status: Status
) -> None:
    rid = _with_derived(conn, status)
    other = repo.add_recording(conn, rel("Sesja B/inne.mp4"), OLD)
    insert_segments(conn, other, ["obcy"])
    before = snapshot(conn)
    repo.refresh_file_info(conn, rid, NEW)
    assert _without_file_columns(snapshot(conn)) == _without_file_columns(before)


def test_refresh_file_info_changes_only_the_given_recording(conn: sqlite3.Connection) -> None:
    rid = _with_derived(conn, "done")
    other = repo.add_recording(conn, rel("Sesja B/inne.mp4"), OLD)
    before_other = _row(conn, other)
    repo.refresh_file_info(conn, rid, NEW)
    assert _row(conn, other) == before_other


def test_refresh_file_info_does_not_touch_meta(conn: sqlite3.Connection) -> None:
    rid = _with_derived(conn, "transcribed")
    before = meta_rows(conn)
    repo.refresh_file_info(conn, rid, NEW)
    assert meta_rows(conn) == before


def test_refresh_file_info_is_idempotent(conn: sqlite3.Connection) -> None:
    rid = _with_derived(conn, "done")
    repo.refresh_file_info(conn, rid, NEW)
    after_first = snapshot(conn)
    repo.refresh_file_info(conn, rid, NEW)
    assert snapshot(conn) == after_first


def test_refresh_file_info_on_missing_recording_raises_invalid_transition(
    conn: sqlite3.Connection,
) -> None:
    _with_derived(conn, "done")
    before = snapshot(conn)
    with pytest.raises(InvalidTransition) as info:
        repo.refresh_file_info(conn, 999, NEW)
    assert info.value.params["recording_id"] == 999
    assert info.value.params["status"] == "missing"
    assert snapshot(conn) == before
    assert not conn.in_transaction


def test_refresh_file_info_on_deleted_recording_raises_invalid_transition(
    conn: sqlite3.Connection,
) -> None:
    keep = _with_derived(conn, "done")
    gone = repo.add_recording(conn, rel("Sesja B/usunięte.avi"), OLD)
    repo.delete_recording(conn, gone)
    before = snapshot(conn)
    with pytest.raises(InvalidTransition) as info:
        repo.refresh_file_info(conn, gone, NEW)
    assert info.value.params["status"] == "missing"
    assert snapshot(conn) == before
    assert repo.get_recording(conn, keep) is not None


def test_refresh_file_info_inside_open_transaction_raises_runtime_error(
    conn: sqlite3.Connection,
) -> None:
    rid = _with_derived(conn, "pending")
    with transaction(conn), pytest.raises(RuntimeError) as info:
        repo.refresh_file_info(conn, rid, NEW)
    assert not isinstance(info.value, NotImplementedError)
