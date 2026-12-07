"""`create_backup`: `<db>.bak-<YYYYMMDD-HHMMSS>` next to the database, keep 3 (LLD §4.6).

The source is a plain SQLite connection to a real file in tmp_path; backups are read
back through plain read-only connections, so these tests depend only on
`create_backup`.
"""

from __future__ import annotations

import contextlib
import os
import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db.backups import create_backup
from fakes import FakePlatform

BACKUP_NAME = re.compile(r"^index\.db\.bak-(\d{8}-\d{6})(-\d+)?$")
_IS_ROOT = bool(getattr(os, "geteuid", lambda: -1)() == 0)
ROWS = [("Sesja_ż", 1), ("Wykład gęślą", 2), ("źdźbło", 3)]


@contextlib.contextmanager
def _read_only(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def db_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "dane"
    directory.mkdir()
    return directory


@pytest.fixture
def source(db_dir: Path) -> Iterator[tuple[sqlite3.Connection, Path]]:
    path = db_dir / "index.db"
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE t (name TEXT NOT NULL, n INTEGER NOT NULL)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", ROWS)
        yield conn, path
    finally:
        conn.close()


def _rows(conn: sqlite3.Connection) -> list[tuple[str, int]]:
    return conn.execute("SELECT name, n FROM t ORDER BY n").fetchall()


def _backups(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if BACKUP_NAME.match(p.name))


def _tmp_files(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


def test_create_backup_names_file_next_to_database_with_stamp(
    source: tuple[sqlite3.Connection, Path],
) -> None:
    conn, path = source
    backup = create_backup(conn, path)
    assert backup.parent == path.parent
    assert BACKUP_NAME.match(backup.name)
    assert backup.is_file()


def test_create_backup_contains_committed_rows(source: tuple[sqlite3.Connection, Path]) -> None:
    conn, path = source
    backup = create_backup(conn, path)
    with _read_only(backup) as copy:
        assert _rows(copy) == ROWS


def test_create_backup_leaves_no_tmp_file(source: tuple[sqlite3.Connection, Path]) -> None:
    conn, path = source
    create_backup(conn, path)
    assert _tmp_files(path.parent) == []


def test_create_backup_leaves_source_usable_and_unchanged(
    source: tuple[sqlite3.Connection, Path],
) -> None:
    conn, path = source
    create_backup(conn, path)
    assert _rows(conn) == ROWS
    conn.execute("INSERT INTO t VALUES ('po kopii', 4)")
    assert len(_rows(conn)) == 4


def test_create_backup_is_not_affected_by_later_writes(
    source: tuple[sqlite3.Connection, Path],
) -> None:
    conn, path = source
    backup = create_backup(conn, path)
    conn.execute("INSERT INTO t VALUES ('później', 9)")
    with _read_only(backup) as copy:
        assert _rows(copy) == ROWS


def test_create_backup_same_second_collision_gets_numeric_suffix(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    # The stamp has 1 s resolution; retry a few times in case a call crosses a second.
    conn, path = source
    for _ in range(5):
        for name in _backups(db_dir):
            (db_dir / name).unlink()
        first = create_backup(conn, path)
        second = create_backup(conn, path)
        first_match = BACKUP_NAME.match(first.name)
        second_match = BACKUP_NAME.match(second.name)
        assert first_match and second_match
        if first_match.group(1) == second_match.group(1):
            break
    else:  # pragma: no cover
        pytest.fail("every attempt crossed a second boundary")
    assert first.name.endswith(first_match.group(1))
    assert second.name == first.name + "-1"
    assert first.is_file() and second.is_file()
    with _read_only(second) as copy:
        assert _rows(copy) == ROWS


def test_create_backup_keeps_three_newest_of_that_database(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    conn, path = source
    old = [
        "index.db.bak-20200101-000000",
        "index.db.bak-20200102-000000",
        "index.db.bak-20200103-000000",
    ]
    for name in old:
        (db_dir / name).write_bytes(b"old backup")
    backup = create_backup(conn, path)
    assert _backups(db_dir) == sorted([backup.name, old[1], old[2]])


def test_create_backup_retention_ignores_other_files(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    conn, path = source
    others = [
        "other.db.bak-20190101-000000",
        "index.db.bak-notes.txt",
        "index.db.backup",
    ]
    for name in [*others, "index.db.bak-20200101-000000", "index.db.bak-20200102-000000"]:
        (db_dir / name).write_bytes(b"x")
    (db_dir / "index.db.bak-20200103-000000").write_bytes(b"x")
    create_backup(conn, path)
    for name in others:
        assert (db_dir / name).exists(), name
    assert (db_dir / "index.db").exists()
    assert not (db_dir / "index.db.bak-20200101-000000").exists()


def test_create_backup_fewer_than_three_keeps_all(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    conn, path = source
    (db_dir / "index.db.bak-20200101-000000").write_bytes(b"x")
    backup = create_backup(conn, path)
    assert _backups(db_dir) == sorted(["index.db.bak-20200101-000000", backup.name])


def test_create_backup_failed_copy_propagates_and_leaves_nothing(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    _, path = source
    closed = sqlite3.connect(path)
    closed.close()
    with pytest.raises(sqlite3.ProgrammingError):
        create_backup(closed, path)
    assert _tmp_files(db_dir) == []
    assert _backups(db_dir) == []


def test_create_backup_failed_copy_does_not_prune_old_backups(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    _, path = source
    old = [f"index.db.bak-2020010{i}-000000" for i in range(1, 4)]
    for name in old:
        (db_dir / name).write_bytes(b"x")
    closed = sqlite3.connect(path)
    closed.close()
    with pytest.raises(sqlite3.ProgrammingError):
        create_backup(closed, path)
    assert _backups(db_dir) == old


@pytest.mark.linux_only
@pytest.mark.skipif(_IS_ROOT, reason="root ignores permissions")
def test_create_backup_unwritable_directory_propagates_and_leaves_nothing(
    db_dir: Path, source: tuple[sqlite3.Connection, Path]
) -> None:
    conn, path = source
    db_dir.chmod(0o555)
    try:
        with pytest.raises((OSError, sqlite3.Error)):
            create_backup(conn, path)
    finally:
        db_dir.chmod(0o755)
    assert _tmp_files(db_dir) == []
    assert _backups(db_dir) == []
    assert _rows(conn) == ROWS


def test_create_backup_of_wal_database_is_a_rollback_journal_file(
    source: tuple[sqlite3.Connection, Path],
) -> None:
    # A backup must open read-only without -wal/-shm files (LLD §4.6).
    conn, path = source
    backup = create_backup(conn, path)
    assert backup.read_bytes()[18:20] == b"\x01\x01"
    before = sorted(p.name for p in backup.parent.iterdir())
    with _read_only(backup) as copy:
        assert _rows(copy) == ROWS
    assert sorted(p.name for p in backup.parent.iterdir()) == before


def test_create_backup_removes_orphans_of_an_interrupted_backup(
    source: tuple[sqlite3.Connection, Path],
) -> None:
    conn, path = source
    orphans = [
        path.with_name("index.db.bak-20200101-000000.tmp"),
        path.with_name("index.db.bak-20200101-000000.tmp-wal"),
        path.with_name("index.db.bak-20200101-000000.tmp-shm"),
        path.with_name("index.db.bak-20200101-000000-1.tmp-journal"),
    ]
    for orphan in orphans:
        orphan.write_bytes(b"x" * 10)
    other = path.with_name("other.db.bak-20200101-000000.tmp")
    other.write_bytes(b"x")
    create_backup(conn, path)
    assert not any(o.exists() for o in orphans)
    assert other.exists()
    assert len(_backups(path.parent)) == 1


def test_create_backup_renames_through_platform_atomic_replace(
    source: tuple[sqlite3.Connection, Path], fake_platform: FakePlatform
) -> None:
    conn, path = source
    backup = create_backup(conn, path)
    assert [(c.src.name, c.dst) for c in fake_platform.replace_calls] == [
        (backup.name + ".tmp", backup)
    ]
