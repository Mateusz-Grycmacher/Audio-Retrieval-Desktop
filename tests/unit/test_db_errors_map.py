"""`db_errors()`: sqlite3 errors as ArdErrors (LLD §6.4), from real failures of real databases."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from ard.core import errors
from ard.core.db import connection
from ard.core.db.connection import open_db, transaction
from dbdata import vector


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "x.db"
    open_db(path, create=True).close()
    return path


@pytest.fixture
def conn(db_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(open_db(db_path)) as opened:
        yield opened


def _insert(conn: sqlite3.Connection, name: str = "Sesja 1") -> None:
    with transaction(conn):
        conn.execute("INSERT INTO sessions (name) VALUES (?)", (name,))


def _sessions(conn: sqlite3.Connection) -> int:
    (count,) = conn.execute("SELECT count(*) FROM sessions").fetchone()
    return int(count)


def test_db_errors_without_an_error_does_nothing(conn: sqlite3.Connection) -> None:
    with connection.db_errors():
        _insert(conn)
    assert _sessions(conn) == 1


def test_db_errors_full_database(conn: sqlite3.Connection) -> None:
    (pages,) = conn.execute("PRAGMA page_count").fetchone()
    conn.execute(f"PRAGMA max_page_count = {int(pages)}")
    with pytest.raises(errors.DbDiskFull), connection.db_errors():
        _insert(conn, "x" * 200_000)
    assert not conn.in_transaction
    assert _sessions(conn) == 0


def test_db_errors_full_database_hidden_by_sqlite_vec(conn: sqlite3.Connection) -> None:
    # sqlite-vec replaces the result code of its failed allocation with a generic one.
    _insert(conn)
    (pages,) = conn.execute("PRAGMA page_count").fetchone()
    conn.execute(f"PRAGMA max_page_count = {int(pages) + 2}")
    with pytest.raises(errors.DbDiskFull), connection.db_errors(), transaction(conn):
        conn.execute(
            "INSERT INTO chunks_vec(chunk_id, session_id, embedding) VALUES (1, 1, ?)",
            (vector(1),),
        )


def test_db_errors_database_locked_by_another_connection(
    conn: sqlite3.Connection, db_path: Path
) -> None:
    conn.execute("PRAGMA busy_timeout = 0")
    with closing(open_db(db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(errors.DbBusy), connection.db_errors():
            _insert(conn)
        other.execute("ROLLBACK")


def test_db_errors_busy_with_an_extended_result_code(
    conn: sqlite3.Connection, db_path: Path
) -> None:
    # A read transaction whose snapshot is old cannot become a write one: BUSY_SNAPSHOT (517).
    conn.execute("BEGIN")
    assert _sessions(conn) == 0
    with closing(open_db(db_path)) as other:
        _insert(other)
    with pytest.raises(errors.DbBusy), connection.db_errors():
        conn.execute("INSERT INTO sessions (name) VALUES ('x')")
    conn.execute("ROLLBACK")


def test_db_errors_table_locked_in_a_shared_cache() -> None:
    uri = "file:ard_locked?mode=memory&cache=shared"
    with (
        closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as writer,
        closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as reader,
    ):
        writer.execute("CREATE TABLE t (x)")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO t VALUES (1)")
        with pytest.raises(errors.DbBusy), connection.db_errors():
            reader.execute("SELECT * FROM t").fetchall()
        writer.execute("ROLLBACK")


def test_db_errors_read_only_connection(db_path: Path) -> None:
    with (
        closing(open_db(db_path, read_only=True)) as conn,
        pytest.raises(errors.DbReadOnly),
        connection.db_errors(),
    ):
        conn.execute("INSERT INTO sessions (name) VALUES ('x')")


def test_db_errors_file_that_is_not_a_database(tmp_path: Path) -> None:
    path = tmp_path / "noise.db"
    path.write_bytes(b"not a database " * 1000)
    with (
        closing(sqlite3.connect(path)) as conn,
        pytest.raises(errors.CorruptDatabase),
        connection.db_errors(),
    ):
        conn.execute("SELECT * FROM sqlite_master").fetchall()


def test_db_errors_damaged_database(tmp_path: Path) -> None:
    path = tmp_path / "damaged.db"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE t (x)")
        conn.execute("INSERT INTO t VALUES ('x')")
        (page_size,) = conn.execute("PRAGMA page_size").fetchone()
    data = bytearray(path.read_bytes())
    data[page_size : 2 * page_size] = b"\xff" * page_size  # the only page of t
    path.write_bytes(bytes(data))
    with (
        closing(sqlite3.connect(path)) as conn,
        pytest.raises(errors.CorruptDatabase),
        connection.db_errors(),
    ):
        conn.execute("SELECT * FROM t").fetchall()


def test_db_errors_mapped_error_names_the_technical_reason(db_path: Path) -> None:
    with (
        closing(open_db(db_path, read_only=True)) as conn,
        pytest.raises(errors.DbReadOnly) as info,
        connection.db_errors(),
    ):
        conn.execute("INSERT INTO sessions (name) VALUES ('x')")
    assert "readonly" in info.value.detail


# --- everything else passes unchanged --------------------------------------------------------


def test_db_errors_integrity_error_passes(conn: sqlite3.Connection) -> None:
    _insert(conn)
    with pytest.raises(sqlite3.IntegrityError), connection.db_errors():
        _insert(conn)


def test_db_errors_sql_error_passes(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.OperationalError, match="no such table"), connection.db_errors():
        conn.execute("SELECT * FROM missing_table")


def test_db_errors_error_of_the_sqlite3_module_passes(db_path: Path) -> None:
    conn = open_db(db_path)
    conn.close()
    with pytest.raises(sqlite3.ProgrammingError), connection.db_errors():  # has no result code
        conn.execute("SELECT 1")


@pytest.mark.parametrize(
    "error",
    [
        errors.InvalidTransition("reset", recording_id=1, status="pending"),
        errors.DbLocked("locked", path="x.db"),
        ValueError("bad data"),
        OSError("disk gone"),
    ],
    ids=["ard_error", "db_locked", "value_error", "os_error"],
)
def test_db_errors_other_exceptions_pass_unchanged(error: Exception) -> None:
    with pytest.raises(type(error)) as info, connection.db_errors():
        raise error
    assert info.value is error
