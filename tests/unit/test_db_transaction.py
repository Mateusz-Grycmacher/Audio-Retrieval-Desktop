"""`transaction()`: BEGIN IMMEDIATE, commit, rollback, no nesting (LLD §4.1, HLD §2.2).

Plain autocommit connections (``isolation_level=None``, as `open_db` returns them) to a
real file in tmp_path, so these tests depend only on `transaction` itself.
"""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db.connection import transaction


@contextlib.contextmanager
def _connect(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "index.db"
    with _connect(path) as conn:
        conn.execute("CREATE TABLE t (x TEXT NOT NULL)")
    return path


def _rows(path: Path) -> list[str]:
    with _connect(path) as conn:
        return [r[0] for r in conn.execute("SELECT x FROM t ORDER BY rowid")]


def _assert_nested_refused(conn: sqlite3.Connection) -> None:
    with pytest.raises(RuntimeError) as info, transaction(conn):
        conn.execute("INSERT INTO t VALUES ('nested')")  # pragma: no cover
    # NotImplementedError is a RuntimeError subclass; it must not count as a refusal.
    assert not isinstance(info.value, NotImplementedError)


def test_transaction_commits_on_normal_exit(db_path: Path) -> None:
    with _connect(db_path) as conn:
        with transaction(conn):
            conn.execute("INSERT INTO t VALUES ('zażółć')")
        assert not conn.in_transaction
    assert _rows(db_path) == ["zażółć"]


def test_transaction_yields_the_same_connection(db_path: Path) -> None:
    with _connect(db_path) as conn, transaction(conn) as inner:
        assert inner is conn


def test_transaction_is_open_inside_block(db_path: Path) -> None:
    with _connect(db_path) as conn, transaction(conn):
        assert conn.in_transaction


@pytest.mark.parametrize("exc_type", [ValueError, KeyboardInterrupt], ids=["error", "interrupt"])
def test_transaction_rolls_back_and_reraises_on_exception(
    db_path: Path, exc_type: type[BaseException]
) -> None:
    with _connect(db_path) as conn:
        with pytest.raises(exc_type), transaction(conn):
            conn.execute("INSERT INTO t VALUES ('a')")
            raise exc_type("boom")
        assert not conn.in_transaction
    assert _rows(db_path) == []


def test_transaction_rollback_keeps_earlier_committed_rows(db_path: Path) -> None:
    with _connect(db_path) as conn:
        with transaction(conn):
            conn.execute("INSERT INTO t VALUES ('kept')")
        with pytest.raises(ValueError), transaction(conn):
            conn.execute("INSERT INTO t VALUES ('lost')")
            raise ValueError
    assert _rows(db_path) == ["kept"]


def test_transaction_nested_raises_runtime_error(db_path: Path) -> None:
    with _connect(db_path) as conn, transaction(conn):
        _assert_nested_refused(conn)
        assert conn.in_transaction


def test_transaction_nested_refusal_keeps_outer_transaction_committable(db_path: Path) -> None:
    with _connect(db_path) as conn, transaction(conn):
        conn.execute("INSERT INTO t VALUES ('before')")
        _assert_nested_refused(conn)
        assert conn.in_transaction
        conn.execute("INSERT INTO t VALUES ('after')")
    assert _rows(db_path) == ["before", "after"]


def test_transaction_nested_refusal_keeps_outer_transaction_rollbackable(db_path: Path) -> None:
    with _connect(db_path) as conn, pytest.raises(ValueError), transaction(conn):
        conn.execute("INSERT INTO t VALUES ('before')")
        _assert_nested_refused(conn)
        raise ValueError
    assert _rows(db_path) == []


def test_transaction_inside_manual_transaction_raises_runtime_error(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.execute("BEGIN")
        try:
            _assert_nested_refused(conn)
            assert conn.in_transaction
        finally:
            conn.execute("ROLLBACK")


def test_transaction_takes_write_lock_immediately(db_path: Path) -> None:
    # BEGIN IMMEDIATE: a second writer is refused at BEGIN, before any statement runs.
    with _connect(db_path) as first, _connect(db_path) as second:
        second.execute("PRAGMA busy_timeout = 0")
        with transaction(first):
            with pytest.raises(sqlite3.OperationalError, match="locked"), transaction(second):
                pass  # pragma: no cover
            assert not second.in_transaction
        with transaction(second):
            second.execute("INSERT INTO t VALUES ('second')")
    assert _rows(db_path) == ["second"]


class _CommitFails(sqlite3.Connection):
    def execute(self, sql: str, *args: object) -> sqlite3.Cursor:
        if sql == "COMMIT":
            raise sqlite3.OperationalError("database is locked")
        return super().execute(sql, *args)  # type: ignore[arg-type]


def test_transaction_failed_commit_rolls_back_and_propagates(db_path: Path) -> None:
    conn = sqlite3.connect(db_path, isolation_level=None, factory=_CommitFails)
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"), transaction(conn):
            conn.execute("INSERT INTO t VALUES ('lost')")
        assert not conn.in_transaction
    finally:
        conn.close()
    assert _rows(db_path) == []
