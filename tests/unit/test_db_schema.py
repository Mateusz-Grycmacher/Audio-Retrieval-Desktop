"""Schema module: DDL, read_meta, schema_version, MIGRATIONS registry (LLD §4.3).

Plain connections to real files in tmp_path; no `open_db`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
import sqlite_vec

from ard.core.db.migrations import MIGRATIONS
from ard.core.db.schema import CURRENT_SCHEMA_VERSION, DDL, read_meta, schema_version
from ard.core.errors import NotAnArdDatabase

EXPECTED_TABLES = {
    "meta",
    "sessions",
    "recordings",
    "segments",
    "chunks",
    "chunks_fts",
    "chunks_vec",
}
EXPECTED_INDEXES = {"ix_recordings_session", "ix_segments_rec", "ix_chunks_rec"}


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(tmp_path / "plain.db", isolation_level=None)
    try:
        yield connection
    finally:
        connection.close()


def _with_meta(conn: sqlite3.Connection, meta: dict[str, str]) -> sqlite3.Connection:
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", list(meta.items()))
    return conn


# --- constants and registry -----------------------------------------------------------


def test_current_schema_version_is_positive_int() -> None:
    assert type(CURRENT_SCHEMA_VERSION) is int
    assert CURRENT_SCHEMA_VERSION >= 1


def test_migrations_are_contiguous_from_2_to_current() -> None:
    assert [m.version for m in MIGRATIONS] == list(range(2, CURRENT_SCHEMA_VERSION + 1))


def test_migrations_have_unique_nonempty_names() -> None:
    names = [m.name for m in MIGRATIONS]
    assert all(names)
    assert len(set(names)) == len(names)


# --- DDL ----------------------------------------------------------------------------------


def test_ddl_creates_all_tables_and_indexes_on_plain_connection(
    conn: sqlite3.Connection,
) -> None:
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(DDL)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert tables >= EXPECTED_TABLES
    assert indexes >= EXPECTED_INDEXES


def test_ddl_writes_no_meta_rows(conn: sqlite3.Connection) -> None:
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.executescript(DDL)
    assert conn.execute("SELECT count(*) FROM meta").fetchone()[0] == 0


# --- read_meta ----------------------------------------------------------------------------


def test_read_meta_returns_all_keys_as_dict(conn: sqlite3.Connection) -> None:
    meta = {"schema_version": "1", "db_id": "ab" * 16, "host_name": "stacja-żółw"}
    _with_meta(conn, meta)
    assert read_meta(conn) == meta


def test_read_meta_empty_table_returns_empty_dict(conn: sqlite3.Connection) -> None:
    _with_meta(conn, {})
    assert read_meta(conn) == {}


# --- schema_version -----------------------------------------------------------------------


@pytest.mark.parametrize(("value", "expected"), [("1", 1), ("2", 2), ("17", 17)])
def test_schema_version_parses_positive_integer(
    conn: sqlite3.Connection, value: str, expected: int
) -> None:
    _with_meta(conn, {"schema_version": value})
    assert schema_version(conn) == expected


@pytest.mark.parametrize(
    "value", ["abc", "0", "-1", "1.5", "", " 2", "2 ", "+2", "02", "\uff12", "1_0"]
)
def test_schema_version_invalid_value_raises_not_an_ard_database(
    conn: sqlite3.Connection, value: str
) -> None:
    _with_meta(conn, {"schema_version": value})
    with pytest.raises(NotAnArdDatabase):
        schema_version(conn)


def test_schema_version_missing_key_raises_not_an_ard_database(
    conn: sqlite3.Connection,
) -> None:
    _with_meta(conn, {"db_id": "x"})
    with pytest.raises(NotAnArdDatabase):
        schema_version(conn)


def test_schema_version_missing_meta_table_raises_not_an_ard_database(
    conn: sqlite3.Connection,
) -> None:
    conn.execute("CREATE TABLE notes (body TEXT)")
    with pytest.raises(NotAnArdDatabase):
        schema_version(conn)


def test_statements_splits_complete_statements_and_keeps_trailing_fragment() -> None:
    from ard.core.db.schema import statements

    script = "CREATE TABLE a (x TEXT); -- note\nCREATE TABLE b (\n  y TEXT\n);\nSELECT 1"
    assert list(statements(script)) == [
        "CREATE TABLE a (x TEXT); -- note",
        "CREATE TABLE b (\n  y TEXT\n);",
        "SELECT 1",
    ]


def test_app_version_without_package_metadata_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    from ard.core.db import schema

    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert schema.app_version() == "0.0.0+unknown"
