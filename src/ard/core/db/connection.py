"""Connections, sqlite-vec loading, opening checks and transactions; LLD §4.1."""

from __future__ import annotations

import contextlib
import errno
import platform as _host
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePath
from urllib.parse import quote

import sqlite_vec

from ard.core.db import backups, migrations, schema
from ard.core.errors import (
    ArdError,
    CorruptDatabase,
    DbBusy,
    DbDiskFull,
    DbReadOnly,
    NotAnArdDatabase,
    SchemaTooNew,
)

__all__ = ["db_errors", "open_db", "transaction"]

_DB_ERRORS: dict[int, type[ArdError]] = {
    sqlite3.SQLITE_FULL: DbDiskFull,
    sqlite3.SQLITE_BUSY: DbBusy,
    sqlite3.SQLITE_LOCKED: DbBusy,
    sqlite3.SQLITE_READONLY: DbReadOnly,
    sqlite3.SQLITE_CORRUPT: CorruptDatabase,
    sqlite3.SQLITE_NOTADB: CorruptDatabase,
}
# sqlite-vec reports a failed allocation of its vector storage (blocks of ~4 MB) with the
# generic code; in practice the disk is full.
_VEC_STORAGE_ERROR = "could not insert a new vector chunk"


@contextmanager
def db_errors() -> Iterator[None]:
    """``sqlite3`` errors of a full, busy, read-only or damaged database as ``ArdError``s.

    Every other exception passes unchanged (LLD §6.4).
    """
    try:
        yield
    except sqlite3.Error as exc:
        mapped = _DB_ERRORS.get(getattr(exc, "sqlite_errorcode", 0) & 0xFF)
        if mapped is None and _VEC_STORAGE_ERROR in str(exc).casefold():
            mapped = DbDiskFull
        if mapped is None:
            raise
        raise mapped(str(exc)) from exc


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` … ``COMMIT``; ``ROLLBACK`` on any exception, which is re-raised."""
    if conn.in_transaction:
        raise RuntimeError("transaction() inside another transaction")
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _configure(conn: sqlite3.Connection) -> None:
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA trusted_schema = OFF")


def _initialize(conn: sqlite3.Connection) -> None:
    """DDL and meta in one transaction: an interruption leaves an empty file."""
    now = schema.utc_now()
    with transaction(conn):
        for statement in schema.statements(schema.DDL):
            conn.execute(statement)
        conn.executemany(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            [
                ("db_id", uuid.uuid4().hex),
                ("host_name", _host.node()),
                ("schema_version", str(schema.CURRENT_SCHEMA_VERSION)),
                ("created_at", now),
                ("updated_at", now),
                ("app_version", schema.app_version()),
            ],
        )


def _read_only_uri(path: PurePath) -> str:
    """``file:`` URI with ``mode=ro`` for an absolute path, also a Windows UNC path.

    ``as_uri()`` puts a UNC server into the URI authority, which SQLite rejects.
    """
    posix = path.as_posix()
    if not posix.startswith("/"):
        posix = "/" + posix  # drive letter: file:///C:/...
    return "file://" + quote(posix, safe="/:") + "?mode=ro"


def _check(conn: sqlite3.Connection, path: Path, *, create: bool) -> int | None:
    """The stored schema_version, or None for a file without tables when ``create``."""
    try:
        if conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone() is None:
            if create:
                return None
            raise NotAnArdDatabase(f"empty database: {path}")
        version = schema.schema_version(conn)
    except sqlite3.DatabaseError as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if code == sqlite3.SQLITE_NOTADB:
            raise NotAnArdDatabase(f"not an SQLite database: {path}") from exc
        if code == sqlite3.SQLITE_CORRUPT:
            raise CorruptDatabase(f"corrupt database: {path}") from exc
        raise
    supported = schema.CURRENT_SCHEMA_VERSION
    if version > supported:
        raise SchemaTooNew(
            f"schema {version} is newer than supported {supported}: {path}",
            found=version,
            supported=supported,
        )
    return version


def _connect(path: Path, *, read_only: bool) -> sqlite3.Connection:
    if read_only:
        conn = sqlite3.connect(_read_only_uri(path.absolute()), uri=True, isolation_level=None)
    else:
        conn = sqlite3.connect(path, isolation_level=None)
    try:
        _configure(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def open_db(path: Path, *, create: bool = False, read_only: bool = False) -> sqlite3.Connection:
    """Open (or create) an ARD database and check its meta (LLD §4.1).

    Raises NotAnArdDatabase, CorruptDatabase, SchemaTooNew or FileNotFoundError; a file
    that fails a check is not modified.
    """
    if create and read_only:
        raise ValueError("create and read_only cannot be combined")
    if not create and not path.exists():
        raise FileNotFoundError(errno.ENOENT, "database not found", str(path))
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    if not read_only and path.exists() and path.stat().st_size > 0:
        # Check on a read-only connection first: closing the last writable connection
        # would checkpoint a hot -wal into a file that fails the checks.
        with contextlib.closing(_connect(path, read_only=True)) as probe:
            _check(probe, path, create=create)
    conn = _connect(path, read_only=read_only)
    try:
        version = _check(conn, path, create=create)
        if version is None:
            _initialize(conn)
            version = schema.CURRENT_SCHEMA_VERSION
        if not read_only:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            if version < schema.CURRENT_SCHEMA_VERSION:
                backups.create_backup(conn, path)
                migrations.migrate(conn)
    except BaseException:
        conn.close()
        raise
    return conn
