"""`open_db`: order of checks, creation, pragmas, read-only mode (LLD §4.1, §4.3, §4.7).

Real SQLite files in tmp_path. Every connection is closed before the test ends, so
tmp cleanup also works on Windows. Foreign files ("not an ARD database", newer schema,
corrupted) are built with plain ``sqlite3`` in rollback-journal mode, so a change of
the journal mode would show up in the file bytes (header bytes 18-19).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import platform
import re
import shutil
import sqlite3
import struct
import sys
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path, PureWindowsPath

import pytest
import sqlite_vec

from ard.core.db import connection, schema
from ard.core.db.connection import _read_only_uri, open_db
from ard.core.db.schema import CURRENT_SCHEMA_VERSION, read_meta, schema_version
from ard.core.errors import CorruptDatabase, NotAnArdDatabase, SchemaTooNew

EXPECTED_OBJECTS = {
    "meta",
    "sessions",
    "recordings",
    "segments",
    "chunks",
    "chunks_fts",
    "chunks_vec",
    "ix_recordings_session",
    "ix_segments_rec",
    "ix_chunks_rec",
}
BACKUP_NAME = re.compile(r"\.bak-\d{8}-\d{6}(-\d+)?$")
DIM = 1024


# --- helpers ------------------------------------------------------------------------


@contextlib.contextmanager
def _opened(path: Path, **kwargs: bool) -> Iterator[sqlite3.Connection]:
    conn = open_db(path, **kwargs)
    try:
        yield conn
    finally:
        conn.close()


def _plain(path: Path, sql: str = "", params: tuple[object, ...] = ()) -> None:
    """Runs ``sql`` on a plain rollback-journal connection (no ARD logic)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        if sql:
            conn.execute(sql, params)
        conn.commit()


def _meta_db(path: Path, meta: dict[str, str]) -> Path:
    """A plain SQLite file with only a ``meta`` table: enough to pass the meta checks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", list(meta.items()))
        conn.commit()
    return path


def _created(path: Path) -> Path:
    with _opened(path, create=True):
        pass
    return path


def _names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")
    return {r[0] for r in rows}


def _siblings(path: Path) -> list[str]:
    return sorted(p.name for p in path.parent.iterdir() if p != path)


def _parse_utc(value: str) -> datetime:
    assert value.endswith("Z"), value
    return datetime.fromisoformat(value[:-1] + "+00:00")


def _vec(seed: int) -> bytes:
    """A float32 vector in sqlite-vec's binary format."""
    values = [((i * 31 + seed * 17) % 97) / 97.0 + 0.01 for i in range(DIM)]
    return struct.pack(f"{DIM}f", *values)


# --- creation -----------------------------------------------------------------------


def test_open_db_create_missing_path_creates_parent_and_all_schema_objects(
    tmp_path: Path,
) -> None:
    path = tmp_path / "new dir" / "nested" / "index.db"
    with _opened(path, create=True) as conn:
        assert _names(conn) >= EXPECTED_OBJECTS
    assert path.is_file()


def test_open_db_create_writes_initial_meta(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        meta = read_meta(conn)
    assert re.fullmatch(r"[0-9a-f]{32}", meta["db_id"])
    assert meta["host_name"] == platform.node()
    assert meta["schema_version"] == str(CURRENT_SCHEMA_VERSION)
    created = _parse_utc(meta["created_at"])
    updated = _parse_utc(meta["updated_at"])
    assert created <= updated
    try:
        expected_version = importlib.metadata.version("ard")
    except importlib.metadata.PackageNotFoundError:
        expected_version = "0.0.0+unknown"
    assert meta["app_version"] == expected_version


def test_open_db_create_writes_no_embedding_or_chunking_meta(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        meta = read_meta(conn)
    assert not [k for k in meta if k.startswith("embedding_") or k == "chunking_version"]


def test_open_db_create_schema_version_reads_current(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        assert schema_version(conn) == CURRENT_SCHEMA_VERSION


def test_open_db_two_created_databases_have_different_db_id(tmp_path: Path) -> None:
    with _opened(tmp_path / "a.db", create=True) as a, _opened(tmp_path / "b.db", create=True) as b:
        assert read_meta(a)["db_id"] != read_meta(b)["db_id"]


def test_open_db_reopen_keeps_meta_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    with _opened(path, create=True) as conn:
        before = read_meta(conn)
    with _opened(path) as conn:
        assert read_meta(conn) == before


def test_open_db_create_on_existing_database_keeps_meta_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    with _opened(path, create=True) as conn:
        before = read_meta(conn)
    with _opened(path, create=True) as conn:
        assert read_meta(conn) == before


def test_open_db_creation_makes_no_backup(tmp_path: Path) -> None:
    path = _created(tmp_path / "index.db")
    with _opened(path):
        pass
    assert not [n for n in _siblings(path) if BACKUP_NAME.search(n)]


@pytest.mark.parametrize("kind", ["zero_bytes", "empty_sqlite"])
def test_open_db_create_initializes_existing_empty_file(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "index.db"
    if kind == "zero_bytes":
        path.write_bytes(b"")
    else:
        _plain(path)
    with _opened(path, create=True) as conn:
        assert _names(conn) >= EXPECTED_OBJECTS
        assert schema_version(conn) == CURRENT_SCHEMA_VERSION


# --- connection settings ------------------------------------------------------------


@pytest.mark.parametrize(
    ("pragma", "expected"),
    [
        ("journal_mode", "wal"),
        ("synchronous", 1),  # NORMAL
        ("foreign_keys", 1),
        ("busy_timeout", 5000),
        ("trusted_schema", 0),
    ],
)
def test_open_db_writable_connection_pragmas(tmp_path: Path, pragma: str, expected: object) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        assert conn.execute(f"PRAGMA {pragma}").fetchone()[0] == expected


@pytest.mark.parametrize(
    ("pragma", "expected"),
    [("foreign_keys", 1), ("busy_timeout", 5000), ("trusted_schema", 0)],
)
def test_open_db_read_only_connection_pragmas(
    tmp_path: Path, pragma: str, expected: object
) -> None:
    path = _created(tmp_path / "index.db")
    with _opened(path, read_only=True) as conn:
        assert conn.execute(f"PRAGMA {pragma}").fetchone()[0] == expected


def test_open_db_isolation_level_is_none(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        assert conn.isolation_level is None


def test_open_db_loads_sqlite_vec(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        assert conn.execute("SELECT vec_version()").fetchone()[0]


def test_open_db_disables_extension_loading_after_sqlite_vec(tmp_path: Path) -> None:
    with (
        _opened(tmp_path / "index.db", create=True) as conn,
        pytest.raises(sqlite3.OperationalError),
    ):
        conn.execute("SELECT load_extension('ard_no_such_extension')")


def test_open_db_enforces_foreign_keys(tmp_path: Path) -> None:
    with (
        _opened(tmp_path / "index.db", create=True) as conn,
        pytest.raises(sqlite3.IntegrityError),
    ):
        conn.execute(
            "INSERT INTO recordings (session_id, rel_path, file_size, file_mtime,"
            " fingerprint, status) VALUES (?, ?, ?, ?, ?, ?)",
            (999, "Sesja/a.avi", 1, 1.0, "f", "pending"),
        )


def test_open_db_status_check_rejects_unknown_status(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        conn.execute("INSERT INTO sessions (id, name) VALUES (1, 'Sesja_ż')")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO recordings (session_id, rel_path, file_size, file_mtime,"
                " fingerprint, status) VALUES (?, ?, ?, ?, ?, ?)",
                (1, "Sesja_ż/a.avi", 1, 1.0, "f", "foo"),
            )


@pytest.mark.parametrize("status", ["pending", "transcribed", "done", "error"])
def test_open_db_status_check_accepts_known_status(tmp_path: Path, status: str) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        conn.execute("INSERT INTO sessions (id, name) VALUES (1, 'Sesja_ż')")
        conn.execute(
            "INSERT INTO recordings (session_id, rel_path, file_size, file_mtime,"
            " fingerprint, status) VALUES (?, ?, ?, ?, ?, ?)",
            (1, "Sesja_ż/a.avi", 1, 1.0, "f", status),
        )
        assert conn.execute("SELECT status FROM recordings").fetchone()[0] == status


def _insert_chunk(conn: sqlite3.Connection, session_id: int, chunk_id: int, stem: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO sessions (id, name) VALUES (?, ?)",
        (session_id, f"Sesja_{session_id}_ąę"),
    )
    conn.execute(
        "INSERT INTO recordings (id, session_id, rel_path, file_size, file_mtime,"
        " fingerprint, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (chunk_id, session_id, f"Sesja_{session_id}/r{chunk_id}.avi", 1, 1.0, "f", "done"),
    )
    conn.execute(
        "INSERT INTO chunks (id, recording_id, idx, start_s, end_s, seg_from, seg_to,"
        " text, text_stem) VALUES (?, ?, 0, 0.0, 45.0, 0, 3, ?, ?)",
        (chunk_id, chunk_id, stem, stem),
    )
    conn.execute("INSERT INTO chunks_fts (rowid, text_stem) VALUES (?, ?)", (chunk_id, stem))
    conn.execute(
        "INSERT INTO chunks_vec (chunk_id, session_id, embedding) VALUES (?, ?, ?)",
        (chunk_id, session_id, _vec(chunk_id)),
    )


def test_open_db_fresh_database_supports_fts5_match(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        _insert_chunk(conn, 1, 1, "zażółć gęślą jaźń")
        _insert_chunk(conn, 1, 2, "całkiem inny tekst")
        rows = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", ('"gęślą"',)
        ).fetchall()
    assert rows == [(1,)]


def test_open_db_fresh_database_supports_filtered_vec_knn(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        _insert_chunk(conn, 1, 1, "alfa")
        _insert_chunk(conn, 2, 2, "beta")
        _insert_chunk(conn, 1, 3, "gamma")
        rows = conn.execute(
            "SELECT chunk_id FROM chunks_vec WHERE embedding MATCH ? AND k = ?"
            " AND session_id IN (?) ORDER BY distance",
            (_vec(2), 10, 1),
        ).fetchall()
    assert {r[0] for r in rows} == {1, 3}


def test_open_db_vec_table_has_1024_dimensions(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        conn.execute("INSERT INTO sessions (id, name) VALUES (1, 'S')")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO chunks_vec (chunk_id, session_id, embedding) VALUES (?, ?, ?)",
                (1, 1, struct.pack("8f", *([0.5] * 8))),
            )


# --- argument and missing-file errors -----------------------------------------------


def test_open_db_missing_file_without_create_raises_and_creates_nothing(tmp_path: Path) -> None:
    path = tmp_path / "index.db"
    with pytest.raises(FileNotFoundError):
        open_db(path)
    assert not path.exists()


def test_open_db_missing_file_read_only_raises_and_creates_nothing(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "index.db"
    with pytest.raises(FileNotFoundError):
        open_db(path, read_only=True)
    assert not path.exists()
    assert not path.parent.exists()


def test_open_db_create_and_read_only_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "index.db"
    with pytest.raises(ValueError):
        open_db(path, create=True, read_only=True)
    assert not path.parent.exists()


# --- not an ARD database --------------------------------------------------------------


def _foreign_random_bytes(path: Path) -> None:
    path.write_bytes(bytes((i * 7 + 3) % 256 for i in range(8192)))


def _foreign_other_table(path: Path) -> None:
    _plain(path, "CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")


def _foreign_meta_without_version(path: Path) -> None:
    _meta_db(path, {"db_id": "0" * 32})


def _foreign_empty_sqlite(path: Path) -> None:
    _plain(path)


def _foreign_zero_bytes(path: Path) -> None:
    path.write_bytes(b"")


def _foreign_version(value: str) -> Callable[[Path], None]:
    def build(path: Path) -> None:
        _meta_db(path, {"schema_version": value})

    return build


FOREIGN_FILES: dict[str, Callable[[Path], None]] = {
    "random_bytes": _foreign_random_bytes,
    "other_table_no_meta": _foreign_other_table,
    "meta_without_schema_version": _foreign_meta_without_version,
    "empty_sqlite": _foreign_empty_sqlite,
    "zero_bytes": _foreign_zero_bytes,
    "version_abc": _foreign_version("abc"),
    "version_zero": _foreign_version("0"),
    "version_negative": _foreign_version("-1"),
    "version_float": _foreign_version("1.5"),
    "version_empty": _foreign_version(""),
}


@pytest.mark.parametrize("kind", sorted(FOREIGN_FILES))
@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read_only"])
def test_open_db_foreign_file_raises_not_an_ard_database_and_leaves_file_untouched(
    tmp_path: Path, kind: str, read_only: bool
) -> None:
    path = tmp_path / "foreign.db"
    FOREIGN_FILES[kind](path)
    original = path.read_bytes()
    with pytest.raises(NotAnArdDatabase):
        open_db(path, read_only=read_only)
    assert path.read_bytes() == original
    assert not (tmp_path / "foreign.db-wal").exists()
    assert not [n for n in _siblings(path) if BACKUP_NAME.search(n)]


@pytest.mark.parametrize(
    "kind", ["random_bytes", "other_table_no_meta", "meta_without_schema_version", "version_abc"]
)
def test_open_db_create_does_not_overwrite_foreign_file(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "foreign.db"
    FOREIGN_FILES[kind](path)
    original = path.read_bytes()
    with pytest.raises(NotAnArdDatabase):
        open_db(path, create=True)
    assert path.read_bytes() == original


@pytest.mark.windows_only
def test_open_db_failure_closes_connection_so_file_can_be_deleted(tmp_path: Path) -> None:
    path = tmp_path / "foreign.db"
    _foreign_other_table(path)
    with pytest.raises(NotAnArdDatabase):
        open_db(path)
    path.unlink()  # a leaked connection would hold a Windows file lock
    assert not path.exists()


# --- corrupted ------------------------------------------------------------------------


def _corrupt_page(path: Path, page: int) -> None:
    """Overwrites one page with a fixed pattern; page 1 keeps its 100-byte file header."""
    data = bytearray(path.read_bytes())
    page_size = struct.unpack(">H", data[16:18])[0]
    start = (page - 1) * page_size + (100 if page == 1 else 0)
    end = page * page_size
    assert end <= len(data)
    data[start:end] = bytes((i * 37 + 11) % 256 for i in range(end - start))
    path.write_bytes(bytes(data))


def _meta_db_with_bulk(path: Path) -> Path:
    meta = {f"filler_{i:03d}": "x" * 50 for i in range(300)}
    meta["schema_version"] = str(CURRENT_SCHEMA_VERSION)
    return _meta_db(path, meta)


@pytest.mark.parametrize("page", [1, 2], ids=["sqlite_master_page", "meta_page"])
@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read_only"])
def test_open_db_corrupted_file_raises_corrupt_database(
    tmp_path: Path, page: int, read_only: bool
) -> None:
    path = _meta_db_with_bulk(tmp_path / "index.db")
    _corrupt_page(path, page)
    original = path.read_bytes()
    with pytest.raises(CorruptDatabase):
        open_db(path, read_only=read_only)
    assert path.read_bytes() == original


# --- newer schema ---------------------------------------------------------------------


@pytest.mark.parametrize("read_only", [False, True], ids=["writable", "read_only"])
def test_open_db_newer_schema_raises_schema_too_new_with_params(
    tmp_path: Path, read_only: bool
) -> None:
    newer = CURRENT_SCHEMA_VERSION + 1
    path = _meta_db(tmp_path / "index.db", {"schema_version": str(newer)})
    with pytest.raises(SchemaTooNew) as info:
        open_db(path, read_only=read_only)
    assert info.value.params == {"found": newer, "supported": CURRENT_SCHEMA_VERSION}


def test_open_db_newer_schema_leaves_file_and_journal_mode_untouched(tmp_path: Path) -> None:
    path = _meta_db(tmp_path / "index.db", {"schema_version": str(CURRENT_SCHEMA_VERSION + 1)})
    original = path.read_bytes()
    assert original[18:20] == b"\x01\x01"  # rollback journal
    with pytest.raises(SchemaTooNew):
        open_db(path)
    assert path.read_bytes() == original
    assert not (tmp_path / "index.db-wal").exists()
    assert not [n for n in _siblings(path) if BACKUP_NAME.search(n)]


def test_open_db_newer_schema_uses_current_version_at_call_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _meta_db(tmp_path / "index.db", {"schema_version": "3"})
    monkeypatch.setattr(schema, "CURRENT_SCHEMA_VERSION", 2)
    with pytest.raises(SchemaTooNew) as info:
        open_db(path)
    assert info.value.params == {"found": 3, "supported": 2}


# --- read-only ------------------------------------------------------------------------


def test_open_db_read_only_reads_existing_database(tmp_path: Path) -> None:
    path = _created(tmp_path / "index.db")
    with _opened(path, read_only=True) as conn:
        assert schema_version(conn) == CURRENT_SCHEMA_VERSION
        assert _names(conn) >= EXPECTED_OBJECTS


def test_open_db_read_only_rejects_writes(tmp_path: Path) -> None:
    path = _meta_db(tmp_path / "index.db", {"schema_version": str(CURRENT_SCHEMA_VERSION)})
    with (
        _opened(path, read_only=True) as conn,
        pytest.raises(sqlite3.OperationalError, match="readonly"),
    ):
        conn.execute("INSERT INTO meta (key, value) VALUES ('x', 'y')")


def test_open_db_read_only_leaves_file_bytes_unchanged(tmp_path: Path) -> None:
    path = _meta_db(tmp_path / "index.db", {"schema_version": str(CURRENT_SCHEMA_VERSION)})
    original = path.read_bytes()
    with _opened(path, read_only=True) as conn:
        assert read_meta(conn) == {"schema_version": str(CURRENT_SCHEMA_VERSION)}
    assert path.read_bytes() == original


SPECIAL_DIRS = [
    pytest.param("with space", id="space"),
    pytest.param("hash#1", id="hash"),
    pytest.param("percent%20x", id="percent"),
    pytest.param("zażółć gęślą jaźń", id="polish"),
    pytest.param(
        "what?mode=rw",
        id="question_mark",
        marks=pytest.mark.skipif(sys.platform == "win32", reason="'?' is invalid on Windows"),
    ),
]


@pytest.mark.parametrize("dirname", SPECIAL_DIRS)
def test_open_db_read_only_handles_special_characters_in_path(tmp_path: Path, dirname: str) -> None:
    path = _meta_db(tmp_path / dirname / "baza #1.db", {"schema_version": "1"})
    with _opened(path, read_only=True) as conn:
        assert read_meta(conn)["schema_version"] == "1"
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO meta (key, value) VALUES ('x', 'y')")


@pytest.mark.parametrize("dirname", SPECIAL_DIRS)
def test_open_db_create_handles_special_characters_in_path(tmp_path: Path, dirname: str) -> None:
    path = tmp_path / dirname / "baza #1.db"
    with _opened(path, create=True) as conn:
        assert schema_version(conn) == CURRENT_SCHEMA_VERSION
    assert path.is_file()


def test_open_db_read_only_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _meta_db(tmp_path / "rel" / "index.db", {"schema_version": "1"})
    monkeypatch.chdir(tmp_path)
    with _opened(Path("rel") / "index.db", read_only=True) as conn:
        assert schema_version(conn) == 1


def test_open_db_read_only_older_schema_returned_without_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _meta_db(tmp_path / "index.db", {"schema_version": "1"})
    original = path.read_bytes()
    monkeypatch.setattr(schema, "CURRENT_SCHEMA_VERSION", 2)
    with _opened(path, read_only=True) as conn:
        assert schema_version(conn) == 1
    assert path.read_bytes() == original
    assert not [n for n in _siblings(path) if BACKUP_NAME.search(n)]


# --- interrupted creation (LLD §4.1 step 4) ---------------------------------------------


def test_open_db_interrupted_creation_leaves_empty_file_that_create_initializes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "index.db"
    real_ddl = schema.DDL
    monkeypatch.setattr(schema, "DDL", real_ddl + "\nCREATE TABLE broken (;\n")
    with pytest.raises(sqlite3.Error):
        open_db(path, create=True)
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert _names(conn) == set()
    monkeypatch.setattr(schema, "DDL", real_ddl)
    with _opened(path, create=True) as conn:
        assert schema_version(conn) == CURRENT_SCHEMA_VERSION
        assert {"meta", "recordings", "chunks_vec"} <= _names(conn)


# --- S9 review: hot WAL, URIs, huge meta values ---------------------------------------


def _hot_wal_copy(tmp_path: Path, sql: str) -> Path:
    """A copy of a WAL database whose last committed change is still only in its -wal."""
    src = tmp_path / "live" / "index.db"
    src.parent.mkdir()
    conn = sqlite3.connect(src, isolation_level=None)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute(sql)
        copy = tmp_path / "copy" / "index.db"
        copy.parent.mkdir()
        shutil.copyfile(src, copy)
        shutil.copyfile(src.with_name("index.db-wal"), copy.with_name("index.db-wal"))
    finally:
        conn.close()
    return copy


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("UPDATE meta SET value = '99' WHERE key = 'schema_version'", SchemaTooNew),
        ("DELETE FROM meta", NotAnArdDatabase),
    ],
    ids=["newer-schema", "not-ard"],
)
@pytest.mark.parametrize("create", [False, True])
def test_open_db_failed_check_does_not_checkpoint_hot_wal_into_file(
    tmp_path: Path, sql: str, error: type[Exception], create: bool
) -> None:
    path = _hot_wal_copy(tmp_path, sql)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    wal = path.with_name("index.db-wal").read_bytes()
    with pytest.raises(error):
        open_db(path, create=create)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert path.with_name("index.db-wal").read_bytes() == wal


@pytest.mark.parametrize(
    ("path", "uri"),
    [
        (PureWindowsPath(r"\\srv\share\dir\x.ardb"), "file:////srv/share/dir/x.ardb?mode=ro"),
        (
            PureWindowsPath(r"C:\Users\Użytkownik\a b#c.ardb"),
            "file:///C:/Users/U%C5%BCytkownik/a%20b%23c.ardb?mode=ro",
        ),
        (Path("/home/u/50%?.ardb"), "file:///home/u/50%25%3F.ardb?mode=ro"),
    ],
    ids=["unc", "drive", "posix"],
)
def test_read_only_uri_handles_unc_drive_and_special_characters(path: object, uri: str) -> None:
    assert _read_only_uri(path) == uri  # type: ignore[arg-type]


def test_open_db_huge_schema_version_value_is_not_an_ard_database(tmp_path: Path) -> None:
    path = _meta_db(tmp_path / "x.db", {"schema_version": "1" * 5_000_000})
    with pytest.raises(NotAnArdDatabase) as info:
        open_db(path)
    assert len(str(info.value)) < 200


def test_open_db_other_sqlite_errors_are_not_mapped(tmp_path: Path) -> None:
    # A lock is not a property of the file: it must not look like "not ARD" or "corrupt".
    path = _created(tmp_path / "index.db")
    holder = sqlite3.connect(path, isolation_level=None)
    plain = sqlite3.connect(path, isolation_level=None)
    try:
        holder.execute("PRAGMA journal_mode = DELETE")
        holder.execute("BEGIN EXCLUSIVE")
        plain.execute("PRAGMA busy_timeout = 0")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            connection._check(plain, path, create=False)
    finally:
        plain.close()
        holder.execute("ROLLBACK")
        holder.close()


def test_open_db_failing_extension_load_closes_connection_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _created(tmp_path / "index.db")

    def broken(conn: sqlite3.Connection) -> None:
        raise sqlite3.OperationalError("cannot load vec0")

    monkeypatch.setattr(sqlite_vec, "load", broken)
    with pytest.raises(sqlite3.OperationalError, match="vec0"):
        open_db(path)
    path.rename(path.with_name("moved.db"))  # no open handle left (matters on Windows)
