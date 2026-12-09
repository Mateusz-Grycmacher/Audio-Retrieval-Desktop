"""Forward migrations: `migrate` and the migration path of `open_db` (LLD §4.1, §4.3, §4.6).

These tests cover the migration runner, so they register fake steps instead of the real
ones (v0002 itself is tested in ``test_db_migration_v0002.py``). They patch the module
attributes ``ard.core.db.schema.CURRENT_SCHEMA_VERSION`` and
``ard.core.db.migrations.MIGRATIONS``; `open_db` and `migrate` must read both at call
time (not copy them with ``from … import``). A v1 database is built from the DDL of the
stored schema-1 fixture (``dbdata.build_schema_db``), independent of the current schema;
tests that need it "up to date" install no steps (``_install(monkeypatch)``: version 1).
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from ard.core.db import migrations, schema
from ard.core.db.connection import open_db
from ard.core.db.migrations import Migration, migrate
from ard.core.db.schema import read_meta, schema_version
from dbdata import build_schema_db

BACKUP_NAME = re.compile(r"^index\.db\.bak-\d{8}-\d{6}(-\d+)?$")
OLD_UPDATED_AT = "2000-01-01T00:00:00Z"
OLD_APP_VERSION = "0.0.1-old"
STATUSES = ("pending", "transcribed", "done", "error")


# --- helpers ------------------------------------------------------------------------


@contextlib.contextmanager
def _opened(path: Path, **kwargs: bool) -> Iterator[sqlite3.Connection]:
    conn = open_db(path, **kwargs)
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def _plain(path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    try:
        yield conn
    finally:
        conn.close()


def _rows(conn: sqlite3.Connection) -> list[tuple[object, ...]]:
    sessions = conn.execute("SELECT id, name FROM sessions ORDER BY id").fetchall()
    recordings = conn.execute(
        "SELECT id, session_id, rel_path, status FROM recordings ORDER BY id"
    ).fetchall()
    segments = conn.execute("SELECT recording_id, idx, text FROM segments ORDER BY id").fetchall()
    return [*sessions, *recordings, *segments]


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def _backups(path: Path) -> list[Path]:
    return sorted(p for p in path.parent.iterdir() if BACKUP_NAME.match(p.name))


def _make_v1(tmp_path: Path) -> Path:
    """A schema-1 database with synthetic rows, a recording per status, and old meta stamps."""
    path = build_schema_db(tmp_path / "index.db", 1, data=False)
    with contextlib.closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO sessions (id, name) VALUES (1, 'Sesja_źdźbło')")
        for i, status in enumerate(STATUSES, start=1):
            conn.execute(
                "INSERT INTO recordings (id, session_id, rel_path, file_size, file_mtime,"
                " fingerprint, status) VALUES (?, 1, ?, 100, 1.5, ?, ?)",
                (i, f"Sesja_źdźbło/nagranie_{i}_ąę.avi", f"fp{i}", status),
            )
        conn.execute(
            "INSERT INTO segments (recording_id, idx, start_s, end_s, text)"
            " VALUES (2, 0, 0.0, 4.5, 'Zażółć gęślą jaźń.')"
        )
        conn.execute("UPDATE meta SET value = ? WHERE key = 'updated_at'", (OLD_UPDATED_AT,))
        conn.execute("UPDATE meta SET value = ? WHERE key = 'app_version'", (OLD_APP_VERSION,))
        conn.execute("COMMIT")
    return path


def _install(monkeypatch: pytest.MonkeyPatch, *steps: Migration) -> None:
    monkeypatch.setattr(migrations, "MIGRATIONS", tuple(steps))
    monkeypatch.setattr(schema, "CURRENT_SCHEMA_VERSION", steps[-1].version if steps else 1)


def _add_note_column(conn: sqlite3.Connection) -> None:
    conn.execute("ALTER TABLE recordings ADD COLUMN note TEXT")


def _add_extra_table(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE extra (x TEXT)")


def _recording(
    log: list[int], version: int, body: Callable[[sqlite3.Connection], None]
) -> Callable[[sqlite3.Connection], None]:
    def upgrade(conn: sqlite3.Connection) -> None:
        log.append(version)
        body(conn)

    return upgrade


def _failing_after_ddl(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE TABLE half_done (x TEXT)")
    conn.execute("UPDATE recordings SET status = 'pending'")
    raise RuntimeError("migration v3 failed")


V2 = Migration(2, "add_note", _add_note_column)
V3 = Migration(3, "add_extra", _add_extra_table)


# --- open_db with an older schema -----------------------------------------------------


def test_open_db_older_schema_applies_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch, V2)
    with _opened(v1_db) as conn:
        assert "note" in _columns(conn, "recordings")
        assert schema_version(conn) == 2


def test_open_db_migration_preserves_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v1_db = _make_v1(tmp_path)
    with _plain(v1_db) as conn:
        before = _rows(conn)
    _install(monkeypatch, V2)
    with _opened(v1_db) as conn:
        assert _rows(conn) == before


def test_open_db_migration_updates_meta(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    v1_db = _make_v1(tmp_path)
    with _plain(v1_db) as conn:
        before = dict(conn.execute("SELECT key, value FROM meta").fetchall())
    _install(monkeypatch, V2)
    with _opened(v1_db) as conn:
        meta = read_meta(conn)
    assert meta["schema_version"] == "2"
    assert meta["updated_at"] != OLD_UPDATED_AT
    assert meta["updated_at"].endswith("Z")
    assert meta["app_version"] != OLD_APP_VERSION
    for key in ("db_id", "host_name", "created_at"):
        assert meta[key] == before[key]


def test_open_db_migration_creates_one_backup_of_old_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    with _plain(v1_db) as conn:
        before = _rows(conn)
    _install(monkeypatch, V2)
    with _opened(v1_db):
        pass
    backups = _backups(v1_db)
    assert len(backups) == 1
    with _opened(backups[0], read_only=True) as conn:
        assert schema_version(conn) == 1
        assert "note" not in _columns(conn, "recordings")
        assert _rows(conn) == before


def test_open_db_migration_leaves_no_temporary_backup_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch, V2)
    with _opened(v1_db):
        pass
    assert not [p for p in v1_db.parent.iterdir() if p.name.endswith(".tmp")]


def test_open_db_migration_chain_applies_steps_in_order_with_one_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    log: list[int] = []
    _install(
        monkeypatch,
        Migration(2, "add_note", _recording(log, 2, _add_note_column)),
        Migration(3, "add_extra", _recording(log, 3, _add_extra_table)),
    )
    with _opened(v1_db) as conn:
        assert schema_version(conn) == 3
        assert "note" in _columns(conn, "recordings")
        assert "extra" in _tables(conn)
    assert log == [2, 3]
    assert len(_backups(v1_db)) == 1


def test_open_db_runs_only_migrations_above_stored_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch, V2)
    with _opened(v1_db):
        pass
    log: list[int] = []
    _install(
        monkeypatch,
        Migration(2, "add_note", _recording(log, 2, _add_note_column)),
        Migration(3, "add_extra", _recording(log, 3, _add_extra_table)),
    )
    with _opened(v1_db) as conn:
        assert schema_version(conn) == 3
    assert log == [3]


def test_open_db_failing_migration_propagates_and_keeps_last_completed_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    with _plain(v1_db) as conn:
        before = _rows(conn)
    _install(monkeypatch, V2, Migration(3, "broken", _failing_after_ddl))
    with pytest.raises(RuntimeError, match="migration v3 failed"):
        open_db(v1_db)
    with _plain(v1_db) as conn:
        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        assert meta["schema_version"] == "2"
        assert "note" in _columns(conn, "recordings")
        assert "half_done" not in _tables(conn)
        assert _rows(conn) == before


def test_open_db_failing_migration_still_leaves_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch, Migration(2, "broken", _failing_after_ddl))
    with pytest.raises(RuntimeError, match="migration v3 failed"):
        open_db(v1_db)
    backups = _backups(v1_db)
    assert len(backups) == 1
    with _plain(backups[0]) as conn:
        assert conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == (
            "1",
        )


def test_open_db_up_to_date_database_makes_no_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)
    with _opened(v1_db) as conn:
        assert schema_version(conn) == 1
    assert _backups(v1_db) == []


def test_open_db_up_to_date_database_keeps_updated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)
    with _opened(v1_db) as conn:
        assert read_meta(conn)["updated_at"] == OLD_UPDATED_AT


def test_open_db_read_only_older_schema_neither_migrates_nor_backs_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    original = v1_db.read_bytes()
    log: list[int] = []
    _install(monkeypatch, Migration(2, "add_note", _recording(log, 2, _add_note_column)))
    with _opened(v1_db, read_only=True) as conn:
        assert schema_version(conn) == 1
        assert "note" not in _columns(conn, "recordings")
    assert log == []
    assert _backups(v1_db) == []
    assert v1_db.read_bytes() == original


# --- migrate() directly ---------------------------------------------------------------


def test_migrate_up_to_date_returns_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)
    with _opened(v1_db) as conn:
        assert migrate(conn) == []
        assert schema_version(conn) == 1


def test_migrate_returns_applied_versions_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)  # opened at version 1, without running the real migrations
    with _opened(v1_db) as conn:
        _install(monkeypatch, V2, V3)
        assert migrate(conn) == [2, 3]
        assert schema_version(conn) == 3
        assert "note" in _columns(conn, "recordings")
        assert "extra" in _tables(conn)


def test_migrate_sets_schema_version_after_each_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    seen: list[str] = []

    def check_v3(conn: sqlite3.Connection) -> None:
        seen.append(
            conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[0]
        )

    _install(monkeypatch)  # opened at version 1, without running the real migrations
    with _opened(v1_db) as conn:
        _install(monkeypatch, V2, Migration(3, "check", check_v3))
        migrate(conn)
    assert seen == ["2"]


def test_migrate_runs_each_step_inside_a_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    states: list[bool] = []

    def probe(conn: sqlite3.Connection) -> None:
        states.append(conn.in_transaction)

    _install(monkeypatch)  # opened at version 1, without running the real migrations
    with _opened(v1_db) as conn:
        _install(monkeypatch, Migration(2, "probe", probe))
        migrate(conn)
        assert not conn.in_transaction
    assert states == [True]


def test_migrate_failing_step_rolls_back_only_that_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)  # opened at version 1, without running the real migrations
    with _opened(v1_db) as conn:
        _install(monkeypatch, V2, Migration(3, "broken", _failing_after_ddl))
        with pytest.raises(RuntimeError, match="migration v3 failed"):
            migrate(conn)
        assert not conn.in_transaction
        assert schema_version(conn) == 2
        assert "half_done" not in _tables(conn)
        statuses = [r[0] for r in conn.execute("SELECT status FROM recordings ORDER BY id")]
    assert statuses == list(STATUSES)


def test_migrate_does_not_create_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The backup is made by open_db before the first step (LLD §4.3), not by migrate.
    v1_db = _make_v1(tmp_path)
    _install(monkeypatch)  # opened at version 1, without running the real migrations
    with _opened(v1_db) as conn:
        _install(monkeypatch, V2)
        migrate(conn)
    assert _backups(v1_db) == []


@contextlib.contextmanager
def _rw(path: Path) -> Iterator[sqlite3.Connection]:
    """A plain writable autocommit connection (no open_db checks or migration)."""
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        yield conn
    finally:
        conn.close()


# --- S9 review: atomic steps, table rebuilds, concurrent runners ---------------------------


def test_migrate_step_that_commits_on_its_own_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _make_v1(tmp_path)

    def commits(conn: sqlite3.Connection) -> None:
        conn.executescript("CREATE TABLE extra (x TEXT);")  # COMMITs the step's transaction

    _install(monkeypatch, Migration(2, "commits", commits))
    with _rw(path) as conn, pytest.raises(RuntimeError, match="transaction"):
        migrate(conn)
    with _rw(path) as conn:
        assert schema_version(conn) == 1


def _rebuild_recordings(conn: sqlite3.Connection) -> None:
    """SQLite's standard table rebuild: new table, copy, DROP old, rename, re-index."""
    (ddl,) = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'recordings'").fetchone()
    conn.execute(ddl.replace("CREATE TABLE recordings", "CREATE TABLE recordings_new", 1))
    conn.execute("INSERT INTO recordings_new SELECT * FROM recordings")
    conn.execute("DROP TABLE recordings")
    conn.execute("ALTER TABLE recordings_new RENAME TO recordings")
    conn.execute("CREATE INDEX ix_recordings_session ON recordings(session_id)")


def test_migrate_foreign_keys_off_step_keeps_children_of_rebuilt_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _make_v1(tmp_path)
    _install(monkeypatch, Migration(2, "rebuild", _rebuild_recordings, foreign_keys_off=True))
    with _opened(path) as conn:
        assert conn.execute("SELECT count(*) FROM segments").fetchone() == (1,)
        assert conn.execute("SELECT count(*) FROM recordings").fetchone() == (4,)
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_migrate_foreign_keys_off_step_with_violation_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _make_v1(tmp_path)

    def orphan(conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM recordings WHERE id = 2")  # leaves its segment dangling

    _install(monkeypatch, Migration(2, "orphan", orphan, foreign_keys_off=True))
    with _rw(path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            migrate(conn)
        assert schema_version(conn) == 1
        assert conn.execute("SELECT count(*) FROM recordings").fetchone() == (4,)
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_migrate_skips_step_applied_meanwhile_by_another_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _make_v1(tmp_path)
    calls: list[int] = []

    def bump_elsewhere(conn: sqlite3.Connection) -> None:
        calls.append(2)
        conn.execute("ALTER TABLE recordings ADD COLUMN note TEXT")

    _install(monkeypatch, Migration(2, "note", bump_elsewhere))
    with _rw(path) as first, _rw(path) as second:
        assert migrate(second) == [2]
        # `first` read the version before `second` migrated: simulate that stale read.
        real = schema.schema_version
        reads = iter([1])
        monkeypatch.setattr(schema, "schema_version", lambda c: next(reads, None) or real(c))
        assert migrate(first) == []
    assert calls == [2]
