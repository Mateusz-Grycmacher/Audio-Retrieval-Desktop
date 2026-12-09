"""Schema 2 and migration v0002 `app_versions_chunking_params` (LLD §4.3, §4.4; ADR-0025, ADR-0026).

The schema-1 database comes from the stored fixture `tests/fixtures/db/schema_v1.sql`
(`dbdata.build_schema_db`): two sessions with Polish names, a recording in every status,
a `done` recording without chunks, segments, chunks, FTS rows and vectors. Migrations run
through `migrate` on a plain connection with sqlite-vec loaded, or through `open_db`.
Synthetic data only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlite_vec

from ard.core.db import migrations, repo, schema
from ard.core.db.connection import open_db
from ard.core.db.migrations import Migration, migrate
from ard.core.db.schema import read_meta, schema_version
from ard.core.db.types import ChunkIn, IndexInfo
from ard.core.errors import SchemaTooNew
from dbdata import build_schema_db, check_fts_integrity, fixture_versions, unit_vectors

BACKUP_NAME = re.compile(r"^index\.db\.bak-\d{8}-\d{6}(-\d+)?$")

V1_COLUMNS = [
    "id",
    "session_id",
    "rel_path",
    "file_size",
    "file_mtime",
    "fingerprint",
    "duration_s",
    "container",
    "video_codec",
    "audio_codec",
    "seek_warning",
    "status",
    "error_msg",
    "asr_model",
    "glossary_hash",
    "processed_at",
    "origin_host",
    "origin_db_id",
]
V1_RECORDINGS_SELECT = (
    "SELECT id, session_id, rel_path, file_size, file_mtime, fingerprint, duration_s, container, "
    "video_codec, audio_codec, seek_warning, status, error_msg, asr_model, glossary_hash, "
    "processed_at, origin_host, origin_db_id FROM recordings ORDER BY id"
)
NEW_COLUMNS = ["asr_app_version", "index_app_version", "chunking_params"]

# Fixture recordings: id -> (rel_path, fingerprint, status).
FIXTURE_RECORDINGS = {
    1: ("Sesja zażółć/wykład 01 ąę.avi", "fp-v1-pending", "pending"),
    2: ("Sesja zażółć/podfolder/nagranie łódź.avi", "fp-v1-transcribed", "transcribed"),
    3: ("Sesja zażółć/nagranie gęślą jaźń.avi", "fp-v1-done", "done"),
    4: ("Druga sesja/nagranie źdźbło.avi", "fp-v1-error", "error"),
    5: ("Druga sesja/cisza.mkv", "fp-v1-done-empty", "done"),
    6: ("Druga sesja/żółw.mp4", "fp-v1-done-second", "done"),
}
WITH_CHUNKS = (3, 6)
WITHOUT_CHUNKS = (1, 2, 4, 5)


# --- helpers ----------------------------------------------------------------------------------


def _connect(path: Path) -> sqlite3.Connection:
    """A plain autocommit connection with sqlite-vec and foreign keys (no open_db logic)."""
    conn = sqlite3.connect(path, isolation_level=None)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextlib.contextmanager
def _plain(path: Path) -> Iterator[sqlite3.Connection]:
    conn = _connect(path)
    try:
        yield conn
    finally:
        conn.close()


@contextlib.contextmanager
def _opened(path: Path, **kwargs: bool) -> Iterator[sqlite3.Connection]:
    conn = open_db(path, **kwargs)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def v1_db(tmp_path: Path) -> Path:
    return build_schema_db(tmp_path / "index.db", 1)


def _migrate_v1(conn: sqlite3.Connection) -> None:
    """Runs the real migrations up to schema 2 on a schema-1 connection; exactly v0002 must
    apply. Later steps (e.g. v0003 rebuilding the FTS index) are held back so these tests see
    v0002 alone; the full chain is covered by `open_db` and the fixture chain test."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(schema, "CURRENT_SCHEMA_VERSION", 2)
        assert migrate(conn) == [2]


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]


def _old_data(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Every schema-1 row except `meta`, by explicit schema-1 columns."""
    queries = {
        "sessions": "SELECT * FROM sessions ORDER BY id",
        "recordings": V1_RECORDINGS_SELECT,
        "segments": "SELECT * FROM segments ORDER BY id",
        "chunks": "SELECT * FROM chunks ORDER BY id",
        "fts_data": "SELECT * FROM chunks_fts_data ORDER BY id",
        "fts_docsize": "SELECT * FROM chunks_fts_docsize ORDER BY id",
        "vec": "SELECT chunk_id, session_id, embedding FROM chunks_vec ORDER BY chunk_id",
    }
    return {name: [tuple(r) for r in conn.execute(sql)] for name, sql in queries.items()}


def _new_values(conn: sqlite3.Connection) -> dict[int, tuple[Any, ...]]:
    return {
        int(r[0]): tuple(r[1:])
        for r in conn.execute(
            "SELECT id, asr_app_version, index_app_version, chunking_params FROM recordings"
        )
    }


def _structure(conn: sqlite3.Connection) -> dict[str, Any]:
    """Normalized schema: objects, columns (PRAGMA table_info), indexes and foreign keys.

    The CREATE text is not compared: ALTER TABLE ADD COLUMN edits it differently from the
    DDL, and comments in the DDL would show up in it.
    """
    objects = sorted(
        (str(t), str(n), str(tbl))
        for t, n, tbl in conn.execute(
            "SELECT type, name, tbl_name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
        )
    )
    tables = [n for t, n, _ in objects if t == "table"]
    columns = {t: [tuple(r) for r in conn.execute(f"PRAGMA table_info({t})")] for t in tables}
    foreign_keys = {
        t: sorted(tuple(r[2:]) for r in conn.execute(f"PRAGMA foreign_key_list({t})"))
        for t in tables
    }
    indexes: dict[str, Any] = {}
    for t in tables:
        for row in conn.execute(f"PRAGMA index_list({t})"):
            name, unique, origin, partial = row[1], row[2], row[3], row[4]
            if str(name).startswith("sqlite_"):
                name = f"{t}:auto:{origin}"
                info = [tuple(r) for r in conn.execute(f"PRAGMA index_info({row[1]})")]
            else:
                info = [tuple(r) for r in conn.execute(f"PRAGMA index_xinfo({name})")]
            indexes[name] = (t, unique, origin, partial, info)
    return {
        "objects": objects,
        "columns": columns,
        "foreign_keys": foreign_keys,
        "indexes": indexes,
    }


def _backups(path: Path) -> list[Path]:
    return sorted(p for p in path.parent.iterdir() if BACKUP_NAME.match(p.name))


def _v2_step() -> Migration:
    steps = [m for m in migrations.MIGRATIONS if m.version == 2]
    assert len(steps) == 1, "migration v0002 is not registered in MIGRATIONS"
    return steps[0]


def _index_info() -> IndexInfo:
    """The index the fixture's chunks were made with (built at call time: schema 2 fields)."""
    return IndexInfo(
        embedding_model="test-embedding", embedding_model_revision="rev-1", embedding_dim=1024
    )


# --- registry and constants -------------------------------------------------------------------


def test_migration_v0002_is_registered_as_additive_step() -> None:
    step = _v2_step()
    assert step.name == "app_versions_chunking_params"
    assert step.foreign_keys_off is False


# --- migrate v1 -> v2: schema -----------------------------------------------------------------


def test_migrate_v1_fixture_applies_v0002_and_sets_schema_version_2(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        assert schema_version(conn) == 2
        assert read_meta(conn)["schema_version"] == "2"


def test_migrate_v1_adds_three_columns_after_origin_db_id_in_order(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        assert _columns(conn, "recordings") == V1_COLUMNS + NEW_COLUMNS


def test_migrate_v1_new_columns_are_nullable_text_without_default(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        info = {
            r[1]: (r[2].upper(), r[3], r[4], r[5])
            for r in conn.execute("PRAGMA table_info(recordings)")
        }
    for column in NEW_COLUMNS:
        assert info[column] == ("TEXT", 0, None, 0), column


def test_fresh_database_and_migrated_v1_have_same_schema(tmp_path: Path, v1_db: Path) -> None:
    with _opened(tmp_path / "fresh" / "index.db", create=True) as fresh:
        fresh_structure = _structure(fresh)
        assert schema_version(fresh) == schema.CURRENT_SCHEMA_VERSION
    with _opened(v1_db) as migrated:
        assert schema_version(migrated) == schema.CURRENT_SCHEMA_VERSION
        migrated_structure = _structure(migrated)
    assert [c[1] for c in fresh_structure["columns"]["recordings"]][-3:] == NEW_COLUMNS
    assert migrated_structure == fresh_structure


@pytest.mark.parametrize("version", fixture_versions(), ids=lambda v: f"schema_v{v}")
def test_every_stored_fixture_migrates_to_current_schema(tmp_path: Path, version: int) -> None:
    # Full chain (db-migration skill): every stored fixture reaches the fresh schema.
    old = build_schema_db(tmp_path / "old" / "index.db", version)
    with _opened(tmp_path / "fresh" / "index.db", create=True) as fresh:
        expected = _structure(fresh)
    with _opened(old) as conn:
        assert schema_version(conn) == schema.CURRENT_SCHEMA_VERSION
        assert _structure(conn) == expected
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]


# --- migrate v1 -> v2: data -------------------------------------------------------------------


def test_migrate_v1_keeps_all_old_rows_unchanged(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        before = _old_data(conn)
        _migrate_v1(conn)
        assert _old_data(conn) == before


def test_migrate_v1_keeps_paths_fingerprints_and_statuses(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        rows = {
            int(r[0]): (r[1], r[2], r[3])
            for r in conn.execute("SELECT id, rel_path, fingerprint, status FROM recordings")
        }
        sessions = [r[0] for r in conn.execute("SELECT name FROM sessions ORDER BY id")]
    assert rows == FIXTURE_RECORDINGS
    assert sessions == ["Sesja zażółć", "Druga sesja"]


def test_migrate_v1_keeps_fts_and_vectors_searchable(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        check_fts_integrity(conn)
        fts = conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rowid", ('"źródło"',)
        ).fetchall()
        (query,) = conn.execute("SELECT embedding FROM chunks_vec WHERE chunk_id = 3").fetchone()
        knn = conn.execute(
            "SELECT chunk_id FROM chunks_vec WHERE embedding MATCH ? AND k = 1 "
            "AND session_id IN (?)",
            (query, 2),
        ).fetchall()
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    assert fts == [(1,), (2,)]
    assert knn == [(3,)]


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("1", "1"), ("7", "7"), (None, "unknown")],
    ids=["version_1", "version_7", "key_missing"],
)
def test_migrate_v1_marks_recordings_with_chunks_with_legacy_chunking_params(
    v1_db: Path, stored: str | None, expected: str
) -> None:
    with _plain(v1_db) as conn:
        if stored is None:
            conn.execute("DELETE FROM meta WHERE key = 'chunking_version'")
        else:
            conn.execute("UPDATE meta SET value = ? WHERE key = 'chunking_version'", (stored,))
        _migrate_v1(conn)
        values = _new_values(conn)
    for rid in WITH_CHUNKS:
        params = values[rid][2]
        assert isinstance(params, str), rid
        assert json.loads(params) == {"legacy_chunking_version": expected}, rid


def test_migrate_v1_recordings_without_chunks_keep_null_chunking_params(v1_db: Path) -> None:
    # Includes the done recording with zero chunks (id 5).
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        values = _new_values(conn)
    assert {rid: values[rid][2] for rid in WITHOUT_CHUNKS} == dict.fromkeys(WITHOUT_CHUNKS)


def test_migrate_v1_leaves_app_version_columns_null(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        _migrate_v1(conn)
        values = _new_values(conn)
    assert {rid: v[:2] for rid, v in values.items()} == dict.fromkeys(
        FIXTURE_RECORDINGS, (None, None)
    )


def test_migrate_v1_deletes_chunking_version_meta_and_keeps_other_keys(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        before = read_meta(conn)
        _migrate_v1(conn)
        after = read_meta(conn)
    assert "chunking_version" not in after
    stamps = {"schema_version", "updated_at", "app_version", "chunking_version"}
    assert {k: v for k, v in after.items() if k not in stamps} == {
        k: v for k, v in before.items() if k not in stamps
    }
    assert set(after) == set(before) - {"chunking_version"}


def test_migrated_v1_keeps_its_index_info(v1_db: Path) -> None:
    with _opened(v1_db) as conn:
        assert repo.read_index_info(conn) == _index_info()
        repo.check_embedding(conn, _index_info())


def test_migrated_v1_chunking_summary_counts_legacy_and_empty_done_recordings(v1_db: Path) -> None:
    with _opened(v1_db) as conn:
        summary = repo.chunking_summary(conn)
    assert summary.get("") == 1  # the done recording without chunks
    assert [(json.loads(k), n) for k, n in summary.items() if k] == [
        ({"legacy_chunking_version": "1"}, 2)
    ]


def test_migrated_v1_transcribed_recording_can_be_indexed_with_new_params(v1_db: Path) -> None:
    # Different chunking_params from the legacy recordings are allowed (ADR-0026).
    chunk = ChunkIn(0.0, 9.0, 0, 1, "Zażółć gęślą jaźń. Druga wypowiedź.", "zażółć wypowiedź")
    with _opened(v1_db) as conn:
        repo.commit_index(
            conn,
            2,
            [chunk],
            unit_vectors(1, 2),
            fingerprint="fp-v1-transcribed",
            index=_index_info(),
            chunking_params='{"chunk_words": 180}',
            app_version="0.2.0",
        )
        row = repo.get_recording(conn, 2)
    assert row is not None
    assert row.status == "done"
    assert row.chunking_params == '{"chunk_words": 180}'


# --- interrupted migration --------------------------------------------------------------------


class _FailingConnection:
    """Forwards to a real connection and raises on the `fail_at`-th execute call (or, if the
    step makes fewer calls, right after the step returns): a step interrupted mid-way."""

    def __init__(self, conn: sqlite3.Connection, fail_at: int) -> None:
        self._conn = conn
        self._fail_at = fail_at
        self.calls = 0

    def _tick(self) -> None:
        self.calls += 1
        if self.calls == self._fail_at:
            raise RuntimeError("injected failure in v0002")

    def execute(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        self._tick()
        return self._conn.execute(*args, **kwargs)

    def executemany(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        self._tick()
        return self._conn.executemany(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def _failing_upgrade(
    real: Callable[[sqlite3.Connection], None], fail_at: int
) -> Callable[[sqlite3.Connection], None]:
    def upgrade(conn: sqlite3.Connection) -> None:
        proxy = _FailingConnection(conn, fail_at)
        real(proxy)  # type: ignore[arg-type]
        raise RuntimeError("injected failure in v0002")

    return upgrade


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 10**6], ids=lambda n: f"call_{n}")
def test_interrupted_v0002_leaves_schema_1_and_data_intact(
    v1_db: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    step = _v2_step()
    broken = dataclasses.replace(step, upgrade=_failing_upgrade(step.upgrade, fail_at))
    monkeypatch.setattr(
        migrations,
        "MIGRATIONS",
        tuple(broken if m.version == 2 else m for m in migrations.MIGRATIONS),
    )
    with _plain(v1_db) as conn:
        meta_before = read_meta(conn)
        data_before = _old_data(conn)
        with pytest.raises(RuntimeError, match="injected failure in v0002"):
            migrate(conn)
        assert not conn.in_transaction
        assert schema_version(conn) == 1
        assert read_meta(conn) == meta_before
        assert _columns(conn, "recordings") == V1_COLUMNS
        assert _old_data(conn) == data_before


def test_v0002_succeeds_after_an_interrupted_attempt(
    v1_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = _v2_step()
    broken = dataclasses.replace(step, upgrade=_failing_upgrade(step.upgrade, 2))
    real_steps = migrations.MIGRATIONS
    monkeypatch.setattr(
        migrations, "MIGRATIONS", tuple(broken if m.version == 2 else m for m in real_steps)
    )
    with _plain(v1_db) as conn:
        with pytest.raises(RuntimeError):
            migrate(conn)
        monkeypatch.setattr(migrations, "MIGRATIONS", real_steps)
        _migrate_v1(conn)
        assert _columns(conn, "recordings") == V1_COLUMNS + NEW_COLUMNS
        assert json.loads(_new_values(conn)[3][2]) == {"legacy_chunking_version": "1"}


# --- open_db ----------------------------------------------------------------------------------


def test_open_db_on_v1_file_migrates_to_current_schema_with_v0002_columns(v1_db: Path) -> None:
    with _opened(v1_db) as conn:
        assert schema_version(conn) == schema.CURRENT_SCHEMA_VERSION
        assert _columns(conn, "recordings") == V1_COLUMNS + NEW_COLUMNS
        assert "chunking_version" not in read_meta(conn)
        row = repo.get_recording(conn, 3)
    assert row is not None
    assert json.loads(row.chunking_params) == {"legacy_chunking_version": "1"}


def test_open_db_on_v1_file_makes_one_backup_of_schema_1(v1_db: Path) -> None:
    with _plain(v1_db) as conn:
        data_before = _old_data(conn)
        meta_before = read_meta(conn)
    with _opened(v1_db) as conn:
        assert schema_version(conn) == schema.CURRENT_SCHEMA_VERSION
    backups = _backups(v1_db)
    assert len(backups) == 1
    with _plain(backups[0]) as conn:
        assert schema_version(conn) == 1
        assert read_meta(conn) == meta_before
        assert _columns(conn, "recordings") == V1_COLUMNS
        assert _old_data(conn) == data_before


def test_open_db_schema_newer_than_current_is_refused_without_modification(v1_db: Path) -> None:
    newer = schema.CURRENT_SCHEMA_VERSION + 1
    with _plain(v1_db) as conn:
        conn.execute("UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(newer),))
    original = v1_db.read_bytes()
    with pytest.raises(SchemaTooNew) as info:
        open_db(v1_db)
    assert info.value.params == {"found": newer, "supported": schema.CURRENT_SCHEMA_VERSION}
    assert v1_db.read_bytes() == original
    assert _backups(v1_db) == []
