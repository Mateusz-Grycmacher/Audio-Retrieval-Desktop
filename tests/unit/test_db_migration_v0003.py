"""Schema 3 and migration v0003 `fts_fold_diacritics` (LLD §4.3; ADR-0028).

v0003 recreates `chunks_fts` with `tokenize = 'unicode61 remove_diacritics 2'` and rebuilds it
from `chunks.text_stem`; nothing else changes. The schema-2 database comes from the stored
fixture `tests/fixtures/db/schema_v2.sql` (`dbdata.build_schema_db`): Polish names, every
status, chunks whose `text_stem` holds terms with diacritics ("gęstość źródło",
"źródło łączenie", "krótki wypowiedź żółw"), FTS rows and vectors. Synthetic data only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
import sqlite3
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import sqlite_vec

from ard.core.db import migrations, schema
from ard.core.db.connection import open_db
from ard.core.db.migrations import Migration, migrate
from ard.core.db.schema import read_meta, schema_version
from dbdata import build_schema_db, check_fts_integrity

BACKUP_NAME = re.compile(r"^index\.db\.bak-\d{8}-\d{6}(-\d+)?$")
TOKENIZE = re.compile(r"tokenize\s*=\s*'([^']*)'", re.IGNORECASE)
STAMPS = {"schema_version", "updated_at", "app_version"}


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
def v2_db(tmp_path: Path) -> Path:
    return build_schema_db(tmp_path / "index.db", 2)


def _v3_step() -> Migration:
    steps = [m for m in migrations.MIGRATIONS if m.version == 3]
    assert len(steps) == 1, "migration v0003 is not registered in MIGRATIONS"
    return steps[0]


def _migrate_v2(conn: sqlite3.Connection) -> None:
    """Runs the real migrations on a schema-2 connection; exactly v0003 must apply."""
    assert migrate(conn) == [3]


def _fts_sql(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
    ).fetchone()
    assert row is not None, "chunks_fts is missing"
    return str(row[0])


def _tokenize(conn: sqlite3.Connection) -> str:
    found = TOKENIZE.search(_fts_sql(conn))
    assert found is not None, _fts_sql(conn)
    return " ".join(found.group(1).split())


def _match(conn: sqlite3.Connection, expression: str) -> list[int]:
    return [
        int(r[0])
        for r in conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rowid", (expression,)
        )
    ]


def _non_fts_data(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Every row outside the FTS index (and outside `meta`)."""
    queries = {
        "sessions": "SELECT * FROM sessions ORDER BY id",
        "recordings": "SELECT * FROM recordings ORDER BY id",
        "segments": "SELECT * FROM segments ORDER BY id",
        "chunks": "SELECT * FROM chunks ORDER BY id",
        "vec": "SELECT chunk_id, session_id, embedding FROM chunks_vec ORDER BY chunk_id",
    }
    return {name: [tuple(r) for r in conn.execute(sql)] for name, sql in queries.items()}


def _fts_data(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    return {
        "fts_data": [tuple(r) for r in conn.execute("SELECT * FROM chunks_fts_data ORDER BY id")],
        "fts_docsize": [
            tuple(r) for r in conn.execute("SELECT * FROM chunks_fts_docsize ORDER BY id")
        ],
    }


def _backups(path: Path) -> list[Path]:
    return sorted(p for p in path.parent.iterdir() if BACKUP_NAME.match(p.name))


# --- registry and constants -------------------------------------------------------------------


def test_current_schema_version_is_3() -> None:
    assert schema.CURRENT_SCHEMA_VERSION == 3


def test_migration_v0003_is_registered_as_non_rebuild_step() -> None:
    step = _v3_step()
    assert step.name == "fts_fold_diacritics"
    assert step.foreign_keys_off is False


def test_fresh_database_fts_folds_diacritics(tmp_path: Path) -> None:
    with _opened(tmp_path / "index.db", create=True) as conn:
        assert _tokenize(conn) == "unicode61 remove_diacritics 2"


# --- migrate v2 -> v3 -------------------------------------------------------------------------


def test_v2_fixture_fts_does_not_fold_diacritics(v2_db: Path) -> None:
    # Precondition: the stored schema-2 fixture is a real pre-v0003 database.
    with _plain(v2_db) as conn:
        assert schema_version(conn) == 2
        assert _tokenize(conn) == "unicode61 remove_diacritics 0"
        assert _match(conn, '"gestosc"') == []


def test_migrate_v2_fixture_applies_v0003_and_sets_schema_version_3(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        assert schema_version(conn) == 3
        assert read_meta(conn)["schema_version"] == "3"


def test_migrate_v2_recreates_chunks_fts_with_remove_diacritics_2(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        sql = _fts_sql(conn)
    assert "remove_diacritics 2" in sql
    assert "remove_diacritics 0" not in sql


def test_migrate_v2_keeps_chunks_fts_external_content_on_text_stem(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        sql = " ".join(_fts_sql(conn).split())
        columns = [r[1] for r in conn.execute("PRAGMA table_info(chunks_fts)")]
    assert re.search(r"content\s*=\s*'chunks'", sql)
    assert re.search(r"content_rowid\s*=\s*'id'", sql)
    assert columns == ["text_stem"]


def test_migrate_v2_rebuilt_fts_passes_integrity_check(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        check_fts_integrity(conn)
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_migrate_v2_fts_has_one_row_per_chunk(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        docs = [int(r[0]) for r in conn.execute("SELECT id FROM chunks_fts_docsize ORDER BY id")]
        chunks = [int(r[0]) for r in conn.execute("SELECT id FROM chunks ORDER BY id")]
    assert docs == chunks == [1, 2, 3]


def test_migrate_v2_keeps_all_non_fts_data_unchanged(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        before = _non_fts_data(conn)
        _migrate_v2(conn)
        assert _non_fts_data(conn) == before


def test_migrate_v2_keeps_text_stem_unchanged(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        stems = [r[0] for r in conn.execute("SELECT text_stem FROM chunks ORDER BY id")]
    assert stems == ["gęstość źródło", "źródło łączenie", "krótki wypowiedź żółw"]


def test_migrate_v2_changes_only_stamps_in_meta(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        before = read_meta(conn)
        _migrate_v2(conn)
        after = read_meta(conn)
    assert set(after) == set(before)
    assert {k: v for k, v in after.items() if k not in STAMPS} == {
        k: v for k, v in before.items() if k not in STAMPS
    }


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ('"gestosc"', [1]),
        ('"wypowiedz"', [3]),
        ('"krotki"', [3]),
        # "ł" is a separate letter, not a diacritic: unicode61 does not fold it.
        ('"zrodło"', [1, 2]),
    ],
    ids=["gestosc", "wypowiedz", "krotki", "zrodlo_with_l"],
)
def test_migrate_v2_query_without_diacritics_finds_fixture_chunks(
    v2_db: Path, expression: str, expected: list[int]
) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        assert _match(conn, expression) == expected


@pytest.mark.parametrize(
    ("expression", "expected"),
    [('"źródło"', [1, 2]), ('"łączenie"', [2]), ('"żółw"', [3])],
    ids=["zrodlo", "laczenie", "zolw"],
)
def test_migrate_v2_query_with_diacritics_still_finds_fixture_chunks(
    v2_db: Path, expression: str, expected: list[int]
) -> None:
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        assert _match(conn, expression) == expected


def test_migrate_v2_without_data_gives_empty_consistent_fts(tmp_path: Path) -> None:
    path = build_schema_db(tmp_path / "index.db", 2, data=False)
    with _plain(path) as conn:
        _migrate_v2(conn)
        assert _tokenize(conn) == "unicode61 remove_diacritics 2"
        check_fts_integrity(conn)
        assert conn.execute("SELECT count(*) FROM chunks_fts_docsize").fetchone() == (0,)


def test_migrated_v2_fts_accepts_new_rows_and_deletes(v2_db: Path) -> None:
    # The rebuilt external-content index works with the stage-B write and delete statements.
    with _plain(v2_db) as conn:
        _migrate_v2(conn)
        conn.execute("BEGIN")
        conn.execute(
            "INSERT INTO chunks_fts (chunks_fts, rowid, text_stem) "
            "SELECT 'delete', id, text_stem FROM chunks WHERE recording_id = 6"
        )
        conn.execute("DELETE FROM chunks_vec WHERE chunk_id = 3")
        conn.execute("DELETE FROM chunks WHERE recording_id = 6")
        conn.execute(
            "INSERT INTO chunks (id, recording_id, idx, start_s, end_s, seg_from, seg_to, text, "
            "text_stem) VALUES (4, 6, 0, 0.0, 20.0, 0, 0, 'Umowę podpisano.', 'umowę umowa')"
        )
        conn.execute("INSERT INTO chunks_fts (rowid, text_stem) VALUES (4, 'umowę umowa')")
        conn.execute("COMMIT")
        check_fts_integrity(conn)
        assert _match(conn, '"umowe"') == [4]
        assert _match(conn, '"krotki"') == []


# --- fresh DB equals migrated -----------------------------------------------------------------


def test_fresh_database_and_migrated_v2_have_same_fts_definition(
    tmp_path: Path, v2_db: Path
) -> None:
    with _opened(tmp_path / "fresh" / "index.db", create=True) as fresh:
        fresh_tokenize = _tokenize(fresh)
        fresh_columns = [tuple(r) for r in fresh.execute("PRAGMA table_info(chunks_fts)")]
        fresh_fts_objects = sorted(
            (str(r[0]), str(r[1]))
            for r in fresh.execute(
                "SELECT type, name FROM sqlite_master WHERE name LIKE 'chunks_fts%'"
            )
        )
    with _opened(v2_db) as migrated:
        assert schema_version(migrated) == 3
        assert _tokenize(migrated) == fresh_tokenize
        assert [tuple(r) for r in migrated.execute("PRAGMA table_info(chunks_fts)")] == (
            fresh_columns
        )
        assert (
            sorted(
                (str(r[0]), str(r[1]))
                for r in migrated.execute(
                    "SELECT type, name FROM sqlite_master WHERE name LIKE 'chunks_fts%'"
                )
            )
            == fresh_fts_objects
        )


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
            raise RuntimeError("injected failure in v0003")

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
        raise RuntimeError("injected failure in v0003")

    return upgrade


def _install_broken_v3(monkeypatch: pytest.MonkeyPatch, fail_at: int) -> tuple[Migration, ...]:
    real_steps = migrations.MIGRATIONS
    step = _v3_step()
    broken = dataclasses.replace(step, upgrade=_failing_upgrade(step.upgrade, fail_at))
    monkeypatch.setattr(
        migrations, "MIGRATIONS", tuple(broken if m.version == 3 else m for m in real_steps)
    )
    return real_steps


@pytest.mark.parametrize("fail_at", [1, 2, 3, 10**6], ids=lambda n: f"call_{n}")
def test_interrupted_v0003_leaves_schema_2_and_fts_intact(
    v2_db: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    _install_broken_v3(monkeypatch, fail_at)
    with _plain(v2_db) as conn:
        meta_before = read_meta(conn)
        data_before = _non_fts_data(conn)
        fts_before = _fts_data(conn)
        with pytest.raises(RuntimeError, match="injected failure in v0003"):
            migrate(conn)
        assert not conn.in_transaction
        assert schema_version(conn) == 2
        assert read_meta(conn) == meta_before
        assert _tokenize(conn) == "unicode61 remove_diacritics 0"
        assert _non_fts_data(conn) == data_before
        assert _fts_data(conn) == fts_before
        check_fts_integrity(conn)
        assert _match(conn, '"źródło"') == [1, 2]


def test_v0003_succeeds_after_an_interrupted_attempt(
    v2_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_steps = _install_broken_v3(monkeypatch, 2)
    with _plain(v2_db) as conn:
        with pytest.raises(RuntimeError):
            migrate(conn)
        monkeypatch.setattr(migrations, "MIGRATIONS", real_steps)
        _migrate_v2(conn)
        assert _tokenize(conn) == "unicode61 remove_diacritics 2"
        check_fts_integrity(conn)
        assert _match(conn, '"gestosc"') == [1]


# --- open_db ----------------------------------------------------------------------------------


def test_open_db_on_v2_file_migrates_to_schema_3(v2_db: Path) -> None:
    with _opened(v2_db) as conn:
        assert schema_version(conn) == 3
        assert _tokenize(conn) == "unicode61 remove_diacritics 2"
        check_fts_integrity(conn)
        assert _match(conn, '"gestosc"') == [1]


def test_open_db_on_v1_file_migrates_through_v0003(tmp_path: Path) -> None:
    path = build_schema_db(tmp_path / "index.db", 1)
    with _opened(path) as conn:
        assert schema_version(conn) == 3
        assert _tokenize(conn) == "unicode61 remove_diacritics 2"
        check_fts_integrity(conn)
        assert _match(conn, '"gestosc"') == [1]


def test_open_db_on_v2_file_makes_one_backup_of_schema_2(v2_db: Path) -> None:
    with _plain(v2_db) as conn:
        meta_before = read_meta(conn)
        data_before = _non_fts_data(conn)
    with _opened(v2_db) as conn:
        assert schema_version(conn) == 3
    backups = _backups(v2_db)
    assert len(backups) == 1
    with _plain(backups[0]) as conn:
        assert schema_version(conn) == 2
        assert read_meta(conn) == meta_before
        assert _tokenize(conn) == "unicode61 remove_diacritics 0"
        assert _non_fts_data(conn) == data_before
