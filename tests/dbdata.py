"""Raw-SQL helpers for repository tests (LLD §4.3, §4.4).

They build database states that the repository under test cannot produce yet
(chunks, FTS rows and vectors come from stage B), and read the state back without
going through the repository. Synthetic data only. Imported as ``from dbdata import …``
(``tests/`` has no ``__init__.py``, so pytest puts it on ``sys.path``).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import sqlite_vec

from ard.core.paths import RelPath, normalize_rel

DIM = 1024

Snapshot = dict[str, list[tuple[Any, ...]]]


def rel(raw: str) -> RelPath:
    return normalize_rel(raw)


def session_id(conn: sqlite3.Connection, name: str) -> int | None:
    row = conn.execute("SELECT id FROM sessions WHERE name = ?", (name,)).fetchone()
    return None if row is None else int(row[0])


def session_names(conn: sqlite3.Connection) -> list[str]:
    return [r[0] for r in conn.execute("SELECT name FROM sessions ORDER BY name")]


def force_status(conn: sqlite3.Connection, recording_id: int, status: str) -> None:
    conn.execute("UPDATE recordings SET status = ? WHERE id = ?", (status, recording_id))


def fill_stage_results(conn: sqlite3.Connection, recording_id: int) -> None:
    """Every stage-result column non-default, as after stage A and stage B."""
    conn.execute(
        "UPDATE recordings SET duration_s = 61.5, container = 'avi', video_codec = 'mpeg4', "
        "audio_codec = 'mp3', seek_warning = 1, error_msg = 'old error', asr_model = 'asr-x', "
        "glossary_hash = 'gh-x', processed_at = '2026-01-02T03:04:05.000000Z', "
        "origin_host = 'host-x', origin_db_id = 'dbid-x' WHERE id = ?",
        (recording_id,),
    )


def insert_segments(conn: sqlite3.Connection, recording_id: int, texts: list[str]) -> None:
    for idx, text in enumerate(texts):
        conn.execute(
            "INSERT INTO segments (recording_id, idx, start_s, end_s, text, words_json) "
            "VALUES (?, ?, ?, ?, ?, NULL)",
            (recording_id, idx, float(idx), float(idx) + 0.5, text),
        )


def vector(seed: int) -> bytes:
    data: bytes = sqlite_vec.serialize_float32([((i * 7 + seed) % 13 + 1) / 13 for i in range(DIM)])
    return data


def insert_chunks(
    conn: sqlite3.Connection, recording_id: int, token: str, count: int = 2
) -> list[int]:
    """Chunks with matching FTS rows and vectors (the recording's session_id), as stage B."""
    (sid,) = conn.execute(
        "SELECT session_id FROM recordings WHERE id = ?", (recording_id,)
    ).fetchone()
    ids: list[int] = []
    for idx in range(count):
        stem = f"{token} slowo{idx}"
        cur = conn.execute(
            "INSERT INTO chunks (recording_id, idx, start_s, end_s, seg_from, seg_to, text, "
            "text_stem) VALUES (?, ?, ?, ?, 0, 0, ?, ?)",
            (recording_id, idx, float(idx), float(idx) + 1.0, stem, stem),
        )
        chunk_id = int(cur.lastrowid or 0)
        conn.execute("INSERT INTO chunks_fts (rowid, text_stem) VALUES (?, ?)", (chunk_id, stem))
        conn.execute(
            "INSERT INTO chunks_vec (chunk_id, session_id, embedding) VALUES (?, ?, ?)",
            (chunk_id, sid, vector(chunk_id)),
        )
        ids.append(chunk_id)
    return ids


def segment_count(conn: sqlite3.Connection, recording_id: int) -> int:
    (n,) = conn.execute(
        "SELECT count(*) FROM segments WHERE recording_id = ?", (recording_id,)
    ).fetchone()
    return int(n)


def chunk_count(conn: sqlite3.Connection, recording_id: int) -> int:
    (n,) = conn.execute(
        "SELECT count(*) FROM chunks WHERE recording_id = ?", (recording_id,)
    ).fetchone()
    return int(n)


def fts_rowids(conn: sqlite3.Connection, token: str) -> set[int]:
    return {
        int(r[0])
        for r in conn.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", (token,))
    }


def check_fts_integrity(conn: sqlite3.Connection) -> None:
    """Raises sqlite3.DatabaseError when the FTS index disagrees with the `chunks` content.

    The ``rank = 1`` form also compares against the external content table; the plain
    ``'integrity-check'`` does not notice stale rows of an external-content index.
    """
    conn.execute("INSERT INTO chunks_fts (chunks_fts, rank) VALUES ('integrity-check', 1)")


def vec_sessions(conn: sqlite3.Connection, chunk_ids: list[int]) -> dict[int, int]:
    """chunk_id -> session_id of the vectors that exist for the given chunks."""
    found: dict[int, int] = {}
    for chunk_id in chunk_ids:
        row = conn.execute(
            "SELECT session_id FROM chunks_vec WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if row is not None:
            found[chunk_id] = int(row[0])
    return found


def snapshot(conn: sqlite3.Connection) -> Snapshot:
    """Every row the repository may write (not `meta`), for "nothing was written" checks."""
    queries = {
        "sessions": "SELECT * FROM sessions ORDER BY id",
        "recordings": "SELECT * FROM recordings ORDER BY id",
        "segments": "SELECT * FROM segments ORDER BY id",
        "chunks": "SELECT * FROM chunks ORDER BY id",
        "fts_data": "SELECT * FROM chunks_fts_data ORDER BY id",
        "fts_docsize": "SELECT * FROM chunks_fts_docsize ORDER BY id",
        "vec": "SELECT chunk_id, session_id, embedding FROM chunks_vec ORDER BY chunk_id",
    }
    return {name: [tuple(r) for r in conn.execute(sql)] for name, sql in queries.items()}


def unit_vectors(n: int, seed: int, dim: int = DIM) -> npt.NDArray[np.float32]:
    """`n` seeded random unit vectors of shape (n, dim), float32 (synthetic embeddings)."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, dim))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    out: npt.NDArray[np.float32] = (raw / np.where(norms == 0, 1.0, norms)).astype(np.float32)
    return out


def write_index_meta(conn: sqlite3.Connection, model: str, revision: str, dim: int) -> None:
    """The three index `meta` keys (LLD §4.3, schema 2), as `commit_index` stores them (text)."""
    for key, value in (
        ("embedding_model", model),
        ("embedding_model_revision", revision),
        ("embedding_dim", str(dim)),
    ):
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def meta_rows(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    """Every `meta` row, for "nothing was written" checks that include `meta`."""
    return [tuple(r) for r in conn.execute("SELECT key, value FROM meta ORDER BY key")]


def fill_versions(
    conn: sqlite3.Connection,
    recording_id: int,
    *,
    asr_app_version: str | None = "0.1.0-asr",
    index_app_version: str | None = "0.1.0-index",
    chunking_params: str | None = '{"chunk_words": 180}',
) -> None:
    """The schema-2 columns (LLD §4.3) set by raw SQL, as stage A and stage B would."""
    conn.execute(
        "UPDATE recordings SET asr_app_version = ?, index_app_version = ?, chunking_params = ? "
        "WHERE id = ?",
        (asr_app_version, index_app_version, chunking_params, recording_id),
    )


# --- stored schema fixtures (db-migration skill) ---------------------------------------------

FIXTURES_DB = Path(__file__).parent / "fixtures" / "db"


def fixture_versions() -> list[int]:
    """Schema versions with a stored fixture `tests/fixtures/db/schema_v<N>.sql`."""
    return sorted(int(p.stem.removeprefix("schema_v")) for p in FIXTURES_DB.glob("schema_v*.sql"))


def _fixture_statements(version: int) -> list[str]:
    script = (FIXTURES_DB / f"schema_v{version}.sql").read_text(encoding="utf-8")
    body = "\n".join(line for line in script.splitlines() if not line.lstrip().startswith("--"))
    statements: list[str] = []
    buffer = ""
    for line in body.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            if buffer.strip():
                statements.append(buffer.strip())
            buffer = ""
    assert not buffer.strip(), f"incomplete statement at the end of schema_v{version}.sql"
    return statements


def build_schema_db(path: Path, version: int = 1, *, data: bool = True) -> Path:
    """A database file at ``path`` from the stored fixture of ``version``, on a plain
    connection (no `open_db`, so nothing is migrated). ``data=False`` keeps only the DDL
    and the `meta` rows. The file is closed and in rollback-journal mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("BEGIN")
        for sql in _fixture_statements(version):
            head = " ".join(sql.split()[:3]).upper()
            if data or head.startswith("CREATE") or head.startswith("INSERT INTO META"):
                conn.execute(sql)
        conn.execute("COMMIT")
    finally:
        conn.close()
    return path
