"""A small database built through the public repository API, for the cross-OS check.

CI builds it on Ubuntu and opens it on Windows (M1 done criterion, HLD §4.2, §6.6):
the schema, ``sqlite-vec``, the ``meta`` checks, NFC ``rel_path`` lookups, FTS and KNN
must all work on the other system. Synthetic data only. Imported as
``from portable_db import …`` (``tests/`` has no ``__init__.py``).
"""

from __future__ import annotations

import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ard.core.db.connection import open_db
from ard.core.db.repo import (
    VEC_DIM,
    check_embedding,
    commit_index,
    commit_transcription,
    find_recording,
    list_segments,
    list_sessions,
)
from ard.core.db.repo import add_recording as _add_recording
from ard.core.db.types import ChunkIn, FileInfo, IndexInfo, MediaInfo, SegmentIn, Word
from ard.core.paths import normalize_rel

CHUNKING_PARAMS = '{"chunk_words": 180, "overlap_s": 10.0}'
APP_VERSION = "0.2.0-portable"


def index_info() -> IndexInfo:
    """Built at call time (schema 2 fields, ADR-0026), so import never fails."""
    return IndexInfo(
        embedding_model="test-embedding", embedding_model_revision="rev-1", embedding_dim=VEC_DIM
    )


# Polish diacritics written in NFD, so the stored NFC form is what is checked.
RAW_REL = unicodedata.normalize("NFD", "Sesja żółta/podfolder/nagranie ąę.avi")
FINGERPRINT = "fp-portable-1"
SEGMENTS = (
    SegmentIn(0.0, 4.0, "Pierwszy fragment o gęstości.", (Word("Pierwszy", 0.0, 0.5, 0.9),)),
    SegmentIn(4.0, 9.5, "Drugi fragment o źródłach."),
    SegmentIn(9.5, 15.0, "Trzeci fragment o łączeniu."),
)
CHUNKS = (
    ChunkIn(
        0.0, 9.5, 0, 1, "Pierwszy fragment o gęstości. Drugi fragment o źródłach.", "gęstość źródło"
    ),
    ChunkIn(
        4.0, 15.0, 1, 2, "Drugi fragment o źródłach. Trzeci fragment o łączeniu.", "źródło łączenie"
    ),
)


def vectors() -> npt.NDArray[np.float32]:
    """Two fixed unit vectors (deterministic on every OS)."""
    out = np.zeros((len(CHUNKS), VEC_DIM), dtype=np.float32)
    out[0, 0] = 1.0
    out[1, 1] = 1.0
    return out


def build_portable_db(path: Path) -> None:
    """Create the database at ``path`` (it must not exist) and close it, checkpointed."""
    conn = open_db(path, create=True)
    try:
        rid = _add_recording(
            conn, normalize_rel(RAW_REL), FileInfo(1234, 1_700_000_000.5, FINGERPRINT)
        )
        media = MediaInfo(15.0, "avi", "mpeg4", "mp3", False)
        commit_transcription(
            conn,
            rid,
            SEGMENTS,
            fingerprint=FINGERPRINT,
            media=media,
            asr_model="test-asr/cpu-int8",
            glossary_hash=None,
            app_version=APP_VERSION,
        )
        commit_index(
            conn,
            rid,
            CHUNKS,
            vectors(),
            fingerprint=FINGERPRINT,
            index=index_info(),
            chunking_params=CHUNKING_PARAMS,
            app_version=APP_VERSION,
        )
    finally:
        conn.close()


def verify_portable_db(path: Path) -> None:
    """Open the database and check every part a moved database relies on (asserts)."""
    conn = open_db(path)
    try:
        _verify(conn)
    finally:
        conn.close()


def _verify(conn: sqlite3.Connection) -> None:
    check_embedding(conn, index_info())
    assert [s.name for s in list_sessions(conn)] == [unicodedata.normalize("NFC", "Sesja żółta")]
    rec = find_recording(conn, normalize_rel(RAW_REL))
    assert rec is not None
    assert rec.rel_path == unicodedata.normalize("NFC", RAW_REL)
    assert rec.status == "done"
    assert rec.fingerprint == FINGERPRINT
    assert (rec.asr_app_version, rec.index_app_version, rec.chunking_params) == (
        APP_VERSION,
        APP_VERSION,
        CHUNKING_PARAMS,
    )
    segments = list_segments(conn, rec.id)
    assert [s.text for s in segments] == [s.text for s in SEGMENTS]
    assert segments[0].words == SEGMENTS[0].words
    fts = conn.execute(
        "SELECT c.seg_from FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ?",
        ('"łączenie"',),
    ).fetchall()
    assert fts == [(1,)]
    knn = conn.execute(
        "SELECT c.seg_from FROM chunks_vec v JOIN chunks c ON c.id = v.chunk_id "
        "WHERE v.embedding MATCH ? AND k = 1",
        (vectors()[0].tobytes(),),
    ).fetchall()
    assert knn == [(0,)]
