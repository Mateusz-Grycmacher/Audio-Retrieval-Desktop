"""The chunk-quality report of recordings in the database; LLD §6.3, §6.6."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from ard.core.config import ChunkingConfig
from ard.core.db import repo
from ard.core.paths import RelPath
from ard.ingest.chunking import (
    ChunkMeasures,
    ChunkReport,
    context_of,
    measure_chunks,
    summarize,
)

__all__ = ["IndexQuality", "index_quality"]


@dataclass(frozen=True)
class IndexQuality:
    recordings: int  # the given ones that are done
    total: ChunkReport  # over all their chunks
    defects: tuple[tuple[RelPath, ChunkReport], ...]  # with uncovered segments or violations


def index_quality(
    conn: sqlite3.Connection,
    recording_ids: Iterable[int],
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int],
) -> IndexQuality:
    """Measure the stored chunks of the recordings that are ``done`` (reads only)."""
    parts: list[ChunkMeasures] = []
    defects: list[tuple[RelPath, ChunkReport]] = []
    for recording_id in recording_ids:
        row = repo.get_recording(conn, recording_id)
        if row is None or row.status != "done":
            continue
        measures = measure_chunks(
            repo.list_chunks(conn, recording_id),
            repo.list_segments(conn, recording_id),
            params,
            count_tokens=count_tokens,
            context=context_of(row.rel_path, params, count_tokens),
        )
        parts.append(measures)
        if measures.uncovered or measures.violations:
            defects.append((row.rel_path, summarize([measures])))
    return IndexQuality(len(parts), summarize(parts), tuple(defects))
