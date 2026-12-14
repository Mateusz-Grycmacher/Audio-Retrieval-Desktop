"""The chunk-quality report over stored recordings (LLD §6.3, §6.6): `index_quality`, `list_chunks`.

The expected totals are computed here from the raw values of every chunk, so they do not
depend on how the report is summed. Words stand in for tokens; synthetic texts only.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from ard.core.config import ChunkingConfig
from ard.core.db import repo
from ard.core.db.failures import Failure
from ard.core.db.types import ChunkIn, FileInfo, SegmentIn
from ard.ingest.chunking import ChunkReport, Stats, chunk_report, make_context
from ard.ingest.quality import IndexQuality, index_quality
from dbdata import rel, unit_vectors
from stages import ASR_MODEL, INDEX, STORED_MEDIA, Lab

PARAMS = ChunkingConfig(
    target_s=20.0, target_words=30, max_s=30.0, max_words=40, overlap_s=5.0, context_prefix=False
)
WITH_CONTEXT = ChunkingConfig(
    target_s=20.0, target_words=30, max_s=30.0, max_words=40, overlap_s=5.0, context_prefix=True
)
NOTHING = ChunkReport(
    chunks=0,
    seconds=None,
    words=None,
    max_tokens=0,
    short_chunks=0,
    uncovered=(),
    clean_boundaries=0.0,
    overlap_s=None,
    violations=0,
)
A, B = "Sesja 1/a.wav", "Sesja 2/b.wav"


def count_words(text: str) -> int:
    return len(text.split())


def words(n: int) -> str:
    return " ".join(f"s{i}" for i in range(n))


def seg(start: float, end: float, n_words: int, ending: str = ".") -> SegmentIn:
    return SegmentIn(start, end, words(n_words) + ending)


def chunk(segments: Sequence[SegmentIn], first: int, last: int) -> ChunkIn:
    text = " ".join(s.text for s in segments[first : last + 1])
    return ChunkIn(
        segments[first].start_s, segments[last].end_s, first, last, text, text.casefold()
    )


# Three chunks: 20 s, 18 s (2 s of overlap, its end is not clean), 8 s (short; 3 s of overlap).
SEGMENTS_A = [
    seg(0.0, 18.0, 12),
    seg(18.0, 20.0, 5),
    seg(20.0, 33.0, 14, ""),
    seg(33.0, 36.0, 3, ""),
    seg(36.0, 41.0, 4),
]
CHUNKS_A = [chunk(SEGMENTS_A, 0, 1), chunk(SEGMENTS_A, 1, 3), chunk(SEGMENTS_A, 3, 4)]
# One chunk of 25 s, clean.
SEGMENTS_B = [seg(0.0, 12.0, 9), seg(12.0, 25.0, 21)]
CHUNKS_B = [chunk(SEGMENTS_B, 0, 1)]


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


def add(
    lab: Lab, rel_path: str, segments: Sequence[SegmentIn], chunks: Sequence[ChunkIn] | None
) -> int:
    """A recording with a stored transcription and, unless None, stored chunks (`done`)."""
    fingerprint = f"fp2:{rel_path}"
    rid = repo.add_recording(lab.conn, rel(rel_path), FileInfo(1000, 1.0, fingerprint))
    repo.commit_transcription(
        lab.conn,
        rid,
        segments,
        fingerprint=fingerprint,
        media=STORED_MEDIA,
        asr_model=ASR_MODEL,
        glossary_hash=None,
        app_version="0.2.0-test",
    )
    if chunks is not None:
        repo.commit_index(
            lab.conn,
            rid,
            chunks,
            unit_vectors(len(chunks), rid),
            fingerprint=fingerprint,
            index=INDEX,
            chunking_params="{}",
            app_version="0.2.0-test",
        )
    return rid


def quality(
    lab: Lab,
    *recording_ids: int,
    params: ChunkingConfig = PARAMS,
    count_tokens: Callable[[str], int] = count_words,
) -> IndexQuality:
    # An iterator: the contract is Iterable.
    return index_quality(lab.conn, iter(recording_ids), params, count_tokens=count_tokens)


def report(lab: Lab, rid: int, chunks: Sequence[ChunkIn], params: ChunkingConfig = PARAMS) -> Any:
    """The report of one recording, from its stored segments."""
    return chunk_report(chunks, lab.segments(rid), params, count_tokens=count_words, context="")


def pooled(values: Sequence[float]) -> Stats:
    """Nearest-rank statistics of the raw values (LLD §6.3)."""
    ordered = sorted(values)

    def rank(share: float) -> float:
        return ordered[math.ceil(share * len(ordered)) - 1]

    return Stats(min=ordered[0], median=rank(0.5), p90=rank(0.9), max=ordered[-1])


# --- list_chunks ---------------------------------------------------------------------------------


def test_list_chunks_returns_what_commit_index_stored(lab: Lab) -> None:
    first, second = add(lab, A, SEGMENTS_A, CHUNKS_A), add(lab, B, SEGMENTS_B, CHUNKS_B)
    assert repo.list_chunks(lab.conn, first) == CHUNKS_A
    assert repo.list_chunks(lab.conn, second) == CHUNKS_B


def test_list_chunks_is_ordered_by_idx(lab: Lab) -> None:
    rid = add(lab, A, SEGMENTS_A, None)
    for idx in (2, 0, 1):  # not the order of the row ids
        c = CHUNKS_A[idx]
        lab.conn.execute(
            "INSERT INTO chunks (recording_id, idx, start_s, end_s, seg_from, seg_to, text, "
            "text_stem) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (rid, idx, c.start_s, c.end_s, c.seg_from, c.seg_to, c.text, c.text_stem),
        )
    assert repo.list_chunks(lab.conn, rid) == CHUNKS_A


def test_list_chunks_of_a_recording_without_chunks_is_empty(lab: Lab) -> None:
    add(lab, A, SEGMENTS_A, CHUNKS_A)
    assert repo.list_chunks(lab.conn, add(lab, B, SEGMENTS_B, None)) == []


# --- totals --------------------------------------------------------------------------------------


def test_index_quality_of_one_recording_is_its_chunk_report(lab: Lab) -> None:
    rid = add(lab, A, SEGMENTS_A, CHUNKS_A)
    found = quality(lab, rid)
    assert found.total == report(lab, rid, CHUNKS_A)
    assert (found.recordings, found.defects) == (1, ())


def test_index_quality_totals_are_the_statistics_of_the_pooled_chunks(lab: Lab) -> None:
    found = quality(lab, add(lab, A, SEGMENTS_A, CHUNKS_A), add(lab, B, SEGMENTS_B, CHUNKS_B))
    both = [*CHUNKS_A, *CHUNKS_B]
    counts = [len(c.text.split()) for c in both]
    assert found.recordings == 2
    assert found.total == ChunkReport(
        chunks=4,
        seconds=pooled([c.end_s - c.start_s for c in both]),
        words=pooled([float(n) for n in counts]),
        max_tokens=max(counts),
        short_chunks=1,
        uncovered=(),
        clean_boundaries=3 / 4,  # not the mean of 2/3 and 1
        overlap_s=pooled([2.0, 3.0]),  # no boundary between two recordings
        violations=0,
    )


def test_index_quality_violations_are_summed(lab: Lab) -> None:
    first, second = add(lab, A, SEGMENTS_A, CHUNKS_A), add(lab, B, SEGMENTS_B, CHUNKS_B)
    strict = ChunkingConfig(
        target_s=10.0, target_words=30, max_s=19.0, max_words=40, overlap_s=5.0,
        context_prefix=False,
    )  # fmt: skip
    found = quality(lab, first, second, params=strict)
    assert found.total.violations == 2  # 20 s and 25 s
    assert {path for path, _ in found.defects} == {A, B}
    assert sum(r.violations for _, r in found.defects) == 2


@pytest.mark.parametrize("params", [PARAMS, WITH_CONTEXT], ids=["plain", "context"])
def test_index_quality_counts_the_context_prefix_when_it_is_on(
    lab: Lab, params: ChunkingConfig
) -> None:
    found = quality(lab, add(lab, A, SEGMENTS_A, CHUNKS_A), params=params)
    context = make_context("Sesja 1", "a.wav", count_words) if params.context_prefix else ""
    longest = max(count_words(context + c.text) for c in CHUNKS_A)
    assert found.total.max_tokens == longest


def test_index_quality_uses_the_context_of_each_recording(lab: Lab) -> None:
    long_name = "Sesja 2/nagranie o dluzszej nazwie.wav"
    first = add(lab, A, SEGMENTS_B, CHUNKS_B)
    second = add(lab, long_name, SEGMENTS_B, CHUNKS_B)
    found = quality(lab, first, second, params=WITH_CONTEXT)
    context = make_context("Sesja 2", "nagranie o dluzszej nazwie.wav", count_words)
    assert found.total.max_tokens == count_words(context + CHUNKS_B[0].text)


# --- which recordings ----------------------------------------------------------------------------


@pytest.mark.parametrize("status", ["pending", "transcribed", "error"])
def test_index_quality_counts_only_done_recordings(lab: Lab, status: str) -> None:
    done = add(lab, A, SEGMENTS_A, CHUNKS_A)
    other = add(lab, B, SEGMENTS_B, None)
    if status == "pending":
        repo.reset_to_pending(lab.conn, other)
    elif status == "error":
        fingerprint = lab.row(other).fingerprint
        failure = Failure("embedding", "ingest.embedding", {}, "synthetic")
        repo.mark_error(lab.conn, other, failure, fingerprint=fingerprint)
    assert lab.status(other) == status
    found = quality(lab, other, done)
    assert found == IndexQuality(1, report(lab, done, CHUNKS_A), ())


def test_index_quality_ignores_recordings_that_were_not_given(lab: Lab) -> None:
    add(lab, A, SEGMENTS_A, CHUNKS_A)
    given = add(lab, B, SEGMENTS_B, CHUNKS_B)
    found = quality(lab, given)
    assert (found.recordings, found.total.chunks) == (1, 1)


def test_index_quality_without_recordings_is_empty(lab: Lab) -> None:
    add(lab, A, SEGMENTS_A, CHUNKS_A)
    assert quality(lab) == IndexQuality(0, NOTHING, ())


def test_index_quality_of_a_recording_without_speech_has_no_chunks(lab: Lab) -> None:
    silent = add(lab, A, [], [])
    assert quality(lab, silent) == IndexQuality(1, NOTHING, ())


def test_index_quality_recording_without_speech_does_not_change_the_totals(lab: Lab) -> None:
    spoken, silent = add(lab, A, SEGMENTS_A, CHUNKS_A), add(lab, B, [], [])
    found = quality(lab, silent, spoken)
    assert found == IndexQuality(2, report(lab, spoken, CHUNKS_A), ())


# --- defects -------------------------------------------------------------------------------------


def test_index_quality_lists_a_recording_with_an_uncovered_segment(lab: Lab) -> None:
    good = add(lab, B, SEGMENTS_B, CHUNKS_B)
    bad = add(lab, A, SEGMENTS_A, CHUNKS_A[:2])  # nothing covers the last segment
    found = quality(lab, good, bad)
    assert found.defects == ((A, report(lab, bad, CHUNKS_A[:2])),)
    assert found.defects[0][1].uncovered == (4,)
    assert found.total.uncovered


def test_index_quality_lists_a_recording_with_a_violation(lab: Lab) -> None:
    good = add(lab, A, SEGMENTS_A, CHUNKS_A)
    segments = [seg(0.0, 31.0, 5)]
    bad = add(lab, B, segments, [chunk(segments, 0, 0)])  # over max_s
    found = quality(lab, good, bad)
    assert [(path, r.violations) for path, r in found.defects] == [(B, 1)]
    assert found.total.violations == 1


def test_index_quality_lists_a_recording_whose_segments_have_no_chunks(lab: Lab) -> None:
    bad = add(lab, A, SEGMENTS_B, [])
    found = quality(lab, bad)
    assert [(path, r.uncovered) for path, r in found.defects] == [(A, (0, 1))]
