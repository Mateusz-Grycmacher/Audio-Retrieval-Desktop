"""Chunking of segments into embedding chunks (LLD §6.3, HLD §6.4, ADR-0026, ADR-0031).

Pure functions: a word counter stands in for the embedding tokenizer and ``str.lower``
for the lemmatizer. Synthetic word lists only ("w<idx>x<n>"), no real transcripts.
Segment times are whole or simple decimal numbers, so every boundary is exact.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Callable, Sequence

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core.config import ChunkingConfig
from ard.core.db.types import ChunkIn, SegmentRow, Word
from ard.core.models import onnx as onnx_mod
from ard.ingest import chunking
from ard.ingest.chunking import (
    ALGORITHM,
    MAX_TOKENS,
    ChunkReport,
    Stats,
    chunk_report,
    make_chunks,
    params_json,
)

DEFAULTS = ChunkingConfig()
EPS = 1e-6


def count_words(text: str) -> int:
    return len(text.split())


def words_text(idx: int, n: int, ending: str = "") -> str:
    """n unique synthetic words; ``ending`` is glued to the last word (e.g. "." or '."')."""
    return " ".join(f"w{idx}x{i}" for i in range(n)) + ending


def seg(
    idx: int,
    start: float,
    end: float,
    text: str,
    words: tuple[Word, ...] | None = None,
) -> SegmentRow:
    return SegmentRow(
        id=1000 + idx,
        recording_id=1,
        idx=idx,
        start_s=float(start),
        end_s=float(end),
        text=text,
        words=words,
    )


def timed_words(text: str, start: float, end: float, inset: float) -> tuple[Word, ...]:
    """Word timestamps spread evenly over [start, end], each shrunk by ``inset`` per side."""
    parts = text.split()
    step = (end - start) / len(parts)
    return tuple(
        Word(w, start + i * step + inset, start + (i + 1) * step - inset, 0.9)
        for i, w in enumerate(parts)
    )


def uniform(
    n: int,
    dur: float,
    *,
    n_words: int = 10,
    ending: Callable[[int], str] = lambda i: ".",
    gaps: dict[int, float] | None = None,
) -> list[SegmentRow]:
    """n back-to-back segments of ``dur`` seconds; ``gaps[i]`` is a pause before segment i."""
    gaps = gaps or {}
    out: list[SegmentRow] = []
    t = 0.0
    for i in range(n):
        t += gaps.get(i, 0.0)
        out.append(seg(i, t, t + dur, words_text(i, n_words, ending(i))))
        t += dur
    return out


def run(
    segments: Sequence[SegmentRow],
    params: ChunkingConfig = DEFAULTS,
    *,
    count_tokens: Callable[[str], int] = count_words,
    stem: Callable[[str], str] = str.lower,
    context: str = "",
) -> list[ChunkIn]:
    return make_chunks(segments, params, count_tokens=count_tokens, stem=stem, context=context)


def ranges(chunks: Sequence[ChunkIn]) -> list[tuple[int, int]]:
    return [(c.seg_from, c.seg_to) for c in chunks]


def assert_within_limits(
    chunks: Sequence[ChunkIn],
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int] = count_words,
    context: str = "",
) -> None:
    for c in chunks:
        assert c.end_s - c.start_s <= params.max_s + EPS, c
        assert len(c.text.split()) <= params.max_words, c
        assert count_tokens(context + c.text) <= MAX_TOKENS, c


# --- constants and params_json ----------------------------------------------------------


def test_chunking_constants_match_lld() -> None:
    assert ALGORITHM == 1
    assert MAX_TOKENS == 512


def test_params_json_contains_every_field_and_algorithm() -> None:
    data = json.loads(params_json(DEFAULTS))
    assert data == {**dataclasses.asdict(DEFAULTS), "algorithm": ALGORITHM}


def test_params_json_is_canonical_sorted_and_compact() -> None:
    params = ChunkingConfig(target_s=40.0, overlap_s=7.5, context_prefix=False)
    expected = json.dumps(
        {**dataclasses.asdict(params), "algorithm": ALGORITHM},
        sort_keys=True,
        separators=(",", ":"),
    )
    text = params_json(params)
    assert text == expected
    assert '"algorithm":1' in text
    assert " " not in text


def test_params_json_equal_configs_give_identical_text() -> None:
    assert params_json(ChunkingConfig()) == params_json(ChunkingConfig())
    assert params_json(ChunkingConfig(target_s=45.0)) == params_json(DEFAULTS)


@pytest.mark.parametrize(
    "changed",
    [
        ChunkingConfig(target_s=46.0),
        ChunkingConfig(target_words=181),
        ChunkingConfig(max_s=61.0),
        ChunkingConfig(max_words=301),
        ChunkingConfig(overlap_s=9.5),
        ChunkingConfig(pause_s=2.0),
        ChunkingConfig(context_prefix=False),
    ],
    ids=lambda c: next(k for k, v in dataclasses.asdict(c).items() if getattr(DEFAULTS, k) != v),
)
def test_params_json_different_params_give_different_text(changed: ChunkingConfig) -> None:
    assert params_json(changed) != params_json(DEFAULTS)


def test_params_json_floats_round_trip_exactly() -> None:
    odd = 0.1 + 0.2  # 0.30000000000000004, not representable in short decimal form
    params = ChunkingConfig(target_s=40 + odd, overlap_s=odd * 10, pause_s=1 + odd)
    data = json.loads(params_json(params))
    assert data["target_s"] == params.target_s
    assert data["overlap_s"] == params.overlap_s
    assert data["pause_s"] == params.pause_s


# --- empty input and single segments ----------------------------------------------------


def test_make_chunks_empty_segment_list_gives_no_chunks() -> None:
    assert run([]) == []


def test_make_chunks_only_whitespace_segments_give_no_chunks() -> None:
    assert run([seg(0, 0, 5, ""), seg(1, 5, 9, "   "), seg(2, 9, 12, "\t\n ")]) == []


def test_make_chunks_skips_empty_segments_at_the_edges() -> None:
    segments = [seg(0, 0, 4, "  "), seg(1, 4, 8, "a b c."), seg(2, 8, 10, " ")]
    chunks = run(segments)
    assert ranges(chunks) == [(1, 1)]
    assert chunks[0].text == "a b c."
    assert (chunks[0].start_s, chunks[0].end_s) == (4.0, 8.0)


def test_make_chunks_single_short_segment_gives_one_stripped_chunk() -> None:
    segments = [seg(3, 12.5, 20.0, "  Ala MA kota.  ")]
    assert run(segments) == [
        ChunkIn(
            start_s=12.5,
            end_s=20.0,
            seg_from=3,
            seg_to=3,
            text="Ala MA kota.",
            text_stem="ala ma kota.",
        )
    ]


def test_make_chunks_joins_unit_texts_with_single_spaces_and_stems_the_result() -> None:
    segments = [seg(0, 0, 3, " One two. "), seg(1, 3, 6, "Three four.\n"), seg(2, 6, 7, "five")]
    chunks = run(segments, stem=lambda t: f"<{t.upper()}>")
    assert len(chunks) == 1
    assert chunks[0].text == "One two. Three four. five"
    assert chunks[0].text_stem == "<ONE TWO. THREE FOUR. FIVE>"


def test_make_chunks_text_does_not_include_context() -> None:
    chunks = run([seg(0, 0, 3, "a b c.")], context="Sesja / plik.avi: ")
    assert chunks[0].text == "a b c."


# --- start_s / end_s ------------------------------------------------------------------


def test_make_chunks_times_come_from_first_and_last_word_when_words_exist() -> None:
    first = seg(
        0,
        10.0,
        20.0,
        "a b c.",
        (Word("a", 10.4, 11.0, 0.9), Word("b", 11.0, 15.0, 0.9), Word("c.", 15.5, 19.0, 0.9)),
    )
    second = seg(1, 20.0, 30.0, "d e.", (Word("d", 20.6, 22.0, 0.9), Word("e.", 22.5, 29.3, 0.9)))
    chunks = run([first, second])
    assert len(chunks) == 1
    assert (chunks[0].start_s, chunks[0].end_s) == (10.4, 29.3)


def test_make_chunks_times_come_from_segments_when_words_are_missing() -> None:
    chunks = run([seg(0, 10.0, 20.0, "a b c."), seg(1, 20.5, 30.0, "d e.")])
    assert len(chunks) == 1
    assert (chunks[0].start_s, chunks[0].end_s) == (10.0, 30.0)


# --- greedy pass: closing at target ------------------------------------------------------


def test_make_chunks_closes_at_sentence_end_once_target_seconds_reached() -> None:
    # 6 s per segment, every one ends a sentence: 42 s < 45 s, 48 s >= 45 s.
    chunks = run(uniform(20, 6.0))
    assert chunks[0].seg_from == 0
    assert chunks[0].seg_to == 7
    assert (chunks[0].start_s, chunks[0].end_s) == (0.0, 48.0)


def test_make_chunks_closes_at_sentence_end_once_target_words_reached() -> None:
    # 1 s, 40 words per segment: 160 words < 180, 200 words >= 180; seconds stay far below.
    chunks = run(uniform(10, 1.0, n_words=40))
    assert chunks[0].seg_to == 4


SENTENCE_ENDS = [".", "?", "!", "…", '."', "?)", "!»", ".”", ".]", "…”"]
NOT_SENTENCE_ENDS = ["", ",", ":", ";", " -", ".x", '"']


@pytest.mark.parametrize("ending", SENTENCE_ENDS)
def test_make_chunks_sentence_end_closes_chunk_after_target(ending: str) -> None:
    # Segment 7 is the first to reach 45 s (48 s); segments 0..6 have no punctuation.
    def end(i: int) -> str:
        return "" if i < 7 else (ending if i == 7 else ".")

    chunks = run(uniform(20, 6.0, ending=end))
    assert chunks[0].seg_to == 7


@pytest.mark.parametrize("ending", NOT_SENTENCE_ENDS)
def test_make_chunks_without_sentence_end_or_pause_chunk_continues_past_target(
    ending: str,
) -> None:
    def end(i: int) -> str:
        return "" if i < 7 else (ending if i == 7 else ".")

    chunks = run(uniform(20, 6.0, ending=end))
    assert chunks[0].seg_to == 8


def test_make_chunks_sentence_end_before_target_does_not_close() -> None:
    chunks = run(uniform(20, 6.0, ending=lambda i: "." if i in (2, 5, 8) else ""))
    assert chunks[0].seg_to == 8


@pytest.mark.parametrize(
    ("gap", "pause_s", "expected_seg_to"),
    [
        (2.0, 1.5, 7),
        (1.5, 1.5, 7),  # "at least pause_s"
        (5.0, 1.5, 7),
        (1.0, 1.5, 8),
        (0.5, 1.5, 8),
        (2.0, 3.0, 8),
    ],
)
def test_make_chunks_pause_closes_chunk_after_target_without_punctuation(
    gap: float, pause_s: float, expected_seg_to: int
) -> None:
    # No punctuation anywhere. Segment 7 ends at 48 s; the pause is before segment 8.
    # Without a close, segment 8 still fits and segment 9 would exceed 60 s.
    segments = uniform(20, 6.0, ending=lambda i: "", gaps={8: gap})
    chunks = run(segments, ChunkingConfig(pause_s=pause_s))
    assert chunks[0].seg_to == expected_seg_to


def test_make_chunks_pause_before_target_does_not_close() -> None:
    segments = uniform(20, 6.0, ending=lambda i: "." if i == 8 else "", gaps={3: 5.0})
    chunks = run(segments)
    # Segments 0..2 end at 18 s, the 5 s pause is before 45 s; first close is at 8 (59 s).
    assert chunks[0].seg_to == 8


# --- greedy pass: hard limits ------------------------------------------------------------


def test_make_chunks_closes_before_unit_that_would_exceed_max_s() -> None:
    # 10 s per segment, no punctuation, no pause: 60 s fits, 70 s would not.
    segments = uniform(12, 10.0, ending=lambda i: "")
    chunks = run(segments)
    assert chunks[0].seg_to == 5
    assert_within_limits(chunks, DEFAULTS)


def test_make_chunks_closes_before_unit_that_would_exceed_max_words() -> None:
    # 100 words per segment: 300 fits, 400 would not; 3 s stay far below target_s.
    segments = uniform(8, 1.0, n_words=100, ending=lambda i: "")
    chunks = run(segments)
    assert chunks[0].seg_to == 2
    assert_within_limits(chunks, DEFAULTS)


def three_per_word(text: str) -> int:
    return 3 * len(text.split())


CONTEXT_15 = " ".join(f"c{i}" for i in range(14)) + " plik.avi: "  # 15 words


@pytest.mark.parametrize(
    ("context", "expected_seg_to"),
    [
        ("", 3),  # 4 x 40 words x 3 = 480 tokens fit, 600 do not
        (CONTEXT_15, 2),  # with 45 context tokens: 405 fit, 525 do not
    ],
    ids=["no_context", "context"],
)
def test_make_chunks_closes_before_unit_that_would_exceed_max_tokens_with_context(
    context: str, expected_seg_to: int
) -> None:
    segments = uniform(12, 1.0, n_words=40, ending=lambda i: "")
    chunks = run(segments, count_tokens=three_per_word, context=context)
    assert chunks[0].seg_to == expected_seg_to
    assert_within_limits(chunks, DEFAULTS, count_tokens=three_per_word, context=context)


# --- overlap -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overlap_s", "expected_seg_from"),
    [
        (0.0, 8),
        (5.0, 8),  # 6 s > 5 s: no unit fits
        (6.0, 7),  # "at most overlap_s"
        (10.0, 7),
        (13.0, 6),
        (20.0, 5),
    ],
)
def test_make_chunks_next_chunk_starts_with_trailing_units_within_overlap(
    overlap_s: float, expected_seg_from: int
) -> None:
    # First chunk is 0..7 (0-48 s); unit k spans 48 - 6k seconds to the chunk end.
    chunks = run(uniform(30, 6.0), ChunkingConfig(overlap_s=overlap_s))
    assert chunks[0].seg_to == 7
    assert chunks[1].seg_from == expected_seg_from


def test_make_chunks_zero_overlap_shares_no_segments() -> None:
    chunks = run(uniform(40, 6.0), ChunkingConfig(overlap_s=0.0))
    assert len(chunks) >= 3
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.seg_from == prev.seg_to + 1


def test_make_chunks_overlap_never_repeats_whole_closed_chunk() -> None:
    # target 10 s: chunk 0..1 (12 s) closes; both units are within 30 s of its end,
    # but the next chunk must advance, so only unit 1 is repeated.
    params = ChunkingConfig(target_s=10.0, overlap_s=30.0)
    chunks = run(uniform(10, 6.0), params)
    assert chunks[0].seg_to == 1
    assert chunks[1].seg_from == 1
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.seg_to > prev.seg_to
        assert nxt.seg_from > prev.seg_from


def test_make_chunks_overlap_units_dropped_from_front_when_next_unit_breaks_limit() -> None:
    # Chunk 0..7 (0-48 s). Overlap 20 s gives units 5,6,7 (30-48 s); with unit 8
    # (48-92 s) that is 62 s > 60, so unit 5 is dropped: 36-92 s = 56 s.
    segments = [*uniform(8, 6.0), seg(8, 48.0, 92.0, words_text(8, 10, "."))]
    chunks = run(segments, ChunkingConfig(overlap_s=20.0))
    assert ranges(chunks) == [(0, 7), (6, 8)]
    assert chunks[1].start_s == 36.0
    assert_within_limits(chunks, DEFAULTS)


# --- splitting of long segments ------------------------------------------------------------


def assert_pieces_of_one_segment(chunks: Sequence[ChunkIn], segment: SegmentRow) -> None:
    assert len(chunks) >= 2
    for c in chunks:
        assert (c.seg_from, c.seg_to) == (segment.idx, segment.idx)
        assert segment.start_s - EPS <= c.start_s < c.end_s <= segment.end_s + EPS
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.start_s > prev.start_s
        assert nxt.end_s > prev.end_s
    # Every word of the segment is in some piece, in order.
    seen = [w for c in chunks for w in c.text.split()]
    assert set(seen) == set(segment.text.split())
    assert chunks[0].text.split()[0] == segment.text.split()[0]
    assert chunks[-1].text.split()[-1] == segment.text.split()[-1]


def test_make_chunks_splits_segment_longer_than_max_s_with_interpolated_times() -> None:
    long = seg(4, 100.0, 250.0, words_text(4, 150))
    chunks = run([long])
    assert_pieces_of_one_segment(chunks, long)
    assert_within_limits(chunks, DEFAULTS)
    assert chunks[0].start_s == pytest.approx(100.0)
    assert chunks[-1].end_s == pytest.approx(250.0)


def test_make_chunks_splits_segment_with_more_than_max_words() -> None:
    long = seg(0, 0.0, 50.0, words_text(0, 700))
    chunks = run([long])
    assert_pieces_of_one_segment(chunks, long)
    assert_within_limits(chunks, DEFAULTS)


def test_make_chunks_splits_segment_over_max_tokens() -> None:
    # 200 words fit max_words, but 600 tokens exceed MAX_TOKENS.
    long = seg(0, 0.0, 20.0, words_text(0, 200))
    chunks = run([long], count_tokens=three_per_word, context=CONTEXT_15)
    assert_pieces_of_one_segment(chunks, long)
    assert_within_limits(chunks, DEFAULTS, count_tokens=three_per_word, context=CONTEXT_15)


def test_make_chunks_split_pieces_take_word_times_when_words_exist() -> None:
    text = words_text(2, 150)
    words = timed_words(text, 0.0, 150.0, inset=0.2)
    long = seg(2, 0.0, 150.0, text, words)
    chunks = run([long])
    assert_pieces_of_one_segment(chunks, long)
    assert_within_limits(chunks, DEFAULTS)
    starts = {w.start_s for w in words}
    ends = {w.end_s for w in words}
    for c in chunks:
        assert c.start_s in starts
        assert c.end_s in ends
    assert chunks[0].start_s == words[0].start_s
    assert chunks[-1].end_s == words[-1].end_s


def test_make_chunks_long_segment_between_normal_ones_is_covered_in_order() -> None:
    segments = [
        seg(0, 0.0, 5.0, words_text(0, 10, ".")),
        seg(1, 5.0, 205.0, words_text(1, 200, ".")),
        seg(2, 205.0, 210.0, words_text(2, 10, ".")),
    ]
    chunks = run(segments)
    assert_within_limits(chunks, DEFAULTS)
    covered = {i for c in chunks for i in range(c.seg_from, c.seg_to + 1)}
    assert covered == {0, 1, 2}
    assert chunks[0].seg_from == 0
    assert chunks[-1].seg_to == 2


# --- short last chunk (ADR-0031) ------------------------------------------------------------


def test_make_chunks_short_tail_is_appended_to_previous_chunk() -> None:
    # Chunk 0..7 (0-48 s) closes; the tail adds only unit 8 (6 s, 10 words) after the
    # overlap; 0-54 s stays within the limits, so there is one chunk.
    segments = uniform(9, 6.0, ending=lambda i: "." if i >= 7 else "")
    chunks = run(segments)
    assert ranges(chunks) == [(0, 8)]
    assert (chunks[0].start_s, chunks[0].end_s) == (0.0, 54.0)
    assert chunks[0].text.split()[-1] == "w8x9."


def test_make_chunks_tail_long_in_seconds_is_not_merged() -> None:
    # New units 8..11 last 24 s >= target_s / 2.
    segments = uniform(12, 6.0, ending=lambda i: "." if i in (7, 11) else "")
    chunks = run(segments)
    assert ranges(chunks) == [(0, 7), (7, 11)]


def test_make_chunks_tail_long_in_words_is_not_merged() -> None:
    # New unit 8 lasts 6 s but holds 100 words >= target_words / 2; appending would fit.
    segments = [
        *uniform(8, 6.0, ending=lambda i: "." if i == 7 else ""),
        seg(8, 48.0, 54.0, words_text(8, 100, ".")),
    ]
    chunks = run(segments)
    assert ranges(chunks) == [(0, 7), (7, 8)]


def test_make_chunks_short_tail_rebalanced_when_append_breaks_limit() -> None:
    # Units 0..9 last 6 s, unit 10 lasts 8 s (60-68 s). Greedy: chunk 0..8 (0-54 s)
    # and tail 8..10 whose new units 9,10 last 14 s. Appending gives 68 s > 60 s.
    # Splitting 0..10 after unit 5 gives 0-36 s and (overlap 5) 30-68 s: 36 s vs 38 s,
    # the smallest difference (also when the overlap is not counted: 36 vs 32).
    segments = [
        *uniform(10, 6.0, ending=lambda i: "." if i in (8, 9) else ""),
        seg(10, 60.0, 68.0, words_text(10, 10, ".")),
    ]
    chunks = run(segments)
    assert ranges(chunks) == [(0, 5), (5, 10)]
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 36.0), (30.0, 68.0)]
    assert_within_limits(chunks, DEFAULTS)


def test_make_chunks_short_tail_stays_when_no_split_fits() -> None:
    # Units: a 0-2 s, b 2-52 s, c 52-67 s. Greedy: chunk a+b (0-52 s), no overlap
    # (b alone spans 50 s), tail c (15 s, short). a+b+c = 67 s > 60 s; the only other
    # split, a | b+c, gives 65 s > 60 s. So the short chunk stays.
    segments = [
        seg(0, 0.0, 2.0, words_text(0, 2, ".")),
        seg(1, 2.0, 52.0, words_text(1, 50, ".")),
        seg(2, 52.0, 67.0, words_text(2, 10, ".")),
    ]
    chunks = run(segments)
    assert ranges(chunks) == [(0, 1), (2, 2)]
    assert [(c.start_s, c.end_s) for c in chunks] == [(0.0, 52.0), (52.0, 67.0)]


# --- pinned example (ADR-0031: a behaviour change must raise ALGORITHM) ----------------------

# (idx, start, end, ending); ending None = whitespace-only segment. 10 words each.
PINNED: list[tuple[int, float, float, str | None]] = [
    (0, 0, 6, "."),
    (1, 6, 12, ""),
    (2, 12, 18, "."),
    (3, 18, 24, ""),
    (4, 24, 30, "."),
    (5, 30, 36, ""),
    (6, 36, 42, "."),
    (7, 42, 48, ""),  # 48 s >= target, no sentence end, no pause: continue
    (8, 48, 54, "."),  # close chunk 1 (0-54 s); overlap = unit 8
    (9, 54, 60, ""),
    (10, 60, 66, ""),  # 2 s pause follows, but chunk 2 has only 18 s
    (11, 68, 74, "."),
    (12, 74, 80, None),  # empty: skipped
    (13, 80, 86, ""),  # 2 s pause follows, chunk 2 has 38 s
    (14, 88, 94, ""),  # 46 s, 2 s pause follows: close chunk 2 (48-94 s); overlap = 14
    (15, 96, 102, ""),
    (16, 102, 108, "?)"),
    (17, 108, 114, ""),
    (18, 114, 120, "!"),
    (19, 120, 126, "…"),  # 38 s: below target
    (20, 126, 134, '."'),  # 46 s: close chunk 3 (88-134 s); overlap = 20
    (21, 134, 140, "."),  # short tail (6 s): appended to chunk 3 (88-140 s = 52 s)
]


def pinned_segments() -> list[SegmentRow]:
    return [
        seg(i, s, e, "   " if ending is None else words_text(i, 10, ending))
        for i, s, e, ending in PINNED
    ]


def test_make_chunks_pinned_example_with_defaults() -> None:
    chunks = run(pinned_segments())
    assert [(c.seg_from, c.seg_to, c.start_s, c.end_s) for c in chunks] == [
        (0, 8, 0.0, 54.0),
        (8, 14, 48.0, 94.0),
        (14, 21, 88.0, 140.0),
    ]
    assert "w12" not in chunks[1].text
    assert chunks[1].text.split()[0] == "w8x0"
    assert len(chunks[1].text.split()) == 60  # units 8,9,10,11,13,14


def test_make_chunks_pinned_example_report_is_clean() -> None:
    segments = pinned_segments()
    chunks = run(segments)
    report = chunk_report(chunks, segments, DEFAULTS, count_tokens=count_words, context="")
    assert report.uncovered == ()
    assert report.violations == 0
    assert report.chunks == 3


# --- property: invariants on generated transcripts -------------------------------------------

ENDINGS = ["", "", "", ".", "?", "!", "…", '."', "?)", ",", ":"]


@st.composite
def transcripts(draw: st.DrawFn) -> list[SegmentRow]:
    n = draw(st.integers(0, 40))
    t = draw(st.integers(0, 1000)) / 10
    out: list[SegmentRow] = []
    for i in range(n):
        t += draw(st.sampled_from([0.0, 0.0, 0.2, 1.0, 1.5, 2.5, 12.0]))
        if out and draw(st.integers(0, 4)) == 0:
            # segments may overlap: only segment starts are non-decreasing upstream
            back = draw(st.sampled_from([0.3, 2.0, 8.0]))
            t = max(out[-1].start_s, t - back)
        if draw(st.integers(0, 9)) == 0:
            dur = draw(st.integers(1, 50)) / 10
            out.append(seg(i, t, t + dur, draw(st.sampled_from(["", "  "]))))
            t += dur
            continue
        n_words = draw(st.integers(1, 60))
        per_word = draw(st.integers(1, 100)) / 20  # 0.05 .. 5 s: one word never exceeds max_s
        dur = round(n_words * per_word, 2)
        text = words_text(i, n_words, draw(st.sampled_from(ENDINGS)))
        inset = per_word * draw(st.sampled_from([0.1, 0.45]))  # 0.45: first word starts late
        words = timed_words(text, t, t + dur, inset=inset) if draw(st.booleans()) else None
        out.append(seg(i, t, t + dur, text, words))
        t += dur
    return out


@st.composite
def chunking_params(draw: st.DrawFn) -> ChunkingConfig:
    target_s = draw(st.integers(20, 240)) / 2
    max_s = draw(st.integers(math.ceil(target_s * 2), 360)) / 2
    overlap_s = draw(st.integers(0, math.floor(target_s))) / 2  # <= target_s / 2
    target_words = draw(st.integers(30, 400))
    max_words = draw(st.integers(target_words, 500))
    pause_s = draw(st.integers(3, 100)) / 10
    return ChunkingConfig(
        target_s=target_s,
        target_words=target_words,
        max_s=max_s,
        max_words=max_words,
        overlap_s=overlap_s,
        pause_s=pause_s,
        context_prefix=draw(st.booleans()),
    )


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    segments=transcripts(),
    params=chunking_params(),
    per_word=st.sampled_from([1, 2, 3]),
    context=st.sampled_from(["", "Sesja 1 / plik.avi: "]),
)
def test_make_chunks_invariants_hold_on_generated_transcripts(
    segments: list[SegmentRow], params: ChunkingConfig, per_word: int, context: str
) -> None:
    def count_tokens(text: str) -> int:
        return per_word * len(text.split()) + 2  # special tokens

    chunks = run(segments, params, count_tokens=count_tokens, context=context)

    non_empty = [s.idx for s in segments if s.text.strip()]
    if not non_empty:
        assert chunks == []
        return
    assert chunks

    assert_within_limits(chunks, params, count_tokens=count_tokens, context=context)
    covered = {i for c in chunks for i in range(c.seg_from, c.seg_to + 1)}
    assert set(non_empty) <= covered
    for c in chunks:
        assert c.text == c.text.strip()
        assert c.text
        assert c.text_stem == c.text.lower()
        assert c.seg_from <= c.seg_to
        assert c.start_s <= c.end_s
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.seg_from >= prev.seg_from
        assert nxt.start_s >= prev.start_s
        assert nxt.seg_to > prev.seg_to or (
            nxt.seg_to == prev.seg_to and nxt.start_s > prev.start_s
        )

    report = chunk_report(chunks, segments, params, count_tokens=count_tokens, context=context)
    assert report.uncovered == ()
    assert report.violations == 0
    assert report.chunks == len(chunks)


# --- chunk_report -----------------------------------------------------------------------------


def report_segments() -> list[SegmentRow]:
    return [
        seg(0, 0.0, 10.0, words_text(0, 10)),
        seg(1, 10.0, 25.0, words_text(1, 10, ".")),  # sentence end
        seg(2, 25.0, 30.0, words_text(2, 5)),  # 2 s pause follows
        seg(3, 32.0, 40.0, words_text(3, 8)),  # no sentence end, no pause
        seg(4, 40.0, 60.0, words_text(4, 20)),  # recording end
    ]


def chunk_of(segments: Sequence[SegmentRow], first: int, last: int) -> ChunkIn:
    part = [s for s in segments if first <= s.idx <= last]
    text = " ".join(s.text.strip() for s in part)
    return ChunkIn(part[0].start_s, part[-1].end_s, first, last, text, text.lower())


def report_chunks(segments: Sequence[SegmentRow]) -> list[ChunkIn]:
    # seconds 25, 20, 15, 28; words 20, 15, 13, 28; overlaps 15, 5, 8
    return [
        chunk_of(segments, 0, 1),
        chunk_of(segments, 1, 2),
        chunk_of(segments, 2, 3),
        chunk_of(segments, 3, 4),
    ]


def report_of(
    chunks: Sequence[ChunkIn],
    segments: Sequence[SegmentRow],
    *,
    params: ChunkingConfig = DEFAULTS,
    count_tokens: Callable[[str], int] = count_words,
    context: str = "",
) -> ChunkReport:
    return chunk_report(chunks, segments, params, count_tokens=count_tokens, context=context)


def test_chunk_report_counts_and_stats_on_known_example() -> None:
    segments = report_segments()
    report = report_of(report_chunks(segments), segments, context="S / f: ")
    assert report == ChunkReport(
        chunks=4,
        seconds=Stats(min=15.0, median=20.0, p90=28.0, max=28.0),
        words=Stats(min=13, median=15, p90=28, max=28),
        max_tokens=31,  # 28 words + 3 context words
        short_chunks=2,  # 20 s / 15 words and 15 s / 13 words
        uncovered=(),
        clean_boundaries=0.75,  # sentence end, pause, (not chunk 3), recording end
        overlap_s=Stats(min=5.0, median=8.0, p90=15.0, max=15.0),
        violations=0,
    )


def test_chunk_report_percentiles_use_nearest_rank() -> None:
    # Ten chunks of 1..10 s, one segment each, i words each.
    segments = []
    t = 0.0
    for i in range(1, 11):
        segments.append(seg(i, t, t + i, words_text(i, i, ".")))
        t += i
    chunks = [chunk_of(segments, s.idx, s.idx) for s in segments]
    report = report_of(chunks, segments)
    assert report.seconds == Stats(min=1.0, median=5.0, p90=9.0, max=10.0)
    assert report.words == Stats(min=1, median=5, p90=9, max=10)


def test_chunk_report_without_chunks_has_no_stats() -> None:
    segments = report_segments()
    report = report_of([], segments)
    assert report.chunks == 0
    assert report.seconds is None
    assert report.words is None
    assert report.overlap_s is None
    assert report.violations == 0
    assert report.uncovered == (0, 1, 2, 3, 4)


def test_chunk_report_lists_uncovered_segments() -> None:
    segments = report_segments()
    chunks = [chunk_of(segments, 0, 1), chunk_of(segments, 3, 4)]
    assert report_of(chunks, segments).uncovered == (2,)


def test_chunk_report_empty_segments_are_not_uncovered() -> None:
    segments = [*report_segments(), seg(5, 60.0, 62.0, "  ")]
    chunks = report_chunks(segments)
    assert report_of(chunks, segments).uncovered == ()


@pytest.mark.parametrize(
    ("chunk", "count_tokens"),
    [
        (ChunkIn(0.0, 70.0, 0, 4, words_text(0, 10), ""), count_words),  # 70 s > 60 s
        (ChunkIn(0.0, 30.0, 0, 4, words_text(0, 301), ""), count_words),  # 301 words
        (ChunkIn(0.0, 30.0, 0, 4, words_text(0, 200), ""), three_per_word),  # 600 tokens
    ],
    ids=["max_s", "max_words", "max_tokens"],
)
def test_chunk_report_counts_violations(chunk: ChunkIn, count_tokens: Callable[[str], int]) -> None:
    segments = report_segments()
    ok = chunk_of(segments, 0, 1)
    report = report_of([ok, chunk], segments, count_tokens=count_tokens)
    assert report.violations == 1


# --- review fixes: overlapping segments, canonical zeros ----------------------------------


def test_make_chunks_starts_never_go_back_when_first_word_starts_late() -> None:
    """Segment A [0, 20] with its first word at 5.0, segment B [1, 24] starting at 1.0.

    Both pass the ASR and repository checks (segment starts are non-decreasing), but a
    chunk starting at B's 1.0 after one starting at 5.0 is rejected by ``commit_index``.
    """
    a = seg(0, 0, 20, "alfa beta.", (Word("alfa", 5.0, 6.0, 0.9), Word("beta.", 6.0, 20.0, 0.9)))
    b = seg(1, 1, 24, "gamma delta.", None)
    params = dataclasses.replace(DEFAULTS, target_s=10.0, overlap_s=0.0)
    chunks = run([a, b], params)
    assert [(c.seg_from, c.seg_to) for c in chunks] == [(0, 0), (1, 1)]
    for prev, nxt in itertools.pairwise(chunks):
        assert nxt.start_s >= prev.start_s
    assert all(c.end_s >= c.start_s for c in chunks)


def test_params_json_negative_zero_equals_zero() -> None:
    assert params_json(dataclasses.replace(DEFAULTS, overlap_s=-0.0)) == params_json(
        dataclasses.replace(DEFAULTS, overlap_s=0.0)
    )


def test_params_json_rejects_non_integral_word_counts() -> None:
    with pytest.raises(ValueError, match="target_words"):
        params_json(dataclasses.replace(DEFAULTS, target_words=180.7))  # type: ignore[arg-type]


# --- make_context (LLD §6.3) --------------------------------------------------------------
# Reached through the module attribute, so a missing name fails only these tests.


def count_chars(text: str) -> int:
    """A tokenizer stand-in where every character is one token (no special tokens)."""
    return len(text)


def split_context(context: str) -> tuple[str, str]:
    """`"<session> / <file>: "` -> (session, file); asserts the structure."""
    assert context.endswith(": "), context
    session, sep, file_name = context[:-2].partition(" / ")
    assert sep == " / ", context
    return session, file_name


def assert_shortened(part: str, original: str) -> None:
    assert part.endswith("…"), part
    assert len(part) >= 2, part  # at least one character kept, plus the ellipsis
    assert original.startswith(part[:-1]), (part, original)
    assert len(part) <= len(original), (part, original)


def test_chunking_token_limits_match_lld() -> None:
    assert chunking.MAX_TOKENS == onnx_mod.MAX_LENGTH == 512
    assert chunking.CONTEXT_MAX_TOKENS == 64


@pytest.mark.parametrize(
    ("session", "file_name"),
    [("sesja01", "nagranie_03.avi"), ("Sesja 2", "wykład część 1.mp4"), ("a", "b")],
)
def test_make_context_short_names_give_session_slash_file_colon(
    session: str, file_name: str
) -> None:
    assert chunking.make_context(session, file_name, count_words) == f"{session} / {file_name}: "


def test_make_context_exactly_at_limit_is_not_shortened() -> None:
    session, file_name = "s" * 30, "f" * (chunking.CONTEXT_MAX_TOKENS - 30 - 5)
    expected = f"{session} / {file_name}: "
    assert len(expected) == chunking.CONTEXT_MAX_TOKENS
    assert chunking.make_context(session, file_name, count_chars) == expected


def test_make_context_shortens_only_the_longer_name_when_that_suffices() -> None:
    session, file_name = "sesja_" + "x" * 120, "plik.avi"
    result = chunking.make_context(session, file_name, count_chars)
    assert count_chars(result) <= chunking.CONTEXT_MAX_TOKENS
    s, f = split_context(result)
    assert f == file_name
    assert_shortened(s, session)


def test_make_context_shortens_long_file_name_when_it_is_the_longer() -> None:
    session, file_name = "sesja01", "nagranie_" + "y" * 150 + ".avi"
    result = chunking.make_context(session, file_name, count_chars)
    assert count_chars(result) <= chunking.CONTEXT_MAX_TOKENS
    s, f = split_context(result)
    assert s == session
    assert_shortened(f, file_name)


def test_make_context_shortens_both_long_names_evenly() -> None:
    session, file_name = "s" * 100, "f" * 90
    result = chunking.make_context(session, file_name, count_chars)
    assert count_chars(result) <= chunking.CONTEXT_MAX_TOKENS
    s, f = split_context(result)
    assert_shortened(s, session)
    assert_shortened(f, file_name)
    assert abs(len(s) - len(f)) <= 1  # the longer one is always shortened next


def test_make_context_shortens_no_more_than_needed() -> None:
    result = chunking.make_context("s" * 100, "f" * 90, count_chars)
    assert count_chars(result) >= chunking.CONTEXT_MAX_TOKENS - 2


def test_make_context_counts_with_the_passed_counter() -> None:
    """Few words but many characters: fits by words, so a word counter keeps the names."""
    session, file_name = "s" * 100, "f" * 90
    assert chunking.make_context(session, file_name, count_words) == f"{session} / {file_name}: "
    seen: list[str] = []

    def recording(text: str) -> int:
        seen.append(text)
        return count_chars(text)

    result = chunking.make_context(session, file_name, recording)
    assert result != f"{session} / {file_name}: "
    assert seen
    assert result in seen  # the returned context was checked with the given counter


def test_make_context_keeps_one_character_of_each_name_when_nothing_fits() -> None:
    session, file_name = "Sesja_długa", "Plik_długi.avi"
    result = chunking.make_context(session, file_name, lambda _text: 10_000)
    s, f = split_context(result)
    assert s in (session[0], session[0] + "…")
    assert f in (file_name[0], file_name[0] + "…")


def test_make_context_shortens_names_with_polish_letters_by_characters() -> None:
    session, file_name = "Ćwiczenia_źródła_" * 6, "żółć_" * 20 + ".avi"
    result = chunking.make_context(session, file_name, count_chars)
    assert count_chars(result) <= chunking.CONTEXT_MAX_TOKENS
    s, f = split_context(result)
    assert_shortened(s, session)
    assert_shortened(f, file_name)
