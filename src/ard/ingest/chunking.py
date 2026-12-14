"""Chunking of transcript segments for stage B (LLD §6.3; HLD §6.4, ADR-0026, ADR-0031).

Pure functions: the embedding tokenizer and the lemmatizer are passed in, so the module
needs no models or database.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from ard.core.config import ChunkingConfig
from ard.core.db.types import ChunkIn, SegmentRow
from ard.core.models.onnx import MAX_LENGTH
from ard.core.paths import RelPath, session_of

__all__ = [
    "ALGORITHM",
    "CONTEXT_MAX_TOKENS",
    "MAX_TOKENS",
    "ChunkMeasures",
    "ChunkReport",
    "Stats",
    "chunk_report",
    "context_of",
    "make_chunks",
    "make_context",
    "measure_chunks",
    "params_json",
    "summarize",
]

ALGORITHM = 1  # raised by hand whenever the chunking behaviour changes (ADR-0031)
MAX_TOKENS = MAX_LENGTH  # embedding model limit, including the context and the special tokens
CONTEXT_MAX_TOKENS = 64  # the context prefix never takes more of the budget

_SENTENCE_END = re.compile(r"[.?!…][\"”»)\]]*$")


def params_json(params: ChunkingConfig) -> str:
    """Canonical JSON of the parameters plus the algorithm version (recordings.chunking_params)."""
    data = dataclasses.asdict(params)
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, float | int):
            continue
        if isinstance(getattr(ChunkingConfig(), key), int):
            if not float(value).is_integer():
                raise ValueError(f"{key} must be a whole number, got {value!r}")
            data[key] = int(value)
        else:
            data[key] = float(value) + 0.0  # -0.0 -> 0.0
    data["algorithm"] = ALGORITHM
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def make_context(session: str, file_name: str, count_tokens: Callable[[str], int]) -> str:
    """``"<session> / <file_name>: "``, names shortened until it fits CONTEXT_MAX_TOKENS."""
    names = [session, file_name]

    def build() -> str:
        return f"{names[0]} / {names[1]}: "

    while count_tokens(build()) > CONTEXT_MAX_TOKENS:
        bare = [n.removesuffix("…") for n in names]
        longer = 0 if len(bare[0]) >= len(bare[1]) else 1
        if len(bare[longer]) <= 1:
            longer = 1 - longer
            if len(bare[longer]) <= 1:
                break  # both at one character: nothing left to shorten
        names[longer] = bare[longer][:-1] + "…"
    return build()


def context_of(rel: RelPath, params: ChunkingConfig, count_tokens: Callable[[str], int]) -> str:
    """The context of a recording's chunks; empty when ``context_prefix`` is off."""
    if not params.context_prefix:
        return ""
    return make_context(session_of(rel), rel.rpartition("/")[2], count_tokens)


@dataclass(frozen=True)
class _Unit:
    """A segment, or a piece of one that broke a hard limit on its own."""

    idx: int
    start_s: float
    end_s: float
    text: str
    n_words: int


class _Chunker:
    def __init__(
        self, params: ChunkingConfig, count_tokens: Callable[[str], int], context: str
    ) -> None:
        self.p = params
        self.count_tokens = count_tokens
        self.context = context

    # --- limits -------------------------------------------------------------------

    def fits(self, units: Sequence[_Unit]) -> bool:
        if units[-1].end_s - units[0].start_s > self.p.max_s:
            return False
        if sum(u.n_words for u in units) > self.p.max_words:
            return False
        return self.count_tokens(self.context + _text(units)) <= MAX_TOKENS

    def reached_target(self, units: Sequence[_Unit]) -> bool:
        duration = units[-1].end_s - units[0].start_s
        words = sum(u.n_words for u in units)
        return duration >= self.p.target_s or words >= self.p.target_words

    def overlap_of(self, closed: Sequence[_Unit]) -> list[_Unit]:
        """Trailing whole units within overlap_s of the chunk end; never all of them."""
        end = closed[-1].end_s
        taken: list[_Unit] = []
        for unit in reversed(closed[1:]):
            if end - unit.start_s > self.p.overlap_s:
                break
            taken.append(unit)
        taken.reverse()
        return taken

    # --- units --------------------------------------------------------------------

    def units(self, segments: Sequence[SegmentRow]) -> list[_Unit]:
        out: list[_Unit] = []
        floor = -math.inf  # unit starts never go back (commit_index rejects that)
        for seg in sorted(segments, key=lambda s: s.idx):
            text = seg.text.strip()
            if not text:
                continue
            words = [w for w in (seg.words or ()) if w.text.strip()]
            start = max(words[0].start_s if words else seg.start_s, floor)
            end = max(words[-1].end_s if words else seg.end_s, start)
            unit = _Unit(seg.idx, start, end, text, len(text.split()))
            pieces = [unit] if self.fits([unit]) else self.split(seg, text, floor)
            out.extend(pieces)
            floor = pieces[-1].start_s
        return out

    def split(self, seg: SegmentRow, text: str, floor: float) -> list[_Unit]:
        """Pieces of one over-limit segment at word boundaries, each within the limits."""
        timed = [(w.text.strip(), w.start_s, w.end_s) for w in (seg.words or ()) if w.text.strip()]
        if not timed:
            tokens = text.split()
            n = len(tokens)
            span = seg.end_s - seg.start_s
            timed = [
                (t, seg.start_s + span * k / n, seg.start_s + span * (k + 1) / n)
                for k, t in enumerate(tokens)
            ]
            timed[-1] = (timed[-1][0], timed[-1][1], seg.end_s)
        timed = _monotone(timed, floor)
        pieces: list[_Unit] = []
        current: list[tuple[str, float, float]] = []
        for word in timed:
            if current and not self.fits([_piece(seg.idx, [*current, word])]):
                pieces.append(_piece(seg.idx, current))
                current = []
            current.append(word)
        pieces.append(_piece(seg.idx, current))
        return pieces

    # --- chunks -------------------------------------------------------------------

    def chunk(self, units: list[_Unit]) -> list[list[_Unit]]:
        chunks: list[list[_Unit]] = []
        overlaps: list[int] = []  # leading overlap units per chunk
        current: list[_Unit] = []
        n_overlap = 0

        def close() -> None:
            nonlocal current, n_overlap
            chunks.append(current)
            overlaps.append(n_overlap)
            current = self.overlap_of(current)
            n_overlap = len(current)

        for i, unit in enumerate(units):
            if current and not self.fits([*current, unit]):
                if len(current) > n_overlap:
                    close()
                while current and not self.fits([*current, unit]):
                    current.pop(0)
                    n_overlap -= 1
            current.append(unit)
            nxt = units[i + 1] if i + 1 < len(units) else None
            pause = nxt is not None and nxt.start_s - unit.end_s >= self.p.pause_s
            if self.reached_target(current) and (_ends_sentence(unit.text) or pause):
                close()
        if len(current) > n_overlap:
            chunks.append(current)
            overlaps.append(n_overlap)
        self.fix_short_tail(chunks, overlaps)
        return chunks

    def fix_short_tail(self, chunks: list[list[_Unit]], overlaps: list[int]) -> None:
        """ADR-0031: append a short last chunk to the previous one, or rebalance the two."""
        if len(chunks) < 2:
            return
        new = chunks[-1][overlaps[-1] :]
        duration = new[-1].end_s - new[0].start_s
        words = sum(u.n_words for u in new)
        if duration >= self.p.target_s / 2 or words >= self.p.target_words / 2:
            return
        combined = [*chunks[-2], *new]
        if self.fits(combined):
            chunks[-2:] = [combined]
            return
        best: tuple[float, list[_Unit], list[_Unit]] | None = None
        for k in range(overlaps[-2] + 1, len(combined)):
            first = combined[:k]
            second_new = combined[k:]
            second = [*self.overlap_of(first), *second_new]
            while len(second) > len(second_new) and not self.fits(second):
                second.pop(0)
            if not self.fits(first) or not self.fits(second):
                continue
            diff = abs(
                (first[-1].end_s - first[0].start_s) - (second[-1].end_s - second[0].start_s)
            )
            if best is None or diff < best[0]:
                best = (diff, first, second)
        if best is not None:
            chunks[-2:] = [best[1], best[2]]


def _monotone(
    words: list[tuple[str, float, float]], floor: float
) -> list[tuple[str, float, float]]:
    """Word starts made non-decreasing from ``floor``, each end no earlier than its start."""
    out: list[tuple[str, float, float]] = []
    for text, start, end in words:
        floor = max(start, floor)
        out.append((text, floor, max(end, floor)))
    return out


def _piece(idx: int, words: Sequence[tuple[str, float, float]]) -> _Unit:
    return _Unit(idx, words[0][1], words[-1][2], " ".join(w[0] for w in words), len(words))


def _text(units: Sequence[_Unit]) -> str:
    return " ".join(u.text for u in units)


def _ends_sentence(text: str) -> bool:
    return _SENTENCE_END.search(text) is not None


def make_chunks(
    segments: Sequence[SegmentRow],
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int],
    stem: Callable[[str], str],
    context: str,
) -> list[ChunkIn]:
    """Chunks of one recording's segments (LLD §6.3)."""
    chunker = _Chunker(params, count_tokens, context)
    out: list[ChunkIn] = []
    for units in chunker.chunk(chunker.units(segments)):
        text = _text(units)
        out.append(
            ChunkIn(
                start_s=units[0].start_s,
                end_s=units[-1].end_s,
                seg_from=units[0].idx,
                seg_to=units[-1].idx,
                text=text,
                text_stem=stem(text),
            )
        )
    return out


# --- quality report ---------------------------------------------------------------


@dataclass(frozen=True)
class Stats:
    min: float
    median: float
    p90: float
    max: float


@dataclass(frozen=True)
class ChunkReport:
    chunks: int
    seconds: Stats | None  # None when there are no chunks
    words: Stats | None
    max_tokens: int  # of context + text
    short_chunks: int  # under half of target_s and of target_words
    uncovered: tuple[int, ...]  # segment idx values in no chunk (must be empty)
    clean_boundaries: float  # share of chunk ends at a sentence end, a pause or the end
    overlap_s: Stats | None  # actual overlap per boundary (seconds)
    violations: int  # chunks over max_s, max_words or MAX_TOKENS (must be 0)


def _rank(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile of sorted values."""
    return values[max(0, math.ceil(p * len(values)) - 1)]


def _stats(values: Sequence[float]) -> Stats | None:
    if not values:
        return None
    v = sorted(values)
    return Stats(min=v[0], median=_rank(v, 0.5), p90=_rank(v, 0.9), max=v[-1])


@dataclass(frozen=True)
class ChunkMeasures:
    """Raw values of one recording, so that several can be summarized together."""

    seconds: tuple[float, ...]
    words: tuple[int, ...]
    max_tokens: int
    short: int
    uncovered: tuple[int, ...]
    clean: int
    overlaps: tuple[float, ...]
    violations: int


def summarize(parts: Iterable[ChunkMeasures]) -> ChunkReport:
    """One report over the chunks of several recordings (``uncovered`` is concatenated)."""
    parts = list(parts)
    chunks = sum(len(p.seconds) for p in parts)
    return ChunkReport(
        chunks=chunks,
        seconds=_stats([s for p in parts for s in p.seconds]),
        words=_stats([float(w) for p in parts for w in p.words]),
        max_tokens=max((p.max_tokens for p in parts), default=0),
        short_chunks=sum(p.short for p in parts),
        uncovered=tuple(idx for p in parts for idx in p.uncovered),
        clean_boundaries=sum(p.clean for p in parts) / chunks if chunks else 0.0,
        overlap_s=_stats([o for p in parts for o in p.overlaps]),
        violations=sum(p.violations for p in parts),
    )


def chunk_report(
    chunks: Sequence[ChunkIn],
    segments: Sequence[SegmentRow],
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int],
    context: str,
) -> ChunkReport:
    """The chunk-quality checks (LLD §6.3), recomputed from the chunks and segments."""
    return summarize(
        [measure_chunks(chunks, segments, params, count_tokens=count_tokens, context=context)]
    )


def measure_chunks(
    chunks: Sequence[ChunkIn],
    segments: Sequence[SegmentRow],
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int],
    context: str,
) -> ChunkMeasures:
    seconds = [c.end_s - c.start_s for c in chunks]
    words = [len(c.text.split()) for c in chunks]
    tokens = [count_tokens(context + c.text) for c in chunks]
    short = sum(
        1
        for s, w in zip(seconds, words, strict=True)
        if s < params.target_s / 2 and w < params.target_words / 2
    )
    violations = sum(
        1
        for s, w, t in zip(seconds, words, tokens, strict=True)
        if s > params.max_s or w > params.max_words or t > MAX_TOKENS
    )

    spoken = sorted((s for s in segments if s.text.strip()), key=lambda s: s.idx)
    uncovered = tuple(
        s.idx for s in spoken if not any(c.seg_from <= s.idx <= c.seg_to for c in chunks)
    )

    by_idx = {s.idx: i for i, s in enumerate(spoken)}
    clean = 0
    for c in chunks:
        i = by_idx.get(c.seg_to)
        if i is None:
            continue
        seg = spoken[i]
        seg_words = [w for w in (seg.words or ()) if w.text.strip()]
        seg_end = seg_words[-1].end_s if seg_words else seg.end_s
        if abs(c.end_s - seg_end) > 1e-6:
            continue  # ends inside a split segment
        if i + 1 == len(spoken) or _ends_sentence(seg.text.strip()):
            clean += 1
            continue
        nxt = spoken[i + 1]
        nxt_words = [w for w in (nxt.words or ()) if w.text.strip()]
        nxt_start = nxt_words[0].start_s if nxt_words else nxt.start_s
        if nxt_start - seg_end >= params.pause_s:
            clean += 1

    overlaps = [max(0.0, a.end_s - b.start_s) for a, b in itertools.pairwise(chunks)]
    return ChunkMeasures(
        seconds=tuple(seconds),
        words=tuple(words),
        max_tokens=max(tokens, default=0),
        short=short,
        uncovered=uncovered,
        clean=clean,
        overlaps=tuple(overlaps),
        violations=violations,
    )
