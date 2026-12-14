"""ASR with faster-whisper and the hallucination filter; LLD §6.2, HLD §6.3, ADR-0004.

``transcribe`` drives any ``AsrEngine`` (``WhisperEngine`` or a test fake): it checks the
cancel flag before every segment, halves the batch size on CUDA out-of-memory and
filters the output so that ``commit_transcription`` always accepts it.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from ard.core.db.types import SegmentIn, Word
from ard.core.errors import (
    AsrFailed,
    GpuFailure,
    IngestCancelled,
    ModelInitFailed,
    ModelMissing,
    OutOfMemory,
)
from ard.ingest.audio import AudioPart

__all__ = [
    "ALWAYS_DROP",
    "BEAM_SIZE",
    "CREDIT_LABELS",
    "LANGUAGE",
    "SILENCE_ONLY",
    "VAD_PARAMETERS",
    "AsrEngine",
    "CancelFlag",
    "FilterReport",
    "RawSegment",
    "Transcript",
    "WhisperEngine",
    "filter_segments",
    "is_out_of_memory",
    "transcribe",
    "transcribe_parts",
]

log = logging.getLogger(__name__)

LANGUAGE = "pl"
BEAM_SIZE = 5
VAD_PARAMETERS = {"min_silence_duration_ms": 500}

NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0
SILENCE_PHRASE_NO_SPEECH = 0.3
LOOP_MIN_REPEATS = 4
LOOP_MAX_NGRAM = 6
SEGMENT_REPEAT_LIMIT = 2  # the third identical consecutive segment is dropped
CREDIT_TAIL_WORDS = 6  # a credit phrase or label is followed by at most this many words

# Folded (ASCII, casefold, no punctuation) phrases never said in a lecture: subtitle and
# video credits that Whisper produces from silence or music.
ALWAYS_DROP: tuple[str, ...] = (
    "napisy wykonane przez",
    "napisy stworzone przez spolecznosc amara org",
    "napisy stworzone przez",
    "napisy przygotowane przez",
    "subskrybuj",
    "subskrybujcie",
    "zasubskrybuj",
    "zostaw lapke",
    "dzieki za obejrzenie",
    "dziekuje za obejrzenie",
)
# Credit labels dropped only when followed by a colon ("Tłumaczenie: …"); without it they
# can open a real sentence ("Tłumaczenie maszynowe …").
CREDIT_LABELS: tuple[str, ...] = ("tlumaczenie", "napisy")
# Phrases that can be said for real; dropped only when the segment is likely silence.
SILENCE_ONLY: tuple[str, ...] = (
    "dziekuje za uwage",
    "dziekuje",
    "dziekuje bardzo",
    "do zobaczenia",
    "dzien dobry",
    "tlumaczenie",  # a credit only as a whole segment; "Tłumaczenie …" can open a sentence
)


# Host RAM: MKL in CTranslate2, the C++ runtimes, ONNX Runtime on the CPU (the VAD).
_HOST_OOM_MARKERS = ("failed to allocate memory", "bad allocation", "bad_alloc")
_OOM_MARKERS = ("out of memory", "alloc_failed", "cudaerrormemoryallocation")
_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json")


class CancelFlag(Protocol):
    """``threading.Event`` or ``multiprocessing.Event``."""

    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class RawSegment:
    """One segment as the engine yields it, before filtering."""

    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...]
    avg_logprob: float
    no_speech_prob: float


class AsrEngine(Protocol):
    name: str  # stored as recordings.asr_model, e.g. "large-v3/cuda/float16"
    device: Literal["cuda", "cpu"]

    def segments(
        self,
        samples: npt.NDArray[np.float32],
        *,
        batch_size: int,
        hotwords: str | None,
        initial_prompt: str | None,
    ) -> Iterator[RawSegment]: ...


@dataclass(frozen=True)
class FilterReport:
    dropped: dict[str, int] = field(default_factory=dict)  # reason -> count (non-zero only)
    collapsed: int = 0
    dropped_segments: tuple[RawSegment, ...] = ()  # for evaluation only, never stored
    collapsed_segments: tuple[RawSegment, ...] = ()  # originals of shortened segments, likewise


@dataclass(frozen=True)
class Transcript:
    segments: tuple[SegmentIn, ...]
    report: FilterReport
    batch_size: int
    asr_model: str


# --- transcribe ---------------------------------------------------------------------------


def transcribe(
    engine: AsrEngine,
    samples: npt.NDArray[np.float32],
    *,
    batch_size: int,
    hotwords: str | None = None,
    initial_prompt: str | None = None,
    cancel: CancelFlag | None = None,
    on_batch_reduced: Callable[[int], None] | None = None,
) -> Transcript:
    """``transcribe_parts`` for audio that is one part."""
    return transcribe_parts(
        engine,
        [AudioPart(samples, 0.0, last=True)],
        batch_size=batch_size,
        hotwords=hotwords,
        initial_prompt=initial_prompt,
        cancel=cancel,
        on_batch_reduced=on_batch_reduced,
    )


def transcribe_parts(
    engine: AsrEngine,
    parts: Iterable[AudioPart],
    *,
    batch_size: int,
    hotwords: str | None = None,
    initial_prompt: str | None = None,
    cancel: CancelFlag | None = None,
    on_batch_reduced: Callable[[int], None] | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> Transcript:
    """One transcript of a recording given in parts (LLD §6.2 "ASR", ADR-0032).

    Out-of-memory restarts the current part with half the batch size (ADR-0004), which
    stays for the following parts. Errors raised by ``parts`` and the callbacks pass
    through unchanged. ``on_progress`` gets the end of every segment, in seconds.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    raw: list[RawSegment] = []
    iterator = iter(parts)
    while (part := next(iterator, None)) is not None:
        samples, start_s = [part.samples], part.start_s
        del part  # neither the next part nor a kept error may find the audio still in use
        report_end = None if on_progress is None else _end_reporter(on_progress, start_s)
        segments, batch_size = _transcribe_part(
            engine,
            samples.pop(),
            batch_size,
            hotwords,
            initial_prompt,
            cancel,
            on_batch_reduced,
            report_end,
        )
        raw.extend(_shifted(s, start_s) for s in segments)
    kept, report = filter_segments(raw)
    if report.dropped or report.collapsed:
        log.info("hallucination filter: dropped %s, collapsed %d", report.dropped, report.collapsed)
    return Transcript(tuple(kept), report, batch_size, engine.name)


class _CallbackFailed(Exception):
    """Carries an error of a caller's callback past the mapping of the engine's errors."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


def _end_reporter(
    on_progress: Callable[[float], None], offset: float
) -> Callable[[RawSegment], None]:
    def report(segment: RawSegment) -> None:
        if math.isfinite(segment.end_s):
            on_progress(segment.end_s + offset)

    return report


def _transcribe_part(
    engine: AsrEngine,
    samples: npt.NDArray[np.float32],
    batch_size: int,
    hotwords: str | None,
    initial_prompt: str | None,
    cancel: CancelFlag | None,
    on_batch_reduced: Callable[[int], None] | None,
    on_segment: Callable[[RawSegment], None] | None,
) -> tuple[list[RawSegment], int]:
    """The engine's segments and the batch size that worked.

    Errors are raised outside ``except`` blocks: a context would keep the frames of the
    engine, and with them the audio, alive as long as the error is kept.
    """
    while True:
        error: BaseException
        try:
            segments = _collect(
                engine, samples, batch_size, hotwords, initial_prompt, cancel, on_segment
            )
            return segments, batch_size
        except IngestCancelled as exc:
            error = IngestCancelled(str(exc))
        except _CallbackFailed as exc:
            error = exc.error
        except MemoryError as exc:  # host RAM: a smaller batch does not help (ADR-0030)
            error = OutOfMemory(f"ASR ran out of host memory: {exc}")
        except RuntimeError as exc:
            host = _is_host_out_of_memory(exc)
            if is_out_of_memory(exc) and not host and batch_size > 1:
                batch_size //= 2
                log.warning("ASR out of memory; retrying with batch size %d", batch_size)
                if on_batch_reduced is not None:
                    on_batch_reduced(batch_size)
                continue
            if host or (is_out_of_memory(exc) and engine.device == "cpu"):
                error = OutOfMemory(f"ASR ran out of host memory: {exc}")
            elif engine.device == "cuda":
                error = GpuFailure(f"ASR failed on the GPU: {exc}")
            else:
                error = AsrFailed(f"ASR failed: {exc}")
        except Exception as exc:  # bad input or a library bug: only this recording fails
            if _is_host_out_of_memory(exc):  # the VAD: ONNX Runtime on the CPU
                error = OutOfMemory(f"ASR ran out of host memory: {exc}")
            else:
                error = AsrFailed(f"ASR failed: {type(exc).__name__}: {exc}")
        del samples
        raise error


def _shifted(seg: RawSegment, offset: float) -> RawSegment:
    """``seg`` in the recording's time; invalid times stay invalid for the filter."""
    if offset == 0 or not (_finite_nonneg(seg.start_s) and _finite_nonneg(seg.end_s)):
        return seg if offset == 0 else replace(seg, start_s=math.nan)
    return replace(
        seg,
        start_s=seg.start_s + offset,
        end_s=seg.end_s + offset,
        words=tuple(
            replace(w, start_s=w.start_s + offset, end_s=w.end_s + offset) for w in seg.words
        ),
    )


def _collect(
    engine: AsrEngine,
    samples: npt.NDArray[np.float32],
    batch_size: int,
    hotwords: str | None,
    initial_prompt: str | None,
    cancel: CancelFlag | None,
    on_segment: Callable[[RawSegment], None] | None,
) -> list[RawSegment]:
    out: list[RawSegment] = []
    stream = engine.segments(
        samples, batch_size=batch_size, hotwords=hotwords, initial_prompt=initial_prompt
    )
    del samples  # a kept traceback must not hold the audio
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise IngestCancelled("cancelled during ASR")
            try:
                segment = next(stream)
            except StopIteration:
                return out
            out.append(segment)
            if on_segment is not None:
                try:
                    on_segment(segment)
                except BaseException as exc:
                    raise _CallbackFailed(exc) from None
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()


def _is_host_out_of_memory(exc: BaseException) -> bool:
    message = str(exc).casefold()
    return any(marker in message for marker in _HOST_OOM_MARKERS)


def is_out_of_memory(exc: BaseException) -> bool:
    """A CUDA out-of-memory error from the engine (CTranslate2, cuBLAS, cuDNN)."""
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).casefold()
    return any(marker in message for marker in _OOM_MARKERS)


# --- filter -------------------------------------------------------------------------------


def filter_segments(raw: Sequence[RawSegment]) -> tuple[list[SegmentIn], FilterReport]:
    """Sanitize and filter engine output (LLD §6.2 "ASR", rules 1 to 7 in order)."""
    kept: list[SegmentIn] = []
    dropped: dict[str, int] = {}
    dropped_segments: list[RawSegment] = []
    collapsed_segments: list[RawSegment] = []
    collapsed = 0
    previous_start = 0.0
    last_folded: str | None = None
    repeats = 0

    def drop(reason: str, seg: RawSegment) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1
        dropped_segments.append(seg)

    for seg in raw:
        if not (_finite_nonneg(seg.start_s) and _finite_nonneg(seg.end_s)):
            drop("invalid", seg)
            continue
        text = unicodedata.normalize("NFC", seg.text).strip()
        folded = _fold(text)
        no_speech = _finite_or(seg.no_speech_prob, 0.0)
        logprob = _finite_or(seg.avg_logprob, 0.0)
        if no_speech > NO_SPEECH_PROB and logprob < LOW_LOGPROB:
            drop("no_speech", seg)
            continue
        if _credit_phrase(folded) or _credit_label(text):
            drop("phrase", seg)
            continue
        if folded in SILENCE_ONLY and no_speech > SILENCE_PHRASE_NO_SPEECH:
            drop("phrase_in_silence", seg)
            continue

        start = max(seg.start_s, previous_start)
        end = max(seg.end_s, start)
        words = _clean_words(seg.words, start, end)
        text, words, was_collapsed = _collapse_loops(text, words)
        if was_collapsed:
            collapsed += 1
            collapsed_segments.append(seg)
        if not text:
            drop("empty", seg)
            continue
        folded = _fold(text)
        repeats = repeats + 1 if folded == last_folded else 1
        last_folded = folded
        if repeats > SEGMENT_REPEAT_LIMIT:
            drop("repeated_segment", seg)
            continue
        kept.append(SegmentIn(start, end, text, words))
        previous_start = start
    report = FilterReport(
        dict(dropped), collapsed, tuple(dropped_segments), tuple(collapsed_segments)
    )
    return kept, report


def _credit_phrase(folded: str) -> bool:
    """A credit phrase opening a short segment; a long one is real speech (whole VAD chunks)."""
    for phrase in ALWAYS_DROP:
        if folded == phrase or folded.startswith(phrase + " "):
            return len(folded.split()) <= len(phrase.split()) + CREDIT_TAIL_WORDS
    return False


def _credit_label(text: str) -> bool:
    head, colon, tail = text.partition(":")
    return (
        bool(colon)
        and _fold(head) in CREDIT_LABELS
        and len(_fold(tail).split()) <= CREDIT_TAIL_WORDS
    )


def _finite_nonneg(value: float) -> bool:
    return math.isfinite(value) and value >= 0


def _finite_or(value: float, default: float) -> float:
    return value if math.isfinite(value) else default


def _clean_words(words: Sequence[Word], start: float, end: float) -> tuple[Word, ...] | None:
    if not words:
        return None
    out: list[Word] = []
    for w in words:
        if not (math.isfinite(w.start_s) and math.isfinite(w.end_s)):
            continue
        ws = min(max(w.start_s, start), end)
        we = min(max(w.end_s, ws), end)
        prob = min(max(w.prob, 0.0), 1.0) if math.isfinite(w.prob) else 0.0
        out.append(Word(unicodedata.normalize("NFC", w.text), ws, we, prob))
    return tuple(out) if out else None


def _collapse_loops(
    text: str, words: tuple[Word, ...] | None
) -> tuple[str, tuple[Word, ...] | None, bool]:
    """Keep the first occurrence of any 1- to 6-gram repeated 4+ times in a row."""
    if words:
        tokens = [w.text for w in words]
        keep = _loop_mask([_fold(t) for t in tokens])
        if all(keep):
            return text, words, False
        kept_words = tuple(w for w, k in zip(words, keep, strict=True) if k)
        rebuilt = unicodedata.normalize("NFC", "".join(w.text for w in kept_words)).strip()
        rebuilt = re.sub(r"\s+", " ", rebuilt)
        return rebuilt, kept_words or None, True
    tokens = text.split()
    keep = _loop_mask([_fold(t) for t in tokens])
    if all(keep):
        return text, words, False
    return " ".join(t for t, k in zip(tokens, keep, strict=True) if k), words, True


def _loop_mask(tokens: list[str]) -> list[bool]:
    keep = [True] * len(tokens)
    i = 0
    while i < len(tokens):
        best: tuple[int, int] | None = None  # (n, repeats)
        for n in range(1, LOOP_MAX_NGRAM + 1):
            gram = tokens[i : i + n]
            if len(gram) < n:
                break
            reps = 1
            while tokens[i + reps * n : i + (reps + 1) * n] == gram:
                reps += 1
            if reps >= LOOP_MIN_REPEATS and (best is None or reps * n > best[0] * best[1]):
                best = (n, reps)
        if best is None:
            i += 1
            continue
        n, reps = best
        for j in range(i + n, i + n * reps):
            keep[j] = False
        i += n * reps
    return keep


def _fold(text: str) -> str:
    """Casefold, strip diacritics (ł → l) and punctuation, collapse spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("ł", "l"))
    ascii_only = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", ascii_only).split())


# --- faster-whisper ----------------------------------------------------------------------


class WhisperEngine:
    """faster-whisper ``BatchedInferencePipeline`` with the HLD §6.3 parameters."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: Literal["cuda", "cpu"],
        compute_type: str,
        label: str,
        beam_size: int = BEAM_SIZE,
    ) -> None:
        from faster_whisper import BatchedInferencePipeline, WhisperModel, vad

        self.device = device
        self.name = f"{label}/{device}/{compute_type}"
        self._beam_size = beam_size
        missing = [n for n in _MODEL_FILES if not (model_dir / n).is_file()]
        if missing:  # never let faster-whisper fall back to a download or a wrong default
            raise ModelMissing(
                f"{model_dir}: missing {', '.join(missing)}",
                role="asr" if label == "large-v3" else "asr_light",
            )
        try:
            vad.get_vad_model()  # cached; loaded lazily it would fail every recording instead
        except Exception as exc:
            raise ModelInitFailed(f"cannot load the VAD model: {exc}") from None
        try:
            self._model = WhisperModel(
                str(model_dir), device=device, compute_type=compute_type, local_files_only=True
            )
        except Exception as exc:
            raise ModelInitFailed(f"cannot load the ASR model: {exc}") from None
        self._pipeline = BatchedInferencePipeline(self._model)

    def segments(
        self,
        samples: npt.NDArray[np.float32],
        *,
        batch_size: int,
        hotwords: str | None,
        initial_prompt: str | None,
    ) -> Iterator[RawSegment]:
        self._pipeline.last_speech_timestamp = 0.0  # stale after an interrupted attempt
        result: Any
        result, _info = self._pipeline.transcribe(
            samples,
            language=LANGUAGE,
            task="transcribe",
            batch_size=batch_size,
            vad_filter=True,
            vad_parameters=dict(VAD_PARAMETERS),
            without_timestamps=False,  # sentence-level segments, not whole 30 s VAD chunks
            word_timestamps=True,
            beam_size=self._beam_size,
            condition_on_previous_text=False,
            hotwords=hotwords,
            initial_prompt=initial_prompt,
        )
        for seg in result:
            words = tuple(
                Word(w.word, float(w.start), float(w.end), float(w.probability))
                for w in (seg.words or ())
            )
            yield RawSegment(
                float(seg.start),
                float(seg.end),
                seg.text,
                words,
                float(seg.avg_logprob),
                float(seg.no_speech_prob),
            )

    def close(self) -> None:
        """Release the model; the worker process exit frees everything anyway (HLD §2.1)."""
        self._model.model.unload_model()
