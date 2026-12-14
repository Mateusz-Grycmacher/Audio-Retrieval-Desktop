"""Audio extraction into memory with PyAV and AVI checks; LLD §6.2, HLD §6.7, ADR-0030.

The audio of a recording is decoded straight into a float32 16 kHz mono array (no
temporary files); a recording too long for the available memory comes in parts, cut at
quiet places (ADR-0032). Time comes from the number of decoded samples, never from the
container header. Source files are opened read-only and never modified.
"""

from __future__ import annotations

import logging
import math
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Self

import av
import av.error
import numpy as np
import numpy.typing as npt

from ard.core import platform
from ard.core.db.types import MediaInfo
from ard.core.errors import AudioDecodeFailed, IngestCancelled, InsufficientMemory

__all__ = [
    "ASR_WORK_PER_SECOND",
    "BYTES_PER_SECOND",
    "DRIFT_TOLERANCE_S",
    "MAX_FIRST_ALLOCATION_S",
    "MEMORY_RESERVE",
    "SAMPLE_RATE",
    "Audio",
    "AudioPart",
    "AudioReader",
    "CancelFlag",
    "PartLimits",
    "avi_has_index",
    "load_audio",
]

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 4  # float32 mono: ~230 MB per hour
MEMORY_RESERVE = 768 * 1024 * 1024  # kept free for the rest of the process
ASR_WORK_PER_SECOND = 160_000  # faster-whisper's extra RAM per second of audio (measured)
DRIFT_TOLERANCE_S = 1.0  # audio vs video duration (HLD §6.7)

_MIB = 1024 * 1024
_ESTIMATE_MARGIN = 1.05
_GROWTH = 1.25
MAX_FIRST_ALLOCATION_S = 3 * 3600  # the first buffer never exceeds 3 h; longer audio grows it
_UNKNOWN_DURATION_S = 600.0  # first buffer when neither duration nor bit rate is known
_MAX_START_OFFSET_S = 60.0
_BAD_PACKETS_MIN = 50
_BAD_PACKETS_RATIO = 0.01
_HDRL_SCAN_LIMIT = 4 * _MIB
_MOVE_BLOCK = 1024 * 1024  # samples
_QUIET_HOP = SAMPLE_RATE // 50  # 20 ms
_QUIET_HOPS = 25  # the cut is the middle of the quietest 0.5 s


class CancelFlag(Protocol):
    """``threading.Event`` or ``multiprocessing.Event``."""

    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class Audio:
    samples: npt.NDArray[np.float32]  # 1-D, 16 kHz mono, in [-1, 1]
    media: MediaInfo


@dataclass(frozen=True)
class AudioPart:
    samples: npt.NDArray[np.float32]  # a view, valid only until the next part is requested
    start_s: float  # position in the recording
    last: bool


@dataclass(frozen=True)
class PartLimits:
    max_part_s: float = 7200.0  # longest part of a split recording (ADR-0032)
    min_part_s: float = 600.0  # less memory than this needs: InsufficientMemory
    window_s: float = 60.0  # the cut is searched this far before and after its target

    def __post_init__(self) -> None:
        # 4 windows: the next cut target always lies after the previous cut
        if not 0 < 4 * self.window_s <= self.min_part_s <= self.max_part_s:
            raise ValueError(f"inconsistent part limits: {self}")


class AudioReader:
    """Decodes the first audio stream of a file once, whole or in parts (LLD §6.2 "Audio").

    Opening raises ``AudioDecodeFailed`` for a file that is not media; ``OSError`` (e.g. a
    missing file) and ``MemoryError`` propagate, also while decoding. Use as a context manager.
    """

    def __init__(
        self,
        path: Path,
        *,
        cancel: CancelFlag | None = None,
        available_memory: Callable[[], int | None] | None = None,
        limits: PartLimits | None = None,
    ) -> None:
        self._path = path
        self._cancel = cancel
        self._memory = available_memory or platform.current().available_memory
        self._limits = limits or PartLimits()
        self._data: npt.NDArray[np.float32] | None = None
        self._decoded = 0  # samples
        self._packets = 0
        self._bad = 0
        self._started = False
        self._closed = False
        self._media: MediaInfo | None = None
        try:
            self._container: Any = av.open(str(path), mode="r")
        except (OSError, MemoryError):
            raise
        except av.error.FFmpegError as exc:
            raise AudioDecodeFailed(f"cannot open: {exc}") from exc

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        self._data = None
        self._container.close()

    @property
    def header_s(self) -> float | None:
        """The length the header claims; None when unknown."""
        streams = self._container.streams.audio
        return _header_seconds(self._path, self._container, streams[0]) if streams else None

    @property
    def media(self) -> MediaInfo:
        if self._media is None:
            raise RuntimeError("media is known only after the last part")
        return self._media

    def parts(self) -> Iterator[AudioPart]:
        """The recording as one part, or as several when it does not fit the memory.

        Raises ``InsufficientMemory`` when not even a short part fits, ``IngestCancelled``
        when ``cancel`` is set and ``AudioDecodeFailed`` without decodable audio.
        """
        return self._parts(split=True)

    def _parts(self, *, split: bool) -> Iterator[AudioPart]:
        if self._started or self._closed:
            raise RuntimeError("the audio can be read only once")
        self._started = True
        return self._generate(split)

    def _generate(self, split: bool) -> Iterator[AudioPart]:
        try:
            yield from self._decode(split)
        except BaseException:
            self._data = None  # a kept traceback must not hold hundreds of MB
            raise

    def _decode(self, split: bool) -> Iterator[AudioPart]:
        if self._closed:
            raise RuntimeError("the audio reader is closed")
        if not self._container.streams.audio:
            raise AudioDecodeFailed("no audio stream")
        stream = self._container.streams.audio[0]
        limits = self._limits
        window = round(limits.window_s * SAMPLE_RATE)
        header_s = self.header_s or _UNKNOWN_DURATION_S
        step, seconds = self._plan(header_s, split)
        planned = math.ceil(header_s * _ESTIMATE_MARGIN * SAMPLE_RATE)
        self._data = self._allocate(max(1, math.ceil(seconds * SAMPLE_RATE)))
        base = 0  # position of the buffer's first sample in the recording
        filled = 0
        targets = 1  # number of the next cut
        origin = 0.0  # cut targets are origin + targets * step (in samples)

        for chunk in self._chunks(stream):
            pos = 0
            while pos < chunk.size:
                target = None if step is None else round(origin + targets * step)
                end = self._live().size if target is None else target + window - base
                if filled < end:
                    count = min(end - filled, chunk.size - pos)
                    target_slice = self._live()[filled : filled + count]
                    np.clip(chunk[pos : pos + count], -1.0, 1.0, out=target_slice)
                    np.nan_to_num(target_slice, copy=False, nan=0.0)  # float PCM may hold NaN
                    del target_slice
                    filled += count
                    pos += count
                    continue
                if target is None:
                    refused = self._grow(filled, planned)
                    if refused is None:
                        continue
                    if not split or filled < limits.min_part_s * SAMPLE_RATE:
                        raise refused
                    longest = min(filled, round(limits.max_part_s * SAMPLE_RATE))
                    target = longest - window  # base is 0: nothing was cut yet
                    step = float(longest - 2 * window)
                    origin, targets = float(target), 0
                cut = _quietest(self._live()[:filled], target - base, window)
                log.info("long recording: part from %.0f s", base / SAMPLE_RATE)
                yield AudioPart(self._live()[:cut], base / SAMPLE_RATE, last=False)
                if self._closed:
                    raise RuntimeError("the audio reader is closed")
                _move_to_front(self._live(), cut, filled)
                base += cut
                filled -= cut
                targets += 1

        if self._bad >= _BAD_PACKETS_MIN and self._bad > _BAD_PACKETS_RATIO * self._packets:
            raise AudioDecodeFailed(
                f"{self._bad} of {self._packets} audio packets could not be decoded"
            )
        if self._decoded == 0:
            raise AudioDecodeFailed("no audio decoded")
        self._media = self._media_info(stream)
        yield AudioPart(self._final(filled, owned=not split), base / SAMPLE_RATE, last=True)

    def _plan(self, header_s: float, split: bool) -> tuple[float | None, float]:
        """(cut step in samples or None for one part, seconds of the first buffer)."""
        limits = self._limits
        expected = header_s * _ESTIMATE_MARGIN
        first = min(expected, MAX_FIRST_ALLOCATION_S)  # a damaged header must not reject
        available = self._memory()
        if available is None:
            log.info("available memory unknown; audio memory check skipped")
            return None, first
        fits = (available - MEMORY_RESERVE) / (BYTES_PER_SECOND + ASR_WORK_PER_SECOND)
        if (expected if split else first) <= fits:
            return None, first
        if not split:
            raise _insufficient(first, available)
        longest = min(fits, limits.max_part_s)
        if longest < limits.min_part_s:
            raise _insufficient(min(expected, limits.min_part_s), available)
        count = max(1, math.ceil(header_s / (longest - 2 * limits.window_s)))
        part_s = header_s / count
        log.info("recording of %.0f s does not fit the memory; about %d parts", header_s, count)
        return part_s * SAMPLE_RATE, part_s + 2 * limits.window_s + 1 / SAMPLE_RATE

    def _allocate(self, count: int) -> npt.NDArray[np.float32]:
        try:
            return np.empty(count, dtype=np.float32)
        except MemoryError:
            raise _insufficient(count / SAMPLE_RATE, self._memory() or 0) from None

    def _grow(self, filled: int, planned: int) -> InsufficientMemory | None:
        """A larger buffer with the same content, or the error when it does not fit.

        When the usual step does not fit, the length from the header (``planned``) is tried.
        """
        size = max(math.ceil(filled * _GROWTH), filled + SAMPLE_RATE)
        available = self._memory()
        # the buffer being replaced is freed, so it counts as available
        limit = math.inf if available is None else available + filled * 4
        if _needed(size / SAMPLE_RATE) > limit and filled < planned < size:
            size = planned
        if available is not None and _needed(size / SAMPLE_RATE) > limit:
            return _insufficient(size / SAMPLE_RATE, available)
        try:
            grown = self._allocate(size)
        except InsufficientMemory as exc:
            return exc
        grown[:filled] = self._live()[:filled]
        self._data = grown
        return None

    def _live(self) -> npt.NDArray[np.float32]:
        if self._data is None:
            raise RuntimeError("the audio reader is closed")
        return self._data

    def _final(self, filled: int, *, owned: bool) -> npt.NDArray[np.float32]:
        data = self._live()
        if not owned:
            return data[:filled]
        self._data = None
        if filled < data.size:
            data.resize(filled, refcheck=False)  # in place: no second buffer
        return data

    def _chunks(self, stream: Any) -> Iterator[npt.NDArray[np.float32]]:
        """Resampled audio in order, as small arrays.

        The timeline stays continuous: a delayed audio start and every undecodable packet
        are filled with silence of their length, and a mid-stream format change flushes the
        resampler and starts a new one.
        """
        yield from self._counted([_silence(_start_offset_samples(self._container, stream))])
        resampler: Any = None
        try:
            for packet in self._container.demux():  # every stream: cancel per packet read
                if self._cancel is not None and self._cancel.is_set():
                    raise IngestCancelled("cancelled during audio extraction")
                if packet.stream.index != stream.index:
                    continue
                self._packets += 1
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:
                    self._bad += 1
                    yield from self._counted([_silence(_packet_samples(packet))])
                    continue
                for frame in frames:
                    resampler, arrays = _resample(resampler, frame)
                    yield from self._counted(arrays)
            if resampler is not None:
                yield from self._counted(_drain(resampler, None))
        except (OSError, MemoryError):  # never taken for a damaged end of the recording
            raise
        except av.error.FFmpegError as exc:
            if self._decoded == 0:
                raise AudioDecodeFailed(f"decoding failed: {exc}") from exc
            log.warning("audio decoding stopped early (%s); kept %d samples", exc, self._decoded)

    def _counted(self, arrays: list[npt.NDArray[np.float32]]) -> Iterator[npt.NDArray[np.float32]]:
        for array in arrays:
            self._decoded += array.size
            yield array

    def _media_info(self, stream: Any) -> MediaInfo:
        streams = self._container.streams
        video = streams.video[0] if streams.video else None
        duration_s = self._decoded / SAMPLE_RATE
        fmt = self._container.format.name
        no_index = fmt == "avi" and not avi_has_index(self._path)
        seek_warning = no_index or _drifts(video, duration_s)
        if seek_warning:
            log.warning(
                "seeking may be inaccurate (%s)",
                "no AVI index" if no_index else "audio and video durations differ",
            )
        return MediaInfo(
            duration_s=duration_s,
            container=fmt,
            video_codec=video.codec_context.name if video is not None else None,
            audio_codec=stream.codec_context.name,
            seek_warning=seek_warning,
        )


def load_audio(
    path: Path,
    *,
    cancel: CancelFlag | None = None,
    available_memory: Callable[[], int | None] | None = None,
) -> Audio:
    """The whole recording at once (LLD §6.2 "Audio"); stage A uses ``AudioReader``.

    Raises ``InsufficientMemory`` before decoding (or when the buffer has to grow) if the
    audio would not fit; other errors as ``AudioReader``.
    """
    with AudioReader(path, cancel=cancel, available_memory=available_memory) as reader:
        (part,) = reader._parts(split=False)
        return Audio(samples=part.samples, media=reader.media)


def _needed(seconds: float) -> float:
    """Bytes of RAM to hold and transcribe ``seconds`` of audio."""
    return seconds * (BYTES_PER_SECOND + ASR_WORK_PER_SECOND) + MEMORY_RESERVE


def _insufficient(seconds: float, available: int) -> InsufficientMemory:
    needed = _needed(seconds)
    return InsufficientMemory(
        f"{seconds:.0f} s of audio need {needed:.0f} bytes, {available} available",
        needed_mb=math.ceil(needed / _MIB),
        available_mb=available // _MIB,
    )


def _quietest(samples: npt.NDArray[np.float32], target: int, window: int) -> int:
    """The middle of the quietest 0.5 s within ``window`` of ``target`` (nearest on a tie)."""
    low = max(0, target - window)
    hops = (min(samples.size, target + window) - low) // _QUIET_HOP
    if hops < _QUIET_HOPS:
        return target
    frames = samples[low : low + hops * _QUIET_HOP].reshape(hops, _QUIET_HOP)
    energy = np.einsum("ij,ij->i", frames, frames, dtype=np.float64)
    sums = np.convolve(energy, np.ones(_QUIET_HOPS), mode="valid")
    middles = low + np.arange(sums.size) * _QUIET_HOP + _QUIET_HOPS * _QUIET_HOP // 2
    quiet = middles[sums <= sums.min() * (1 + 1e-6)]
    return int(quiet[np.abs(quiet - target).argmin()])


def _move_to_front(data: npt.NDArray[np.float32], start: int, end: int) -> None:
    """``data[start:end]`` to the front, in blocks: memory may be short (no second copy)."""
    for pos in range(start, end, _MOVE_BLOCK):
        block = data[pos : min(pos + _MOVE_BLOCK, end)].copy()
        data[pos - start : pos - start + block.size] = block


def _silence(count: int) -> npt.NDArray[np.float32]:
    return np.zeros(max(0, count), dtype=np.float32)


def _new_resampler() -> Any:
    return av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)


def _resample(resampler: Any, frame: Any) -> tuple[Any, list[npt.NDArray[np.float32]]]:
    if resampler is None:
        resampler = _new_resampler()
    try:
        return resampler, _drain(resampler, frame)
    except ValueError:  # the decoded format, layout or rate changed mid-stream
        rest = _drain(resampler, None)
        resampler = _new_resampler()
        return resampler, rest + _drain(resampler, frame)


def _drain(resampler: Any, frame: Any) -> list[npt.NDArray[np.float32]]:
    return [
        out.to_ndarray().reshape(-1).astype(np.float32, copy=False)
        for out in resampler.resample(frame)
    ]


def _start_offset_samples(container: Any, stream: Any) -> int:
    """Silence for an audio stream that starts after the container (e.g. AVI audio delay)."""
    if stream.start_time is None or not stream.time_base:
        return 0
    start = float(stream.start_time * stream.time_base)
    base = (container.start_time or 0) / 1_000_000
    offset = start - base
    return round(offset * SAMPLE_RATE) if 0 < offset <= _MAX_START_OFFSET_S else 0


def _packet_samples(packet: Any) -> int:
    if packet.duration and packet.time_base:
        return round(float(packet.duration * packet.time_base) * SAMPLE_RATE)
    return 0


def _header_seconds(path: Path, container: Any, stream: Any) -> float | None:
    """The container's claimed duration, else a bit-rate estimate, else None."""
    if container.duration:
        return float(container.duration) / 1_000_000
    if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
    bit_rate = container.bit_rate or stream.bit_rate
    if bit_rate:
        return float(path.stat().st_size * 8 / bit_rate)
    return None


def _drifts(video: Any, duration_s: float) -> bool:
    if video is None:
        return False
    video_s: float | None = None
    if video.frames and video.average_rate:
        video_s = float(video.frames / video.average_rate)
    elif video.duration and video.time_base:
        video_s = float(video.duration * video.time_base)
    return video_s is not None and abs(video_s - duration_s) > DRIFT_TOLERANCE_S


def avi_has_index(path: Path) -> bool:
    """True unless ``path`` is an AVI whose top-level RIFF structure has no index.

    Reads chunk headers only: ``idx1`` in the first RIFF, an OpenDML ``indx`` in the
    header list or a following ``RIFF AVIX`` count as an index. A non-AVI or unreadable
    file gives True (no warning without evidence).
    """
    try:
        with path.open("rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"AVI ":
                return True
            riff_end = 8 + struct.unpack("<I", head[4:8])[0]
            pos = 12
            while pos + 8 <= riff_end:
                f.seek(pos)
                chunk = f.read(12)
                if len(chunk) < 8:
                    break
                tag = chunk[:4]
                size = struct.unpack("<I", chunk[4:8])[0]
                if tag == b"idx1":
                    return True
                if (
                    tag == b"LIST"
                    and chunk[8:12] == b"hdrl"
                    and b"indx" in f.read(max(0, min(size - 4, _HDRL_SCAN_LIMIT)))
                ):
                    return True
                pos += 8 + size + (size & 1)
            f.seek(riff_end + (riff_end & 1))
            nxt = f.read(12)
            return len(nxt) == 12 and nxt[:4] == b"RIFF" and nxt[8:12] == b"AVIX"
    except OSError:
        return True
