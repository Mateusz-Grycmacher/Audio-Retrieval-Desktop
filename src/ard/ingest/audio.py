"""Audio extraction into memory with PyAV and AVI checks; LLD §6.2, HLD §6.7, ADR-0030.

The audio of a recording is decoded straight into a float32 16 kHz mono array (no
temporary files). Time comes from the number of decoded samples, never from the
container header. Source files are opened read-only and never modified.
"""

from __future__ import annotations

import logging
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import av
import av.error
import numpy as np
import numpy.typing as npt

from ard.core import platform
from ard.core.db.types import MediaInfo
from ard.core.errors import AudioDecodeFailed, IngestCancelled, InsufficientMemory

__all__ = [
    "BYTES_PER_SECOND",
    "DRIFT_TOLERANCE_S",
    "MAX_FIRST_ALLOCATION_S",
    "MEMORY_RESERVE",
    "SAMPLE_RATE",
    "Audio",
    "CancelFlag",
    "avi_has_index",
    "load_audio",
]

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 4  # float32 mono: ~230 MB per hour
MEMORY_RESERVE = 1536 * 1024 * 1024  # kept free for the model and the rest of the process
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


class CancelFlag(Protocol):
    """``threading.Event`` or ``multiprocessing.Event``."""

    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class Audio:
    samples: npt.NDArray[np.float32]  # 1-D, 16 kHz mono, in [-1, 1]
    media: MediaInfo


def load_audio(
    path: Path,
    *,
    cancel: CancelFlag | None = None,
    available_memory: Callable[[], int | None] | None = None,
) -> Audio:
    """Decode the first audio stream of ``path`` into memory (LLD §6.2 "Audio").

    Raises ``InsufficientMemory`` before decoding (or when the buffer has to grow) if the
    audio would not fit, ``IngestCancelled`` when ``cancel`` is set, ``AudioDecodeFailed``
    for files without decodable audio; ``OSError`` (e.g. a missing file) propagates.
    """
    memory = available_memory or platform.current().available_memory
    try:
        container = av.open(str(path), mode="r")
    except OSError:
        raise
    except av.error.FFmpegError as exc:
        raise AudioDecodeFailed(f"cannot open: {exc}") from exc
    try:
        return _decode(path, container, cancel, memory)
    finally:
        container.close()


def _decode(
    path: Path,
    container: Any,
    cancel: CancelFlag | None,
    memory: Callable[[], int | None],
) -> Audio:
    if not container.streams.audio:
        raise AudioDecodeFailed("no audio stream")
    stream = container.streams.audio[0]
    video = container.streams.video[0] if container.streams.video else None

    estimate = _header_seconds(path, container, stream)
    first = min(estimate, MAX_FIRST_ALLOCATION_S)  # a damaged header must not reject a recording
    buf = _Buffer(max(1, math.ceil(first * SAMPLE_RATE * _ESTIMATE_MARGIN)), memory)
    try:
        packets, bad = _fill(container, stream, buf, cancel)
        if bad and bad >= _BAD_PACKETS_MIN and bad > _BAD_PACKETS_RATIO * max(packets, 1):
            raise AudioDecodeFailed(f"{bad} of {packets} audio packets could not be decoded")
        if buf.filled == 0:
            raise AudioDecodeFailed("no audio decoded")
        samples = buf.take()
    except BaseException:
        buf.release()  # the traceback must not keep hundreds of MB alive
        raise
    np.clip(samples, -1.0, 1.0, out=samples)
    duration_s = samples.size / SAMPLE_RATE
    fmt = container.format.name
    no_index = fmt == "avi" and not avi_has_index(path)
    drift = _drifts(video, duration_s)
    seek_warning = no_index or drift
    if seek_warning:
        log.warning(
            "seeking may be inaccurate (%s)",
            "no AVI index" if no_index else "audio and video durations differ",
        )
    info = MediaInfo(
        duration_s=duration_s,
        container=fmt,
        video_codec=video.codec_context.name if video is not None else None,
        audio_codec=stream.codec_context.name,
        seek_warning=seek_warning,
    )
    return Audio(samples=samples, media=info)


class _Buffer:
    """A growing float32 buffer whose every allocation passes the memory check."""

    def __init__(self, capacity: int, memory: Callable[[], int | None]) -> None:
        self._memory = memory
        self.filled = 0
        self._data: npt.NDArray[np.float32] | None = _allocate(capacity, memory)

    def append(self, chunk: npt.NDArray[np.float32]) -> None:
        data = self._live()
        end = self.filled + chunk.size
        if end > data.size:
            grown = _allocate(max(math.ceil(data.size * _GROWTH), end), self._memory)
            grown[: self.filled] = data[: self.filled]
            self._data = data = grown
        data[self.filled : end] = chunk
        self.filled = end

    def append_silence(self, count: int) -> None:
        if count > 0:
            self.append(np.zeros(count, dtype=np.float32))

    def take(self) -> npt.NDArray[np.float32]:
        """The decoded samples, shrunk in place (no second buffer)."""
        data = self._live()
        self._data = None
        if self.filled < data.size:
            data.resize(self.filled, refcheck=False)
        return data

    def _live(self) -> npt.NDArray[np.float32]:
        if self._data is None:
            raise RuntimeError("audio buffer already taken or released")
        return self._data

    def release(self) -> None:
        self._data = None


def _allocate(count: int, memory: Callable[[], int | None]) -> npt.NDArray[np.float32]:
    _check_memory(count * 4, memory)
    try:
        return np.empty(count, dtype=np.float32)
    except MemoryError as exc:
        available = memory()
        raise InsufficientMemory(
            f"allocation of {count * 4} bytes failed",
            needed_mb=math.ceil((count * 4 + MEMORY_RESERVE) / _MIB),
            available_mb=(available // _MIB) if available is not None else 0,
        ) from exc


def _fill(container: Any, stream: Any, buf: _Buffer, cancel: CancelFlag | None) -> tuple[int, int]:
    """Decode every audio packet into ``buf``; returns (audio packets, undecodable packets).

    The timeline stays continuous: a delayed audio start and every undecodable packet are
    filled with silence of their length, and a mid-stream format change flushes the
    resampler and starts a new one.
    """
    buf.append_silence(_start_offset_samples(container, stream))
    resampler: Any = None
    packets = 0
    bad = 0
    try:
        for packet in container.demux():  # every stream: cancel is checked per packet read
            if cancel is not None and cancel.is_set():
                raise IngestCancelled("cancelled during audio extraction")
            if packet.stream.index != stream.index:
                continue
            packets += 1
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                bad += 1
                buf.append_silence(_packet_samples(packet))
                continue
            for frame in frames:
                resampler = _resample(resampler, frame, buf)
        if resampler is not None:
            _drain(resampler, None, buf)
    except OSError:
        raise
    except av.error.FFmpegError as exc:
        if buf.filled == 0:
            raise AudioDecodeFailed(f"decoding failed: {exc}") from exc
        log.warning("audio decoding stopped early (%s); kept %d samples", exc, buf.filled)
    return packets, bad


def _new_resampler() -> Any:
    return av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)


def _resample(resampler: Any, frame: Any, buf: _Buffer) -> Any:
    if resampler is None:
        resampler = _new_resampler()
    try:
        _drain(resampler, frame, buf)
    except ValueError:  # the decoded format, layout or rate changed mid-stream
        _drain(resampler, None, buf)
        resampler = _new_resampler()
        _drain(resampler, frame, buf)
    return resampler


def _drain(resampler: Any, frame: Any, buf: _Buffer) -> None:
    for out in resampler.resample(frame):
        buf.append(out.to_ndarray().reshape(-1).astype(np.float32, copy=False))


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


def _header_seconds(path: Path, container: Any, stream: Any) -> float:
    """The container's claimed duration, else a bit-rate estimate, else an upper bound."""
    if container.duration:
        return float(container.duration) / 1_000_000
    if stream.duration and stream.time_base:
        return float(stream.duration * stream.time_base)
    bit_rate = container.bit_rate or stream.bit_rate
    if bit_rate:
        return float(path.stat().st_size * 8 / bit_rate)
    return _UNKNOWN_DURATION_S


def _check_memory(buffer_bytes: int, memory: Callable[[], int | None]) -> None:
    available = memory()
    if available is None:
        log.info("available memory unknown; audio memory check skipped")
        return
    needed = buffer_bytes + MEMORY_RESERVE
    if needed > available:
        raise InsufficientMemory(
            f"audio needs {needed} bytes, {available} available",
            needed_mb=math.ceil(needed / _MIB),
            available_mb=available // _MIB,
        )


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
