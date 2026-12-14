"""Tiny generated media for audio tests (LLD §10.2, HLD §6.7).

Every helper writes a fresh file with PyAV (or plain byte edits) at the given path,
normally inside `tmp_path`. Nothing here is ever committed. The files are synthetic
tones, a few seconds long, so tests that use them stay in the fast suite.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

FPS = 5
WIDTH, HEIGHT = 160, 120
DEFAULT_FREQ = 440.0
AMPLITUDE = 0.5
_AUDIO_BLOCK = 1024  # samples per frame handed to the encoder (PyAV re-frames as needed)

_FORMAT_BY_SUFFIX = {
    ".avi": "avi",
    ".mp4": "mp4",
    ".m4a": "mp4",
    ".mkv": "matroska",
    ".wav": "wav",
    ".mp3": "mp3",
}


def has_encoder(name: str) -> bool:
    """True when the bundled FFmpeg can encode with `name`."""
    try:
        av.codec.Codec(name, "w")
    except Exception:  # any failure means "not available"
        return False
    return True


def tone_signal(
    seconds: float, rate: int, freqs: float | Sequence[float] = DEFAULT_FREQ
) -> np.ndarray:
    """A sine tone per channel, shape (channels, samples), float32 in [-AMPLITUDE, AMPLITUDE]."""
    per_channel = [freqs] if isinstance(freqs, (int, float)) else list(freqs)
    t = np.arange(round(seconds * rate)) / rate
    return np.stack([AMPLITUDE * np.sin(2 * np.pi * f * t) for f in per_channel]).astype(np.float32)


def gap_signal(seconds: float, rate: int, gaps: Sequence[tuple[float, float, float]]) -> np.ndarray:
    """A mono tone, shape (1, samples), whose level is scaled inside the given gaps.

    Each gap is `(start_s, end_s, gain)`; gain 0.0 is digital silence, 0.1 a quiet murmur.
    """
    signal = tone_signal(seconds, rate)
    for start_s, end_s, gain in gaps:
        signal[:, round(start_s * rate) : round(end_s * rate)] *= gain
    return signal


def _layout(channels: int) -> str:
    return {1: "mono", 2: "stereo"}[channels]


def _container_format(path: Path, fmt: str | None) -> str:
    return fmt or _FORMAT_BY_SUFFIX[path.suffix.lower()]


def _add_audio_stream(
    out: av.container.OutputContainer,
    acodec: str,
    rate: int,
    channels: int,
    vbr: bool,
) -> av.audio.stream.AudioStream:
    a = out.add_stream(acodec, rate=rate, layout=_layout(channels))
    if vbr:
        a.codec_context.flags |= av.codec.context.Flags.qscale
        a.codec_context.global_quality = 4 * 118  # LAME -V4
    elif acodec in ("mp3", "libmp3lame", "ac3", "aac", "mp2"):
        a.codec_context.bit_rate = 128_000
    return a


def _add_video_stream(
    out: av.container.OutputContainer, vcodec: str
) -> av.video.stream.VideoStream:
    v = out.add_stream(vcodec, rate=FPS)
    v.width, v.height = WIDTH, HEIGHT
    v.pix_fmt = "yuvj420p" if vcodec == "mjpeg" else "yuv420p"
    if vcodec == "mpeg4":
        v.codec_context.gop_size = 25  # sparse keyframes, like Xvid
    return v


def _audio_frames(signal: np.ndarray, rate: int):  # type: ignore[no-untyped-def]
    channels = signal.shape[0]
    for start in range(0, signal.shape[1], _AUDIO_BLOCK):
        block = np.ascontiguousarray(signal[:, start : start + _AUDIO_BLOCK])
        frame = av.AudioFrame.from_ndarray(block, format="fltp", layout=_layout(channels))
        frame.sample_rate = rate
        frame.pts = start
        frame.time_base = Fraction(1, rate)
        yield start / rate, frame


def _video_frames(seconds: float):  # type: ignore[no-untyped-def]
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for n in range(round(seconds * FPS)):
        img[:] = (n * 7) % 255
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        frame.pts = n
        yield n / FPS, frame


def write_media(
    path: Path,
    seconds: float,
    *,
    acodec: str | None,
    vcodec: str | None = None,
    fmt: str | None = None,
    rate: int = 44_100,
    freqs: float | Sequence[float] = DEFAULT_FREQ,
    vbr: bool = False,
    video_seconds: float | None = None,
    signal: np.ndarray | None = None,
) -> Path:
    """Write a tone (and optionally a grey video) with interleaved packets.

    `freqs` is one frequency (mono) or one per channel (e.g. stereo).
    `video_seconds` defaults to `seconds`; set it to make audio and video lengths differ.
    `signal`, shape (channels, samples) at `rate`, replaces the tone (`freqs` is ignored).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    vlen = seconds if video_seconds is None else video_seconds
    with av.open(str(path), "w", format=_container_format(path, fmt)) as out:
        a = v = None
        if acodec is not None:
            if signal is None:
                signal = tone_signal(seconds, rate, freqs)
            a = _add_audio_stream(out, acodec, rate, signal.shape[0], vbr)
        if vcodec is not None:
            v = _add_video_stream(out, vcodec)
        events: list[tuple[float, int, object]] = []
        if a is not None and signal is not None:
            events += [(t, 0, f) for t, f in _audio_frames(signal, rate)]
        if v is not None:
            events += [(t, 1, f) for t, f in _video_frames(vlen)]
        events.sort(key=lambda e: (e[0], e[1]))
        for _, kind, frame in events:
            stream = a if kind == 0 else v
            assert stream is not None
            for packet in stream.encode(frame):  # type: ignore[arg-type]
                out.mux(packet)
        for stream in (a, v):
            if stream is not None:
                for packet in stream.encode(None):
                    out.mux(packet)
    return path


def tone_avi(
    path: Path,
    seconds: float,
    *,
    vcodec: str = "mpeg4",
    acodec: str = "libmp3lame",
    vbr: bool = False,
    rate: int | None = None,
    freqs: float | Sequence[float] = DEFAULT_FREQ,
    video_seconds: float | None = None,
) -> Path:
    """An AVI with a tone and a grey video (MPEG-4 + MP3 by default, like the client's files)."""
    if rate is None:
        rate = 48_000 if acodec == "ac3" else 44_100
    return write_media(
        path,
        seconds,
        acodec=acodec,
        vcodec=vcodec,
        fmt="avi",
        rate=rate,
        freqs=freqs,
        vbr=vbr,
        video_seconds=video_seconds,
    )


def avi_pcm(path: Path, seconds: float, *, video_seconds: float | None = None) -> Path:
    """MJPEG + 16-bit PCM in AVI (exact audio length, no encoder delay)."""
    return tone_avi(path, seconds, vcodec="mjpeg", acodec="pcm_s16le", video_seconds=video_seconds)


def mp4_aac(path: Path, seconds: float, *, vcodec: str = "mpeg4") -> Path:
    """MPEG-4 video + AAC audio in MP4."""
    return write_media(path, seconds, acodec="aac", vcodec=vcodec, fmt="mp4")


def audio_only(
    path: Path,
    seconds: float,
    codec: str,
    *,
    rate: int = 44_100,
    freqs: float | Sequence[float] = DEFAULT_FREQ,
) -> Path:
    """An audio-only file; the container comes from the suffix (.wav, .mp3, .m4a, .mkv)."""
    return write_media(path, seconds, acodec=codec, rate=rate, freqs=freqs)


def gap_wav(
    path: Path,
    seconds: float,
    gaps: Sequence[tuple[float, float, float]] = (),
    *,
    rate: int = 16_000,
) -> Path:
    """16-bit PCM WAV of `gap_signal`; at 16 kHz the decoded samples are not resampled."""
    signal = gap_signal(seconds, rate, gaps)
    return write_media(path, seconds, acodec="pcm_s16le", rate=rate, signal=signal)


def live_mkv(path: Path, seconds: float, *, rate: int = 44_100) -> Path:
    """AAC in a Matroska file written as a live stream: its header holds no length."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="matroska", options={"live": "1"}) as out:
        a = _add_audio_stream(out, "aac", rate, 1, vbr=False)
        for _, frame in _audio_frames(tone_signal(seconds, rate), rate):
            for packet in a.encode(frame):
                out.mux(packet)
        for packet in a.encode(None):
            out.mux(packet)
    return path


def video_only(path: Path, seconds: float, *, vcodec: str = "mpeg4") -> Path:
    """A file with a video stream and no audio stream."""
    return write_media(path, seconds, acodec=None, vcodec=vcodec)


def strip_index(src: Path, dst: Path) -> Path:
    """Copy an AVI and rename its idx1 chunk to JUNK (an interrupted recording, M0 S3)."""
    shutil.copyfile(src, dst)
    data = bytearray(dst.read_bytes())
    pos = data.rfind(b"idx1")
    assert pos > 0, "no idx1 chunk to strip"
    data[pos : pos + 4] = b"JUNK"
    dst.write_bytes(bytes(data))
    return dst


def truncate(src: Path, dst: Path, fraction: float) -> Path:
    """Copy the first `fraction` of `src` into `dst` (a recording cut off mid-file)."""
    data = src.read_bytes()
    dst.write_bytes(data[: int(len(data) * fraction)])
    return dst


def set_avi_header_length(src: Path, dst: Path, seconds: float) -> Path:
    """Copy an AVI whose headers claim `seconds` of media, whatever the data holds.

    Rewrites `avih.dwTotalFrames` and every `strh.dwLength` (in that stream's
    `dwScale`/`dwRate` units). Packets and idx1 are untouched, so a short claim models a
    header that under-reports the audio and a long claim one that over-reports it.
    """
    data = bytearray(src.read_bytes())
    pos = data.find(b"avih")
    assert pos > 0, "no avih chunk"
    # avih payload: dwMicroSecPerFrame (0) ... dwTotalFrames (16)
    (usec_per_frame,) = struct.unpack_from("<I", data, pos + 8)
    struct.pack_into("<I", data, pos + 8 + 16, max(1, round(seconds * 1e6 / usec_per_frame)))
    start = 0
    while (pos := data.find(b"strh", start)) > 0:
        # strh payload: fccType, fccHandler, dwFlags, wPriority+wLanguage,
        # dwInitialFrames, dwScale (20), dwRate (24), dwStart, dwLength (32)
        scale, rate = struct.unpack_from("<II", data, pos + 8 + 20)
        struct.pack_into("<I", data, pos + 8 + 32, max(1, round(seconds * rate / scale)))
        start = pos + 4
    dst.write_bytes(bytes(data))
    return dst


def random_bytes(path: Path, size: int = 64 * 1024, seed: int = 0) -> Path:
    """A file of seeded random bytes (not a media file)."""
    path.write_bytes(np.random.default_rng(seed).bytes(size))
    return path


def is_open(path: Path) -> bool:
    """True when this process holds `path` open (Linux: /proc; Windows: a rename fails)."""
    if sys.platform == "linux":
        target = str(path.resolve())
        for fd in Path("/proc/self/fd").iterdir():
            try:
                if str(fd.readlink()) == target:
                    return True
            except OSError:  # the descriptor of the listing itself
                continue
        return False
    probe = path.with_name(path.name + ".probe")
    try:
        path.rename(probe)
    except PermissionError:
        return True
    probe.rename(path)
    return False


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audio_packet_count(path: Path) -> int:
    """Number of packets in the first audio stream (test oracle for per-packet checks)."""
    with av.open(str(path)) as c:
        return sum(1 for p in c.demux(c.streams.audio[0]) if p.size)


def header_duration_s(path: Path) -> float | None:
    """Container duration from the header as FFmpeg reports it (test oracle)."""
    with av.open(str(path)) as c:
        return c.duration / 1_000_000 if c.duration else None
