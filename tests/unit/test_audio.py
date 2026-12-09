"""In-memory audio extraction with PyAV and the RAM check (LLD §6.2 "Audio", HLD §6.7, ADR-0030).

Real PyAV on tiny generated media (`tests/media.py`), never committed. The targets are
reached through the module attribute (`audio.load_audio`), so a missing name fails each
test on its own instead of breaking collection.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

import media
from ard.core import errors
from ard.core.db.types import MediaInfo
from ard.ingest import audio
from fakes import FakePlatform

SR = 16_000
MIB = 1024 * 1024
PLENTY = 64 * 1024 * MIB  # 64 GiB: always enough for these tiny files
FREQ = 440.0


# --- helpers -----------------------------------------------------------------


def _plenty() -> int:
    return PLENTY


@dataclass
class CountingFlag:
    """A `CancelFlag` whose `is_set()` turns True after `set_after` calls (never if None)."""

    set_after: int | None = None
    calls: int = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.set_after is not None and self.calls > self.set_after


@dataclass
class MemorySequence:
    """`available_memory` that returns the given values in order (the last one repeats)."""

    values: list[int | None]
    calls: int = 0
    seen: list[int | None] = field(default_factory=list)

    def __call__(self) -> int | None:
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        self.seen.append(value)
        return value


def _empty(path: Path) -> Path:
    path.write_bytes(b"")
    return path


def _load(path: Path, **kwargs: object) -> audio.Audio:
    kwargs.setdefault("available_memory", _plenty)
    return audio.load_audio(path, **kwargs)  # type: ignore[arg-type]


def _spectrum(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.fft.rfftfreq(samples.size, 1 / SR), np.abs(np.fft.rfft(samples))


def _dominant_hz(samples: np.ndarray) -> float:
    freqs, mag = _spectrum(samples)
    return float(freqs[int(mag.argmax())])


def _band_peak(samples: np.ndarray, hz: float, width: float = 10.0) -> float:
    freqs, mag = _spectrum(samples)
    return float(mag[(freqs > hz - width) & (freqs < hz + width)].max())


def _needed_mb(header_seconds: float) -> float:
    """The documented estimate in MiB: header * BYTES_PER_SECOND * 1.05 + MEMORY_RESERVE."""
    return (header_seconds * audio.BYTES_PER_SECOND * 1.05 + audio.MEMORY_RESERVE) / MIB


def _assert_valid_samples(result: audio.Audio) -> None:
    samples = result.samples
    assert isinstance(samples, np.ndarray)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size > 0
    assert np.isfinite(samples).all()
    assert float(np.abs(samples).max()) <= 1.0
    assert result.media.duration_s == pytest.approx(samples.size / SR, abs=1 / SR)


# --- constants -------------------------------------------------------------------


def test_audio_constants_match_contract() -> None:
    assert audio.SAMPLE_RATE == SR
    assert audio.BYTES_PER_SECOND == SR * 4
    assert audio.MEMORY_RESERVE == 1536 * MIB
    assert audio.DRIFT_TOLERANCE_S == 1.0


# --- scenario 1: formats -------------------------------------------------------

# (id, builder(path), seconds, suffix, container, video codec, accepted audio codec names,
#  encoders needed)
FormatCase = tuple[
    str,
    Callable[[Path, float], Path],
    str,
    str,
    str | None,
    frozenset[str],
    tuple[str, ...],
]

FORMAT_CASES: list[FormatCase] = [
    (
        "avi_mpeg4_mp3_vbr",
        lambda p, s: media.tone_avi(p, s, vbr=True),
        ".avi",
        "avi",
        "mpeg4",
        frozenset({"mp3", "mp3float"}),
        ("mpeg4", "libmp3lame"),
    ),
    (
        "avi_mpeg4_mp3_cbr",
        lambda p, s: media.tone_avi(p, s),
        ".avi",
        "avi",
        "mpeg4",
        frozenset({"mp3", "mp3float"}),
        ("mpeg4", "libmp3lame"),
    ),
    (
        "avi_mjpeg_pcm",
        media.avi_pcm,
        ".avi",
        "avi",
        "mjpeg",
        frozenset({"pcm_s16le"}),
        ("mjpeg", "pcm_s16le"),
    ),
    (
        "avi_h264_ac3",
        lambda p, s: media.tone_avi(p, s, vcodec="libx264", acodec="ac3"),
        ".avi",
        "avi",
        "h264",
        frozenset({"ac3", "ac3_fixed"}),
        ("libx264", "ac3"),
    ),
    (
        "mp4_mpeg4_aac",
        media.mp4_aac,
        ".mp4",
        "mov,mp4,m4a,3gp,3g2,mj2",
        "mpeg4",
        frozenset({"aac"}),
        ("mpeg4", "aac"),
    ),
    (
        "wav_pcm",
        lambda p, s: media.audio_only(p, s, "pcm_s16le"),
        ".wav",
        "wav",
        None,
        frozenset({"pcm_s16le"}),
        ("pcm_s16le",),
    ),
    (
        "mp3",
        lambda p, s: media.audio_only(p, s, "libmp3lame"),
        ".mp3",
        "mp3",
        None,
        frozenset({"mp3", "mp3float"}),
        ("libmp3lame",),
    ),
    (
        "m4a_aac",
        lambda p, s: media.audio_only(p, s, "aac", rate=48_000),
        ".m4a",
        "mov,mp4,m4a,3gp,3g2,mj2",
        None,
        frozenset({"aac"}),
        ("aac",),
    ),
]

FORMAT_IDS = [c[0] for c in FORMAT_CASES]


@pytest.fixture(params=FORMAT_CASES, ids=FORMAT_IDS)
def format_case(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[Path, FormatCase]]:
    case: FormatCase = request.param
    missing = [enc for enc in case[6] if not media.has_encoder(enc)]
    if missing:
        pytest.skip(f"bundled FFmpeg lacks encoder(s): {', '.join(missing)}")
    path = case[1](tmp_path / f"{case[0]}{case[2]}", 5.0)
    yield path, case


def test_load_audio_samples_are_16khz_mono_float32_in_range(
    format_case: tuple[Path, FormatCase],
) -> None:
    path, _ = format_case
    result = _load(path)
    assert isinstance(result, audio.Audio)
    _assert_valid_samples(result)


def test_load_audio_duration_is_decoded_samples_close_to_generated_length(
    format_case: tuple[Path, FormatCase],
) -> None:
    path, _ = format_case
    result = _load(path)
    assert result.media.duration_s == pytest.approx(result.samples.size / audio.SAMPLE_RATE)
    assert result.media.duration_s == pytest.approx(5.0, abs=0.1)


def test_load_audio_media_info_names_container_and_codecs(
    format_case: tuple[Path, FormatCase],
) -> None:
    path, (_, _, _, container, vcodec, acodecs, _) = format_case
    info = _load(path).media
    assert isinstance(info, MediaInfo)
    assert info.container == container
    assert info.video_codec == vcodec
    assert info.audio_codec in acodecs


def test_load_audio_well_formed_file_has_no_seek_warning(
    format_case: tuple[Path, FormatCase],
) -> None:
    path, _ = format_case
    assert _load(path).media.seek_warning is False


# --- scenario 2: the signal survives ---------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: media.tone_avi(p / "a.avi", 4.0, vbr=True), id="avi_mp3_vbr"),
        pytest.param(lambda p: media.avi_pcm(p / "a.avi", 4.0), id="avi_pcm"),
        pytest.param(lambda p: media.audio_only(p / "a.m4a", 4.0, "aac"), id="m4a_aac"),
    ],
)
def test_load_audio_tone_frequency_preserved(tmp_path: Path, build: Callable[[Path], Path]) -> None:
    samples = _load(build(tmp_path)).samples
    assert _dominant_hz(samples) == pytest.approx(FREQ, abs=5.0)


def test_load_audio_tone_is_not_silent(tmp_path: Path) -> None:
    samples = _load(media.tone_avi(tmp_path / "a.avi", 4.0)).samples
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 0.1  # a 0.5-amplitude sine has RMS ~0.35


# --- scenario 3: downmix and resampling -------------------------------------------


@pytest.mark.parametrize(
    ("suffix", "codec", "rate"),
    [
        (".wav", "pcm_s16le", 48_000),
        (".wav", "pcm_s16le", 44_100),
        (".mp3", "libmp3lame", 44_100),
        (".m4a", "aac", 48_000),
    ],
)
def test_load_audio_stereo_input_downmixed_and_resampled(
    tmp_path: Path, suffix: str, codec: str, rate: int
) -> None:
    path = media.audio_only(tmp_path / f"st{suffix}", 4.0, codec, rate=rate, freqs=(440, 1000))
    result = _load(path)
    _assert_valid_samples(result)
    assert result.media.duration_s == pytest.approx(4.0, abs=0.1)
    left, right = _band_peak(result.samples, 440), _band_peak(result.samples, 1000)
    # both channels are present in the mono signal, with comparable weight
    assert min(left, right) > 0.5 * max(left, right)


# --- scenario 4: AVI without an index ----------------------------------------------


def test_avi_has_index_true_for_normal_avi(tmp_path: Path) -> None:
    assert audio.avi_has_index(media.tone_avi(tmp_path / "a.avi", 3.0)) is True


def test_avi_has_index_false_when_idx1_renamed(tmp_path: Path) -> None:
    src = media.tone_avi(tmp_path / "a.avi", 3.0)
    assert audio.avi_has_index(media.strip_index(src, tmp_path / "noidx.avi")) is False


def test_avi_has_index_true_with_opendml_avix_riff(tmp_path: Path) -> None:
    src = media.tone_avi(tmp_path / "a.avi", 3.0)
    path = media.strip_index(src, tmp_path / "odml.avi")
    # A second top-level RIFF of form AVIX (OpenDML / AVI 2.0) with an empty movi list.
    movi = b"LIST" + (4).to_bytes(4, "little") + b"movi"
    with path.open("ab") as f:
        f.write(b"RIFF" + (4 + len(movi)).to_bytes(4, "little") + b"AVIX" + movi)
    assert audio.avi_has_index(path) is True


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: media.mp4_aac(p / "a.mp4", 2.0), id="mp4"),
        pytest.param(lambda p: media.random_bytes(p / "noise.avi"), id="random_bytes"),
        pytest.param(lambda p: _empty(p / "empty.avi"), id="empty"),
        pytest.param(lambda p: p / "missing.avi", id="missing"),
    ],
)
def test_avi_has_index_true_without_evidence(tmp_path: Path, build: Callable[[Path], Path]) -> None:
    assert audio.avi_has_index(build(tmp_path)) is True


def test_load_audio_avi_without_index_sets_seek_warning(tmp_path: Path) -> None:
    src = media.tone_avi(tmp_path / "a.avi", 4.0, vbr=True)
    info = _load(media.strip_index(src, tmp_path / "noidx.avi")).media
    assert info.seek_warning is True


def test_load_audio_avi_without_index_duration_from_samples(tmp_path: Path) -> None:
    src = media.tone_avi(tmp_path / "a.avi", 4.0, vbr=True)
    full = _load(src)
    stripped = _load(media.strip_index(src, tmp_path / "noidx.avi"))
    _assert_valid_samples(stripped)
    assert stripped.samples.size == pytest.approx(full.samples.size, abs=1152)
    assert stripped.media.duration_s == pytest.approx(4.0, abs=0.1)


# --- scenario 5: audio vs video drift ------------------------------------------------


@pytest.mark.parametrize(
    ("audio_s", "video_s", "warning"),
    [
        pytest.param(4.0, 7.0, True, id="video_3s_longer"),
        pytest.param(7.0, 4.0, True, id="audio_3s_longer"),
        pytest.param(5.0, 5.6, False, id="within_tolerance"),
        pytest.param(5.0, 5.0, False, id="equal"),
    ],
)
def test_load_audio_seek_warning_from_audio_video_drift(
    tmp_path: Path, audio_s: float, video_s: float, warning: bool
) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", audio_s, video_seconds=video_s)
    result = _load(path)
    assert result.media.seek_warning is warning
    assert result.media.duration_s == pytest.approx(audio_s, abs=0.05)


# --- scenario 6: memory check -----------------------------------------------------------


def test_load_audio_insufficient_memory_raises_before_decoding(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 3.0)
    flag = CountingFlag()
    with pytest.raises(errors.InsufficientMemory) as info:
        audio.load_audio(path, cancel=flag, available_memory=lambda: 1 * MIB)
    assert flag.calls == 0  # no packet was read
    assert info.value.params["needed_mb"] > info.value.params["available_mb"]


def test_insufficient_memory_is_ingest_error() -> None:
    assert issubclass(errors.InsufficientMemory, errors.IngestError)
    assert errors.InsufficientMemory.code == "ingest.insufficient_memory"


def test_load_audio_insufficient_memory_params_are_whole_mib(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 3.0)
    with pytest.raises(errors.InsufficientMemory) as info:
        audio.load_audio(path, available_memory=lambda: 100 * MIB)
    params = info.value.params
    assert isinstance(params["needed_mb"], int)
    assert isinstance(params["available_mb"], int)
    assert params["available_mb"] == 100
    assert params["needed_mb"] == pytest.approx(_needed_mb(3.0), abs=1)


def test_load_audio_unknown_memory_skips_check(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 3.0)
    result = audio.load_audio(path, available_memory=lambda: None)
    assert result.media.duration_s == pytest.approx(3.0, abs=0.05)


def test_load_audio_enough_memory_passes(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 3.0)
    result = audio.load_audio(path, available_memory=_plenty)
    assert result.media.duration_s == pytest.approx(3.0, abs=0.05)


def test_load_audio_memory_reserve_alone_is_not_enough(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 10.0)
    with pytest.raises(errors.InsufficientMemory):
        audio.load_audio(path, available_memory=lambda: audio.MEMORY_RESERVE)


def test_load_audio_memory_check_counts_audio_size_on_top_of_reserve(tmp_path: Path) -> None:
    # 10 s needs ~672 kB on top of the reserve: 300 kB extra is too little.
    path = media.avi_pcm(tmp_path / "a.avi", 10.0)
    with pytest.raises(errors.InsufficientMemory):
        audio.load_audio(path, available_memory=lambda: audio.MEMORY_RESERVE + 300_000)


def test_load_audio_memory_reserve_plus_audio_size_is_enough(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 10.0)
    result = audio.load_audio(path, available_memory=lambda: audio.MEMORY_RESERVE + 2 * MIB)
    assert result.media.duration_s == pytest.approx(10.0, abs=0.05)


def test_load_audio_needed_mb_follows_header_duration(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 2.0)
    hour = media.set_avi_header_length(src, tmp_path / "hour.avi", 3600.0)
    assert media.header_duration_s(hour) == pytest.approx(3600.0)
    with pytest.raises(errors.InsufficientMemory) as info:
        audio.load_audio(hour, available_memory=lambda: 1 * MIB)
    assert info.value.params["needed_mb"] == pytest.approx(_needed_mb(3600.0), abs=1)


def test_load_audio_needed_mb_scales_with_duration(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 2.0)
    needed: list[int] = []
    for seconds in (1800.0, 3600.0):
        path = media.set_avi_header_length(src, tmp_path / f"h{int(seconds)}.avi", seconds)
        with pytest.raises(errors.InsufficientMemory) as info:
            audio.load_audio(path, available_memory=lambda: 1 * MIB)
        needed.append(info.value.params["needed_mb"])
    per_half_hour = 1800 * audio.BYTES_PER_SECOND * 1.05 / MIB  # ~115 MiB
    assert needed[1] - needed[0] == pytest.approx(per_half_hour, abs=2)


def test_load_audio_default_memory_source_is_platform(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    fake_platform.memory = 1 * MIB
    path = media.avi_pcm(tmp_path / "a.avi", 2.0)
    with pytest.raises(errors.InsufficientMemory):
        audio.load_audio(path)
    assert fake_platform.memory_calls >= 1


def test_load_audio_default_memory_source_unknown_skips_check(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    fake_platform.memory = None
    path = media.avi_pcm(tmp_path / "a.avi", 2.0)
    assert audio.load_audio(path).media.duration_s == pytest.approx(2.0, abs=0.05)
    assert fake_platform.memory_calls >= 1


# --- scenario 11: header lies (buffer growth) ---------------------------------------------


def test_load_audio_header_shorter_than_audio_grows_buffer(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 5.0)
    short = media.set_avi_header_length(src, tmp_path / "short.avi", 0.2)
    assert media.header_duration_s(short) == pytest.approx(0.2, abs=0.05)
    result = _load(short)
    _assert_valid_samples(result)
    assert result.media.duration_s == pytest.approx(5.0, abs=0.01)
    assert _dominant_hz(result.samples) == pytest.approx(FREQ, abs=5.0)


def test_load_audio_buffer_growth_repeats_memory_check(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 5.0)
    short = media.set_avi_header_length(src, tmp_path / "short.avi", 0.2)
    memory = MemorySequence([PLENTY])
    _load(short, available_memory=memory)
    assert memory.calls >= 2


def test_load_audio_buffer_growth_without_memory_raises(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 5.0)
    short = media.set_avi_header_length(src, tmp_path / "short.avi", 0.2)
    # Enough for the header estimate, then nothing left once the buffer has to grow.
    memory = MemorySequence([PLENTY, audio.MEMORY_RESERVE])
    with pytest.raises(errors.InsufficientMemory):
        _load(short, available_memory=memory)


def test_load_audio_header_longer_than_audio_trims_to_decoded(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 3.0)
    long = media.set_avi_header_length(src, tmp_path / "long.avi", 60.0)
    result = _load(long)
    _assert_valid_samples(result)
    assert result.samples.size == pytest.approx(3.0 * SR, abs=SR // 100)


# --- scenario 7: cancellation --------------------------------------------------------------


def test_ingest_cancelled_is_ingest_error() -> None:
    assert issubclass(errors.IngestCancelled, errors.IngestError)
    assert errors.IngestCancelled.code == "ingest.cancelled"


def test_load_audio_cancel_set_from_start_raises(tmp_path: Path) -> None:
    path = media.tone_avi(tmp_path / "a.avi", 3.0)
    with pytest.raises(errors.IngestCancelled):
        _load(path, cancel=CountingFlag(set_after=0))


def test_load_audio_cancel_accepts_threading_event(tmp_path: Path) -> None:
    path = media.tone_avi(tmp_path / "a.avi", 3.0)
    event = threading.Event()
    event.set()
    with pytest.raises(errors.IngestCancelled):
        _load(path, cancel=event)


def test_load_audio_cancel_mid_decode_raises_at_next_check(tmp_path: Path) -> None:
    path = media.tone_avi(tmp_path / "a.avi", 5.0)
    assert media.audio_packet_count(path) > 40
    flag = CountingFlag(set_after=20)
    with pytest.raises(errors.IngestCancelled):
        _load(path, cancel=flag)
    assert flag.calls == 21  # raised at the first check that saw the flag set


def test_load_audio_cancel_checked_before_every_audio_packet(tmp_path: Path) -> None:
    path = media.tone_avi(tmp_path / "a.avi", 5.0)
    flag = CountingFlag()
    _load(path, cancel=flag)
    assert flag.calls >= media.audio_packet_count(path)


# --- scenario 8: bad input ---------------------------------------------------------------------


def test_load_audio_video_only_file_raises_decode_failed(tmp_path: Path) -> None:
    path = media.video_only(tmp_path / "v.mp4", 2.0)
    with pytest.raises(errors.AudioDecodeFailed):
        _load(path)


def test_load_audio_random_bytes_raise_decode_failed(tmp_path: Path) -> None:
    with pytest.raises(errors.AudioDecodeFailed):
        _load(media.random_bytes(tmp_path / "noise.avi"))


def test_load_audio_empty_file_raises_decode_failed(tmp_path: Path) -> None:
    with pytest.raises(errors.AudioDecodeFailed):
        _load(_empty(tmp_path / "empty.avi"))


def test_load_audio_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as info:
        _load(tmp_path / "missing.avi")
    assert not isinstance(info.value, errors.ArdError)


# --- scenario 9: truncated file --------------------------------------------------------------


def test_load_audio_truncated_avi_returns_shorter_valid_audio(tmp_path: Path) -> None:
    src = media.tone_avi(tmp_path / "a.avi", 5.0, vbr=True)
    cut = media.truncate(src, tmp_path / "cut.avi", 0.6)
    result = _load(cut)
    _assert_valid_samples(result)
    assert 1.0 < result.media.duration_s < 4.5
    assert result.media.seek_warning is True  # idx1 was at the end and is gone


# --- scenario 10: the source file is never modified -----------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: media.tone_avi(p / "a.avi", 3.0, vbr=True), id="avi_mp3"),
        pytest.param(
            lambda p: media.strip_index(media.tone_avi(p / "a.avi", 3.0), p / "noidx.avi"),
            id="avi_without_index",
        ),
        pytest.param(lambda p: media.mp4_aac(p / "a.mp4", 3.0), id="mp4_aac"),
    ],
)
def test_load_audio_leaves_source_file_unmodified(
    tmp_path: Path, build: Callable[[Path], Path]
) -> None:
    path = build(tmp_path)
    before = (path.stat().st_size, path.stat().st_mtime_ns, media.sha256(path))
    _load(path)
    audio.avi_has_index(path)
    after = (path.stat().st_size, path.stat().st_mtime_ns, media.sha256(path))
    assert after == before


def test_load_audio_writes_no_files_next_to_source(tmp_path: Path) -> None:
    folder = tmp_path / "src"
    path = media.tone_avi(folder / "a.avi", 3.0)
    before = sorted(folder.iterdir())
    _load(path)
    assert sorted(folder.iterdir()) == before


# --- review findings (M2 S5) ---------------------------------------------------------------


def test_load_audio_header_claiming_hours_decodes_with_limited_memory(tmp_path: Path) -> None:
    # A damaged header (interrupted recording, HLD §6.7) must not reject a short recording.
    src = media.avi_pcm(tmp_path / "a.avi", 3.0)
    huge = media.set_avi_header_length(src, tmp_path / "huge.avi", 12 * 3600.0)
    limited = audio.MEMORY_RESERVE + 1024 * MIB  # 1 GiB on top of the reserve
    result = audio.load_audio(huge, available_memory=lambda: limited)
    assert result.media.duration_s == pytest.approx(3.0, abs=0.05)


def test_load_audio_first_allocation_is_capped(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 2.0)
    huge = media.set_avi_header_length(src, tmp_path / "huge.avi", 12 * 3600.0)
    with pytest.raises(errors.InsufficientMemory) as info:
        audio.load_audio(huge, available_memory=lambda: 1 * MIB)
    cap_mb = (
        audio.MAX_FIRST_ALLOCATION_S * audio.BYTES_PER_SECOND * 1.05 + audio.MEMORY_RESERVE
    ) / MIB
    assert info.value.params["needed_mb"] <= cap_mb + 1


def test_load_audio_allocation_failure_is_insufficient_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 2.0)

    def fail(*_: object, **__: object) -> None:
        raise MemoryError

    monkeypatch.setattr(audio.np, "empty", fail)
    with pytest.raises(errors.InsufficientMemory):
        audio.load_audio(path, available_memory=lambda: None)


def test_load_audio_non_ascii_file_name(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "zażółć gęślą jaźń.avi", 2.0)
    result = _load(path)
    assert result.media.duration_s == pytest.approx(2.0, abs=0.05)


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions")
def test_load_audio_unreadable_file_raises_permission_error(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 1.0)
    path.chmod(0)
    try:
        with pytest.raises(PermissionError) as info:
            _load(path)
        assert not isinstance(info.value, errors.ArdError)
    finally:
        path.chmod(0o644)


def test_avi_has_index_tiny_list_chunk_reads_no_further(tmp_path: Path) -> None:
    path = tmp_path / "bad.avi"
    body = b"AVI " + b"LIST" + (2).to_bytes(4, "little") + b"hd" + b"\x00" * 64
    path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)
    assert audio.avi_has_index(path) is False


def test_load_audio_returned_samples_own_their_memory(tmp_path: Path) -> None:
    # The trim at the end must not keep a larger buffer alive behind a view.
    result = _load(media.avi_pcm(tmp_path / "a.avi", 2.0))
    assert result.samples.base is None
    assert result.samples.flags.owndata
