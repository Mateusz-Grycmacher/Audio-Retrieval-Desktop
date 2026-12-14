"""Recordings too long for the memory, decoded in parts (LLD §6.2 "Audio", ADR-0032).

`AudioReader` on real PyAV and small generated media, with small `PartLimits` and an
injected `available_memory` computed from the public constants. `load_audio` with unknown
memory is the oracle for the samples of the whole recording. New names are reached through
the module (`audio.AudioReader`), so each test fails on its own.
"""

from __future__ import annotations

import gc
import math
import struct
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import media
from ard.core import errors
from ard.core.db.types import MediaInfo
from ard.ingest import asr, audio
from fakes import CountingFlag, FakeASR, FakePlatform, MemorySequence

SR = 16_000
MIB = 1024 * 1024
PLENTY = 64 * 1024 * MIB
MAX_PART_S = 10.0
MIN_PART_S = 4.0
WINDOW_S = 1.0
TWO_SAMPLES_S = 2 / SR  # rounding of seconds to whole samples


# --- helpers -----------------------------------------------------------------------


@dataclass(frozen=True)
class Got:
    """A copy of one part (the original is a view, valid only until the next part)."""

    start_s: float
    last: bool
    samples: np.ndarray

    @property
    def seconds(self) -> float:
        return self.samples.size / SR


def _limits(**kwargs: float) -> audio.PartLimits:
    values = {"max_part_s": MAX_PART_S, "min_part_s": MIN_PART_S, "window_s": WINDOW_S}
    return audio.PartLimits(**(values | kwargs))


def _need_bytes(seconds: float) -> int:
    """The documented memory for `seconds` of audio."""
    per_second = audio.BYTES_PER_SECOND + audio.ASR_WORK_PER_SECOND
    return math.ceil(seconds * per_second) + audio.MEMORY_RESERVE


def _memory_for(seconds: float) -> Callable[[], int]:
    """`available_memory` that fits `seconds` of audio and (almost) nothing more."""
    available = _need_bytes(seconds) + 16
    return lambda: available


def _reader(path: Path, memory: Callable[[], int | None], **kwargs: Any) -> audio.AudioReader:
    kwargs.setdefault("limits", _limits())
    return audio.AudioReader(path, available_memory=memory, **kwargs)


def _read(
    path: Path, memory: Callable[[], int | None], **kwargs: Any
) -> tuple[list[Got], MediaInfo]:
    with _reader(path, memory, **kwargs) as reader:
        parts = [Got(p.start_s, p.last, p.samples.copy()) for p in reader.parts()]
        return parts, reader.media


def _whole(path: Path) -> audio.Audio:
    return audio.load_audio(path, available_memory=lambda: None)


def _assert_complete(parts: list[Got], path: Path) -> None:
    """The parts are exactly the recording: no sample lost, repeated or moved."""
    assert parts
    assert [p.last for p in parts] == [False] * (len(parts) - 1) + [True]
    assert all(p.samples.size > 0 for p in parts)
    position = 0
    for p in parts:
        assert p.start_s == pytest.approx(position / SR, abs=1e-6)
        position += p.samples.size
    joined = np.concatenate([p.samples for p in parts])
    assert np.array_equal(joined, _whole(path).samples)


def _cuts(parts: list[Got]) -> list[float]:
    return [p.start_s for p in parts[1:]]


def _assert_released(path: Path) -> None:
    """Nobody holds the file open: it can be renamed and deleted on every OS."""
    if sys.platform == "linux":
        handles = []
        for fd in Path("/proc/self/fd").iterdir():
            try:
                handles.append(str(fd.readlink()))
            except OSError:  # the descriptor of the listing itself
                continue
        assert str(path.resolve()) not in handles
    moved = path.with_name("moved" + path.suffix)
    path.rename(moved)
    moved.unlink()


# --- contract ------------------------------------------------------------------------


def test_part_limits_defaults_match_contract() -> None:
    limits = audio.PartLimits()
    assert (limits.max_part_s, limits.min_part_s, limits.window_s) == (7200.0, 600.0, 60.0)


# --- whole recordings ------------------------------------------------------------------


@pytest.mark.parametrize("available", [PLENTY, None], ids=["enough", "unknown"])
def test_reader_recording_that_fits_is_one_part(tmp_path: Path, available: int | None) -> None:
    # Longer than max_part_s: only the memory decides about splitting.
    path = media.avi_pcm(tmp_path / "a.avi", 20.0)
    parts, info = _read(path, lambda: available)
    assert [(p.start_s, p.last) for p in parts] == [(0.0, True)]
    _assert_complete(parts, path)
    assert info == _whole(path).media


def test_reader_part_samples_are_mono_float32_in_range(tmp_path: Path) -> None:
    signal = 3.0 * media.tone_signal(20.0, SR)  # peaks at 1.5: has to be clipped
    path = tmp_path / "loud.wav"
    media.write_media(path, 20.0, acodec="pcm_f32le", rate=SR, signal=signal)
    parts, _ = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) > 1
    for p in parts:
        assert p.samples.dtype == np.float32
        assert p.samples.ndim == 1
        assert float(np.abs(p.samples).max()) == 1.0


@pytest.mark.parametrize(
    ("fits_s", "split"),
    [pytest.param(21.1, False, id="just_enough"), pytest.param(20.9, True, id="just_too_little")],
)
def test_reader_splits_only_when_header_length_plus_margin_does_not_fit(
    tmp_path: Path, fits_s: float, split: bool
) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 20.0)  # needs 1.05 * 20 = 21 s
    parts, _ = _read(path, _memory_for(fits_s))
    assert (len(parts) > 1) is split


def test_reader_short_recording_that_fits_ignores_the_shortest_part(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 2.0)
    parts, _ = _read(path, _memory_for(3.0))  # less than min_part_s
    assert len(parts) == 1
    _assert_complete(parts, path)


def test_reader_default_memory_source_is_platform(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    fake_platform.memory = 1 * MIB
    path = media.gap_wav(tmp_path / "a.wav", 2.0)
    with pytest.raises(errors.InsufficientMemory), audio.AudioReader(path) as reader:
        next(iter(reader.parts()))
    assert fake_platform.memory_calls >= 1


# --- several parts ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: media.gap_wav(p / "a.wav", 35.0), id="wav_16k"),
        pytest.param(lambda p: media.avi_pcm(p / "a.avi", 35.0), id="avi_pcm_44k"),
        pytest.param(lambda p: media.tone_avi(p / "a.avi", 35.0, vbr=True), id="avi_mp3_vbr"),
    ],
)
def test_reader_parts_joined_are_the_whole_recording(
    tmp_path: Path, build: Callable[[Path], Path]
) -> None:
    path = build(tmp_path)
    parts, _ = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) >= 4
    _assert_complete(parts, path)


def test_reader_no_part_is_longer_than_max_part(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 35.0)
    parts, _ = _read(path, _memory_for(30.0))  # memory allows more than max_part_s
    assert len(parts) >= 4
    assert max(p.seconds for p in parts) <= MAX_PART_S + TWO_SAMPLES_S


def test_reader_parts_fit_the_memory_below_max_part(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 35.0)
    parts, _ = _read(path, _memory_for(6.0))
    assert max(p.seconds for p in parts) <= 6.0 + TWO_SAMPLES_S
    _assert_complete(parts, path)


def test_reader_slightly_too_long_recording_has_no_tiny_last_part(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 11.0)
    parts, _ = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) == 2
    for p in parts:
        assert p.seconds == pytest.approx(5.5, abs=WINDOW_S + TWO_SAMPLES_S)


def test_reader_recording_that_fits_only_without_the_margin_is_one_part(tmp_path: Path) -> None:
    # 20 s + 2 windows of 0.2 s fit, 1.05 * 20 s does not: n = ceil(20 / 20.2) = 1.
    path = media.gap_wav(tmp_path / "a.wav", 20.0)
    parts, _ = _read(path, _memory_for(20.6), limits=_limits(max_part_s=60.0, window_s=0.2))
    assert len(parts) == 1
    _assert_complete(parts, path)


def test_reader_decodes_the_file_once(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    whole, split = CountingFlag(), CountingFlag()
    audio.load_audio(path, available_memory=lambda: None, cancel=whole)
    parts, _ = _read(path, _memory_for(MAX_PART_S), cancel=split)
    assert len(parts) > 1
    assert split.calls == whole.calls  # one check per packet read


@pytest.fixture(scope="module")
def module_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("parts")


@settings(max_examples=25, deadline=None)
@given(
    tenths=st.integers(20, 300),
    fits_tenths=st.integers(42, 120),
    gap_at=st.floats(0.0, 1.0),
)
def test_reader_parts_are_complete_bounded_and_even_for_any_length(
    module_dir: Path, tenths: int, fits_tenths: int, gap_at: float
) -> None:
    seconds, fits_s = tenths / 10, fits_tenths / 10
    gap = gap_at * seconds
    path = media.gap_wav(module_dir / "a.wav", seconds, [(gap, gap + 0.7, 0.0)])
    parts, info = _read(path, _memory_for(fits_s))
    _assert_complete(parts, path)
    assert info.duration_s == pytest.approx(seconds, abs=1e-3)
    if len(parts) > 1:
        lengths = [p.seconds for p in parts]
        assert max(lengths) <= min(fits_s, MAX_PART_S) + TWO_SAMPLES_S
        assert max(lengths) - min(lengths) <= 4 * WINDOW_S + TWO_SAMPLES_S


# --- the cut ------------------------------------------------------------------------------

# 20 s with parts of at most 10 s and a 1 s window: n = ceil(20 / 8) = 3 equal parts.
CUT_SECONDS = 20.0
TARGETS = (CUT_SECONDS / 3, 2 * CUT_SECONDS / 3)

Gap = tuple[float, float, float]


def _cut_positions(tmp_path: Path, gaps: list[Gap]) -> list[float]:
    path = media.gap_wav(tmp_path / "a.wav", CUT_SECONDS, gaps)
    parts, _ = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) == 3
    return _cuts(parts)


@pytest.mark.parametrize("gain", [0.0, 0.05], ids=["digital_silence", "quiet_noise"])
def test_reader_cuts_in_the_middle_of_a_pause_near_the_target(tmp_path: Path, gain: float) -> None:
    # One pause before its target, one after it, both inside the window; 0.6 s each.
    pauses = [(TARGETS[0] - 0.85, TARGETS[0] - 0.25), (TARGETS[1] + 0.15, TARGETS[1] + 0.75)]
    cuts = _cut_positions(tmp_path, [(a, b, gain) for a, b in pauses])
    for cut, (start, end) in zip(cuts, pauses, strict=True):
        assert cut == pytest.approx((start + end) / 2, abs=0.08)


def test_reader_cuts_in_the_quieter_of_two_pauses(tmp_path: Path) -> None:
    t = TARGETS[0]
    noisy, silent = (t - 0.35, t + 0.25, 0.1), (t + 0.3, t + 0.9, 0.0)
    cut = _cut_positions(tmp_path, [noisy, silent])[0]
    assert silent[0] < cut < silent[1]


def test_reader_cuts_in_the_pause_nearest_to_the_target_on_a_tie(tmp_path: Path) -> None:
    t = TARGETS[0]
    far, near = (t - 0.95, t - 0.35, 0.0), (t + 0.05, t + 0.65, 0.0)
    cut = _cut_positions(tmp_path, [far, near])[0]
    assert near[0] < cut < near[1]


def test_reader_prefers_a_long_pause_to_a_short_gap_between_words(tmp_path: Path) -> None:
    t = TARGETS[0]
    short, long = (t - 0.05, t + 0.05, 0.0), (t - 0.85, t - 0.25, 0.0)
    cut = _cut_positions(tmp_path, [short, long])[0]
    assert long[0] < cut < long[1]


def test_reader_ignores_a_pause_outside_the_window(tmp_path: Path) -> None:
    t = TARGETS[0]
    cut = _cut_positions(tmp_path, [(t - 2.5, t - 1.5, 0.0)])[0]
    assert abs(cut - t) <= WINDOW_S + TWO_SAMPLES_S


def test_reader_uniform_tone_is_still_cut_within_the_window(tmp_path: Path) -> None:
    cuts = _cut_positions(tmp_path, [])
    for cut, target in zip(cuts, TARGETS, strict=True):
        assert abs(cut - target) <= WINDOW_S + TWO_SAMPLES_S


def test_reader_silent_recording_is_cut_at_the_targets(tmp_path: Path) -> None:
    cuts = _cut_positions(tmp_path, [(0.0, CUT_SECONDS, 0.0)])
    assert cuts == pytest.approx(TARGETS, abs=0.03)  # 20 ms steps


# --- not enough memory ----------------------------------------------------------------------


def _insufficient(
    path: Path, memory: Callable[[], int | None], **kwargs: Any
) -> errors.InsufficientMemory:
    with (
        pytest.raises(errors.InsufficientMemory) as info,
        _reader(path, memory, **kwargs) as reader,
    ):
        for _ in reader.parts():
            pass
    return info.value


def test_reader_memory_below_the_shortest_part_raises_before_decoding(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 20.0)
    flag = CountingFlag()
    error = _insufficient(path, _memory_for(MIN_PART_S - 1), cancel=flag)
    assert flag.calls == 0  # no packet was read
    assert error.params["needed_mb"] == math.ceil(_need_bytes(MIN_PART_S) / MIB)
    assert error.params["available_mb"] == _memory_for(MIN_PART_S - 1)() // MIB


def test_reader_memory_for_exactly_the_shortest_part_is_enough(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 12.0)
    parts, _ = _read(path, _memory_for(MIN_PART_S))
    assert max(p.seconds for p in parts) <= MIN_PART_S + TWO_SAMPLES_S
    _assert_complete(parts, path)


@pytest.mark.parametrize(
    ("header_s", "needed_s"),
    [
        pytest.param(3600.0, 600.0, id="long_recording_needs_the_shortest_part"),
        pytest.param(20.0, 21.0, id="short_recording_needs_itself"),
    ],
)
def test_reader_needed_memory_with_default_limits(
    tmp_path: Path, header_s: float, needed_s: float
) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 2.0)
    path = media.set_avi_header_length(src, tmp_path / "h.avi", header_s)
    error = _insufficient(path, _memory_for(10.0), limits=audio.PartLimits())
    assert error.params["needed_mb"] == pytest.approx(_need_bytes(needed_s) / MIB, abs=1)
    assert error.params["available_mb"] == _memory_for(10.0)() // MIB


# --- headers that lie ---------------------------------------------------------------------


def test_reader_overstating_header_gives_one_part_of_the_real_length(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 5.0)
    path = media.set_avi_header_length(src, tmp_path / "long.avi", 3600.0)
    parts, info = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) == 1
    _assert_complete(parts, path)
    assert info.duration_s == pytest.approx(5.0, abs=0.01)


@pytest.mark.parametrize("seconds", [7.9, 8.0, 8.9, 9.0, 9.1, 16.0, 17.0])
def test_reader_overstating_header_ends_correctly_around_a_cut(
    tmp_path: Path, seconds: float
) -> None:
    # 80 s claimed: 10 parts of 8 s, the first cut is made once 9 s are decoded.
    src = media.avi_pcm(tmp_path / "a.avi", seconds)
    path = media.set_avi_header_length(src, tmp_path / "long.avi", 80.0)
    parts, info = _read(path, _memory_for(MAX_PART_S))
    _assert_complete(parts, path)
    assert info.duration_s == pytest.approx(seconds, abs=0.01)


def test_reader_understating_header_in_parts_mode_stays_complete_and_bounded(
    tmp_path: Path,
) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 35.0)
    path = media.set_avi_header_length(src, tmp_path / "short.avi", 12.0)
    parts, info = _read(path, _memory_for(MAX_PART_S))
    _assert_complete(parts, path)
    assert max(p.seconds for p in parts) <= MAX_PART_S + TWO_SAMPLES_S
    assert info.duration_s == pytest.approx(35.0, abs=0.01)


def _understated(tmp_path: Path, seconds: float, header_s: float) -> Path:
    src = media.avi_pcm(tmp_path / "a.avi", seconds)
    path = media.set_avi_header_length(src, tmp_path / "short.avi", header_s)
    assert media.header_duration_s(path) == pytest.approx(header_s, abs=0.05)
    return path


def test_reader_buffer_grows_in_one_part_with_enough_memory(tmp_path: Path) -> None:
    path = _understated(tmp_path, 20.0, 5.0)
    memory = MemorySequence([PLENTY])
    parts, _ = _read(path, memory)
    assert len(parts) == 1
    assert memory.calls >= 2  # checked again for the growth
    _assert_complete(parts, path)


def test_reader_growth_counts_the_replaced_buffer_as_available(tmp_path: Path) -> None:
    # 5.25 s grow once by 25 %. The old buffer (336 kB) covers the missing 200 kB.
    path = _understated(tmp_path, 6.0, 5.0)
    memory = MemorySequence([PLENTY, _need_bytes(1.25 * 5.25) - 200_000])
    parts, _ = _read(path, memory)
    assert len(parts) == 1
    _assert_complete(parts, path)


@pytest.mark.parametrize("growths", [0, 1])
def test_reader_continues_in_parts_when_memory_runs_out_during_growth(
    tmp_path: Path, growths: int
) -> None:
    path = _understated(tmp_path, 20.0, 5.0)
    memory = MemorySequence([PLENTY] * (1 + growths) + [audio.MEMORY_RESERVE])
    parts, info = _read(path, memory)
    assert len(parts) > 1
    buffer_s = 5.25 * 1.25**growths
    assert max(p.seconds for p in parts) <= buffer_s + 0.1  # the buffer keeps its size
    _assert_complete(parts, path)
    assert info == _whole(path).media


def test_reader_failed_growth_allocation_continues_in_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _understated(tmp_path, 20.0, 5.0)
    expected = _whole(path).samples
    real_empty = np.empty

    def limited(shape: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        if isinstance(shape, int) and shape > 6 * SR:
            raise MemoryError
        return real_empty(shape, *args, **kwargs)

    monkeypatch.setattr(audio.np, "empty", limited)
    parts, _ = _read(path, lambda: None)
    assert len(parts) > 1
    assert np.array_equal(np.concatenate([p.samples for p in parts]), expected)


def test_reader_growth_without_memory_below_the_shortest_part_raises(tmp_path: Path) -> None:
    path = _understated(tmp_path, 20.0, 2.0)  # 2.1 s decoded, min_part_s is 4
    error = _insufficient(path, MemorySequence([PLENTY, audio.MEMORY_RESERVE]))
    assert error.params["needed_mb"] > error.params["available_mb"]


# --- media -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "seek_warning"),
    [
        pytest.param(lambda p: media.avi_pcm(p / "a.avi", 25.0), False, id="clean"),
        pytest.param(
            lambda p: media.strip_index(media.avi_pcm(p / "a.avi", 25.0), p / "n.avi"),
            True,
            id="no_index",
        ),
        pytest.param(
            lambda p: media.avi_pcm(p / "a.avi", 25.0, video_seconds=28.0), True, id="drift"
        ),
    ],
)
def test_reader_media_describes_the_whole_recording(
    tmp_path: Path, build: Callable[[Path], Path], seek_warning: bool
) -> None:
    path = build(tmp_path)
    parts, info = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) > 1
    assert info == _whole(path).media
    assert info.duration_s == pytest.approx(25.0, abs=0.01)
    assert info.seek_warning is seek_warning


def test_reader_media_is_available_only_from_the_last_part_on(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 20.0)
    with _reader(path, _memory_for(MAX_PART_S)) as reader:
        with pytest.raises(RuntimeError):
            _ = reader.media
        seen = []
        for part in reader.parts():
            seen.append(part.last)
            if part.last:
                assert reader.media.duration_s == pytest.approx(20.0, abs=1e-3)
            else:
                with pytest.raises(RuntimeError):
                    _ = reader.media
    assert seen == [False, False, True]


# --- length from the header (progress of stage A, LLD §6.5) ----------------------------------


@pytest.mark.parametrize("claimed_s", [None, 1.0, 60.0], ids=["true", "too_short", "too_long"])
def test_reader_header_s_is_the_claimed_length_before_decoding(
    tmp_path: Path, claimed_s: float | None
) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 3.0)
    if claimed_s is not None:
        path = media.set_avi_header_length(path, tmp_path / "b.avi", claimed_s)
    expected = media.header_duration_s(path)
    with _reader(path, lambda: PLENTY) as reader:
        assert reader.header_s == pytest.approx(expected)
        assert reader.header_s == pytest.approx(claimed_s or 3.0, abs=0.25)


def test_reader_header_s_is_none_when_the_header_has_no_length(tmp_path: Path) -> None:
    path = media.live_mkv(tmp_path / "a.mkv", 1.0)
    with _reader(path, lambda: None) as reader:
        assert reader.header_s is None


# --- cancellation and release ---------------------------------------------------------------


@pytest.mark.parametrize("fraction", [0.0, 0.1, 0.5, 0.95])
def test_reader_cancel_during_any_part_raises_at_the_next_packet(
    tmp_path: Path, fraction: float
) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    set_after = int(media.audio_packet_count(path) * fraction)
    flag = CountingFlag(set_after)
    with pytest.raises(errors.IngestCancelled):
        _read(path, _memory_for(MAX_PART_S), cancel=flag)
    assert flag.calls == set_after + 1
    _assert_released(path)


def test_reader_cancel_between_parts_raises(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    event = threading.Event()
    starts = []
    with (
        pytest.raises(errors.IngestCancelled),
        _reader(path, _memory_for(MAX_PART_S), cancel=event) as reader,
    ):
        for part in reader.parts():
            starts.append(part.start_s)
            event.set()
    assert starts == [0.0]
    _assert_released(path)


def test_reader_cancel_keeps_no_audio_in_the_traceback(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    event = threading.Event()
    buffer = None
    with (
        pytest.raises(errors.IngestCancelled) as info,
        _reader(path, _memory_for(MAX_PART_S), cancel=event) as reader,
    ):
        for part in reader.parts():
            buffer = weakref.ref(part.samples if part.samples.base is None else part.samples.base)
            event.set()
            del part
    gc.collect()
    assert info.value.__traceback__ is not None
    assert buffer is not None
    assert buffer() is None


def test_reader_close_before_the_last_part_releases_file_and_buffer(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    reader = _reader(path, _memory_for(MAX_PART_S))
    parts = reader.parts()
    part = next(parts)
    assert part.last is False
    buffer = weakref.ref(part.samples if part.samples.base is None else part.samples.base)
    del part
    reader.close()
    _assert_released(path)  # although the iterator still exists
    del parts
    gc.collect()
    assert buffer() is None


def test_reader_leaving_the_context_early_releases_the_file(tmp_path: Path) -> None:
    path = media.avi_pcm(tmp_path / "a.avi", 25.0)
    with _reader(path, _memory_for(MAX_PART_S)) as reader:
        parts = reader.parts()
        next(parts)
    _assert_released(path)


def test_reader_closed_without_reading_releases_the_file(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 2.0)
    with _reader(path, lambda: PLENTY) as reader:
        reader.close()  # leaving the context closes it again
    _assert_released(path)


def test_reader_failed_memory_check_releases_the_file(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 20.0)
    _insufficient(path, _memory_for(1.0))
    _assert_released(path)


def test_reader_leaves_source_unmodified_and_writes_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    folder = tmp_path / "src"
    path = media.avi_pcm(folder / "a.avi", 25.0)
    before = (path.stat().st_size, path.stat().st_mtime_ns, media.sha256(path))
    parts, _ = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) > 1
    assert (path.stat().st_size, path.stat().st_mtime_ns, media.sha256(path)) == before
    assert list(folder.iterdir()) == [path]
    assert list(temp.iterdir()) == []


# --- bad input --------------------------------------------------------------------------------


def _empty(path: Path) -> Path:
    path.write_bytes(b"")
    return path


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda p: media.video_only(p / "v.mp4", 2.0), id="no_audio_stream"),
        pytest.param(lambda p: media.random_bytes(p / "noise.avi"), id="random_bytes"),
        pytest.param(lambda p: _empty(p / "empty.avi"), id="empty"),
    ],
)
def test_reader_undecodable_file_raises_decode_failed(
    tmp_path: Path, build: Callable[[Path], Path]
) -> None:
    path = build(tmp_path)
    with pytest.raises(errors.AudioDecodeFailed):
        _read(path, _memory_for(MAX_PART_S))
    _assert_released(path)


def test_reader_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _read(tmp_path / "missing.avi", lambda: PLENTY)


def test_reader_truncated_recording_keeps_what_was_decoded_in_parts(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 35.0)
    path = media.truncate(src, tmp_path / "cut.avi", 0.6)
    parts, info = _read(path, _memory_for(MAX_PART_S))
    assert len(parts) > 1
    _assert_complete(parts, path)
    assert info == _whole(path).media
    assert 15.0 < info.duration_s < 25.0


# --- load_audio needs the whole recording ----------------------------------------------------


def test_load_audio_recording_that_needs_parts_raises(tmp_path: Path) -> None:
    src = media.avi_pcm(tmp_path / "a.avi", 2.0)
    path = media.set_avi_header_length(src, tmp_path / "long.avi", 7200.0)
    with pytest.raises(errors.InsufficientMemory) as info:
        audio.load_audio(path, available_memory=_memory_for(3600.0))
    needed_mb = _need_bytes(1.05 * 7200.0) / MIB
    assert info.value.params["needed_mb"] == pytest.approx(needed_mb, abs=1)


def test_load_audio_never_returns_only_the_first_part(tmp_path: Path) -> None:
    # Over 10 min (the default shortest part) are decoded when the buffer cannot grow:
    # AudioReader would go on in parts, load_audio must not return a truncated recording.
    src = media.write_media(
        tmp_path / "a.avi",
        700.0,
        acodec="pcm_s16le",
        vcodec="mjpeg",
        rate=8_000,
        video_seconds=1.0,
    )
    path = media.set_avi_header_length(src, tmp_path / "short.avi", 620.0)
    assert audio.PartLimits().min_part_s < 1.05 * 620.0
    with pytest.raises(errors.InsufficientMemory):
        audio.load_audio(path, available_memory=MemorySequence([PLENTY, audio.MEMORY_RESERVE]))


# --- with the ASR ------------------------------------------------------------------------------


def test_reader_parts_feed_transcribe_parts(tmp_path: Path) -> None:
    path = media.gap_wav(tmp_path / "a.wav", 20.0)
    starts: list[float] = []

    def noting(parts: Iterator[audio.AudioPart]) -> Iterator[audio.AudioPart]:
        for part in parts:
            starts.append(part.start_s)
            yield part

    engine = FakeASR(script=[asr.RawSegment(1.0, 2.0, "Zdanie.", (), -0.2, 0.05)])
    with _reader(path, _memory_for(MAX_PART_S)) as reader:
        transcript = asr.transcribe_parts(engine, noting(reader.parts()), batch_size=2)
    assert sum(c.samples_len for c in engine.calls) == _whole(path).samples.size
    assert len(starts) == 3
    # The third identical segment in a row is dropped by the filter, also across cuts.
    assert [s.start_s for s in transcript.segments] == pytest.approx([s + 1.0 for s in starts[:2]])


# --- review findings (M2 S8a) ---------------------------------------------------------------


def _float_wav_with_nan(path: Path, seconds: float, nan_at_s: float) -> Path:
    """Float PCM WAV written by hand: an encoder may refuse or alter a NaN."""
    samples = media.tone_signal(seconds, SR)[0].astype("<f4")
    samples[int(nan_at_s * SR)] = np.nan
    data = samples.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, SR, SR * 4, 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def test_reader_nan_sample_near_a_cut_becomes_silence(tmp_path: Path) -> None:
    path = _float_wav_with_nan(tmp_path / "a.wav", 20.0, nan_at_s=6.7)
    parts, _ = _read(path, _memory_for(10.0))
    assert len(parts) == 3  # targets every 20/3 s: the NaN lies in the first window
    _assert_complete(parts, path)
    assert all(np.isfinite(p.samples).all() for p in parts)


@pytest.mark.parametrize(
    ("max_part_s", "min_part_s", "window_s"),
    [
        (10.0, 3.9, 1.0),  # the next cut target could fall before the previous cut
        (3.0, 4.0, 1.0),
        (10.0, 4.0, 0.0),
        (10.0, 4.0, -1.0),
    ],
)
def test_part_limits_reject_inconsistent_values(
    max_part_s: float, min_part_s: float, window_s: float
) -> None:
    with pytest.raises(ValueError):
        audio.PartLimits(max_part_s=max_part_s, min_part_s=min_part_s, window_s=window_s)


def test_reader_growth_refused_keeps_every_part_within_max_part(tmp_path: Path) -> None:
    # ~25.6 s are in memory when the growth is refused: more than two longest parts.
    path = _understated(tmp_path, 40.0, 20.0)
    memory = MemorySequence([PLENTY, PLENTY, audio.MEMORY_RESERVE])
    parts, _ = _read(path, memory)
    assert max(p.seconds for p in parts) <= MAX_PART_S + TWO_SAMPLES_S
    _assert_complete(parts, path)


def test_reader_growth_falls_back_to_the_planned_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first buffer is capped, and +25 % steps would overshoot the planned 21 s.
    monkeypatch.setattr(audio, "MAX_FIRST_ALLOCATION_S", 5.0)
    path = media.avi_pcm(tmp_path / "a.avi", 20.0)
    budget = _need_bytes(1.05 * 20.0) + 64
    buffers = [0, *(math.ceil(5 * SR * 1.25**n) for n in range(7))]
    memory = MemorySequence([budget - 4 * size for size in buffers])
    parts, _ = _read(path, memory)
    assert len(parts) == 1
    _assert_complete(parts, path)


def test_reader_iterator_first_used_after_close_is_a_runtime_error(tmp_path: Path) -> None:
    reader = _reader(media.avi_pcm(tmp_path / "a.avi", 5.0), lambda: PLENTY)
    parts = reader.parts()
    reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(parts)
