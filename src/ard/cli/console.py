"""Printing of the commands: safe text and the progress of a stage; LLD §6.6."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Literal

from ard.core.errors import ArdError
from ard.ingest.chunking import ChunkReport, Stats
from ard.ingest.messages import (
    BatchReduced,
    Progress,
    RecordingDone,
    RecordingFailed,
    RecordingStarted,
    StageMessage,
    StageStarted,
)
from ard.ingest.quality import IndexQuality

__all__ = [
    "StageView",
    "describe",
    "duration",
    "failure_line",
    "print_quality",
    "safe",
    "say",
    "say_from_signal",
    "tolerate_any_text",
    "warn",
]


log = logging.getLogger(__name__)


def tolerate_any_text() -> None:
    """Print characters that the output encoding lacks escaped instead of failing."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def safe(text: object) -> str:
    """One line without control characters: a file name must not control the terminal."""
    return "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in str(text)
    )


def say(text: str = "") -> None:
    _write("stdout", safe(text) + "\n")


def warn(text: str) -> None:
    _write("stderr", safe(text) + "\n")


def _write(name: Literal["stdout", "stderr"], text: str) -> None:
    """Output that cannot be written must not stop hours of work: the stream is dropped."""
    stream = getattr(sys, name)
    if stream is None:
        return
    try:
        stream.write(text)
        stream.flush()
    except (OSError, ValueError) as exc:  # a closed pipe, a full disk, a closed file
        setattr(sys, name, None)
        log.warning("no more output to %s: %s", name, exc)
        with suppress(OSError, ValueError):  # Python flushes the old stream at the exit
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, stream.fileno())
            os.close(null)


def say_from_signal(text: str) -> None:
    """``print`` is not reentrant, so a signal handler writes to the descriptor."""
    if sys.stderr is None:  # the descriptor may belong to another file
        return
    with suppress(OSError):
        os.write(2, f"\n{text}\n".encode())


def duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{secs:02}"


def describe(error: ArdError) -> str:
    return f"{error.code}: {error.detail}" if error.detail else error.code


def failure_line(failure: RecordingFailed) -> str:
    later = "" if failure.stored else " (kept in the queue)"
    return f"{failure.rel_path}: {failure.stage}: {describe(failure.error)}{later}"


class StageView:
    """Prints the messages of one stage as they come."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._live = bool(sys.stdout and sys.stdout.isatty())
        self._width = 0  # of the line rewritten in place
        self._total = 0
        self._number: dict[int, int] = {}
        self._start = 0.0

    def __call__(self, message: StageMessage) -> None:
        if isinstance(message, Progress):
            self._progress(message.fraction)
            return
        self._clear()
        if isinstance(message, StageStarted):
            self._total = message.total_recordings
            say(f"{message.stage}: {message.total_recordings} recordings")
        elif isinstance(message, RecordingStarted):
            number = self._number.setdefault(message.recording_id, len(self._number) + 1)
            length = "" if message.duration_s is None else f" ({duration(message.duration_s)})"
            say(f"[{number}/{self._total}] {message.rel_path}{length}")
            self._start = self._clock()
        elif isinstance(message, BatchReduced):
            say(f"  batch size {message.old_batch_size} -> {message.new_batch_size} (low VRAM)")
        elif isinstance(message, RecordingDone):
            say(f"  {message.status} in {duration(self._clock() - self._start)}")
        elif isinstance(message, RecordingFailed):
            say(f"  FAILED {failure_line(message)}")

    def _progress(self, fraction: float) -> None:
        if not self._live:
            return
        text = f"  {fraction:4.0%}"
        if fraction > 0:
            left = (self._clock() - self._start) * (1 - fraction) / fraction
            text += f", {duration(left)} left"
        _write("stdout", "\r" + text.ljust(self._width))
        self._width = len(text)

    def _clear(self) -> None:
        if self._width:
            _write("stdout", "\r" + " " * self._width + "\r")
            self._width = 0


def print_quality(quality: IndexQuality) -> None:
    total = quality.total
    say(f"chunk quality: {quality.recordings} recordings, {total.chunks} chunks")
    if total.chunks:
        say(f"  length [s]:       {_stats(total.seconds)}")
        say(f"  words:            {_stats(total.words)}")
        say(f"  overlap [s]:      {_stats(total.overlap_s)}")
        say(f"  max tokens:       {total.max_tokens}")
        say(f"  short chunks:     {total.short_chunks}")
        say(f"  clean boundaries: {total.clean_boundaries:.0%}")
    say(f"  uncovered segments: {len(total.uncovered)}, over a limit: {total.violations}")
    for rel_path, report in quality.defects:
        say(f"  DEFECT {rel_path}: {_defect(report)}")


def _defect(report: ChunkReport) -> str:
    return f"{len(report.uncovered)} uncovered segments, {report.violations} chunks over a limit"


def _stats(stats: Stats | None) -> str:
    if stats is None:
        return "-"
    return (
        f"min {stats.min:.1f}, median {stats.median:.1f}, p90 {stats.p90:.1f}, max {stats.max:.1f}"
    )
