"""What runs inside spawned workers in the tests of the supervisor and worker (LLD §6.1).

Everything here is at module level, so it pickles under `spawn`; a child finds this module
through the parent's `sys.path`. Processes share state only through files in the `folder` of
the loader: `attempts.txt` has one line per attempt, so a fake knows how often it was tried.
Synthetic data only.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import struct
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ard.core.db.lock import lock_db
from ard.ingest import messages as msg
from ard.ingest import pipeline, supervisor, worker
from ard.ingest.asr import RawSegment
from fakes import FakeASR, FakeEmbedder
from stages import INDEX, SCRIPT, segment, simple_stem

EXIT_CODE = 7
GIVE_UP_S = 45.0  # nothing here runs longer, so a broken supervisor cannot leave it behind
POLL_S = 0.01
LOGGER = "ard.fake_loader"
LOG_TEXT = "ładowanie modelu 100%"
NATIVE_TEXT = b"native library failure\n"

_stop_event: Any = None  # set by `expose_stop` in the child
_held: list[Any] = []  # keeps the lock of `hold_lock` until the process ends


def wait_until(condition: Callable[[], bool], timeout_s: float = GIVE_UP_S) -> bool:
    """Bounded polling of a condition in another process."""
    deadline = time.monotonic() + timeout_s
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(POLL_S)
    return True


def hang() -> None:
    """A long native call: it neither looks at `cancel` nor sends anything."""
    wait_until(lambda: False)


def hang_marker(folder: Path) -> Path:
    return folder / "hanging"


def alive_file(folder: Path) -> Path:
    """Locked (`lock_db`) while the hanging process lives."""
    return folder / "alive.db"


def hold_lock(folder: Path) -> None:
    path = alive_file(folder)
    path.touch()
    _held.append(lock_db(path))


@dataclass(frozen=True)
class Act:
    """What happens in the first `times` attempts at a recording."""

    kind: Literal["exit", "sigkill", "hang", "endless", "wait_stop"]
    times: int = 1000


@dataclass(frozen=True)
class FakeLoader(worker.ModelLoader):
    """Fake models that misbehave as planned.

    Keys of `plan`: the length in seconds of the recording in ASR, `"embed"` in stage B,
    `"open:<file name>"` (entry `crash_while_opening`), `"done:<id>"` (`crash_before_done`).
    """

    folder: Path
    plan: Mapping[int | str, Act] = field(default_factory=dict)

    def transcription(self, job: Any) -> Any:
        logging.getLogger(LOGGER).warning(LOG_TEXT)
        return PlannedASR(script=SCRIPT, loader=self)

    def embedding(self, job: Any) -> Any:
        embedder = FakeEmbedder(on_call=lambda index, texts: self.perform("embed"))
        return worker.EmbeddingSetup(embedder=embedder, index=INDEX, stem=simple_stem)

    def attempt(self, key: int | str) -> Act | None:
        """Records the attempt; what is planned for it."""
        with (self.folder / "attempts.txt").open("a", encoding="utf-8") as fh:
            fh.write(f"{key}\n")
        act = self.plan.get(key)
        return act if act and attempts(self.folder).count(str(key)) <= act.times else None

    def perform(self, key: int | str) -> Act | None:
        act = self.attempt(key)
        if act is None:
            return None
        if act.kind == "exit":
            os._exit(EXIT_CODE)
        elif act.kind == "sigkill":
            os.kill(os.getpid(), signal.SIGKILL)
        elif act.kind == "hang":
            hold_lock(self.folder)
            hang_marker(self.folder).touch()
            hang()
        elif act.kind == "wait_stop":
            assert wait_until(_stop_event.is_set)
        return act


@dataclass
class PlannedASR(FakeASR):
    loader: FakeLoader | None = None

    def segments(self, samples: Any, **options: Any) -> Iterator[RawSegment]:
        assert self.loader is not None
        act = self.loader.perform(round(len(samples) / 16_000))
        if act is not None and act.kind == "endless":
            return _endless()
        return super().segments(samples, **options)


def _endless() -> Iterator[RawSegment]:
    deadline = time.monotonic() + GIVE_UP_S
    while time.monotonic() < deadline:
        yield segment("Bez końca.", 0.0, 0.25)
        time.sleep(POLL_S)


def attempts(folder: Path) -> list[str]:
    """The keys of all attempts so far, in order."""
    path = folder / "attempts.txt"
    return path.read_text(encoding="utf-8").split() if path.exists() else []


class CrashingLoader(FakeLoader):
    """A native crash while the model is loading."""

    def transcription(self, job: Any) -> Any:
        self.attempt("load")
        os.write(2, NATIVE_TEXT)
        os._exit(EXIT_CODE)


class HangingLoader(FakeLoader):
    def transcription(self, job: Any) -> Any:
        hang_marker(self.folder).touch()
        hang()


class SecondLoadCrashes(FakeLoader):
    """The driver is broken by the first crash: every later process dies while loading."""

    def transcription(self, job: Any) -> Any:
        self.attempt("load")
        if attempts(self.folder).count("load") > 1:
            os._exit(EXIT_CODE)
        return super().transcription(job)


class DiesWhenUnpickled:
    """An entry that ends the process while it reads its arguments: it never reads the job."""

    def __call__(self, *args: Any) -> None:
        raise AssertionError("never called")

    def __reduce__(self) -> Any:
        return os._exit, (EXIT_CODE,)


class BuggyLoader(FakeLoader):
    def transcription(self, job: Any) -> Any:
        raise RuntimeError("synthetic bug")


@dataclass
class InterruptibleASR(FakeASR):
    """Segments without end. The file `stop_seen` appears once the worker was asked to stop

    after this recording, so a test knows that the first Ctrl+C was handled.
    """

    folder: Path | None = None

    def segments(self, samples: Any, **options: Any) -> Iterator[RawSegment]:
        assert self.folder is not None
        return self._until_cancelled(self.folder)

    def _until_cancelled(self, folder: Path) -> Iterator[RawSegment]:
        hold_lock(folder)
        hang_marker(folder).touch()
        for found in _endless():
            if _stop_event.is_set():
                stop_seen(folder).touch()
            yield found


def stop_seen(folder: Path) -> Path:
    return folder / "stop_seen"


class EndlessLoader(FakeLoader):
    """A transcription that only `cancel` ends; needs the entry `expose_stop`."""

    def transcription(self, job: Any) -> Any:
        return InterruptibleASR(folder=self.folder)


# --- worker entries (the process target) --------------------------------------------------------


def expose_stop(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """Lets the act `wait_stop` hold a recording until the stop request has arrived."""
    global _stop_event
    _stop_event = events.stop_after_current
    worker.run_stage(stage, job, events, messages, loader)


def crash_while_opening(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """A native crash in the decoder, before `RecordingStarted`."""
    original = pipeline.AudioReader

    def opening(path: Path, **options: Any) -> Any:
        key = f"open:{path.name}"
        if key in loader.plan:
            loader.perform(key)
        return original(path, **options)

    pipeline.AudioReader = opening  # type: ignore[assignment,misc]
    worker.run_stage(stage, job, events, messages, loader)


class _CrashBeforeDone:
    """The channel of a process that dies between a commit and its `RecordingDone`."""

    def __init__(self, connection: Any, loader: FakeLoader) -> None:
        self._connection = connection
        self._loader = loader

    def send(self, message: Any) -> None:
        if isinstance(message, msg.RecordingDone):
            key = f"done:{message.recording_id}"
            if key in self._loader.plan:
                self._loader.perform(key)
        self._connection.send(message)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def crash_before_done(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    worker.run_stage(stage, job, events, _CrashBeforeDone(messages, loader), loader)  # type: ignore[arg-type]


def crash_inside_message(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """The first process dies after the length and a few bytes of a message (POSIX frames)."""
    if loader.attempt("frame") is None:
        worker.run_stage(stage, job, events, messages, loader)
        return
    messages.send(msg.StageStarted(stage, len(job.recording_ids)))
    os.write(messages.fileno(), struct.pack("!i", 1000) + b"x" * 10)
    os._exit(EXIT_CODE)


def hang_after_finish(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    try:
        worker.run_stage(stage, job, events, messages, loader)
    finally:
        hang()


def hang_while_exiting(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """A bug, and then a thread or a native destructor that never ends."""
    try:
        worker.run_stage(stage, job, events, messages, loader)
    except SystemExit:
        hang()


def crash_after_mark_error(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """Dies between storing a failure and reporting it."""
    original = pipeline.repo.mark_error

    def mark_error(*args: Any, **options: Any) -> None:
        original(*args, **options)
        os._exit(EXIT_CODE)

    pipeline.repo.mark_error = mark_error
    worker.run_stage(stage, job, events, messages, loader)


def die_holding_the_flags(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """Dies inside `is_set()`, with unread messages left in the channel."""
    messages.send(msg.StageStarted(stage, len(job.recording_ids)))
    for rid in job.recording_ids:
        messages.send(msg.RecordingStarted(rid, f"{rid}.wav", None))  # type: ignore[arg-type]
        messages.send(msg.RecordingDone(rid, "transcribed"))
    events.cancel._cond.acquire()
    events.stop_after_current._cond.acquire()
    os._exit(EXIT_CODE)


def stubborn(stage: Any, job: Any, events: Any, messages: Any, loader: Any) -> None:
    """Ignores `cancel` and SIGTERM; only `kill()` ends it."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    messages.send(msg.StageStarted(stage, len(job.recording_ids)))
    hang()


# --- a parent that dies -------------------------------------------------------------------------


def _ignore(message: Any) -> None:
    pass


def supervise(job: Any, loader: FakeLoader) -> None:
    """Process target: another application that indexes until it is killed."""
    supervisor.StageRunner("transcription", job, on_message=_ignore, loader=loader).run()


# --- the command line ---------------------------------------------------------------------------


def command_line(argv: list[str], loader: FakeLoader) -> None:
    """Process target: `ard <argv>` with fake models; ends with the exit code of the command."""
    from ard.__main__ import _parser
    from ard.cli import commands
    from clilab import real_process_backend

    backend = real_process_backend(loader, entry=expose_stop)
    raise SystemExit(commands.run(_parser().parse_args(argv), backend))


def group_command_line(argv: list[str], loader: FakeLoader) -> None:
    """`command_line` as the leader of its own process group, like a job of a shell."""
    os.setpgid(0, 0)
    command_line(argv, loader)


class SlowStart(FakeLoader):
    """Holds the worker of one stage before its first own instruction (arguments are read there).

    The file `starting` appears; the worker goes on when the test writes `go`.
    """

    def __reduce__(self) -> Any:
        return _slow_start, (self.folder, dict(self.plan))


def _slow_start(folder: Path, plan: dict[int | str, Act]) -> SlowStart:
    if multiprocessing.current_process().name == "ard-worker":
        number = len(list(folder.glob("starting-*"))) + 1
        (folder / f"starting-{number}").touch()
        wait_until((folder / f"go-{number}").exists)
    return SlowStart(folder, plan)
