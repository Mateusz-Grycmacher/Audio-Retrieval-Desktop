"""The parent's side of the worker: start, messages, interruption, crashes; LLD §6.1."""

from __future__ import annotations

import logging
import multiprocessing
import pickle
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event
from typing import Any, Literal

from ard.core import logs, platform
from ard.core.db import repo
from ard.core.db.connection import db_errors, open_db
from ard.core.db.failures import Failure, load_failure
from ard.core.db.types import RecordingRow, Status
from ard.core.errors import ArdError, InvalidTransition, OutOfMemory, WorkerCrashed, from_code
from ard.ingest.messages import (
    Log,
    Outcome,
    RecordingDone,
    RecordingFailed,
    RecordingStarted,
    Stage,
    StageFinished,
    StageStarted,
)
from ard.ingest.pipeline import Emit, IngestJob
from ard.ingest.worker import ModelLoader, WorkerEvents, enter, run_stage

__all__ = [
    "CANCEL_TIMEOUT_S",
    "MAX_CRASHED_IN_ROW",
    "TERMINATE_TIMEOUT_S",
    "StageRunner",
    "WorkerEntry",
]

log = logging.getLogger(__name__)

CANCEL_TIMEOUT_S = 5.0  # HLD §2.2
TERMINATE_TIMEOUT_S = 2.0
MAX_CRASHED_IN_ROW = 3  # recordings; more means that the fault is not in them
_POLL_S = 0.05
_KILLED_TIMEOUT_S = 5.0  # a process stuck in a driver does not end even then
_SIGKILL = 9  # not in ``signal`` on Windows

WorkerEntry = Callable[[Stage, IngestJob, WorkerEvents, Connection, ModelLoader], None]


@dataclass(frozen=True)
class _Exit:
    code: int | None  # None: never started, or not ended even by kill()
    finished: StageFinished | None = None
    began: bool = False  # the stage itself started (the models were loaded)
    forced: bool = False  # ended by this side


class _ReceiverFailed(BaseException):
    """An error of ``on_message``: never taken for an error of the worker or the database."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


class StageRunner:
    """Runs one stage in its own process; ``run`` blocks, ``interrupt`` may come from anywhere."""

    def __init__(
        self,
        stage: Stage,
        job: IngestJob,
        *,
        on_message: Emit,
        loader: ModelLoader | None = None,
        entry: WorkerEntry = run_stage,
        cancel_timeout_s: float = CANCEL_TIMEOUT_S,
        terminate_timeout_s: float = TERMINATE_TIMEOUT_S,
    ) -> None:
        self._stage: Stage = stage
        self._job = job
        self._receiver = on_message
        self._loader = loader or ModelLoader()
        self._entry = entry
        self._cancel_timeout_s = cancel_timeout_s
        self._terminate_timeout_s = terminate_timeout_s
        # Plain attributes: safe to set in a signal handler and from any thread.
        self._cancelled = False
        self._stop = False
        self._announced = False
        self._open: int | None = None  # id between its first and last message
        self._done: list[int] = []
        self._failed: list[RecordingFailed] = []
        self._crashes: Counter[int] = Counter()
        self._in_row: list[int] = []  # recordings failed by crashes since the last finished one
        self._passed: tuple[Event, ...] = ()

    def interrupt(self, how: Literal["now", "after_current"]) -> None:
        if how == "now":
            self._cancelled = True
        else:
            self._stop = True

    def run(self) -> StageFinished:
        try:
            outcome, error = self._supervise()
            if not self._announced:
                self._deliver(StageStarted(self._stage, 0))
            finished = StageFinished(
                self._stage,
                outcome,
                tuple(self._done),
                tuple(self._failed),
                None if error is None else _clean(error),
            )
            self._deliver(finished)
            return finished
        except _ReceiverFailed as exc:
            receiver_error = exc.error
        raise receiver_error

    # --- processes ------------------------------------------------------------------

    def _supervise(self) -> tuple[Outcome, ArdError | None]:
        job = self._job
        while True:
            if self._cancelled:
                return "cancelled", None
            ended = self._run_process(job)
            if ended.finished is not None:
                return ended.finished.outcome, ended.finished.error
            if self._cancelled:
                return "cancelled", None
            crashed = WorkerCrashed(
                f"the worker process ended with code {ended.code}", exit_code=ended.code
            )
            log.error("%s: %s", self._stage, crashed)
            if not ended.began:  # no recording is at fault
                return ("stopped", None) if self._stop else ("failed", crashed)
            try:
                with db_errors(), closing(open_db(job.db_path)) as conn:
                    result, waiting = self._after_crash(conn, ended, crashed)
            except ArdError as exc:
                return "failed", exc
            except (OSError, sqlite3.Error) as exc:
                log.error("the database cannot be used after the crash: %s", exc)
                return "failed", crashed
            if result is not None:
                return result, crashed if result == "failed" else None
            job = self._limited(waiting)

    def _run_process(self, job: IngestJob) -> _Exit:
        context = multiprocessing.get_context("spawn")
        events = WorkerEvents(context.Event(), context.Event())
        receiver, sender = context.Pipe(duplex=False)
        jobs, job_sender = context.Pipe(duplex=False)
        process = context.Process(
            target=enter,
            args=(self._entry, self._stage, events, jobs, sender, self._loader),
            name="ard-worker",
            daemon=True,
        )
        with closing(receiver):
            try:
                # Ctrl+C in a terminal reaches every process: here only the parent decides,
                # and a worker that is still starting could not ignore it yet.
                with platform.current().children_without_ctrl_c():
                    process.start()
            except OSError as exc:
                log.error("the worker process cannot be started: %s", exc)
                job_sender.close()
                return _Exit(None)
            finally:
                # With copies here, a process that died would block recv() and send().
                sender.close()
                jobs.close()
            _in_background(lambda: _send_job(job_sender, job))
            try:
                return self._pump(process, receiver, events)
            finally:
                if process.is_alive():
                    process.kill()
                    process.join(_KILLED_TIMEOUT_S)
                if process.pid is not None:
                    logs.tidy_worker_logs(process.pid)

    def _pump(self, process: Any, receiver: Any, events: WorkerEvents) -> _Exit:
        """Receive until the process has exited; end it when it does not exit in time."""
        finished: StageFinished | None = None
        began = False
        is_open = True
        limits = iter(
            (
                (self._cancel_timeout_s, "did not stop in time: terminated", process.terminate),
                (self._terminate_timeout_s, "did not terminate: killed", process.kill),
                (_KILLED_TIMEOUT_S, "cannot be killed: abandoned", None),
            )
        )
        limit = next(limits)
        forced = False  # the events are not touched any more
        since: float | None = None  # waiting for the exit
        while True:
            message: Any = None
            if is_open:
                try:
                    if receiver.poll(_POLL_S):
                        message = receiver.recv()
                except (EOFError, OSError, pickle.UnpicklingError):
                    is_open = False
            else:
                process.join(_POLL_S)
            if isinstance(message, StageFinished):
                finished = message
            elif message is not None:
                began = began or isinstance(message, StageStarted)
                self._receive(message)
            if not process.is_alive() and not (is_open and _pending(receiver)):
                process.join()
                return _Exit(process.exitcode, finished, began, forced)
            if not forced:
                self._pass_requests(events)
            now = time.monotonic()
            if since is None:
                if self._cancelled or finished is not None or not is_open:
                    since = now
            elif now - since >= limit[0]:
                log.warning("the worker process %s", limit[1])
                if limit[2] is None:
                    return _Exit(None, finished, False, True)
                limit[2]()
                forced, since, limit = True, now, next(limits)

    def _pass_requests(self, events: WorkerEvents) -> None:
        """Set the requested flags of this process, each once.

        In a thread: a worker that died by itself inside ``is_set()`` holds the lock forever.
        """
        for requested, event in (
            (self._stop, events.stop_after_current),
            (self._cancelled, events.cancel),
        ):
            if requested and event not in self._passed:
                self._passed = (*self._passed, event)
                _in_background(event.set)

    def _deliver(self, message: Any) -> None:
        try:
            self._receiver(message)
        except BaseException as exc:
            raise _ReceiverFailed(exc) from None

    def _receive(self, message: Any) -> None:
        if isinstance(message, Log):
            logger = logging.getLogger(message.logger)
            if logger.isEnabledFor(message.level):
                record = logger.makeRecord(
                    message.logger, message.level, "", 0, message.message, (), None
                )
                record.processName = "ard-worker"
                logger.handle(record)
            return
        if isinstance(message, StageStarted):
            if self._announced:  # a restarted process
                return
            self._announced = True
        elif isinstance(message, RecordingStarted):
            self._open = message.recording_id
        elif isinstance(message, RecordingDone):
            self._open = None
            self._in_row.clear()
            self._done.append(message.recording_id)
        elif isinstance(message, RecordingFailed):
            self._open = None
            self._failed.append(message)
        self._deliver(message)

    # --- after a crash ----------------------------------------------------------------

    def _after_crash(
        self, conn: sqlite3.Connection, ended: _Exit, crashed: WorkerCrashed
    ) -> tuple[Outcome | None, list[RecordingRow]]:
        """The result of the stage, or None and the recordings for the next process."""
        settled = self._settle(conn)
        waiting = self._waiting(conn)
        between = self._open is None and bool(self._done or self._failed)
        if self._stop and (settled or between):  # the current recording was finished
            return "stopped", []
        if not waiting:
            return "completed", []
        if settled:  # the crash belongs to the finished recording, not to the next one
            return None, waiting
        current = waiting[0]
        self._crashes[current.id] += 1
        if self._crashes[current.id] < 2:
            return None, waiting
        self._fail(conn, current, ended, crashed)
        if len(self._in_row) >= MAX_CRASHED_IN_ROW:
            self._put_back(conn)
            return "failed", []
        if self._stop:
            return "stopped", []
        return (None, waiting[1:]) if waiting[1:] else ("completed", [])

    def _settle(self, conn: sqlite3.Connection) -> bool:
        """Report a recording whose end is stored, but whose last message was lost."""
        row = None if self._open is None else repo.get_recording(conn, self._open)
        if row is None:
            return False
        if self._stage == "transcription" and row.status == "transcribed":
            self._receive(RecordingDone(row.id, "transcribed"))
        elif self._stage == "embedding" and row.status == "done":
            self._receive(RecordingDone(row.id, "done"))
        elif row.status == "error":
            stored = load_failure(row.error_msg)
            error = from_code(stored.code, stored.detail, stored.params)
            if error is None:
                error = WorkerCrashed(stored.detail, exit_code=None)
            self._receive(RecordingFailed(row.id, row.rel_path, self._stage, error, True))
        else:
            return False
        return True

    def _waiting(self, conn: sqlite3.Connection) -> list[RecordingRow]:
        """The job's recordings still to do, in order; the first one was being processed."""
        source: Status = "pending" if self._stage == "transcription" else "transcribed"
        rows = {row.id: row for row in repo.list_recordings(conn, statuses=[source])}
        failed = {f.recording_id for f in self._failed}
        return [rows[rid] for rid in self._job.recording_ids if rid in rows and rid not in failed]

    def _put_back(self, conn: sqlite3.Connection) -> None:
        """Too many crashes in a row: the recordings are not at fault (ADR-0033)."""
        for i, failed in enumerate(self._failed):
            if failed.recording_id in self._in_row and failed.stored:
                with suppress(InvalidTransition):
                    repo.reset_failed(conn, failed.recording_id)
                    self._failed[i] = replace(failed, stored=False)

    def _fail(
        self, conn: sqlite3.Connection, row: RecordingRow, ended: _Exit, crashed: WorkerCrashed
    ) -> None:
        """The process died on this recording twice: go on without it."""
        error: ArdError = crashed
        stored = False
        if ended.code == -_SIGKILL and not ended.forced:
            error = OutOfMemory("the system killed the worker process")  # temporary (ADR-0033)
        else:
            failure = Failure(self._stage, crashed.code, crashed.params, crashed.detail)
            try:
                repo.mark_error(conn, row.id, failure, fingerprint=self._fingerprint(row.id))
                stored = True
            except InvalidTransition as changed:
                error = changed
        if self._open != row.id:
            self._receive(RecordingStarted(row.id, row.rel_path, row.duration_s))
        self._receive(RecordingFailed(row.id, row.rel_path, self._stage, _clean(error), stored))
        self._in_row.append(row.id)

    def _fingerprint(self, recording_id: int) -> str:
        return self._job.fingerprints[self._job.recording_ids.index(recording_id)]

    def _limited(self, rows: list[RecordingRow]) -> IngestJob:
        return replace(
            self._job,
            recording_ids=tuple(row.id for row in rows),
            fingerprints=tuple(self._fingerprint(row.id) for row in rows),
        )


def _pending(receiver: Any) -> bool:
    try:
        return bool(receiver.poll(0))
    except (EOFError, OSError):
        return False


def _in_background(action: Callable[[], None]) -> None:
    threading.Thread(target=action, name="ard-worker-io", daemon=True).start()


def _send_job(connection: Any, job: IngestJob) -> None:
    with closing(connection), suppress(OSError):  # the process is gone: seen by _pump
        connection.send(job)


def _clean(error: ArdError) -> ArdError:
    """Without frames: they would keep the closed connection alive."""
    error.__cause__ = error.__context__ = None
    return error.with_traceback(None)
