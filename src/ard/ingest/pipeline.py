"""Stages A (transcription) and B (embedding) over ready models; LLD §6.5, §6.4.

One recording is one transaction: an interruption or a failure leaves it as it was, and
the same job can be run again to resume it. Processes, queues and model loading belong
to the worker (LLD §6.1).
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ard.core.config import AsrConfig, ChunkingConfig, Device
from ard.core.db import repo
from ard.core.db.connection import db_errors
from ard.core.db.failures import Failure
from ard.core.db.types import FileInfo, IndexInfo, RecordingRow, Status
from ard.core.errors import (
    ArdError,
    AsrFailed,
    AudioDecodeFailed,
    EmbeddingFailed,
    FileChanged,
    IngestCancelled,
    InsufficientMemory,
    InvalidTransition,
    ModelInitFailed,
    OutOfMemory,
    ScanCancelled,
    SourceFileUnavailable,
    SourceFolderUnavailable,
)
from ard.core.models.onnx import Embedder
from ard.core.paths import RelPath, RootFolder, session_of
from ard.ingest.asr import AsrEngine, transcribe_parts
from ard.ingest.audio import AudioReader, CancelFlag, PartLimits
from ard.ingest.chunking import make_chunks, make_context, params_json
from ard.ingest.messages import (
    BatchReduced,
    Outcome,
    Progress,
    RecordingDone,
    RecordingFailed,
    RecordingStarted,
    Stage,
    StageFinished,
    StageMessage,
    StageStarted,
)
from ard.ingest.scan import fingerprint

__all__ = ["Emit", "IngestJob", "run_embedding", "run_transcription"]

log = logging.getLogger(__name__)

Emit = Callable[[StageMessage], None]

# A drive, UNC or POSIX path: up to the quote or colon after it, as it may contain spaces.
_ABSOLUTE_PATH = re.compile(
    r"""(?<![\w.<>/\\])(?:[A-Za-z]:[\\/]|\\\\|/(?=[^\s/]))(?:[^'":\n]*[\\/])?[^\s'":]*"""
)

_STORED = (AudioDecodeFailed, AsrFailed, EmbeddingFailed)  # the recording itself is at fault
_TEMPORARY = (  # ADR-0033: the recording keeps its status
    SourceFileUnavailable,
    FileChanged,
    InsufficientMemory,
    OutOfMemory,
    InvalidTransition,  # reset, replaced or deleted meanwhile
)


@dataclass(frozen=True)
class IngestJob:
    """What to index; picklable (the worker is a spawned process)."""

    db_path: Path
    root: Path
    models_dir: Path
    device: Device
    recording_ids: tuple[int, ...]  # in processing order
    fingerprints: tuple[str, ...]  # per recording, as seen by the scan
    asr: AsrConfig
    chunking: ChunkingConfig
    app_version: str

    def __post_init__(self) -> None:
        if not self.app_version:
            raise ValueError("app_version must not be empty")
        if len(self.recording_ids) != len(self.fingerprints):
            raise ValueError("one fingerprint per recording is required")


def run_transcription(
    conn: sqlite3.Connection,
    job: IngestJob,
    engine: AsrEngine,
    *,
    emit: Emit,
    cancel: CancelFlag,
    stop_after_current: CancelFlag,
    available_memory: Callable[[], int | None] | None = None,
    limits: PartLimits | None = None,
) -> StageFinished:
    """Stage A: every ``pending`` recording of the job becomes ``transcribed``."""
    root = RootFolder(job.root)
    batch_size = job.asr.batch_size

    def process(run: _Run, row: RecordingRow) -> None:
        nonlocal batch_size
        path = _source_path(root, row.rel_path)
        try:
            before = path.stat()
            found = fingerprint(path, before.st_size, cancel=cancel)
            if found != row.fingerprint:
                # Nothing was made from the old content, so the next run may take the new one.
                # The scan alone would not notice a change that keeps the size and mtime.
                info = FileInfo(before.st_size, before.st_mtime, found)
                with db_errors():
                    repo.refresh_file_info(conn, row.id, info)
                raise FileChanged("the file differs from the scanned one")
            with AudioReader(
                path, cancel=cancel, available_memory=available_memory, limits=limits
            ) as reader:
                header_s = reader.header_s
                run.started(row, header_s)
                furthest = 0.0

                def progress(position_s: float) -> None:
                    nonlocal furthest
                    if header_s and position_s > furthest:
                        furthest = position_s
                        run.emit(Progress(row.id, min(1.0, position_s / header_s)))

                def reduced(new: int) -> None:
                    nonlocal batch_size
                    old, batch_size = batch_size, new  # stays for the next recordings
                    run.emit(BatchReduced(row.id, old, new))

                transcript = transcribe_parts(
                    engine,
                    reader.parts(),
                    batch_size=batch_size,
                    cancel=cancel,
                    on_batch_reduced=reduced,
                    on_progress=progress,
                )
                media = reader.media
            _check_unchanged(path, before)
        except (AudioDecodeFailed, AsrFailed):
            _check_unchanged(path, before)  # a half-written file is not a damaged one
            raise
        except OSError as exc:
            raise SourceFileUnavailable(f"{type(exc).__name__}: {exc}") from None
        _check(cancel)
        try:
            with db_errors():
                repo.commit_transcription(
                    conn,
                    row.id,
                    transcript.segments,
                    fingerprint=row.fingerprint,
                    media=media,
                    asr_model=transcript.asr_model,
                    glossary_hash=None,  # M4
                    app_version=job.app_version,
                )
        except ValueError as exc:
            raise AsrFailed(f"transcript rejected by the database: {exc}") from None

    run = _Run(conn, job, "transcription", emit, cancel, stop_after_current, root)
    return run.run("pending", "transcribed", process)


def run_embedding(
    conn: sqlite3.Connection,
    job: IngestJob,
    embedder: Embedder,
    *,
    index: IndexInfo,
    stem: Callable[[str], str],
    emit: Emit,
    cancel: CancelFlag,
    stop_after_current: CancelFlag,
) -> StageFinished:
    """Stage B: every ``transcribed`` recording of the job becomes ``done``.

    It does not read the source files.
    """
    chunking_params = params_json(job.chunking)

    def prepare() -> None:
        if index.embedding_dim != repo.VEC_DIM:
            raise ModelInitFailed(
                f"the embedding model has {index.embedding_dim} dimensions, not {repo.VEC_DIM}"
            )
        with db_errors():
            repo.check_embedding(conn, index)

    def process(run: _Run, row: RecordingRow) -> None:
        run.started(row, row.duration_s)
        batch_size = embedder.batch_size

        def reduced(new: int) -> None:
            nonlocal batch_size
            old, batch_size = batch_size, new
            run.emit(BatchReduced(row.id, old, new))

        try:
            with db_errors():
                segments = repo.list_segments(conn, row.id)
            context = ""
            if job.chunking.context_prefix:
                context = make_context(
                    session_of(row.rel_path),
                    row.rel_path.rpartition("/")[2],
                    embedder.count_tokens,
                )
            chunks = make_chunks(
                segments,
                job.chunking,
                count_tokens=embedder.count_tokens,
                stem=stem,
                context=context,
            )
            _check(cancel)
            vectors = embedder.embed_passages(
                [context + chunk.text for chunk in chunks],
                cancel=cancel,
                on_batch_reduced=reduced,
            )
            _check(cancel)
            with db_errors():
                repo.commit_index(
                    conn,
                    row.id,
                    chunks,
                    vectors,
                    fingerprint=row.fingerprint,
                    index=index,
                    chunking_params=chunking_params,
                    app_version=job.app_version,
                )
        except ValueError as exc:
            raise EmbeddingFailed(f"the recording cannot be indexed: {exc}") from None

    run = _Run(conn, job, "embedding", emit, cancel, stop_after_current, None)
    return run.run("transcribed", "done", process, prepare)


# --- the loop shared by both stages -----------------------------------------------------------


class _EmitFailed(BaseException):
    """An error of the message receiver: never taken for a failure of a recording."""

    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error


class _Run:
    """One run of a stage: the queue, the checkpoints, the messages and the error classes."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        job: IngestJob,
        stage: Stage,
        emit: Emit,
        cancel: CancelFlag,
        stop_after_current: CancelFlag,
        root: RootFolder | None,  # None: the stage does not read the source folder
    ) -> None:
        self._conn = conn
        self._job = job
        self._stage: Stage = stage
        self._receiver = emit
        self._cancel = cancel
        self._stop = stop_after_current
        self._root = root
        self._started: int | None = None
        self._done: list[int] = []
        self._failed: list[RecordingFailed] = []

    def emit(self, message: StageMessage) -> None:
        try:
            self._receiver(message)
        except BaseException as exc:
            raise _EmitFailed(exc) from None

    def started(self, row: RecordingRow, duration_s: float | None) -> None:
        if self._started != row.id:
            self._started = row.id
            self.emit(RecordingStarted(row.id, row.rel_path, duration_s))

    def run(
        self,
        source: Status,
        target: Literal["transcribed", "done"],
        process: Callable[[_Run, RecordingRow], None],
        prepare: Callable[[], None] | None = None,
    ) -> StageFinished:
        try:
            outcome, error = self._loop(source, target, process, prepare)
            finished = StageFinished(
                self._stage, outcome, tuple(self._done), tuple(self._failed), error
            )
            self.emit(finished)
            return finished
        except _EmitFailed as exc:
            receiver_error = exc.error
        raise receiver_error

    def _loop(
        self,
        source: Status,
        target: Literal["transcribed", "done"],
        process: Callable[[_Run, RecordingRow], None],
        prepare: Callable[[], None] | None,
    ) -> tuple[Outcome, ArdError | None]:
        announced = False
        try:
            queue = self._queue(source)
            self.emit(StageStarted(self._stage, len(queue)))
            announced = True
            _check(self._cancel)
            if prepare is not None and queue:
                prepare()
            for i, (row, expected) in enumerate(queue):
                _check(self._cancel)
                if i > 0 and self._stop.is_set():
                    return "stopped", None
                try:
                    if row.fingerprint != expected:
                        raise InvalidTransition(
                            "the recording changed after the scan",
                            recording_id=row.id,
                            status=row.status,
                        )
                    try:
                        process(self, row)
                    except MemoryError as exc:
                        raise OutOfMemory(f"out of host memory: {exc}") from None
                except (*_STORED, *_TEMPORARY) as exc:
                    self._fail(row, exc)
                else:
                    self._done.append(row.id)
                    self.emit(RecordingDone(row.id, target))
        except (IngestCancelled, ScanCancelled):
            return "cancelled", None
        except ArdError as exc:
            if not announced:
                self.emit(StageStarted(self._stage, 0))
            log.error("stage %s ended: %s: %s", self._stage, exc.code, exc)
            return "failed", _clean(exc)
        return "completed", None

    def _queue(self, source: Status) -> list[tuple[RecordingRow, str]]:
        """The job's recordings waiting for this stage, with the job's fingerprints."""
        with db_errors():
            rows = {r.id: r for r in repo.list_recordings(self._conn, statuses=[source])}
        pairs = zip(self._job.recording_ids, self._job.fingerprints, strict=True)
        return [(rows[rid], expected) for rid, expected in pairs if rid in rows]

    def _fail(self, row: RecordingRow, exc: ArdError) -> None:
        """Report a failed recording, and store the reason when the recording is at fault."""
        if isinstance(exc, SourceFileUnavailable) and not self._source_available():
            raise SourceFolderUnavailable("the source folder is missing or empty")
        self.started(row, row.duration_s)
        stored = False
        if isinstance(exc, _STORED):
            detail = self._without_path(exc.detail, row.rel_path)
            failure = Failure(self._stage, exc.code, exc.params, detail)
            try:
                with db_errors():
                    repo.mark_error(self._conn, row.id, failure, fingerprint=row.fingerprint)
                stored = True
            except InvalidTransition as reset:
                exc = reset
        log.warning("recording %d failed in %s: %s", row.id, self._stage, exc.code)
        message = RecordingFailed(row.id, row.rel_path, self._stage, _clean(exc), stored)
        self._failed.append(message)
        self.emit(message)

    def _source_available(self) -> bool:
        """A disconnected drive often leaves an empty folder where it was mounted."""
        with suppress(OSError), os.scandir(self._job.root) as entries:
            return next(entries, None) is not None
        return False

    def _without_path(self, detail: str, rel: RelPath) -> str:
        """No local path in a database that moves between computers."""
        root = str(self._job.root)
        paths = [str(self._job.root.joinpath(*rel.split("/"))), root]
        if self._root is not None and (found := self._root.locate(rel).path) is not None:
            paths.insert(0, str(found))
        for path in paths:
            replacement = "<root>" if path == root else rel
            for form in (repr(path)[1:-1], path):  # messages may contain repr(path)
                detail = detail.replace(form, replacement)
        return _ABSOLUTE_PATH.sub("<path>", detail)  # e.g. of the installation


def _source_path(root: RootFolder, rel: RelPath) -> Path:
    found = root.locate(rel)
    if found.path is None:
        raise SourceFileUnavailable(f"source file {found.match}")
    return found.path


def _check_unchanged(path: Path, before: os.stat_result) -> None:
    try:
        after = path.stat()
    except OSError as exc:
        raise SourceFileUnavailable(f"{type(exc).__name__}: {exc}") from None
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise FileChanged("the file changed while it was read")


def _check(cancel: CancelFlag) -> None:
    if cancel.is_set():
        raise IngestCancelled("cancelled")


def _clean(error: ArdError) -> ArdError:
    """The error without frames: they would keep audio alive as long as the message."""
    error.__cause__ = error.__context__ = None
    return error.with_traceback(None)
