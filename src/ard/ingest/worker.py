"""Code of the spawned worker process: one stage over its own models; LLD §6.1.

The parent's side is ``ard.ingest.supervisor``.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import signal
import sys
import threading
from collections.abc import Callable
from contextlib import closing, suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.synchronize import Event
from typing import Any

from ard.core import logs
from ard.core.config import AsrModel
from ard.core.db.connection import db_errors, open_db
from ard.core.db.types import IndexInfo
from ard.core.errors import ArdError, GpuFailure, IngestCancelled, ModelInitFailed, NotAnArdDatabase
from ard.core.models.device import detect_device
from ard.core.models.onnx import DeviceName, Embedder, OnnxEmbedder
from ard.core.models.registry import ModelRegistry, ModelRole
from ard.core.text.lemma import Lemmatizer, index_text
from ard.ingest.asr import AsrEngine, WhisperEngine
from ard.ingest.messages import Log, Outcome, Stage, StageFinished, StageStarted, WorkerMessage
from ard.ingest.pipeline import IngestJob, run_embedding, run_transcription

__all__ = [
    "EXIT_CRASHED",
    "EXIT_ORPHANED",
    "EmbeddingSetup",
    "ModelLoader",
    "WorkerEvents",
    "asr_role",
    "enter",
    "run_stage",
]

log = logging.getLogger(__name__)

EXIT_CRASHED = 1  # an unexpected exception
EXIT_ORPHANED = 3  # the parent process is gone


@dataclass(frozen=True)
class WorkerEvents:
    """New for every process; the worker only polls them, never waits (LLD §6.1)."""

    cancel: Event
    stop_after_current: Event


@dataclass(frozen=True)
class EmbeddingSetup:
    embedder: Embedder
    index: IndexInfo
    stem: Callable[[str], str]


def asr_role(device: DeviceName, model: AsrModel) -> ModelRole:
    """The model pack role that transcribes; the CPU always takes the lighter one (ADR-0004)."""
    return "asr" if device == "cuda" and model == "large-v3" else "asr_light"


class ModelLoader:
    """Loads the models of a stage inside the worker; picklable."""

    def transcription(self, job: IngestJob) -> AsrEngine:
        device = _device(job)
        role = asr_role(device, job.asr.model)
        entry = ModelRegistry(job.models_dir).model(role)
        try:
            return WhisperEngine(
                entry.path,
                device=device,
                compute_type="float16" if device == "cuda" else "int8",
                label="large-v3" if role == "asr" else "large-v3-turbo",
                beam_size=job.asr.beam_size,
            )
        except ModelInitFailed as exc:
            raise _init_error(exc, device) from None

    def embedding(self, job: IngestJob) -> EmbeddingSetup:
        device = _device(job)
        entry = ModelRegistry(job.models_dir).model("embedding")
        try:
            embedder = OnnxEmbedder.from_entry(entry, device)
        except ModelInitFailed as exc:
            raise _init_error(exc, device) from None
        lemmatizer = Lemmatizer()
        return EmbeddingSetup(
            embedder,
            IndexInfo(entry.id, entry.source_revision, embedder.dim),
            lambda text: index_text(text, lemmatizer),
        )


def enter(
    entry: Callable[[Stage, IngestJob, WorkerEvents, Connection, ModelLoader], None],
    stage: Stage,
    events: WorkerEvents,
    jobs: Connection,
    messages: Connection,
    loader: ModelLoader,
) -> None:
    """The target of the process. The job comes through a pipe, as it can be large:

    the parent would wait in ``Process.start()`` until this process has read its arguments.
    """
    _ignore_ctrl_c()
    _exit_with_parent()
    with closing(jobs):
        job = jobs.recv()
    entry(stage, job, events, messages, loader)


def run_stage(
    stage: Stage,
    job: IngestJob,
    events: WorkerEvents,
    messages: Connection,
    loader: ModelLoader,
) -> None:
    """One stage in this process; ends it with ``EXIT_CRASHED`` after an unexpected error."""
    _ignore_ctrl_c()
    os.environ["HF_HUB_OFFLINE"] = "1"
    logs.capture_stderr(logs.worker_log_path(os.getpid()))
    send = _Sender(messages)
    logs.start_worker_logging(lambda level, name, text: send(Log(level, name, text)))
    try:
        _run(stage, job, events, send, loader)
    except Exception:
        log.critical("unexpected error in the %s worker", stage, exc_info=True)
        sys.exit(EXIT_CRASHED)
    finally:
        send.close()  # from now on the parent limits the time to exit


class _Sender:
    """Messages may come from several threads (logging)."""

    def __init__(self, connection: Connection) -> None:
        self._connection = connection
        self._lock = threading.Lock()
        self._closed = False

    def __call__(self, message: WorkerMessage) -> None:
        with self._lock:
            if self._closed:  # a log record of the interpreter's exit
                return
            try:
                self._connection.send(message)
            except (BrokenPipeError, ConnectionResetError):
                os._exit(EXIT_ORPHANED)  # nobody receives: the parent is gone

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._connection.close()


def _run(
    stage: Stage, job: IngestJob, events: WorkerEvents, send: _Sender, loader: ModelLoader
) -> None:
    def ended(outcome: Outcome, error: ArdError | None = None) -> None:
        send(StageStarted(stage, 0))
        send(StageFinished(stage, outcome, (), (), error))

    def check() -> None:
        if events.cancel.is_set():
            raise IngestCancelled("cancelled")

    flags: dict[str, Any] = {
        "emit": send,
        "cancel": events.cancel,
        "stop_after_current": events.stop_after_current,
    }
    try:
        check()
        with db_errors():
            try:
                conn = open_db(job.db_path)
            except FileNotFoundError as exc:
                raise NotAnArdDatabase(f"database not found: {exc.filename}") from None
    except IngestCancelled:
        return ended("cancelled")
    except ArdError as exc:
        return ended("failed", _clean(exc))
    with closing(conn):
        try:
            engine: AsrEngine | None = None
            setup: EmbeddingSetup | None = None
            if stage == "transcription":
                engine = loader.transcription(job)
            else:
                setup = loader.embedding(job)
            check()
        except IngestCancelled:
            return ended("cancelled")
        except ArdError as exc:
            log.error("the %s models cannot be used: %s: %s", stage, exc.code, exc)
            return ended("failed", _clean(exc))
        if engine is not None:
            log.info("transcription with %s", engine.name)
            run_transcription(conn, job, engine, **flags)
        elif setup is not None:
            log.info("embedding with %s", setup.index.embedding_model)
            with closing(setup.embedder) as embedder:
                run_embedding(conn, job, embedder, index=setup.index, stem=setup.stem, **flags)


def _device(job: IngestJob) -> Any:
    report = detect_device(job.device)  # loads the CUDA libraries of this process
    if report.chosen == "cpu" and job.require_gpu:
        raise GpuFailure(f"the GPU cannot be used: {report.reason}")
    if report.chosen == "cpu" and job.device != "cpu":
        log.warning("running on the CPU: %s", report.reason)
    return report.chosen


def _init_error(exc: ModelInitFailed, device: str) -> ArdError:
    """On the GPU the caller can offer the CPU instead."""
    return GpuFailure(exc.detail) if device == "cuda" else exc


def _clean(error: ArdError) -> ArdError:
    error.__cause__ = error.__context__ = None
    return error.with_traceback(None)


def _ignore_ctrl_c() -> None:
    """In a terminal it reaches both processes; the parent decides what it means."""
    with suppress(ValueError):  # not in the main thread
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def _exit_with_parent() -> None:
    """End this process as soon as its parent is gone, also during a native call."""
    parent = multiprocessing.parent_process()
    if parent is None:  # not a child process
        return

    def watch() -> None:
        wait([parent.sentinel])
        os._exit(EXIT_ORPHANED)

    threading.Thread(target=watch, name="parent-watch", daemon=True).start()
