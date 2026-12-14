"""The commands ``ard ingest``, ``ard rechunk`` and ``ard status``; LLD §6.6.

This process never loads a model: the stages run in worker processes (LLD §6.1).
"""

from __future__ import annotations

import argparse
import errno
import logging
import os
import platform as os_platform
import re
import signal
import sqlite3
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from types import FrameType
from typing import Any

from ard.cli.args import CHUNKING_PREFIX
from ard.cli.console import (
    StageView,
    describe,
    failure_line,
    print_quality,
    say,
    say_from_signal,
    tolerate_any_text,
    warn,
)
from ard.core import logs, platform
from ard.core.config import AsrModel, ChunkingConfig, Config, Device, load_config, validate
from ard.core.db import repo
from ard.core.db.backups import copy_db
from ard.core.db.connection import db_errors, open_db
from ard.core.db.failures import load_failure
from ard.core.db.lock import lock_db
from ard.core.db.schema import CURRENT_SCHEMA_VERSION, app_version, schema_version
from ard.core.db.types import IndexInfo, Status
from ard.core.errors import (
    ArdError,
    DbError,
    GpuFailure,
    IngestCancelled,
    ModelInitFailed,
    PreflightFailed,
    ScanCancelled,
)
from ard.core.models.device import DeviceReport, detect_device, free_vram_mb
from ard.core.models.onnx import DeviceName, token_counter
from ard.core.models.registry import ModelRegistry
from ard.core.paths import RootFolder
from ard.ingest.chunking import params_json
from ard.ingest.job import JobPlan, plan_job, problem_text
from ard.ingest.messages import Stage, StageFinished
from ard.ingest.pipeline import IngestJob
from ard.ingest.quality import index_quality
from ard.ingest.supervisor import StageRunner
from ard.ingest.worker import ModelLoader, asr_role

__all__ = [
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_OK",
    "EXIT_REFUSED",
    "Backend",
    "Interrupts",
    "run",
]

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 2
EXIT_INTERRUPTED = 130

_VRAM_MARGIN_MB = 500  # ADR-0004
_STAGES: tuple[tuple[Stage, Status], ...] = (
    ("transcription", "pending"),
    ("embedding", "transcribed"),
)


def _index_info(registry: ModelRegistry) -> IndexInfo:
    entry = registry.model("embedding")
    if entry.dim is None:
        raise ModelInitFailed(f"model {entry.id} has no dimension in the manifest")
    return IndexInfo(entry.id, entry.source_revision, entry.dim)


def _count_tokens(registry: ModelRegistry) -> Callable[[str], int]:
    return token_counter(registry.model("embedding").path)


def _check_asr(registry: ModelRegistry, device: DeviceName, model: AsrModel) -> None:
    registry.model(asr_role(device, model))


@dataclass(frozen=True)
class Backend:
    """What the tests replace."""

    loader: ModelLoader | None = None
    detect: Callable[[Device], DeviceReport] = detect_device
    index_info: Callable[[ModelRegistry], IndexInfo] = _index_info
    count_tokens: Callable[[ModelRegistry], Callable[[str], int]] = _count_tokens
    check_asr: Callable[[ModelRegistry, DeviceName, AsrModel], None] = _check_asr
    runner: Callable[..., StageRunner] = StageRunner


class Interrupts:
    """What Ctrl+C means; installed as the SIGINT handler and polled as a cancel flag.

    The handler runs between any two instructions of the main thread, so it only sets
    plain attributes, calls ``StageRunner.interrupt`` and writes to a file descriptor.
    """

    def __init__(self, *, graceful: bool) -> None:
        self._graceful = graceful  # the first Ctrl+C in a stage lets the recording finish
        self._presses = 0
        self._cancelled = False
        self._stage: Stage | None = None
        self._runner: StageRunner | None = None

    def is_set(self) -> bool:
        """Stop now."""
        return self._cancelled

    def check(self) -> None:
        if self._cancelled:
            raise IngestCancelled("cancelled")

    @property
    def began(self) -> bool:
        """A stage was started, so the command was not refused."""
        return self._stage is not None

    def begin(self, stage: Stage, runner: StageRunner) -> None:
        self._stage, self._runner = stage, runner
        if self._cancelled:  # pressed just before
            runner.interrupt("now")

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        self._presses += 1
        if self._graceful and self._stage is not None and self._presses == 1:
            if self._stage == "transcription":
                if self._runner is not None:
                    self._runner.interrupt("after_current")
                text = "Finishing the current recording, then indexing what is transcribed."
            else:
                text = "Indexing is being finished."
            say_from_signal(f"{text} Press Ctrl+C again to stop now.")
            return
        self._cancelled = True
        if self._runner is not None:
            self._runner.interrupt("now")
        say_from_signal("Stopping now.")


def run(args: argparse.Namespace, backend: Backend | None = None) -> int:
    """Run the parsed command; returns its exit code."""
    tolerate_any_text()
    if not logs.setup_logging():
        warn("warning: no log file can be written")
    log.info("ard %s on %s: %s", app_version(), os_platform.platform(), args.command)
    command = {"ingest": _ingest, "rechunk": _rechunk, "status": _status}[args.command]
    interrupts = Interrupts(graceful=args.command == "ingest")
    previous: Any = None
    with suppress(ValueError):  # not in the main thread
        previous = signal.signal(signal.SIGINT, interrupts)
    try:
        return command(args, backend or Backend(), interrupts)
    except (IngestCancelled, ScanCancelled):
        warn("stopped")
        return EXIT_INTERRUPTED
    except ArdError as exc:
        log.error("%s refused: %s", args.command, describe(exc))
        reasons = exc.params.get("reasons") if isinstance(exc, PreflightFailed) else None
        for text in reasons or [describe(exc)]:
            warn(f"error: {text}")
        return EXIT_REFUSED
    except (OSError, sqlite3.Error) as exc:
        log.error("%s refused", args.command, exc_info=True)
        warn(f"error: {exc}")
        return EXIT_FAILED if interrupts.began else EXIT_REFUSED
    except Exception:
        log.critical("unexpected error in %s", args.command, exc_info=True)
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


# --- ard ingest -----------------------------------------------------------------------


def _ingest(args: argparse.Namespace, backend: Backend, interrupts: Interrupts) -> int:
    config = _config(args)
    path = args.root if args.root is not None else config.root_folder
    if path is None:
        raise PreflightFailed("no source folder: give ROOT or set root_folder in config.toml")
    root = RootFolder(path.absolute(), config.ingest.extensions)
    problems = root.problems()
    if problems:
        raise PreflightFailed("source folder refused", reasons=[problem_text(p) for p in problems])

    report = backend.detect(config.device)
    if report.chosen == "cpu" and config.device != "cpu":
        raise PreflightFailed(
            f"the GPU cannot be used: {report.reason}; add --device cpu to transcribe on the "
            "CPU (much slower, with a lighter model)"
        )
    log.info("device: %s (%s)", report.chosen, report.reason)
    registry = ModelRegistry(config.resolved_models_dir())
    index = backend.index_info(registry)
    backend.check_asr(registry, report.chosen, config.asr.model)
    interrupts.check()

    db_path = config.resolved_db_path().absolute()
    with closing(lock_db(db_path, create=True)):
        with closing(_open(db_path, create=True)) as conn, db_errors():
            repo.check_embedding(conn, index)
            say(f"scanning {root.path}")
            plan = plan_job(
                conn,
                root,
                sessions=args.sessions,
                retry_failed=args.retry_failed,
                reprocess_changed=args.reprocess_changed,
                cancel=interrupts,
            )
            _print_plan(plan)
            _warn_mixed(conn, config.chunking)
        interrupts.check()
        job = IngestJob(
            db_path=db_path,
            root=root.path,
            models_dir=config.resolved_models_dir(),
            device=report.chosen,
            recording_ids=tuple(r.id for r in plan.selected),
            fingerprints=tuple(r.fingerprint for r in plan.selected),
            asr=config.asr,
            chunking=config.chunking,
            app_version=app_version(),
            require_gpu=report.chosen == "cuda",
        )
        if report.chosen == "cuda" and any(r.status == "pending" for r in plan.selected):
            _warn_low_vram(registry, config.asr.model)
        finished, cut_short = _run_stages(job, backend, interrupts)
        code = _print_result(job, finished, backend.count_tokens, registry)
    if cut_short:
        return EXIT_INTERRUPTED
    return EXIT_FAILED if plan.skipped_files else code


def _print_plan(plan: JobPlan) -> None:
    report = plan.report
    say(
        f"{len(report.new)} new, {len(report.moved)} moved, {len(report.changed)} changed, "
        f"{len(report.missing)} missing on disk, {len(report.unreadable)} unreadable"
    )
    for issue in report.name_issues:
        if issue.severity == "warning":
            warn(f"warning: {issue.rel}: {issue.kind} ({issue.detail})")
    for path in plan.skipped_files:
        warn(f"warning: left out, unreadable or an ambiguous name: {path}")
    for rows, text in (
        (plan.missing, "left out, not on disk"),
        (plan.changed, "left out, the file changed (--reprocess-changed starts it again)"),
        (plan.failed, "left out, failed before (--retry-failed tries again)"),
    ):
        for row in rows:
            warn(f"warning: {text}: {row.rel_path}")
    say(f"{len(plan.selected)} recordings to process")


def _warn_mixed(conn: sqlite3.Connection, params: ChunkingConfig) -> None:
    current = params_json(params)
    others = sum(n for key, n in repo.chunking_summary(conn).items() if key != current)
    if others:
        warn(
            f"warning: {others} recordings are indexed with other chunking parameters "
            "(see ard status; ard rechunk makes a database with equal ones)"
        )


def _warn_low_vram(registry: ModelRegistry, model: AsrModel) -> None:
    free = free_vram_mb()
    try:
        needed = registry.model(asr_role("cuda", model)).vram_mb + _VRAM_MARGIN_MB
    except ArdError:
        return  # checked before
    if free is not None and free < needed:
        warn(f"warning: low VRAM: {free} MB free, about {needed} MB needed for the transcription")


# --- the stages -----------------------------------------------------------------------


def _run_stages(
    job: IngestJob, backend: Backend, interrupts: Interrupts
) -> tuple[list[StageFinished], bool]:
    """The stages that have something to do, and whether the user cut the run short."""
    finished: list[StageFinished] = []
    for stage, waiting in _STAGES:
        if finished and not _may_go_on(finished[-1]):
            break
        if not _any_in(job, waiting):
            continue
        if interrupts.is_set():
            return finished, True
        finished.append(_run_stage(stage, job, backend, interrupts))
    return finished, any(f.outcome in ("stopped", "cancelled") for f in finished)


def _run_stage(
    stage: Stage, job: IngestJob, backend: Backend, interrupts: Interrupts
) -> StageFinished:
    if stage == "embedding":  # the same model on the CPU: a lost GPU does not stop it
        job = replace(job, require_gpu=False)
    runner = backend.runner(stage, job, on_message=StageView(), loader=backend.loader)
    interrupts.begin(stage, runner)
    ended = runner.run()
    log.info("stage %s: %s, %d done", stage, ended.outcome, len(ended.done))
    if ended.error is not None:
        warn(f"error: {stage} ended: {describe(ended.error)}")
    return ended


def _may_go_on(ended: StageFinished) -> bool:
    """Finished transcripts are indexed, unless the user or the database stopped the run."""
    return ended.outcome != "cancelled" and not isinstance(ended.error, DbError)


def _any_in(job: IngestJob, status: Status) -> bool:
    ids = set(job.recording_ids)
    if not ids:
        return False
    try:
        with closing(_open(job.db_path)) as conn, db_errors():
            return any(r.id in ids for r in repo.list_recordings(conn, statuses=[status]))
    except (ArdError, sqlite3.Error, OSError):
        log.warning("cannot look for %s recordings", status, exc_info=True)
        return True  # the stage itself reports what is wrong with the database


def _print_result(
    job: IngestJob,
    finished: Sequence[StageFinished],
    count_tokens: Callable[[ModelRegistry], Callable[[str], int]],
    registry: ModelRegistry,
) -> int:
    """The end of the run; everything is stored already, so nothing here refuses the command."""
    code = EXIT_OK
    indexed = [i for f in finished if f.stage == "embedding" for i in f.done]
    if indexed:
        try:
            counter = count_tokens(registry)
            with closing(_open(job.db_path)) as conn, db_errors():
                quality = index_quality(conn, indexed, job.chunking, count_tokens=counter)
            print_quality(quality)
        except (ArdError, sqlite3.Error, OSError) as exc:
            log.error("no quality report", exc_info=True)
            warn(f"error: no quality report: {exc}")
            code = EXIT_FAILED
    failed = [failure for f in finished for failure in f.failed]
    if failed:
        say(f"{len(failed)} failed:")
        for failure in failed:
            say(f"  {failure_line(failure)}")
        code = EXIT_FAILED
    for f in finished:
        if f.error is None:
            continue
        warn(f"error: {f.stage} did not finish: {describe(f.error)}")
        if isinstance(f.error, GpuFailure):
            warn("the rest can be processed on the CPU with --device cpu (slower)")
        code = EXIT_FAILED
    if not finished:
        say("nothing to do")
    return code


# --- ard rechunk ----------------------------------------------------------------------


def _rechunk(args: argparse.Namespace, backend: Backend, interrupts: Interrupts) -> int:
    config = _config(args)
    params = _chunking(args, config.chunking)
    source = config.resolved_db_path().absolute()
    out: Path = args.out.absolute()
    if not source.is_file():
        raise FileNotFoundError(errno.ENOENT, "database not found", str(source))
    _refuse_existing(out)
    registry = ModelRegistry(config.resolved_models_dir())
    backend.index_info(registry)  # the model must be there before anything is copied
    report = backend.detect(config.device)
    if report.chosen == "cpu" and config.device != "cpu":
        warn(f"warning: running on the CPU: {report.reason}")

    with closing(_open(source, read_only=True)) as original, closing(lock_db(out, create=True)):
        _refuse_existing(out)
        _remove_copies(out)  # of a killed run
        copy = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        try:
            say(f"copying {source}")
            with db_errors():
                copy_db(original, copy, check=interrupts.check)
            original.close()  # an open reader would hold back the -wal of the source
            interrupts.check()
            job = _rechunk_job(copy, config, params, report.chosen, interrupts)
            ended = _run_stage("embedding", job, backend, interrupts)
            if ended.outcome in ("stopped", "cancelled"):
                return EXIT_INTERRUPTED
            code = _print_result(job, [ended], backend.count_tokens, registry)
            interrupts.check()
            if ended.outcome == "failed" or not _publish(copy, out):
                return EXIT_FAILED
            say(f"written: {out}")
            return code
        finally:
            _remove_copies(out)


def _rechunk_job(
    copy: Path,
    config: Config,
    params: ChunkingConfig,
    device: DeviceName,
    interrupts: Interrupts,
) -> IngestJob:
    with closing(_open(copy)) as conn, db_errors():
        for row in repo.list_recordings(conn, statuses=["done"]):
            interrupts.check()
            repo.reset_to_transcribed(conn, row.id)
        rows = repo.list_recordings(conn, statuses=["transcribed"])
    if not rows:
        raise PreflightFailed("the database holds no transcript to index")
    return IngestJob(
        db_path=copy,
        root=config.root_folder or copy.parent,  # not read: the transcripts are stored
        models_dir=config.resolved_models_dir(),
        device=device,
        recording_ids=tuple(r.id for r in rows),
        fingerprints=tuple(r.fingerprint for r in rows),
        asr=config.asr,
        chunking=params,
        app_version=app_version(),
    )


def _publish(copy: Path, out: Path) -> bool:
    try:
        _finish_copy(copy)
        _refuse_existing(out)
        platform.current().atomic_replace(copy, out)
    except (ArdError, sqlite3.Error, OSError) as exc:
        log.error("the output cannot be written", exc_info=True)
        warn(f"error: the output cannot be written: {exc}")
        return False
    return True


def _finish_copy(path: Path) -> None:
    """Leave one file: nothing in a -wal that a rename would lose."""
    with closing(_open(path)) as conn, db_errors():
        conn.execute("PRAGMA journal_mode = DELETE")


def _refuse_existing(out: Path) -> None:
    if os.path.lexists(out):
        raise FileExistsError(errno.EEXIST, "the output exists", str(out))


def _remove_copies(out: Path) -> None:
    """The unfinished ``<out>.<pid>.tmp`` and all that belongs to it."""
    pattern = re.compile(re.escape(out.name) + r"\.\d+\.tmp([.-].*)?")
    for entry in out.parent.iterdir():
        if pattern.fullmatch(entry.name):
            with suppress(OSError):
                entry.unlink()


# --- ard status -----------------------------------------------------------------------


def _status(args: argparse.Namespace, backend: Backend, interrupts: Interrupts) -> int:
    db_path = _config(args).resolved_db_path().absolute()
    with closing(_open(db_path, read_only=True)) as conn, db_errors():
        found = schema_version(conn)
        if found < CURRENT_SCHEMA_VERSION:
            raise PreflightFailed(
                f"the database has the older schema {found}; ard ingest updates it"
            )
        rows = repo.list_recordings(conn)
        params = repo.chunking_summary(conn)
    counts = Counter(r.status for r in rows)
    for status in ("pending", "transcribed", "done", "error"):
        say(f"{status}: {counts[status]}")
    for key, count in sorted(params.items()):
        say(f"chunking of {count} recordings: {key or 'unknown'}")
    if args.failed:
        for row in rows:
            if row.status == "error":
                failure = load_failure(row.error_msg)
                known = ": ".join(t for t in (failure.stage, failure.code) if t)
                say(f"{row.rel_path}: {known + ': ' if known else ''}{failure.detail}")
    return EXIT_OK


# --- shared ---------------------------------------------------------------------------


def _config(args: argparse.Namespace) -> Config:
    """The configuration with the options of this run; it is never saved."""
    loaded = load_config()
    for issue in loaded.issues:
        warn(f"warning: config.toml: {issue.key}: {issue.detail}")
    changes: dict[str, Any] = {}
    for option, key in (("db", "db_path"), ("models", "models_dir"), ("device", "device")):
        value = getattr(args, option, None)
        if value is not None:
            changes[key] = value
    return replace(loaded.config, **changes)


def _chunking(args: argparse.Namespace, defaults: ChunkingConfig) -> ChunkingConfig:
    given = {
        name.removeprefix(CHUNKING_PREFIX): value
        for name, value in vars(args).items()
        if name.startswith(CHUNKING_PREFIX) and value is not None
    }
    raw = {**vars(defaults), **given}
    config, issues = validate({"chunking": raw})
    if issues:
        reasons = [f"{i.key}: {i.detail.partition(';')[0]}" for i in issues]
        raise PreflightFailed("chunking parameters refused", reasons=reasons)
    return config.chunking


def _open(path: Path, *, create: bool = False, read_only: bool = False) -> sqlite3.Connection:
    with db_errors():
        return open_db(path, create=create, read_only=read_only)
