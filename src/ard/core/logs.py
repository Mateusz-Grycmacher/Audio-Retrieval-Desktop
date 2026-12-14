"""Logging: the log file, forwarding from the worker process and its stderr file; LLD §9.3."""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
import time
from collections.abc import Callable
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path

from ard.core import appdirs

__all__ = [
    "WORKER_LOGS_KEPT",
    "capture_stderr",
    "configured_level",
    "setup_logging",
    "start_worker_logging",
    "tidy_worker_logs",
    "worker_log_path",
]

WORKER_LOGS_KEPT = 5
LOG_FILE = "ard.log"
MAX_LOG_BYTES = 5 * 1024 * 1024
LOG_FILES = 5  # the current one included

_THIRD_PARTY = ("faster_whisper", "httpx", "huggingface_hub", "libav", "onnxruntime", "PIL")

SendLog = Callable[[int, str, str], None]


def configured_level() -> int:
    """``DEBUG`` with ``ARD_LOG=debug``, otherwise ``INFO``."""
    debug = os.environ.get("ARD_LOG", "").strip().casefold() == "debug"
    return logging.DEBUG if debug else logging.INFO


def setup_logging(*, level: int | None = None) -> bool:
    """Log this process to ``ard.log``; ``False`` when there is no log file."""
    root = logging.getLogger()
    for old in [h for h in root.handlers if isinstance(h, _LogFile | _NoLogFile)]:
        root.removeHandler(old)
        old.close()
    level = configured_level() if level is None else level
    root.setLevel(level)
    for name in _THIRD_PARTY:
        logging.getLogger(name).setLevel(
            logging.WARNING if level > logging.DEBUG else logging.NOTSET
        )
    handler: logging.Handler
    try:
        appdirs.logs_dir().mkdir(parents=True, exist_ok=True)
        handler = _LogFile(
            appdirs.logs_dir() / LOG_FILE,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_FILES - 1,
            encoding="utf-8",
            errors="backslashreplace",
        )
    except OSError:
        root.addHandler(_NoLogFile())
        return False
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03dZ %(levelname)s %(processName)s %(name)s: %(message)s",
        "%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    root.addHandler(handler)
    return True


class _NoLogFile(logging.NullHandler):
    """Without any handler Python would print warnings to the console."""


class _LogFile(RotatingFileHandler):
    """Never ends the app nor prints: a problem with the file only costs log records.

    Several processes of the app may write to the file.
    """

    def doRollover(self) -> None:
        if self.stream:
            own = os.fstat(self.stream.fileno())
            self.stream.close()
            self.stream = None  # opened again by the next record
            with suppress(OSError):
                if os.path.samestat(own, Path(self.baseFilename).stat()):
                    self._rotate()
                # otherwise another process has rotated it: go on in its new file

    def _rotate(self) -> None:
        """The current file is moved aside first.

        When that fails (on Windows another process has it open), logging goes on in it and
        no older file is pushed out. A file left aside by a killed process is taken over.
        """
        base = Path(self.baseFilename)
        aside = base.with_name(base.name + ".rotating")
        if not aside.exists():
            base.replace(aside)
        for n in range(self.backupCount - 1, 0, -1):
            older = base.with_name(f"{base.name}.{n}")
            if older.exists():
                older.replace(base.with_name(f"{base.name}.{n + 1}"))
        aside.replace(base.with_name(f"{base.name}.1"))

    def handleError(self, record: logging.LogRecord) -> None:
        if not isinstance(sys.exc_info()[1], OSError):
            super().handleError(record)  # a wrong log call


class _Forwarder(logging.Handler):
    def __init__(self, send: SendLog) -> None:
        super().__init__()
        self._send = send

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record)
        except Exception as exc:  # a wrong log call must not end the indexing
            text = f"{record.msg!r} (not formatted: {exc})"
        self._send(record.levelno, record.name, text)


def start_worker_logging(send: SendLog) -> None:
    """Make ``send`` (level, logger, message) the only destination of this process's log."""
    level = configured_level()
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    root.addHandler(_Forwarder(send))
    root.setLevel(level)
    if level > logging.DEBUG:
        for name in _THIRD_PARTY:
            logging.getLogger(name).setLevel(logging.WARNING)


def worker_log_path(pid: int) -> Path:
    return appdirs.logs_dir() / f"worker-{pid}.log"


def capture_stderr(path: Path) -> bool:
    """Send file descriptor 2 to ``path``: native libraries write there when they crash."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o600)
        try:
            os.dup2(fd, 2)
        finally:
            if fd != 2:
                os.close(fd)
        # Without a console (the Windows GUI build) sys.stderr is None.
        sys.stderr = open(  # noqa: SIM115
            2,
            "w",
            encoding="utf-8",
            errors="backslashreplace",
            buffering=1,
            closefd=False,
        )
        faulthandler.enable(file=sys.stderr)
    except OSError:
        return False
    return True


def tidy_worker_logs(pid: int) -> None:
    """After the worker ``pid`` exited: drop its log when empty and keep the newest ones."""
    with suppress(OSError):
        own = worker_log_path(pid)
        if own.stat().st_size == 0:
            own.unlink()
    found: list[tuple[float, Path]] = []
    with suppress(OSError):
        for path in appdirs.logs_dir().glob("worker-*.log"):
            with suppress(OSError):
                found.append((path.stat().st_mtime, path))
    for _, path in sorted(found, reverse=True)[WORKER_LOGS_KEPT:]:
        with suppress(OSError):  # e.g. still open in another process on Windows
            path.unlink()
