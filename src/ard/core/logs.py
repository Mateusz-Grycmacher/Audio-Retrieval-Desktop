"""Logging: forwarding from the worker process and its stderr file; LLD §9.3.

The log file of the application (``setup_logging``) comes with the CLI (M2 S11).
"""

from __future__ import annotations

import faulthandler
import logging
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from ard.core import appdirs

__all__ = [
    "WORKER_LOGS_KEPT",
    "capture_stderr",
    "configured_level",
    "start_worker_logging",
    "tidy_worker_logs",
    "worker_log_path",
]

WORKER_LOGS_KEPT = 5

_THIRD_PARTY = ("faster_whisper", "httpx", "huggingface_hub", "libav", "onnxruntime", "PIL")

SendLog = Callable[[int, str, str], None]


def configured_level() -> int:
    """``DEBUG`` with ``ARD_LOG=debug``, otherwise ``INFO``."""
    debug = os.environ.get("ARD_LOG", "").strip().casefold() == "debug"
    return logging.DEBUG if debug else logging.INFO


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
