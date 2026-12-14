"""`setup_logging`: the log file of the application (LLD §9.3).

Every test starts without logging handlers and puts the global state back. `capfd` proves
that a broken log file never writes to the terminal (the logging module reports its own
errors there).
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import pytest

from ard.core import appdirs, logs

LINE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z (?P<level>\w+) (?P<process>\S+) "
    r"(?P<logger>\S+): (?P<message>.*)"
)
ours = logging.getLogger("ard.fake")


@pytest.fixture(autouse=True)
def fresh_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Like a new process; afterwards handlers are closed (Windows) and levels restored."""
    monkeypatch.delenv("ARD_LOG", raising=False)
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    levels = {
        name: logger.level
        for name, logger in logging.root.manager.loggerDict.items()
        if isinstance(logger, logging.Logger)
    }
    root.handlers[:] = []
    try:
        yield
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)
        for name, logger in logging.root.manager.loggerDict.items():
            if isinstance(logger, logging.Logger):
                logger.setLevel(levels.get(name, logging.NOTSET))


def log_path() -> Path:
    return appdirs.logs_dir() / "ard.log"


def lines(path: Path | None = None) -> list[str]:
    return (path or log_path()).read_text(encoding="utf-8").splitlines()


def entries() -> list[tuple[str, str]]:
    """(logger, message) of every line that is not from `setup_logging` itself."""
    found = [LINE.fullmatch(line) for line in lines()]
    assert all(found)
    parsed = [(m["logger"], m["message"]) for m in found if m]
    return [entry for entry in parsed if entry[0] != logs.__name__]


def file_handler() -> RotatingFileHandler:
    (handler,) = [h for h in logging.getLogger().handlers if isinstance(h, RotatingFileHandler)]
    return handler


# --- lines ---------------------------------------------------------------------------------------


def test_setup_logging_writes_utf8_lines_into_a_new_folder() -> None:
    assert not log_path().parent.exists()
    assert logs.setup_logging() is True
    ours.info("nagranie %d: zażółć gęślą", 3)
    match = LINE.fullmatch(lines()[-1])
    assert match is not None
    assert match.groupdict() == {
        "level": "INFO",
        "process": "MainProcess",
        "logger": "ard.fake",
        "message": "nagranie 3: zażółć gęślą",
    }


def test_setup_logging_line_has_the_utc_time_in_milliseconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tzset = getattr(time, "tzset", None)  # POSIX only
    try:
        if tzset is not None:
            monkeypatch.setenv("TZ", "Etc/GMT-5")  # local time is 5 hours ahead
            tzset()
        logs.setup_logging()
        moment = datetime(2026, 11, 28, 14, 3, 11, 125_000, tzinfo=UTC).timestamp()
        record = logging.makeLogRecord(
            {
                "name": "ard.ingest.fake",
                "levelno": logging.WARNING,
                "levelname": "WARNING",
                "msg": "z procesu indeksowania",
                "processName": "ard-worker",
                "created": moment,
                "msecs": 125.0,
            }
        )
        logging.getLogger("ard.ingest.fake").handle(record)
        assert lines()[-1] == (
            "2026-11-28T14:03:11.125Z WARNING ard-worker ard.ingest.fake: z procesu indeksowania"
        )
    finally:
        monkeypatch.undo()
        if tzset is not None:
            tzset()


def test_setup_logging_writes_the_traceback() -> None:
    logs.setup_logging()
    try:
        raise ValueError("synthetic bug")
    except ValueError:
        ours.exception("nieudany krok")
    text = log_path().read_text(encoding="utf-8")
    assert "nieudany krok" in text
    assert "ValueError: synthetic bug" in text


# --- level ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ard_log", "level", "written"),
    [
        (None, None, ["info", "warning"]),
        ("debug", None, ["debug", "info", "warning"]),
        (None, logging.DEBUG, ["debug", "info", "warning"]),
        ("debug", logging.WARNING, ["warning"]),
    ],
)
def test_setup_logging_level_comes_from_the_argument_or_ard_log(
    monkeypatch: pytest.MonkeyPatch, ard_log: str | None, level: int | None, written: list[str]
) -> None:
    if ard_log is not None:
        monkeypatch.setenv("ARD_LOG", ard_log)
    logs.setup_logging(level=level)
    ours.debug("debug")
    ours.info("info")
    ours.warning("warning")
    assert [message for _, message in entries()] == written


@pytest.mark.parametrize("name", ["onnxruntime", "faster_whisper", "PIL"])
def test_setup_logging_caps_third_party_loggers_at_warning(name: str) -> None:
    logs.setup_logging()
    logging.getLogger(name).info("szczegół")
    logging.getLogger(name).warning("ostrzeżenie")
    assert entries() == [(name, "ostrzeżenie")]


def test_setup_logging_does_not_cap_third_party_loggers_in_debug_mode() -> None:
    logs.setup_logging()
    logs.setup_logging(level=logging.DEBUG)  # also lifts the cap of the first call
    logging.getLogger("faster_whisper").debug("szczegół")
    assert entries() == [("faster_whisper", "szczegół")]


# --- handlers ------------------------------------------------------------------------------------


def test_setup_logging_twice_writes_every_line_once() -> None:
    logs.setup_logging()
    ours.info("pierwszy")
    assert logs.setup_logging() is True
    ours.info("drugi")
    assert [message for _, message in entries()] == ["pierwszy", "drugi"]


def test_setup_logging_keeps_a_handler_of_someone_else() -> None:
    seen: list[str] = []

    class Other(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(record.getMessage())

    other = Other()
    logging.getLogger().addHandler(other)
    logs.setup_logging()
    logs.setup_logging()
    ours.info("wpis")
    assert other in logging.getLogger().handlers
    assert seen[-1:] == ["wpis"]


def test_setup_logging_adds_no_console_output(capfd: pytest.CaptureFixture[str]) -> None:
    logs.setup_logging()
    ours.error("wpis")
    assert capfd.readouterr() == ("", "")


# --- a log file that cannot be used --------------------------------------------------------------


@pytest.mark.parametrize("blocked", ["state", "logs", "ard.log"])
def test_setup_logging_without_a_usable_file_returns_false(
    capfd: pytest.CaptureFixture[str], blocked: str
) -> None:
    if blocked == "ard.log":
        log_path().mkdir(parents=True)  # a folder where the file should be
    else:
        taken = {"state": appdirs.state_dir(), "logs": appdirs.logs_dir()}[blocked]
        taken.parent.mkdir(parents=True, exist_ok=True)
        taken.write_text("a file, not a folder", encoding="utf-8")
    assert logs.setup_logging() is False
    ours.info("wpis")
    ours.error("następny")
    assert "Logging error" not in capfd.readouterr().err


def test_setup_logging_survives_characters_that_utf8_cannot_encode(
    capfd: pytest.CaptureFixture[str],
) -> None:
    logs.setup_logging()
    ours.info("plik %s", "nagranie\udcff.avi")  # a Linux file name with an invalid byte
    ours.info("następny")
    first, second = entries()
    assert first[1].startswith("plik nagranie")
    assert first[1].endswith(".avi")
    assert second[1] == "następny"
    assert capfd.readouterr().err == ""


# --- rotation ------------------------------------------------------------------------------------


def test_setup_logging_rotates_at_five_megabytes_and_keeps_five_files() -> None:
    logs.setup_logging()
    handler = file_handler()
    assert handler.maxBytes == 5 * 1024 * 1024
    assert handler.backupCount == 4  # and the current one


def test_setup_logging_rotates_a_full_file() -> None:
    logs.setup_logging()
    file_handler().maxBytes = 500
    for i in range(12):
        ours.info("wpis %03d", i)
    rotated = log_path().with_name("ard.log.1")
    assert rotated.exists()
    assert "wpis 011" in lines()[-1]
    assert log_path().stat().st_size <= 500


def _block_renames(monkeypatch: pytest.MonkeyPatch, *, only: Path | None = None) -> None:
    """Renaming fails as on Windows while another process has the file open."""
    for name in ("rename", "replace"):
        real: Any = getattr(os, name)

        def blocked(src: Any, dst: Any, *, _real: Any = real, **kw: Any) -> None:
            if only is None or Path(src) == only:
                raise PermissionError(13, "The process cannot access the file", str(src))
            _real(src, dst, **kw)

        monkeypatch.setattr(os, name, blocked)


def test_setup_logging_goes_on_in_the_same_file_when_it_cannot_be_rotated(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.setup_logging()
    file_handler().maxBytes = 500
    with monkeypatch.context() as patch:
        _block_renames(patch)
        for i in range(40):
            ours.info("wpis %03d", i)
    assert [message for _, message in entries()] == [f"wpis {i:03d}" for i in range(40)]
    assert capfd.readouterr() == ("", "")


def test_setup_logging_failed_rotations_do_not_push_out_the_older_files(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    folder = log_path().parent
    folder.mkdir(parents=True)
    for n in (1, 2, 3):
        (folder / f"ard.log.{n}").write_text(f"stary plik {n}\n", encoding="utf-8")
    logs.setup_logging()
    file_handler().maxBytes = 500
    with monkeypatch.context() as patch:
        _block_renames(patch, only=log_path())  # only the current file is open elsewhere
        for i in range(40):
            ours.info("wpis %03d", i)
    kept = "".join(p.read_text(encoding="utf-8") for p in folder.glob("ard.log*"))
    assert all(f"stary plik {n}\n" in kept for n in (1, 2, 3))
    assert all(kept.count(f"wpis {i:03d}\n") == 1 for i in range(40))
    assert capfd.readouterr() == ("", "")


def test_setup_logging_comes_back_after_the_folder_was_gone(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logs.setup_logging()
    handler = file_handler()
    handler.maxBytes = 100
    ours.info("przed " + "x" * 100)
    real = handler._open

    def gone() -> Any:
        raise FileNotFoundError(2, "synthetic")

    with monkeypatch.context() as patch:
        _block_renames(patch)
        patch.setattr(handler, "_open", gone)
        ours.info("w trakcie")
        ours.info("w trakcie")
    assert handler._open == real
    ours.info("po")
    assert entries()[-1][1] == "po"
    assert capfd.readouterr() == ("", "")


def test_setup_logging_recovers_a_file_from_a_killed_rotation() -> None:
    folder = log_path().parent
    folder.mkdir(parents=True)
    (folder / "ard.log.rotating").write_text("przerwany\n", encoding="utf-8")
    logs.setup_logging()
    file_handler().maxBytes = 300
    for i in range(6):
        ours.info("wpis %03d", i)
    kept = "".join(p.read_text(encoding="utf-8") for p in folder.glob("ard.log*"))
    assert "przerwany\n" in kept
    assert all(f"wpis {i:03d}" in kept for i in range(6))


@pytest.mark.linux_only
def test_setup_logging_does_not_rotate_the_new_file_of_another_process() -> None:
    logs.setup_logging()
    file_handler().maxBytes = 300
    ours.info("stary " + "x" * 200)
    log_path().rename(log_path().with_name("ard.log.1"))  # rotated by another process
    log_path().write_text("nowy\n", encoding="utf-8")
    ours.info("wpis " + "y" * 200)
    assert log_path().read_text(encoding="utf-8").startswith("nowy\n")
    assert "wpis" in log_path().read_text(encoding="utf-8")
    assert not log_path().with_name("ard.log.2").exists()
