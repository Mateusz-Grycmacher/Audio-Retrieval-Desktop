"""Logging of the worker process (LLD §9.3): level, forwarding, native stderr, old logs."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from ard.core import appdirs, logs

Sent = list[tuple[int, str, str]]


# --- level ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "level"),
    [(None, logging.INFO), ("", logging.INFO), ("debug", logging.DEBUG), ("xyz", logging.INFO)],
)
def test_configured_level_follows_ard_log(
    monkeypatch: pytest.MonkeyPatch, value: str | None, level: int
) -> None:
    if value is None:
        monkeypatch.delenv("ARD_LOG", raising=False)
    else:
        monkeypatch.setenv("ARD_LOG", value)
    assert logs.configured_level() == level


# --- forwarding ----------------------------------------------------------------------------------


def _start(monkeypatch: pytest.MonkeyPatch, level: str = "") -> Sent:
    monkeypatch.setenv("ARD_LOG", level)
    sent: Sent = []
    logs.start_worker_logging(
        lambda number, logger, message: sent.append((number, logger, message))
    )
    sent.clear()
    return sent


@pytest.mark.usefixtures("worker_process_state")
def test_worker_logging_sends_level_logger_and_formatted_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _start(monkeypatch)
    logging.getLogger("ard.ingest.fake").info("nagranie %d z %s", 3, "próby")
    assert sent == [(logging.INFO, "ard.ingest.fake", "nagranie 3 z próby")]


@pytest.mark.usefixtures("worker_process_state")
def test_worker_logging_sends_the_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _start(monkeypatch)
    try:
        raise ValueError("synthetic bug")
    except ValueError:
        logging.getLogger("ard.ingest.fake").exception("nieudany krok")
    ((level, _, message),) = sent
    assert level == logging.ERROR
    assert message.startswith("nieudany krok")
    assert "Traceback" in message
    assert "ValueError: synthetic bug" in message


@pytest.mark.usefixtures("worker_process_state")
def test_worker_logging_survives_a_record_that_cannot_be_formatted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _start(monkeypatch)
    log = logging.getLogger("ard.ingest.fake")
    log.warning("%d nagrań", "dużo")
    log.warning("następny wpis")
    assert sent[-1] == (logging.WARNING, "ard.ingest.fake", "następny wpis")


@pytest.mark.usefixtures("worker_process_state")
@pytest.mark.parametrize("name", ["onnxruntime", "faster_whisper", "PIL"])
def test_worker_logging_caps_third_party_loggers_at_warning(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sent = _start(monkeypatch)
    logging.getLogger(name).info("szczegół")
    logging.getLogger(name).warning("ostrzeżenie")
    assert sent == [(logging.WARNING, name, "ostrzeżenie")]


@pytest.mark.usefixtures("worker_process_state")
@pytest.mark.parametrize("name", ["ard.ingest.fake", "faster_whisper"])
def test_worker_logging_sends_everything_in_debug_mode(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sent = _start(monkeypatch, "debug")
    logging.getLogger(name).debug("szczegół")
    assert sent == [(logging.DEBUG, name, "szczegół")]


@pytest.mark.usefixtures("worker_process_state")
def test_worker_logging_leaves_out_debug_records_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = _start(monkeypatch)
    logging.getLogger("ard.ingest.fake").debug("szczegół")
    assert sent == []


# --- native stderr -------------------------------------------------------------------------------


def test_worker_log_path_is_named_by_the_process() -> None:
    assert logs.worker_log_path(4321) == appdirs.logs_dir() / "worker-4321.log"


@pytest.mark.usefixtures("worker_process_state")
def test_capture_stderr_redirects_native_output_into_a_new_folder() -> None:
    path = logs.worker_log_path(4321)
    assert not path.parent.exists()
    assert logs.capture_stderr(path) is True
    os.write(2, b"native library output\n")
    assert b"native library output" in path.read_bytes()


@pytest.mark.usefixtures("worker_process_state")
def test_capture_stderr_in_an_unusable_folder_changes_nothing(tmp_path: Path) -> None:
    blocker = tmp_path / "logs"
    blocker.write_text("a file, not a folder", encoding="utf-8")
    before = os.fstat(2)
    assert logs.capture_stderr(blocker / "worker-1.log") is False
    after = os.fstat(2)
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)


# --- old logs ------------------------------------------------------------------------------------


def _log(pid: int, age: int, content: str = "x") -> Path:
    """A worker log written `age` seconds before a fixed moment."""
    path = logs.worker_log_path(pid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    moment = 1_700_000_000 - age
    os.utime(path, (moment, moment))
    return path


def test_tidy_worker_logs_deletes_only_the_empty_log_of_that_process() -> None:
    mine, others = _log(10, 0, ""), _log(11, 1, "")
    logs.tidy_worker_logs(10)
    assert not mine.exists()
    assert others.exists()  # e.g. of a worker that still runs


def test_tidy_worker_logs_keeps_a_log_with_content() -> None:
    mine = _log(10, 0, "native library output")
    logs.tidy_worker_logs(10)
    assert mine.read_text(encoding="utf-8") == "native library output"


def test_tidy_worker_logs_keeps_the_newest_ones() -> None:
    # The age does not follow the process number or the order of names.
    ages = {100: 3, 9: 0, 55: 6, 7: 2, 300: 5, 21: 1, 8: 4}
    paths = {age: _log(pid, age) for pid, age in ages.items()}
    _log(10, 0, "")
    other = appdirs.logs_dir() / "ard.log"
    other.write_text("x", encoding="utf-8")
    os.utime(other, (1, 1))
    logs.tidy_worker_logs(10)
    left = {p.name for p in appdirs.logs_dir().iterdir()}
    assert left == {paths[age].name for age in range(logs.WORKER_LOGS_KEPT)} | {"ard.log"}


def test_tidy_worker_logs_tolerates_a_missing_folder() -> None:
    logs.tidy_worker_logs(10)
    assert not appdirs.logs_dir().exists()
