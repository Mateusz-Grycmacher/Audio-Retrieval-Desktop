"""The commands in the entry point (LLD §1, §6.6): help, passing on, and nothing heavy loaded."""

from __future__ import annotations

import multiprocessing
import subprocess
import sys
from collections.abc import Iterator

import pytest

from ard import __main__ as entry
from ard.cli import commands
from clilab import logging_restored

HEAVY = ("av", "numpy", "onnxruntime", "faster_whisper", "ctranslate2", "PySide6", "sqlite_vec")


@pytest.fixture(autouse=True)
def process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`main` sets the start method and the offline mode of its process."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    method = multiprocessing.get_start_method(allow_none=True)
    try:
        with logging_restored():
            yield
    finally:
        multiprocessing.set_start_method(method, force=True)


@pytest.mark.parametrize(
    ("command", "options"),
    [
        (
            "ingest",
            "--db --models --device --session --retry-failed --reprocess-changed",
        ),
        (
            "rechunk",
            "--out --db --models --device --target-s --target-words --max-s --max-words "
            "--overlap-s --pause-s --context-prefix --no-context-prefix",
        ),
        ("status", "--db --failed"),
    ],
)
def test_help_of_a_command_lists_its_options(
    capsys: pytest.CaptureFixture[str], command: str, options: str
) -> None:
    with pytest.raises(SystemExit) as caught:
        entry.main([command, "--help"])
    assert caught.value.code == 0
    text = capsys.readouterr().out
    assert [option for option in options.split() if option not in text] == []


def test_parsing_the_commands_loads_nothing_heavy() -> None:
    """Every start of the GUI and of a worker process imports the parser."""
    code = (
        "import sys\n"
        "from ard.__main__ import _parser\n"
        "_parser().parse_args(['ingest', 'zrodlo', '--device', 'cpu'])\n"
        "_parser().parse_args(['rechunk', '--out', 'nowa.db', '--target-s', '30'])\n"
        "_parser().parse_args(['status', '--failed'])\n"
        f"print([name for name in {HEAVY!r} if name in sys.modules])\n"
    )
    done = subprocess.run(  # noqa: S603  (fixed code, this interpreter)
        [sys.executable, "-c", code], capture_output=True, encoding="utf-8", timeout=50
    )
    assert (done.returncode, done.stdout.strip()) == (0, "[]"), done.stderr


@pytest.mark.parametrize("argv", [["ingest"], ["rechunk", "--out", "nowa.db"], ["status"]])
def test_main_runs_the_command_and_returns_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    seen: list[str] = []

    def run(args: object, backend: object = None) -> int:
        seen.append(args.command)  # type: ignore[attr-defined]
        return 130

    monkeypatch.setattr(commands, "run", run)
    assert entry.main(argv) == 130
    assert seen == argv[:1]


@pytest.mark.parametrize("value", ["gpu", ""])
def test_unknown_device_is_an_argument_error(
    capsys: pytest.CaptureFixture[str], value: str
) -> None:
    with pytest.raises(SystemExit) as caught:
        entry.main(["ingest", "--device", value])
    assert caught.value.code == 2
    assert "argument --device" in capsys.readouterr().err
