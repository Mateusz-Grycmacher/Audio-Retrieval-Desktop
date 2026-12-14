"""The command line with real worker processes (LLD §6.6, §6.1, §10.4; HLD R11, R12).

Fake models (`tests/workers.py`) in spawned processes and a real database. The details of the
commands are in `tests/unit/test_cli_*.py`. Recordings are told apart by their length: a 1 s,
b 2 s. Timing assertions are upper bounds only. Synthetic data only.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import workers
from ard.cli import commands
from ard.core.config import ChunkingConfig
from ard.ingest.chunking import params_json
from clilab import CliLab, can_lock, cli_lab, make_done, real_process_backend
from media import random_bytes, sha256
from workers import Act, FakeLoader, attempts

A, B = "Sesja 1/a.wav", "Sesja 2/b.wav"
PATIENT_S = 30.0


@pytest.fixture
def cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> Iterator[CliLab]:
    with cli_lab(tmp_path, monkeypatch, capfd) as lab:
        yield lab
    assert multiprocessing.active_children() == []


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


def with_processes(loader: FakeLoader) -> dict[str, Any]:
    backend: commands.Backend = real_process_backend(loader)
    return {"runner": backend.runner, "loader": loader}


def test_ingest_with_real_workers_then_again_with_nothing_to_do(cli: CliLab, folder: Path) -> None:
    cli.wav(A, 1.0)
    cli.wav(B, 2.0)
    backend = with_processes(FakeLoader(folder))
    assert cli.ingest(**backend) == 0
    assert cli.statuses() == {A: "done", B: "done"}
    assert attempts(folder) == ["1", "2", "embed", "embed"]
    assert cli.ingest(**backend) == 0
    assert len(attempts(folder)) == 4


def test_ingest_goes_on_after_a_damaged_file_and_status_lists_it(cli: CliLab, folder: Path) -> None:
    random_bytes(cli.wav(A))
    cli.wav(B, 2.0)
    assert cli.ingest(**with_processes(FakeLoader(folder))) == 1
    assert cli.statuses() == {A: "error", B: "done"}
    seen = len(cli.out)
    assert cli.status("--failed") == 0
    assert A in cli.out[seen:]
    assert "ingest.audio_decode" in cli.out[seen:]


def test_rechunk_with_a_real_worker_writes_a_new_database(cli: CliLab, folder: Path) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A), lab.add_audio(B))
    before, names = sha256(cli.db), cli.files()
    assert cli.rechunk("--overlap-s", "5", **with_processes(FakeLoader(folder))) == 0
    assert attempts(folder) == ["embed", "embed"]
    assert sha256(cli.db) == before
    assert cli.files() - names == {"nowa.db", "nowa.db.lock"}
    params = params_json(ChunkingConfig(overlap_s=5.0))
    rows = cli.rows(cli.out_db)
    assert {p: (r.status, r.chunking_params) for p, r in rows.items()} == {
        A: ("done", params),
        B: ("done", params),
    }


# --- Ctrl+C in a real process -------------------------------------------------------------------


@contextmanager
def ingest_process(
    cli: CliLab, loader: FakeLoader, *, target: Any = workers.command_line
) -> Iterator[Any]:
    argv = ["ingest", str(cli.root), "--db", str(cli.db), "--models", str(cli.models)]
    process = multiprocessing.get_context("spawn").Process(target=target, args=(argv, loader))
    process.start()
    try:
        yield process
    finally:
        process.kill()
        process.join(PATIENT_S)


def _ctrl_c(process: Any) -> None:
    os.kill(process.pid, signal.SIGINT)


@pytest.mark.linux_only
def test_first_ctrl_c_finishes_the_recording_and_indexes_it(cli: CliLab, folder: Path) -> None:
    cli.wav(A, 1.0)
    cli.wav(B, 2.0)
    with ingest_process(cli, FakeLoader(folder, {1: Act("wait_stop")})) as process:
        assert workers.wait_until(
            lambda: attempts(folder) == ["1"] or not process.is_alive(), PATIENT_S
        )
        assert attempts(folder) == ["1"]
        _ctrl_c(process)  # the transcription waits until the worker knows about it
        process.join(PATIENT_S)
        assert process.exitcode == 130
    assert cli.statuses() == {A: "done", B: "pending"}
    assert attempts(folder) == ["1", "embed"]
    assert can_lock(cli.db)


@pytest.mark.linux_only
def test_second_ctrl_c_stops_the_command_and_its_worker(cli: CliLab, folder: Path) -> None:
    cli.wav(A)
    with ingest_process(cli, workers.EndlessLoader(folder)) as process:
        for seen in (workers.hang_marker(folder), workers.stop_seen(folder)):
            assert workers.wait_until(
                lambda seen=seen: seen.exists() or not process.is_alive(),  # type: ignore[misc]
                PATIENT_S,
            )
            assert seen.exists()
            _ctrl_c(process)
        process.join(PATIENT_S)
        assert process.exitcode == 130
    assert can_lock(workers.alive_file(folder))  # held while the worker lived
    assert cli.statuses() == {A: "pending"}
    assert can_lock(cli.db)


@pytest.mark.linux_only
@pytest.mark.parametrize("stage", [1, 2], ids=["transcription", "embedding"])
def test_ctrl_c_of_the_terminal_does_not_kill_a_starting_worker(
    cli: CliLab, folder: Path, stage: int
) -> None:
    """A terminal sends it to every process of the group, also to one that is still starting."""
    cli.wav(A, 1.0)
    cli.wav(B, 2.0)
    with ingest_process(
        cli, workers.SlowStart(folder), target=workers.group_command_line
    ) as process:
        for number in (1, 2):
            starting = folder / f"starting-{number}"
            assert workers.wait_until(
                lambda seen=starting: seen.exists() or not process.is_alive(),  # type: ignore[misc]
                PATIENT_S,
            )
            assert starting.exists()
            if number == stage:
                os.killpg(process.pid, signal.SIGINT)
            (folder / f"go-{number}").touch()
        process.join(PATIENT_S)
    if stage == 1:
        assert process.exitcode == 130
        assert cli.statuses() == {A: "done", B: "pending"}
    else:
        assert process.exitcode == 0
        assert cli.statuses() == {A: "done", B: "done"}
