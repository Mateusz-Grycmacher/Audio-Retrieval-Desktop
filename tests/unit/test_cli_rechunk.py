"""`ard rechunk` (LLD §6.6, §4.2, §2.4; ADR-0026, ADR-0035): a new database, the source as it was.

The stage runs in the pytest process (`clilab.FakeRunner`). Synthetic data only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ard.__main__ import _parser
from ard.cli import commands
from ard.core import errors
from ard.core.config import ChunkingConfig
from ard.core.db import backups, repo
from ard.core.db.failures import load_failure
from ard.core.db.lock import lock_db
from ard.ingest import messages as msg
from ard.ingest.chunking import params_json
from clilab import (
    NO_GPU,
    CliLab,
    FakeRunner,
    can_lock,
    cli_lab,
    detect_nothing,
    make_done,
    make_error,
    make_transcribed,
    write_pack,
)
from dbdata import build_schema_db, check_fts_integrity
from fakes import FakeEmbedder
from media import sha256
from stages import INDEX

A, B, C, D, E = (f"Sesja 1/{name}.wav" for name in "abcde")
NEW = ("--target-s", "30", "--overlap-s", "5")
NEW_CHUNKING = ChunkingConfig(target_s=30.0, overlap_s=5.0)


@pytest.fixture
def cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> Iterator[CliLab]:
    with cli_lab(tmp_path, monkeypatch, capfd) as lab:
        yield lab


def prepare(cli: CliLab, *, index: Any = INDEX) -> str:
    """a and b done, c transcribed, d pending, e failed; returns the checksum of the file."""
    with cli.prepared() as lab:
        a, b, c, _, e = (lab.add_audio(path) for path in (A, B, C, D, E))
        make_done(lab, a, b, index=index)
        make_transcribed(lab, c)
        make_error(lab, e)
    return sha256(cli.db)


def prepare_done(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A), lab.add_audio(B))


# --- the copy -----------------------------------------------------------------------------------


def test_rechunk_indexes_every_transcription_into_a_new_database(cli: CliLab) -> None:
    prepare(cli)
    assert cli.rechunk(*NEW) == 0
    assert cli.stages == ["embedding"]
    assert cli.runs[0].job.chunking == NEW_CHUNKING
    rows = cli.rows(cli.out_db)
    assert {path: row.status for path, row in rows.items()} == {
        A: "done",
        B: "done",
        C: "done",
        D: "pending",
        E: "error",
    }
    for path in (A, B, C):
        assert rows[path].chunking_params == params_json(NEW_CHUNKING)
    with cli.open(cli.out_db) as conn:
        check_fts_integrity(conn)


def test_rechunk_leaves_the_source_unchanged(cli: CliLab) -> None:
    before = prepare(cli)
    assert cli.rechunk(*NEW) == 0
    assert sha256(cli.db) == before
    rows = cli.rows()
    assert [rows[path].status for path in (A, B, C)] == ["done", "done", "transcribed"]
    assert rows[A].chunking_params == params_json(ChunkingConfig())


def test_rechunk_keeps_pending_and_failed_recordings_as_they_are(cli: CliLab) -> None:
    prepare(cli)
    before = cli.rows()
    assert cli.rechunk(*NEW) == 0
    after = cli.rows(cli.out_db)
    assert [after[path] for path in (D, E)] == [before[path] for path in (D, E)]


def test_rechunk_leaves_only_the_output_and_its_lock_file(cli: CliLab) -> None:
    prepare(cli)
    before = cli.files()
    assert cli.rechunk(*NEW) == 0
    assert cli.files() - before == {"nowa.db", "nowa.db.lock"}


def test_rechunk_works_on_a_copy_under_the_lock_of_the_output(cli: CliLab) -> None:
    prepare(cli)
    seen: list[tuple[bool, bool]] = []
    cli.on_run = lambda runner: seen.append((can_lock(cli.out_db), cli.out_db.exists()))
    assert cli.rechunk(*NEW) == 0
    assert seen == [(False, False)]
    path = cli.runs[0].job.db_path
    assert path.parent == cli.out_db.parent
    assert path.name.startswith("nowa.db.")
    assert path.name.endswith(".tmp")
    assert can_lock(cli.out_db)


def test_rechunk_accepts_a_database_of_another_embedding_model(cli: CliLab) -> None:
    prepare(cli, index=dataclasses.replace(INDEX, embedding_model="other-embedder"))
    assert cli.rechunk(*NEW) == 0
    with cli.open(cli.out_db) as conn:
        assert repo.read_index_info(conn) == INDEX


def test_rechunk_works_while_the_source_is_locked(cli: CliLab) -> None:
    prepare(cli)
    held = lock_db(cli.db)
    try:
        assert cli.rechunk(*NEW) == 0
    finally:
        held.close()
    assert cli.out_db.exists()


def test_rechunk_prints_a_quality_report(cli: CliLab) -> None:
    prepare(cli)
    assert cli.rechunk(*NEW) == 0
    assert cli.tokens.calls > 0
    assert "chunks" in cli.out


def test_rechunk_of_an_older_schema_leaves_source_and_folder_clean(cli: CliLab) -> None:
    """Opening the copy migrates it; the backup made before that must not stay behind."""
    build_schema_db(cli.db, 2)
    before, names = sha256(cli.db), cli.files()
    assert cli.rechunk(*NEW) == 0
    assert sha256(cli.db) == before
    assert cli.files() - names == {"nowa.db", "nowa.db.lock"}


# --- parameters ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "changes"),
    [
        ((), {}),
        (("--target-s", "30.5"), {"target_s": 30.5}),
        (("--target-words", "120"), {"target_words": 120}),
        (("--max-s", "90"), {"max_s": 90.0}),
        (("--max-words", "250"), {"max_words": 250}),
        (("--overlap-s", "0"), {"overlap_s": 0.0}),
        (("--pause-s", "2.5"), {"pause_s": 2.5}),
        (("--context-prefix",), {"context_prefix": True}),
    ],
    ids=lambda value: " ".join(value) if isinstance(value, tuple) else "",
)
def test_rechunk_options_replace_single_keys_of_the_configuration(
    cli: CliLab, options: tuple[str, ...], changes: dict[str, Any]
) -> None:
    prepare_done(cli)
    configured = ChunkingConfig(target_s=40.0, target_words=150, context_prefix=False)
    config = cli.configure(chunking=configured)
    before = config.read_bytes()
    assert cli.rechunk(*options) == 0
    assert cli.runs[0].job.chunking == dataclasses.replace(configured, **changes)
    assert config.read_bytes() == before


def test_rechunk_can_switch_the_context_prefix_off(cli: CliLab) -> None:
    prepare_done(cli)
    assert cli.rechunk("--no-context-prefix") == 0
    assert cli.runs[0].job.chunking == ChunkingConfig(context_prefix=False)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--target-s", "5"),
        ("--target-s", "nan"),
        ("--target-s", "long"),
        ("--target-s", "70"),  # over max_s
        ("--target-words", "10"),
        ("--target-words", "120.5"),
        ("--target-words", "350"),  # over max_words
        ("--max-s", "20"),  # under target_s
        ("--overlap-s", "30"),  # over half of target_s
        ("--pause-s", "0.1"),
    ],
)
def test_rechunk_refuses_invalid_parameters(
    cli: CliLab, capfd: pytest.CaptureFixture[str], option: str, value: str
) -> None:
    prepare_done(cli)
    before = cli.files()
    argv = ["rechunk", "--db", cli.db, "--models", cli.models, "--out", cli.out_db, option, value]
    try:
        _parser().parse_args([str(arg) for arg in argv])
    except SystemExit as exc:  # a value that argparse itself refuses
        err = capfd.readouterr().err
        assert exc.code == 2
        assert f"argument {option}" in err
    else:
        assert cli.run(*argv) == 2
        assert option.strip("-").split("-")[0] in cli.out
    assert cli.runs == []
    assert cli.files() == before


# --- refusals -----------------------------------------------------------------------------------


def test_rechunk_without_an_output_is_an_argument_error(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        _parser().parse_args(["rechunk"])
    assert caught.value.code == 2
    assert "--out" in capfd.readouterr().err


def test_rechunk_refuses_an_existing_output(cli: CliLab) -> None:
    prepare_done(cli)
    cli.out_db.write_bytes(b"something else")
    assert cli.rechunk(*NEW) == 2
    assert cli.out_db.read_bytes() == b"something else"
    assert cli.out_db.name in cli.out
    assert cli.runs == []


def test_rechunk_refuses_its_source_as_output(cli: CliLab) -> None:
    before = prepare(cli)
    assert cli.rechunk(*NEW, out=cli.base / "zrodlo" / ".." / cli.db.name) == 2
    assert sha256(cli.db) == before
    assert cli.runs == []


def test_rechunk_of_a_missing_database_is_refused(cli: CliLab) -> None:
    assert cli.rechunk(*NEW) == 2
    assert cli.db.name in cli.out
    assert not cli.db.exists()
    assert cli.files() <= {"models", "nowa.db.lock"}


@pytest.mark.parametrize("content", ["newer", "text"])
def test_rechunk_refuses_a_database_it_cannot_read(cli: CliLab, content: str) -> None:
    if content == "newer":
        with cli.prepared() as lab:
            lab.conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    else:
        cli.db.write_text("notatki " * 500, encoding="utf-8")
    before = sha256(cli.db), cli.files()
    assert cli.rechunk(*NEW) == 2
    assert ("db.schema_too_new" if content == "newer" else "db.not_ard") in cli.out
    assert sha256(cli.db) == before[0]
    assert cli.files() - before[1] <= {"nowa.db.lock"}


def test_rechunk_refuses_an_output_that_another_run_is_writing(cli: CliLab) -> None:
    prepare_done(cli)
    held = lock_db(cli.out_db, create=True)
    before = cli.files()
    try:
        assert cli.rechunk(*NEW) == 2
    finally:
        held.close()
    assert "db.locked" in cli.out
    assert cli.runs == []
    assert cli.files() == before


def test_rechunk_without_the_embedding_model_is_refused(cli: CliLab, tmp_path: Path) -> None:
    prepare_done(cli)
    models = tmp_path / "paczka"
    write_pack(models, ["asr", "asr_light"])
    before = cli.files()
    assert cli.rechunk("--models", models, defaults=("index_info", "count_tokens")) == 2
    assert "model.missing" in cli.out
    assert cli.runs == []
    assert cli.files() - before <= {"nowa.db.lock"}


def test_rechunk_does_not_need_a_speech_model(cli: CliLab, tmp_path: Path) -> None:
    prepare_done(cli)
    models = tmp_path / "paczka"
    write_pack(models, ["embedding"])
    assert cli.rechunk("--models", models, defaults=("index_info", "check_asr")) == 0


# --- the device ---------------------------------------------------------------------------------


def test_rechunk_runs_on_the_gpu_that_was_found(cli: CliLab) -> None:
    prepare_done(cli)
    assert cli.rechunk() == 0
    assert cli.runs[0].job.device == "cuda"


@pytest.mark.parametrize("option", [(), ("--device", "cuda")], ids=["auto", "cuda"])
def test_rechunk_without_a_gpu_warns_and_uses_the_cpu(cli: CliLab, option: tuple[str, ...]) -> None:
    prepare_done(cli)
    assert cli.rechunk(*option, detect=detect_nothing) == 0
    assert (cli.runs[0].job.device, cli.runs[0].job.require_gpu) == ("cpu", False)
    assert NO_GPU in cli.out
    assert "warning" in cli.out.casefold()


# --- failures and Ctrl+C ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "error", "code"),
    [
        ("failed", errors.GpuFailure("the driver is gone"), 1),
        ("failed", errors.DbDiskFull("no space"), 1),
        ("cancelled", None, 130),
    ],
    ids=["gpu", "disk full", "cancelled"],
)
def test_rechunk_that_did_not_complete_leaves_nothing(
    cli: CliLab, outcome: str, error: errors.ArdError | None, code: int
) -> None:
    before = prepare(cli)
    names = cli.files()

    def on_run(runner: FakeRunner) -> Any:
        ended = runner.work(1, outcome, error)
        for suffix in ("-wal", "-shm", "-journal"):  # of a worker that was killed
            path = runner.job.db_path
            path.with_name(path.name + suffix).write_bytes(b"leftover")
        return ended

    cli.on_run = on_run
    assert cli.rechunk(*NEW) == code
    if error is not None:
        assert error.code in cli.out
    assert cli.files() - names <= {"nowa.db.lock"}
    assert sha256(cli.db) == before


def test_rechunk_stores_a_single_failure_in_the_output(cli: CliLab) -> None:
    prepare_done(cli)

    def fail_first(index: int, texts: Any) -> None:
        if index == 0:
            raise ValueError("synthetic")

    cli.embedder = FakeEmbedder(on_call=fail_first)
    assert cli.rechunk(*NEW) == 1
    assert cli.statuses(cli.out_db) == {A: "error", B: "done"}
    assert load_failure(cli.rows(cli.out_db)[A].error_msg).code == "ingest.embedding"
    assert A in cli.out
    assert "ingest.embedding" in cli.out
    assert cli.statuses() == {A: "done", B: "done"}


def test_first_ctrl_c_interrupts_rechunk_now(cli: CliLab) -> None:
    prepare_done(cli)
    names = cli.files()

    def react(runner: FakeRunner, message: Any) -> None:
        if isinstance(message, msg.RecordingStarted) and message.rel_path == B:
            cli.press()

    cli.react = react
    assert cli.rechunk(*NEW) == 130
    assert cli.runs[0].interrupts == ["now"]
    assert cli.files() - names <= {"nowa.db.lock"}
    assert cli.signals == []


def test_ctrl_c_while_the_database_is_copied_stops_rechunk(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ard.cli import commands

    prepare_done(cli)
    names = cli.files()
    original = backups.copy_db

    def copy_db(*args: Any, **options: Any) -> None:
        original(*args, **options)
        cli.press()

    monkeypatch.setattr(backups, "copy_db", copy_db)
    monkeypatch.setattr(commands, "copy_db", copy_db, raising=False)
    assert cli.rechunk(*NEW) == 130
    assert cli.files() - names <= {"nowa.db.lock"}


def test_rechunk_leaves_no_copy_after_an_unexpected_exception(cli: CliLab) -> None:
    prepare_done(cli)
    names = cli.files()

    def crash(runner: FakeRunner) -> None:
        raise RuntimeError("synthetic bug")

    cli.on_run = crash
    try:
        assert cli.rechunk(*NEW) == 1
    except RuntimeError as exc:
        assert str(exc) == "synthetic bug"
    assert cli.stages == ["embedding"]
    assert cli.files() - names <= {"nowa.db.lock"}
    assert can_lock(cli.out_db)


def test_rechunk_deletes_the_leftovers_of_a_killed_run(cli: CliLab) -> None:
    prepare_done(cli)
    out = cli.base / "nowa[1].db"
    leftovers = {f"{out.name}.4242.tmp{suffix}" for suffix in ("", "-wal", "-shm", "-journal")}
    unrelated = {
        "nowa1.db.4242.tmp",
        "inna.db.4242.tmp",
        "nowa[1].db.notatki.tmp",
        "nowa[1].db.bak-20260101-120000",
    }
    for name in leftovers | unrelated:
        (cli.base / name).write_bytes(b"old")
    assert cli.rechunk(*NEW, out=out) == 0
    assert cli.files() & leftovers == set()
    assert unrelated <= cli.files()


def test_rechunk_without_any_transcription_is_refused(cli: CliLab) -> None:
    with cli.prepared() as lab:
        lab.add_audio(A)
    assert cli.rechunk(*NEW) == 2
    assert cli.runs == []
    assert not cli.out_db.exists()
    assert not [name for name in cli.files() if ".tmp" in name]


def test_rechunk_that_cannot_finish_its_output_is_a_failure(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare_done(cli)

    def refuse(path: Path) -> None:
        raise OSError("synthetic: disk error")

    monkeypatch.setattr(commands, "_finish_copy", refuse)
    assert cli.rechunk(*NEW) == 1
    assert not cli.out_db.exists()
    assert not [name for name in cli.files() if ".tmp" in name]


def test_ctrl_c_during_the_quality_report_stops_rechunk(cli: CliLab) -> None:
    prepare_done(cli)

    def count(text: str) -> int:
        if not pressed:
            pressed.append(text)
            cli.press()
        return 3

    pressed: list[str] = []
    assert cli.rechunk(*NEW, count_tokens=lambda registry: count) == 130
    assert pressed
    assert not cli.out_db.exists()
    assert not [name for name in cli.files() if ".tmp" in name]
