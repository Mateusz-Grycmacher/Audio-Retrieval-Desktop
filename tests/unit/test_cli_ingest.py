"""`ard ingest` (LLD §6.6, §6.4; HLD R7a, R11, R12; ADR-0026, ADR-0027, ADR-0029, ADR-0033,
ADR-0035).

The stages run in the pytest process (`clilab.FakeRunner`); real processes are in
`tests/integration/test_cli.py`. The output is checked for key words only. Synthetic data only.
"""

from __future__ import annotations

import dataclasses
import io
import os
import re
import signal
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ard.cli import commands
from ard.core import errors
from ard.core.config import AsrConfig, ChunkingConfig, IngestConfig
from ard.core.db import repo
from ard.core.db.lock import lock_db, lock_path
from ard.core.db.types import FileInfo
from ard.ingest import messages as msg
from ard.ingest import scan
from clilab import (
    NO_GPU,
    VRAM_MB,
    CliLab,
    FakeRunner,
    can_lock,
    cli_lab,
    detect_nothing,
    make_done,
    make_error,
    make_transcribed,
    rewrite,
    write_pack,
)
from dbdata import rel
from fakes import FakeEmbedder
from media import random_bytes
from stages import INDEX

A, B, C = "Sesja 1/a.wav", "Sesja 1/b.wav", "Sesja 2/c.wav"
OTHER_CHUNKING = ChunkingConfig(target_s=30.0, max_s=50.0)


@pytest.fixture
def cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> Iterator[CliLab]:
    with cli_lab(tmp_path, monkeypatch, capfd) as lab:
        yield lab


def started(message: Any, rel_path: str) -> bool:
    return isinstance(message, msg.RecordingStarted) and message.rel_path == rel_path


def nothing_created(cli: CliLab) -> bool:
    return not cli.db.exists() and not lock_path(cli.db).exists()


# --- the normal course --------------------------------------------------------------------------


def test_ingest_transcribes_and_indexes_every_recording(cli: CliLab) -> None:
    cli.wav(B, 2.0)
    cli.wav(C)
    cli.wav(A)
    assert cli.ingest() == 0
    assert cli.stages == ["transcription", "embedding"]
    assert cli.statuses() == {A: "done", B: "done", C: "done"}
    rows = cli.rows()
    job = cli.runs[0].job
    assert job.recording_ids == tuple(rows[path].id for path in (A, B, C))
    assert job.fingerprints == tuple(rows[path].fingerprint for path in (A, B, C))
    assert [runner.loader for runner in cli.runs] == [cli.loader, cli.loader]
    for text in (A, B, C, "[1/3]", "[3/3]"):
        assert text in cli.out


def test_ingest_takes_defaults_from_the_configuration(cli: CliLab, tmp_path: Path) -> None:
    cli.wav(A)
    (cli.root / "Sesja 1" / "inny.mp3").write_bytes(b"not an indexed extension")
    models = tmp_path / "paczka"
    write_pack(models)
    asr = AsrConfig(model="large-v3-turbo", batch_size=1, beam_size=3)
    config = cli.configure(
        root_folder=cli.root,
        db_path=cli.db,
        models_dir=models,
        device="cpu",
        asr=asr,
        chunking=OTHER_CHUNKING,
        ingest=IngestConfig(extensions=(".wav",)),
    )
    before = config.read_bytes()
    assert cli.run("ingest") == 0
    job = cli.runs[0].job
    assert (job.root, job.db_path, job.models_dir) == (cli.root, cli.db, models)
    assert (job.device, job.asr, job.chunking) == ("cpu", asr, OTHER_CHUNKING)
    assert job.app_version
    assert cli.statuses() == {A: "done"}
    assert config.read_bytes() == before
    assert [path.name for path in config.parent.iterdir()] == ["config.toml"]


def test_ingest_options_override_the_configuration_without_saving(
    cli: CliLab, tmp_path: Path
) -> None:
    cli.wav(A)
    elsewhere = tmp_path / "inne"
    config = cli.configure(
        root_folder=elsewhere / "zrodlo",
        db_path=elsewhere / "inna.db",
        models_dir=elsewhere / "models",
        device="cpu",
    )
    before = config.read_bytes()
    assert cli.ingest("--device", "cuda") == 0
    job = cli.runs[0].job
    assert (job.root, job.db_path, job.models_dir) == (cli.root, cli.db, cli.models)
    assert job.device == "cuda"
    assert not elsewhere.exists()
    assert config.read_bytes() == before


def test_ingest_without_a_configuration_file_does_not_create_one(cli: CliLab) -> None:
    cli.wav(A)
    path = cli.configure()
    path.unlink()
    assert cli.ingest() == 0
    assert not path.exists()


def test_ingest_prints_configuration_issues_and_goes_on(cli: CliLab) -> None:
    cli.wav(A)
    path = cli.configure()
    path.write_text("version = 1\n[asr]\nbatch_size = 999\n", encoding="utf-8")
    assert cli.ingest() == 0
    assert "asr.batch_size" in cli.out
    assert cli.runs[0].job.asr == AsrConfig()


def test_ingest_again_starts_no_runner(cli: CliLab) -> None:
    cli.wav(A)
    assert cli.ingest() == 0
    cli.runs.clear()
    calls = cli.tokens.calls
    assert cli.ingest() == 0
    assert cli.runs == []
    assert cli.tokens.calls == calls  # no quality report without new recordings


def test_ingest_of_transcribed_recordings_runs_only_the_embedding(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_transcribed(lab, lab.add_audio(A))
    assert cli.ingest() == 0
    assert cli.stages == ["embedding"]
    assert cli.statuses() == {A: "done"}


def test_ingest_session_option_selects_sessions(cli: CliLab) -> None:
    for path in (A, C, "Sesja 3/d.wav"):
        cli.wav(path)
    assert cli.ingest("--session", "Sesja 1", "--session", "Sesja 3") == 0
    assert cli.statuses() == {A: "done", C: "pending", "Sesja 3/d.wav": "done"}


def test_ingest_prints_a_quality_report_after_the_stages(cli: CliLab) -> None:
    cli.wav(A)

    def reset(runner: FakeRunner) -> None:
        cli.tokens.calls = 0

    cli.on_run = reset
    assert cli.ingest() == 0
    assert cli.tokens.calls > 0
    assert "chunks" in cli.out


# --- refusals -----------------------------------------------------------------------------------


def test_ingest_without_any_source_folder_is_refused(cli: CliLab) -> None:
    cli.configure(db_path=cli.db, models_dir=cli.models)
    assert cli.run("ingest") == 2
    assert nothing_created(cli)
    assert cli.runs == []
    assert cli.out.strip()


@pytest.mark.parametrize("kind", ["missing", "no_sessions", "recordings_in_root"])
def test_ingest_of_a_wrong_folder_is_refused_before_anything_is_created(
    cli: CliLab, kind: str
) -> None:
    if kind == "no_sessions":
        cli.root.mkdir()
    elif kind == "recordings_in_root":
        cli.wav(A)
        cli.wav("luzem.wav")
    assert cli.ingest() == 2
    assert cli.runs == []
    assert nothing_created(cli)
    assert cli.out.strip()


@pytest.mark.parametrize("configured", ["auto", "cuda"])
@pytest.mark.parametrize("option", [None, "auto", "cuda"])
def test_ingest_without_a_usable_gpu_is_refused(
    cli: CliLab, configured: str, option: str | None
) -> None:
    cli.wav(A)
    cli.configure(device=configured)
    options = () if option is None else ("--device", option)
    assert cli.ingest(*options, detect=detect_nothing) == 2
    assert NO_GPU in cli.out
    assert "--device cpu" in cli.out
    assert cli.runs == []
    assert nothing_created(cli)


@pytest.mark.parametrize("how", ["option", "configuration"])
def test_ingest_on_the_cpu_when_it_was_requested(cli: CliLab, how: str) -> None:
    cli.wav(A)
    cli.configure(device="cuda" if how == "option" else "cpu")
    options = ("--device", "cpu") if how == "option" else ()
    assert cli.ingest(*options, detect=detect_nothing) == 0
    assert [(r.job.device, r.job.require_gpu) for r in cli.runs] == [("cpu", False)] * 2


def test_ingest_requires_the_gpu_only_for_the_transcription(cli: CliLab) -> None:
    """The embedding model is the same on the CPU, so a lost GPU does not stop stage B."""
    cli.wav(A)
    assert cli.ingest() == 0
    assert [(r.stage, r.job.device, r.job.require_gpu) for r in cli.runs] == [
        ("transcription", "cuda", True),
        ("embedding", "cuda", False),
    ]


@pytest.mark.parametrize(
    ("roles", "options", "asr_model", "code"),
    [
        (None, (), "large-v3", "model.pack_invalid"),
        (("asr", "asr_light"), (), "large-v3", "model.missing"),
        (("asr_light", "embedding"), (), "large-v3", "model.missing"),
        (("asr", "embedding"), (), "large-v3-turbo", "model.missing"),
        (("asr", "embedding"), ("--device", "cpu"), "large-v3", "model.missing"),
    ],
    ids=["no pack", "no embedding", "no asr", "no light asr", "no light asr for the cpu"],
)
def test_ingest_without_a_needed_model_is_refused(
    cli: CliLab,
    tmp_path: Path,
    roles: tuple[str, ...] | None,
    options: tuple[str, ...],
    asr_model: Any,
    code: str,
) -> None:
    cli.wav(A)
    cli.configure(asr=AsrConfig(model=asr_model))
    models = tmp_path / "paczka"
    models.mkdir()
    if roles is not None:
        write_pack(models, roles)
    real = ("index_info", "check_asr", "count_tokens")
    assert cli.ingest("--models", models, *options, defaults=real) == 2
    assert code in cli.out
    assert cli.runs == []
    assert nothing_created(cli)


@pytest.mark.parametrize(
    ("roles", "options"),
    [(("asr", "embedding"), ()), (("asr_light", "embedding"), ("--device", "cpu"))],
    ids=["gpu", "cpu"],
)
def test_ingest_needs_only_the_models_of_its_device(
    cli: CliLab, tmp_path: Path, roles: tuple[str, ...], options: tuple[str, ...]
) -> None:
    cli.wav(A)
    models = tmp_path / "paczka"
    write_pack(models, roles)
    real = ("index_info", "check_asr")
    assert cli.ingest("--models", models, *options, defaults=real) == 0
    assert cli.statuses() == {A: "done"}


def test_ingest_into_a_locked_database_is_refused(cli: CliLab) -> None:
    cli.wav(A)
    held = lock_db(cli.db, create=True)
    try:
        assert cli.ingest() == 2
    finally:
        held.close()
    assert "db.locked" in cli.out
    assert cli.runs == []
    assert not cli.db.exists()


def test_ingest_with_another_embedding_model_is_refused_before_the_transcription(
    cli: CliLab,
) -> None:
    with cli.prepared() as lab:
        other = dataclasses.replace(INDEX, embedding_model="other-embedder")
        make_done(lab, lab.add_audio(A), index=other)
    cli.wav(B)
    assert cli.ingest() == 2
    assert "db.embedding_mismatch" in cli.out
    assert cli.runs == []
    assert cli.statuses() == {A: "done"}


def test_ingest_into_a_newer_database_is_refused(cli: CliLab) -> None:
    with cli.prepared() as lab:
        lab.add_audio(A)
        lab.conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    before = cli.db.read_bytes()
    assert cli.ingest() == 2
    assert "db.schema_too_new" in cli.out
    assert cli.runs == []
    assert cli.db.read_bytes() == before


def test_ingest_into_a_file_that_is_no_database_is_refused(cli: CliLab) -> None:
    cli.wav(A)
    cli.db.write_text("notatki " * 500, encoding="utf-8")
    before = cli.db.read_bytes()
    assert cli.ingest() == 2
    assert "db.not_ard" in cli.out
    assert cli.db.read_bytes() == before
    assert can_lock(cli.db)


def test_ingest_of_an_unknown_session_is_refused(cli: CliLab) -> None:
    cli.wav(A)
    assert cli.ingest("--session", "Sesja 9") == 2
    assert "Sesja 9" in cli.out
    assert cli.runs == []
    assert cli.statuses() == {}


@pytest.mark.linux_only
def test_ingest_of_names_that_windows_refuses_is_refused(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav("Sesja 1/co?.wav")
    assert cli.ingest() == 2
    assert "Sesja 1/co?.wav" in cli.out
    assert cli.runs == []
    assert cli.statuses() == {}


# --- the lock and the connection ----------------------------------------------------------------


def test_ingest_holds_the_lock_and_no_connection_while_the_workers_run(cli: CliLab) -> None:
    cli.wav(A)
    assert cli.ingest() == 0
    assert [(r.db_locked, r.db_open) for r in cli.runs] == [(True, False), (True, False)]
    assert can_lock(cli.db)


def _crash(runner: FakeRunner) -> None:
    raise RuntimeError("synthetic bug")


def _run_into_a_bug(call: Callable[[], int]) -> None:
    """An unexpected exception may leave the command or end it with an error code."""
    try:
        code = call()
    except RuntimeError as exc:
        assert str(exc) == "synthetic bug"
    else:
        assert code == 1


def test_ingest_releases_the_lock_after_an_unexpected_exception(cli: CliLab) -> None:
    cli.wav(A)
    cli.on_run = _crash
    _run_into_a_bug(cli.ingest)
    assert cli.stages == ["transcription"]
    assert can_lock(cli.db)


# --- failures -----------------------------------------------------------------------------------


def test_ingest_prints_a_failure_at_once_and_again_at_the_end(cli: CliLab) -> None:
    with cli.prepared() as lab:
        lab.add_damaged(B)
    cli.wav(A)
    cli.wav(C)
    before_c: list[str] = []

    def react(runner: FakeRunner, message: Any) -> None:
        if runner.stage == "transcription" and started(message, C):
            before_c.append(cli.drain())
        elif runner.stage == "embedding":
            cli.drain()

    cli.react = react
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "done", B: "error", C: "done"}
    assert B in before_c[0]
    assert "ingest.audio_decode" in before_c[0]


def test_ingest_lists_the_failures_after_the_last_stage(cli: CliLab) -> None:
    with cli.prepared() as lab:
        lab.add_damaged(B)
    cli.wav(A)
    printed: list[int] = []

    def react(runner: FakeRunner, message: Any) -> None:
        cli.drain()
        printed.append(len(cli.out))

    cli.react = react
    assert cli.ingest() == 1
    tail = cli.out[printed[-1] :]
    for text in (B, "transcription", "ingest.audio_decode"):
        assert text in tail


def test_ingest_lists_a_temporary_failure_and_keeps_the_status(cli: CliLab) -> None:
    cli.wav(A)
    gone = cli.wav(B)

    def disconnect(runner: FakeRunner) -> None:
        gone.unlink(missing_ok=True)

    cli.on_run = disconnect
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "done", B: "pending"}
    assert "ingest.source_file" in cli.out


def test_ingest_lists_a_failure_of_the_embedding(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)

    def fail_first(index: int, texts: Any) -> None:
        if index == 0:
            raise ValueError("synthetic")

    cli.embedder = FakeEmbedder(on_call=fail_first)
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "error", B: "done"}
    assert "ingest.embedding" in cli.out


def _stage_a(
    count: int, outcome: str, error: errors.ArdError | None = None
) -> Callable[[FakeRunner], Any]:
    """Stage A ends like this after `count` recordings; stage B is normal."""

    def on_run(runner: FakeRunner) -> Any:
        return runner.work(count, outcome, error) if runner.stage == "transcription" else None

    return on_run


@pytest.mark.parametrize(
    "error",
    [
        errors.GpuFailure("the driver is gone"),
        errors.SourceFolderUnavailable("the source folder is missing or empty"),
        errors.WorkerCrashed("ended", exit_code=7),
    ],
    ids=lambda error: error.code,
)
def test_ingest_indexes_what_a_failed_transcription_finished(
    cli: CliLab, error: errors.ArdError
) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.on_run = _stage_a(1, "failed", error)
    assert cli.ingest() == 1
    assert cli.stages == ["transcription", "embedding"]
    assert cli.statuses() == {A: "done", B: "pending"}
    assert error.code in cli.out


def test_ingest_without_anything_transcribed_starts_no_embedding(cli: CliLab) -> None:
    cli.wav(A)
    cli.on_run = _stage_a(0, "failed", errors.GpuFailure("the driver is gone"))
    assert cli.ingest() == 1
    assert cli.stages == ["transcription"]


@pytest.mark.parametrize("stage", ["transcription", "embedding"])
def test_ingest_names_the_cpu_option_after_a_gpu_failure(cli: CliLab, stage: str) -> None:
    cli.wav(A)

    def on_run(runner: FakeRunner) -> Any:
        if runner.stage == stage:
            return runner.work(0, "failed", errors.GpuFailure("the driver is gone"))
        return None

    cli.on_run = on_run
    assert cli.ingest() == 1
    assert "ingest.gpu_failure" in cli.out
    assert "--device cpu" in cli.out


@pytest.mark.parametrize("kind", [errors.DbDiskFull, errors.CorruptDatabase])
def test_ingest_starts_no_embedding_after_a_database_error(
    cli: CliLab, kind: type[errors.ArdError]
) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.on_run = _stage_a(1, "failed", kind("synthetic"))
    assert cli.ingest() == 1
    assert cli.stages == ["transcription"]
    assert kind.code in cli.out
    assert cli.statuses() == {A: "transcribed", B: "pending"}


# --- what is left out ---------------------------------------------------------------------------


def test_ingest_names_the_option_that_retries_failed_recordings(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_error(lab, lab.add_audio(A))
    cli.wav(B)
    assert cli.ingest() == 0
    assert cli.statuses() == {A: "error", B: "done"}
    assert A in cli.out
    assert "--retry-failed" in cli.out


def test_ingest_retry_failed_processes_them(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_error(lab, lab.add_audio(A))
    assert cli.ingest("--retry-failed") == 0
    assert cli.statuses() == {A: "done"}


def test_ingest_names_the_option_that_takes_changed_files(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A))
        old = lab.row(1).fingerprint
        rewrite(lab.path(A), 2.0)
    cli.wav(B)
    assert cli.ingest() == 0
    assert cli.rows()[A].fingerprint == old
    assert A in cli.out
    assert "--reprocess-changed" in cli.out


def test_ingest_reprocess_changed_starts_from_the_new_file(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A))
        old = lab.row(1).fingerprint
        rewrite(lab.path(A), 2.0)
    assert cli.ingest("--reprocess-changed") == 0
    assert cli.stages == ["transcription", "embedding"]
    row = cli.rows()[A]
    assert (row.status, row.duration_s) == ("done", pytest.approx(2.0, abs=0.01))
    assert row.fingerprint != old


def test_ingest_reports_a_missing_recording_and_leaves_it_out(cli: CliLab) -> None:
    with cli.prepared() as lab:
        repo.add_recording(lab.conn, rel(B), FileInfo(1000, 1.0, "fp2:gone"))
    cli.wav(A)
    assert cli.ingest() == 0
    assert B in cli.out
    assert cli.runs[0].job.recording_ids == (cli.rows()[A].id,)
    assert cli.statuses() == {A: "done", B: "pending"}


def _unreadable(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    original = scan.fingerprint

    def fingerprint(path: Path, size: int, **options: Any) -> str:
        if path.name == name:
            raise PermissionError(13, "Permission denied", str(path))
        return original(path, size, **options)

    monkeypatch.setattr(scan, "fingerprint", fingerprint)


def test_ingest_with_an_unreadable_file_works_but_reports_it(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli.wav(A)
    cli.wav(B)
    _unreadable(monkeypatch, "b.wav")
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "done"}
    assert "b.wav" in cli.out


def test_ingest_ignores_unreadable_files_of_other_sessions(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli.wav(A)
    cli.wav(C)
    _unreadable(monkeypatch, "c.wav")
    assert cli.ingest("--session", "Sesja 1") == 0
    assert cli.statuses() == {A: "done"}


def test_ingest_with_twin_files_works_but_reports_them(cli: CliLab) -> None:
    cli.wav(A)
    folder = cli.root / "Sesja 1"
    for form in ("NFC", "NFD"):
        name = unicodedata.normalize(form, "dwójka.wav")  # type: ignore[arg-type]
        cli.wav(f"Sesja 1/{name}")
    if len(list(folder.iterdir())) != 3:
        pytest.skip("file system normalizes Unicode names; NFC/NFD twins cannot exist")
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "done"}
    assert "jka.wav" in cli.out


# --- warnings -----------------------------------------------------------------------------------


def test_ingest_warns_about_recordings_with_other_chunking_parameters(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A), chunking=OTHER_CHUNKING)
    cli.wav(B)
    assert cli.ingest() == 0
    assert re.search(r"warning.*chunk", cli.out, re.IGNORECASE)


def test_ingest_does_not_warn_when_all_chunking_parameters_are_equal(cli: CliLab) -> None:
    with cli.prepared() as lab:
        make_done(lab, lab.add_audio(A), chunking=OTHER_CHUNKING)
    cli.configure(chunking=OTHER_CHUNKING)
    cli.wav(B)
    assert cli.ingest() == 0
    assert not re.search(r"warning", cli.out, re.IGNORECASE)


NEEDED_MB = VRAM_MB["asr"] + 500


@pytest.mark.parametrize(
    ("free_mb", "options", "warned"),
    [
        (NEEDED_MB - 1, (), True),
        (NEEDED_MB, (), False),
        (None, (), False),
        (100, ("--device", "cpu"), False),
    ],
    ids=["too little", "enough", "unknown", "cpu"],
)
def test_ingest_warns_about_low_vram_and_goes_on(
    cli: CliLab, free_mb: int | None, options: tuple[str, ...], warned: bool
) -> None:
    cli.wav(A)
    cli.free_vram(free_mb)
    assert cli.ingest(*options) == 0
    assert cli.statuses() == {A: "done"}
    assert bool(re.search(r"warning.*vram", cli.out, re.IGNORECASE)) == warned


# --- Ctrl+C -------------------------------------------------------------------------------------


def _press_at(cli: CliLab, *places: tuple[str, str, int]) -> Callable[[FakeRunner, Any], None]:
    """Ctrl+C `times` times when the recording starts in the stage: (stage, path, times)."""

    def react(runner: FakeRunner, message: Any) -> None:
        for stage, path, times in places:
            if runner.stage == stage and started(message, path):
                for _ in range(times):
                    cli.press()

    return react


def test_first_ctrl_c_in_stage_a_finishes_the_recording_and_indexes(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.react = _press_at(cli, ("transcription", A, 1))
    assert cli.ingest() == 130
    assert cli.runs[0].interrupts == ["after_current"]
    assert cli.stages == ["transcription", "embedding"]
    assert cli.runs[1].interrupts == []
    assert cli.statuses() == {A: "done", B: "pending"}


def test_first_ctrl_c_during_the_last_recording_is_a_normal_end(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.react = _press_at(cli, ("transcription", B, 1))
    assert cli.ingest() == 0
    assert cli.runs[0].interrupts == ["after_current"]
    assert cli.statuses() == {A: "done", B: "done"}


def test_second_ctrl_c_in_stage_a_interrupts_now_and_starts_no_stage(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.wav(C)
    cli.react = _press_at(cli, ("transcription", B, 2))
    assert cli.ingest() == 130
    assert cli.stages == ["transcription"]
    assert cli.runs[0].interrupts == ["after_current", "now"]
    assert cli.statuses() == {A: "transcribed", B: "pending", C: "pending"}
    assert can_lock(cli.db)


def test_first_ctrl_c_in_stage_b_changes_nothing(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.react = _press_at(cli, ("embedding", A, 1))
    assert cli.ingest() == 0
    assert [runner.interrupts for runner in cli.runs] == [[], []]
    assert cli.statuses() == {A: "done", B: "done"}


def test_second_ctrl_c_in_stage_b_interrupts_now(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.react = _press_at(cli, ("embedding", B, 2))
    assert cli.ingest() == 130
    assert cli.runs[1].interrupts == ["now"]
    assert cli.statuses() == {A: "done", B: "transcribed"}


def test_one_ctrl_c_in_each_stage_interrupts_the_second_one_now(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.react = _press_at(cli, ("transcription", A, 1), ("embedding", A, 1))
    assert cli.ingest() == 130
    assert [runner.interrupts for runner in cli.runs] == [["after_current"], ["now"]]
    assert cli.statuses() == {A: "transcribed", B: "pending"}


def test_ctrl_c_in_stage_b_that_comes_too_late_is_a_normal_end(cli: CliLab) -> None:
    """The exit code tells what happened, not how often the key was pressed."""
    cli.wav(A)

    def react(runner: FakeRunner, message: Any) -> None:
        if runner.stage == "embedding" and isinstance(message, msg.StageFinished):
            cli.press()
            cli.press()

    cli.react = react
    assert cli.ingest() == 0
    assert cli.statuses() == {A: "done"}


def test_cancelled_transcription_starts_no_embedding(cli: CliLab) -> None:
    cli.wav(A)
    cli.wav(B)
    cli.on_run = _stage_a(1, "cancelled")
    assert cli.ingest() == 130
    assert cli.stages == ["transcription"]


def test_ctrl_c_during_the_scan_stops_at_once(cli: CliLab, monkeypatch: pytest.MonkeyPatch) -> None:
    cli.wav(A)
    cli.wav(B)
    original = scan.fingerprint

    def fingerprint(path: Path, size: int, **options: Any) -> str:
        if path.name == "a.wav":
            cli.press()
        return original(path, size, **options)

    monkeypatch.setattr(scan, "fingerprint", fingerprint)
    assert cli.ingest() == 130
    assert cli.runs == []
    assert can_lock(cli.db)


def test_ctrl_c_writes_its_message_to_stderr(cli: CliLab) -> None:
    cli.wav(A)
    answers: list[str] = []

    def react(runner: FakeRunner, message: Any) -> None:
        if runner.stage == "transcription" and started(message, A):
            for _ in range(2):
                cli.drain()
                before = len(cli.err)
                cli.press()
                cli.drain()
                answers.append(cli.err[before:].strip())

    cli.react = react
    assert cli.ingest() == 130
    assert len(answers) == 2
    assert all(answers)


@pytest.mark.parametrize("how", ["normal", "refused", "interrupted", "bug"])
def test_ingest_restores_the_previous_sigint_handler(cli: CliLab, how: str) -> None:
    cli.wav(A)
    if how == "bug":
        cli.on_run = _crash
        _run_into_a_bug(cli.ingest)
    elif how == "interrupted":
        cli.react = _press_at(cli, ("transcription", A, 2))
        assert cli.ingest() == 130
    elif how == "refused":
        assert cli.ingest("--session", "Sesja 9") == 2
    else:
        assert cli.ingest() == 0
    assert signal.getsignal(signal.SIGINT) == cli.previous_handler
    assert cli.signals == []


# --- output -------------------------------------------------------------------------------------


def test_ingest_escapes_what_the_output_encoding_lacks(cli: CliLab) -> None:
    cli.wav("Sesja 1/łódka.wav")
    printed = cli.replace_output("cp1252")
    assert cli.ingest() == 0
    assert cli.statuses() == {"Sesja 1/łódka.wav": "done"}
    assert "\\u0142" in printed()
    assert "dka.wav" in printed()


def test_ingest_escapes_terminal_control_characters_in_names(cli: CliLab) -> None:
    """U+009B starts a control sequence; it is allowed in a file name on every system."""
    cli.wav("Sesja 1/x\x9b31m.wav")
    printed = cli.replace_output("utf-8")
    assert cli.ingest() == 0
    assert "31m.wav" in printed()
    assert "\x9b" not in printed()


@pytest.mark.linux_only
@pytest.mark.parametrize("name", [b"z\x1b[2Jz.wav", b"z\nz.wav", b"z\xffz.wav"])
def test_ingest_reports_undecodable_and_control_names_escaped(cli: CliLab, name: bytes) -> None:
    good = cli.wav(A)
    bad = good.parent / os.fsdecode(name)
    bad.write_bytes(good.read_bytes())
    printed = cli.replace_output("utf-8")
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "done"}
    assert "z.wav" in printed()
    assert "\x1b" not in printed()
    assert "z\nz" not in printed()


def test_ingest_rewrites_no_line_when_the_output_is_redirected(cli: CliLab) -> None:
    cli.wav(A)
    printed = cli.replace_output("utf-8")
    assert cli.ingest() == 0
    assert A in printed()
    assert "\r" not in printed()


def test_ingest_shows_the_percentage_on_a_terminal(cli: CliLab) -> None:
    cli.wav(A)
    printed = cli.replace_output("utf-8", tty=True)
    assert cli.ingest() == 0
    assert "\r" in printed()
    assert re.search(r"\d\s?%", printed())


def test_second_ctrl_c_that_comes_after_stage_a_starts_no_embedding(cli: CliLab) -> None:
    cli.wav(A)

    def on_run(runner: FakeRunner) -> Any:
        ended = runner.work()
        cli.press()
        cli.press()
        return ended

    cli.on_run = on_run
    assert cli.ingest() == 130
    assert cli.stages == ["transcription"]
    assert cli.statuses() == {A: "transcribed"}


def test_database_error_between_the_stages_is_reported_by_the_next_stage(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transcription is stored: this is no refusal to start."""
    cli.wav(A)
    original = commands._open

    def on_run(runner: FakeRunner) -> Any:
        if runner.stage == "embedding":
            return msg.StageFinished("embedding", "failed", (), (), errors.DbBusy("synthetic"))
        ended = runner.work()

        def busy(*args: Any, **options: Any) -> Any:
            monkeypatch.setattr(commands, "_open", original)
            raise errors.DbBusy("synthetic")

        monkeypatch.setattr(commands, "_open", busy)
        return ended

    cli.on_run = on_run
    assert cli.ingest() == 1
    assert cli.stages == ["transcription", "embedding"]
    assert "db.busy" in cli.out


def test_second_ctrl_c_with_nothing_left_for_stage_b_is_a_normal_end(cli: CliLab) -> None:
    random_bytes(cli.wav(A))

    def on_run(runner: FakeRunner) -> Any:
        ended = runner.work()
        cli.press()
        cli.press()
        return ended

    cli.on_run = on_run
    assert cli.ingest() == 1
    assert cli.statuses() == {A: "error"}


class _Closed(io.StringIO):
    """The reader of a pipe is gone, or the disk of a redirected log is full."""

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")


def test_output_that_cannot_be_written_does_not_stop_the_run(
    cli: CliLab, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli.wav(A)
    cli.wav(B)

    def on_run(runner: FakeRunner) -> None:
        if runner.stage == "transcription":
            monkeypatch.setattr("sys.stdout", _Closed())
            monkeypatch.setattr("sys.stderr", _Closed())

    cli.on_run = on_run
    assert cli.ingest() == 0
    assert cli.statuses() == {A: "done", B: "done"}


def test_os_error_after_the_start_of_a_stage_is_a_failure(cli: CliLab) -> None:
    cli.wav(A)

    def on_run(runner: FakeRunner) -> Any:
        raise OSError("synthetic")

    cli.on_run = on_run
    assert cli.ingest() == 1
