"""The supervisor of the ingestion worker (LLD §6.1, §9.4, §10.4; HLD §2.1, §2.2; ADR-0033).

Real spawned processes with fake models (`tests/workers.py`) and a real database. Timing
assertions are upper bounds only. Recordings are told apart by their length: a 1 s, b 2 s, ….
Synthetic data only.
"""

from __future__ import annotations

import logging
import multiprocessing
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import workers
from ard.core import appdirs, errors
from ard.core.db.lock import lock_db
from ard.ingest import messages, supervisor
from dbdata import chunk_count, segment_count
from stages import Lab, check_protocol
from workers import EXIT_CODE, Act, FakeLoader, attempts

A, B, C, D = "Sesja 1/a.wav", "Sesja 1/b.wav", "Sesja 2/c.wav", "Sesja 2/d.wav"
PATIENT_S = 30.0  # a limit that a cooperative exit never reaches
SHORT_S = 0.3
SLACK_S = 12.0  # below `PATIENT_S` and `workers.GIVE_UP_S`

ALWAYS_CRASHES = Act("exit")
CRASHES_ONCE = Act("exit", times=1)


@pytest.fixture(autouse=True)
def no_process_left() -> Iterator[None]:
    """`run` returns (or raises) only after its process has exited."""
    yield
    left = multiprocessing.active_children()
    for process in left:
        process.kill()
        process.join(PATIENT_S)
    assert left == []


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    path = tmp_path / "shared"
    path.mkdir()
    return path


class Supervised:
    """One `StageRunner` with the messages it delivered."""

    def __init__(
        self,
        stage: str,
        job: Any,
        loader: FakeLoader,
        *,
        react: Callable[[Any, Any], None] | None = None,  # (runner, message)
        cancel_timeout_s: float = PATIENT_S,
        terminate_timeout_s: float = PATIENT_S,
        **options: Any,
    ) -> None:
        self.stage = stage
        self.react = react
        self.messages: list[Any] = []
        self.threads: set[int] = set()
        self.runner: Any = supervisor.StageRunner(
            stage,  # type: ignore[arg-type]
            job,
            on_message=self._receive,
            loader=loader,
            cancel_timeout_s=cancel_timeout_s,
            terminate_timeout_s=terminate_timeout_s,
            **options,
        )

    def _receive(self, message: Any) -> None:
        self.messages.append(message)
        self.threads.add(threading.get_ident())
        if self.react is not None:
            self.react(self.runner, message)

    def run(self) -> Any:
        result = self.runner.run()
        check_protocol(self.messages, result, self.stage, supervised=True)
        assert self.of_type("StageStarted") == self.messages[:1]
        assert self.of_type("StageFinished") == self.messages[-1:]
        assert self.threads == {threading.get_ident()}
        return result

    def of_type(self, name: str) -> list[Any]:
        return [m for m in self.messages if type(m).__name__ == name]


def _interrupt(how: str, on: str, rid: int) -> Callable[[Any, Any], None]:
    """Interrupts when the first message of type `on` about recording `rid` arrives."""

    def react(runner: Any, message: Any) -> None:
        if type(message).__name__ == on and message.recording_id == rid:
            runner.interrupt(how)

    return react


# --- the normal course ---------------------------------------------------------------------------


def test_runner_runs_stage_a_then_stage_b(lab: Lab, folder: Path) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    job, loader = lab.job(a, b), FakeLoader(folder)

    first = Supervised("transcription", job, loader)
    result = first.run()
    assert (result.outcome, result.done, result.failed) == ("completed", (a, b), ())
    assert first.messages[0] == messages.StageStarted("transcription", 2)
    assert [lab.status(a), lab.status(b)] == ["transcribed", "transcribed"]

    second = Supervised("embedding", job, loader)
    result = second.run()
    assert (result.outcome, result.done, result.failed) == ("completed", (a, b), ())
    assert second.messages[0] == messages.StageStarted("embedding", 2)
    assert [lab.status(a), lab.status(b)] == ["done", "done"]


def test_worker_log_records_reach_the_parents_log_only(
    lab: Lab, folder: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = Supervised("transcription", lab.job(lab.add_audio(A)), FakeLoader(folder))
    run.run()
    found = [(r.levelno, r.getMessage()) for r in caplog.records if r.name == workers.LOGGER]
    assert found == [(logging.WARNING, workers.LOG_TEXT)]
    assert run.of_type("Log") == []


# --- interruption --------------------------------------------------------------------------------


def test_interrupt_now_during_asr_cancels_and_keeps_finished_recordings(
    lab: Lab, folder: Path
) -> None:
    a, b, c = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0), lab.add_audio(C, 3.0)
    interrupted_at: list[float] = []

    def react(runner: Any, message: Any) -> None:
        if isinstance(message, messages.Progress) and message.recording_id == b:
            interrupted_at.append(time.monotonic())
            runner.interrupt("now")

    loader = FakeLoader(folder, {2: Act("endless")})
    result = Supervised("transcription", lab.job(a, b, c), loader, react=react).run()
    # Far below the limit for terminate(), so the worker ended on its own.
    assert time.monotonic() - interrupted_at[0] < SLACK_S
    assert (result.outcome, result.done, result.failed) == ("cancelled", (a,), ())
    assert [lab.status(r) for r in (a, b, c)] == ["transcribed", "pending", "pending"]
    assert [segment_count(lab.conn, r) for r in (a, b, c)] == [2, 0, 0]


def test_interrupt_now_before_run_starts_no_process(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    run = Supervised("transcription", lab.job(a), workers.CrashingLoader(folder))
    run.runner.interrupt("now")
    result = run.run()
    assert (result.outcome, result.done, result.failed) == ("cancelled", (), ())
    assert len(run.messages) == 2
    assert attempts(folder) == []
    assert lab.status(a) == "pending"


def test_interrupt_now_terminates_a_worker_that_ignores_cancel(lab: Lab, folder: Path) -> None:
    """The model is still loading: no checkpoint and no message yet (HLD §2.2)."""
    a = lab.add_audio(A)
    run = Supervised(
        "transcription", lab.job(a), workers.HangingLoader(folder), cancel_timeout_s=SHORT_S
    )
    interrupted_at: list[float] = []

    def interrupt() -> None:
        workers.wait_until(workers.hang_marker(folder).exists)
        interrupted_at.append(time.monotonic())
        run.runner.interrupt("now")

    other = threading.Thread(target=interrupt)
    other.start()
    result = run.run()
    elapsed = time.monotonic() - interrupted_at[0]
    other.join()
    assert workers.hang_marker(folder).exists()
    assert elapsed < SLACK_S
    assert (result.outcome, result.done, result.failed) == ("cancelled", (), ())
    assert lab.status(a) == "pending"


@pytest.mark.linux_only
def test_interrupt_now_kills_a_worker_that_ignores_sigterm(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    interrupted_at: list[float] = []

    def react(runner: Any, message: Any) -> None:
        if isinstance(message, messages.StageStarted):
            interrupted_at.append(time.monotonic())
            runner.interrupt("now")

    result = Supervised(
        "transcription",
        lab.job(a),
        FakeLoader(folder),
        react=react,
        entry=workers.stubborn,
        cancel_timeout_s=SHORT_S,
        terminate_timeout_s=SHORT_S,
    ).run()
    assert time.monotonic() - interrupted_at[0] < SLACK_S
    # The runner's own SIGKILL is an interruption, not an out-of-memory kill.
    assert (result.outcome, result.done, result.failed) == ("cancelled", (), ())
    assert lab.status(a) == "pending"


def test_interrupt_after_current_finishes_the_current_recording(lab: Lab, folder: Path) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription",
        lab.job(a, b),
        FakeLoader(folder, {1: Act("wait_stop")}),
        react=_interrupt("after_current", "RecordingStarted", a),
        entry=workers.expose_stop,
    ).run()
    assert (result.outcome, result.done, result.failed) == ("stopped", (a,), ())
    assert [lab.status(a), lab.status(b)] == ["transcribed", "pending"]


# --- crashes -------------------------------------------------------------------------------------


def _assert_crashed(failed: Any, rid: int, exit_code: int = EXIT_CODE) -> None:
    assert (failed.recording_id, failed.stored) == (rid, True)
    assert type(failed.error) is errors.WorkerCrashed
    assert failed.error.params == {"exit_code": exit_code}


def test_crash_once_restarts_the_worker_and_finishes_everything(lab: Lab, folder: Path) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised("transcription", lab.job(a, b), FakeLoader(folder, {2: CRASHES_ONCE})).run()
    assert (result.outcome, result.done, result.failed) == ("completed", (a, b), ())
    assert attempts(folder) == ["1", "2", "2"]
    assert [lab.status(a), lab.status(b)] == ["transcribed", "transcribed"]


def test_crash_twice_on_one_recording_marks_it_and_goes_on(lab: Lab, folder: Path) -> None:
    a, b, c = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0), lab.add_audio(C, 3.0)
    result = Supervised(
        "transcription", lab.job(a, b, c), FakeLoader(folder, {2: ALWAYS_CRASHES})
    ).run()
    assert (result.outcome, result.done) == ("completed", (a, c))
    (failed,) = result.failed
    _assert_crashed(failed, b)
    assert attempts(folder) == ["1", "2", "2", "3"]
    assert [lab.status(r) for r in (a, b, c)] == ["transcribed", "error", "transcribed"]
    stored = lab.stored_failure(b)
    assert (stored.stage, stored.code) == ("transcription", "ingest.worker_crashed")
    assert stored.params == {"exit_code": EXIT_CODE}


def test_crash_twice_in_stage_b_marks_the_recording(lab: Lab, folder: Path) -> None:
    a = lab.add_transcribed(A, ["Pierwsze zdanie."])
    result = Supervised(
        "embedding", lab.job(a), FakeLoader(folder, {"embed": ALWAYS_CRASHES})
    ).run()
    (failed,) = result.failed
    _assert_crashed(failed, a)
    assert failed.stage == "embedding"
    assert lab.status(a) == "error"
    assert lab.stored_failure(a).stage == "embedding"
    assert chunk_count(lab.conn, a) == 0
    assert segment_count(lab.conn, a) == 1


def test_crash_before_recording_started_is_attributed_to_that_recording(
    lab: Lab, folder: Path
) -> None:
    a, b, c = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0), lab.add_audio(C, 3.0)
    result = Supervised(
        "transcription",
        lab.job(a, b, c),
        FakeLoader(folder, {"open:b.wav": ALWAYS_CRASHES}),
        entry=workers.crash_while_opening,
    ).run()
    assert (result.outcome, result.done) == ("completed", (a, c))
    (failed,) = result.failed
    _assert_crashed(failed, b)
    assert [lab.status(r) for r in (a, b, c)] == ["transcribed", "error", "transcribed"]


def test_crash_after_a_temporary_failure_is_not_attributed_to_the_failed_recording(
    lab: Lab, folder: Path
) -> None:
    """a still waits in the database, but it was already reported (ADR-0033)."""
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    job = lab.job(a, b)
    lab.path(A).unlink()
    result = Supervised("transcription", job, FakeLoader(folder, {2: CRASHES_ONCE})).run()
    assert (result.outcome, result.done) == ("completed", (b,))
    (failed,) = result.failed
    assert (failed.recording_id, type(failed.error), failed.stored) == (
        a,
        errors.SourceFileUnavailable,
        False,
    )
    assert [lab.status(a), lab.status(b)] == ["pending", "transcribed"]


@pytest.mark.linux_only
def test_killed_twice_is_out_of_memory_and_keeps_the_status(lab: Lab, folder: Path) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription", lab.job(a, b), FakeLoader(folder, {1: Act("sigkill")})
    ).run()
    assert (result.outcome, result.done) == ("completed", (b,))
    (failed,) = result.failed
    assert (failed.recording_id, type(failed.error), failed.stored) == (
        a,
        errors.OutOfMemory,
        False,
    )
    assert attempts(folder) == ["1", "1", "2"]
    assert [lab.status(a), lab.status(b)] == ["pending", "transcribed"]


def test_crash_while_loading_the_model_fails_the_stage_without_retry(
    lab: Lab, folder: Path
) -> None:
    a = lab.add_audio(A)
    result = Supervised("transcription", lab.job(a), workers.CrashingLoader(folder)).run()
    assert (result.outcome, result.done, result.failed) == ("failed", (), ())
    assert type(result.error) is errors.WorkerCrashed
    assert result.error.params == {"exit_code": EXIT_CODE}
    assert attempts(folder) == ["load"]
    assert lab.status(a) == "pending"


def test_native_error_output_of_a_crashed_worker_is_kept(lab: Lab, folder: Path) -> None:
    Supervised("transcription", lab.job(lab.add_audio(A)), workers.CrashingLoader(folder)).run()
    (log,) = appdirs.logs_dir().glob("worker-*.log")
    assert workers.NATIVE_TEXT.strip() in log.read_bytes()


def test_crashes_of_three_recordings_in_a_row_fail_the_stage(lab: Lab, folder: Path) -> None:
    paths = enumerate((A, B, C, D), start=1)
    rids = [lab.add_audio(path, float(seconds)) for seconds, path in paths]
    loader = FakeLoader(folder, dict.fromkeys((1, 2, 3), ALWAYS_CRASHES))
    result = Supervised("transcription", lab.job(*rids), loader).run()
    assert (result.outcome, result.done) == ("failed", ())
    assert type(result.error) is errors.WorkerCrashed
    assert [f.recording_id for f in result.failed] == rids[:3]
    assert "4" not in attempts(folder)
    # The fault is probably not in the recordings, so they stay in the queue (ADR-0033).
    assert [f.stored for f in result.failed] == [False] * 3
    assert [lab.status(rid) for rid in rids] == ["pending"] * 4


def test_a_finished_recording_resets_the_count_of_crashed_ones(lab: Lab, folder: Path) -> None:
    paths = enumerate((A, B, C, D), start=1)
    rids = [lab.add_audio(path, float(seconds)) for seconds, path in paths]
    loader = FakeLoader(folder, dict.fromkeys((1, 3, 4), ALWAYS_CRASHES))
    result = Supervised("transcription", lab.job(*rids), loader).run()
    assert (result.outcome, result.done) == ("completed", (rids[1],))
    assert [f.recording_id for f in result.failed] == [rids[0], rids[2], rids[3]]


@pytest.mark.parametrize("crashed", [0, 1], ids=["others-waiting", "last-recording"])
def test_crash_after_the_commit_reports_the_recording_as_done(
    lab: Lab, folder: Path, crashed: int
) -> None:
    rids = [lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)]
    run = Supervised(
        "transcription",
        lab.job(*rids),
        FakeLoader(folder, {f"done:{rids[crashed]}": CRASHES_ONCE}),
        entry=workers.crash_before_done,
    )
    result = run.run()
    assert (result.outcome, result.done, result.failed) == ("completed", tuple(rids), ())
    assert run.of_type("RecordingDone") == [
        messages.RecordingDone(rid, "transcribed") for rid in rids
    ]
    assert [key for key in attempts(folder) if key in ("1", "2")] == ["1", "2"]


def test_requested_stop_is_honoured_when_the_current_recording_crashed(
    lab: Lab, folder: Path
) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription",
        lab.job(a, b),
        FakeLoader(folder, {1: ALWAYS_CRASHES}),
        react=_interrupt("after_current", "RecordingStarted", a),
    ).run()
    assert (result.outcome, result.done) == ("stopped", ())
    (failed,) = result.failed
    _assert_crashed(failed, a)
    assert "2" not in attempts(folder)
    assert lab.status(b) == "pending"


@pytest.mark.linux_only
def test_process_dying_inside_a_message_does_not_block_the_runner(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    result = Supervised(
        "transcription",
        lab.job(a),
        FakeLoader(folder, {"frame": CRASHES_ONCE}),
        entry=workers.crash_inside_message,
    ).run()
    assert (result.outcome, result.done, result.failed) == ("completed", (a,), ())


# --- the ends of the process ---------------------------------------------------------------------


@pytest.mark.parametrize("base", [Exception, BrokenPipeError, errors.DbBusy])
def test_exception_of_on_message_propagates_and_ends_the_process(
    lab: Lab, folder: Path, base: type[Exception]
) -> None:
    class ReceiverError(base):  # type: ignore[misc,valid-type]
        pass

    def react(runner: Any, message: Any) -> None:
        if isinstance(message, messages.Progress):
            raise ReceiverError

    a = lab.add_audio(A)
    run = Supervised(
        "transcription", lab.job(a), FakeLoader(folder, {1: Act("endless")}), react=react
    )
    with pytest.raises(ReceiverError):
        run.runner.run()
    assert multiprocessing.active_children() == []
    assert lab.status(a) == "pending"


def test_worker_that_hangs_after_its_result_is_ended(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    finished_at: list[float] = []

    def react(runner: Any, message: Any) -> None:
        if isinstance(message, messages.RecordingDone):
            finished_at.append(time.monotonic())

    result = Supervised(
        "transcription",
        lab.job(a),
        FakeLoader(folder),
        react=react,
        entry=workers.hang_after_finish,
        cancel_timeout_s=SHORT_S,
        terminate_timeout_s=SHORT_S,
    ).run()
    assert time.monotonic() - finished_at[0] < SLACK_S
    assert (result.outcome, result.done, result.failed) == ("completed", (a,), ())


def _can_lock(path: Path) -> bool:
    try:
        lock_db(path).close()
    except errors.DbLocked:
        return False
    return True


def test_worker_ends_when_its_parent_is_killed(lab: Lab, folder: Path) -> None:
    """The worker is inside a long native call, so no checkpoint or send can end it.

    It holds an OS lock while it lives, which works alike on Linux and Windows.
    """
    a = lab.add_audio(A)
    loader = FakeLoader(folder, {1: Act("hang")})
    parent = multiprocessing.get_context("spawn").Process(
        target=workers.supervise, args=(lab.job(a), loader)
    )
    parent.start()
    try:
        hanging = workers.hang_marker(folder).exists
        assert workers.wait_until(lambda: hanging() or not parent.is_alive(), PATIENT_S)
        assert hanging()
        assert not _can_lock(workers.alive_file(folder))
    finally:
        parent.kill()
        parent.join(PATIENT_S)
    assert workers.wait_until(lambda: _can_lock(workers.alive_file(folder)), SLACK_S)
    assert (lab.status(a), segment_count(lab.conn, a)) == ("pending", 0)
    assert lab.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


# --- review findings (M2 S10) --------------------------------------------------------------------


def test_exception_of_on_message_after_a_crash_propagates(lab: Lab, folder: Path) -> None:
    """The message about the crashed recording comes from the supervisor itself."""

    def react(runner: Any, message: Any) -> None:
        if isinstance(message, messages.RecordingFailed):
            raise BrokenPipeError("synthetic")

    run = Supervised(
        "transcription",
        lab.job(lab.add_audio(A)),
        FakeLoader(folder, {1: ALWAYS_CRASHES}),
        react=react,
    )
    with pytest.raises(BrokenPipeError, match="synthetic"):
        run.runner.run()


def test_process_that_never_reads_a_large_job_does_not_block_the_runner(
    lab: Lab, folder: Path
) -> None:
    a = lab.add_audio(A)
    count = 20_000
    job = lab.job(
        a,
        recording_ids=tuple(range(1, count + 1)),
        fingerprints=tuple(f"{i:064}" for i in range(count)),
    )
    run = Supervised("transcription", job, FakeLoader(folder), entry=workers.DiesWhenUnpickled())
    results: list[Any] = []
    thread = threading.Thread(target=lambda: results.append(run.runner.run()), daemon=True)
    thread.start()
    thread.join(SLACK_S)
    assert not thread.is_alive()
    assert (results[0].outcome, type(results[0].error)) == ("failed", errors.WorkerCrashed)


def test_large_job_reaches_the_worker(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    count = 20_000
    job = lab.job(
        a,
        recording_ids=(*range(1000, 1000 + count), a),
        fingerprints=(*(f"{i:064}" for i in range(count)), lab.row(a).fingerprint),
    )
    result = Supervised("transcription", job, FakeLoader(folder)).run()
    assert (result.outcome, result.done) == ("completed", (a,))


def test_crash_while_loading_after_a_restart_blames_no_recording(lab: Lab, folder: Path) -> None:
    rids = [lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)]
    loader = workers.SecondLoadCrashes(folder, {1: ALWAYS_CRASHES})
    result = Supervised("transcription", lab.job(*rids), loader).run()
    assert (result.outcome, result.failed) == ("failed", ())
    assert type(result.error) is errors.WorkerCrashed
    assert attempts(folder) == ["load", "1", "load"]
    assert [lab.status(rid) for rid in rids] == ["pending", "pending"]


@pytest.mark.parametrize("how", ["now", "after_current"])
def test_worker_that_died_holding_the_flags_does_not_block_the_runner(
    lab: Lab, folder: Path, how: str
) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    run = Supervised(
        "transcription",
        lab.job(a, b),
        FakeLoader(folder),
        react=lambda runner, message: runner.interrupt(how),
        entry=workers.die_holding_the_flags,
    )
    results: list[Any] = []
    # A daemon thread, so that a blocked runner fails the test instead of hanging it.
    thread = threading.Thread(target=lambda: results.append(run.runner.run()), daemon=True)
    thread.start()
    thread.join(SLACK_S)
    assert not thread.is_alive()
    assert results[0].outcome == ("cancelled" if how == "now" else "stopped")


def test_worker_that_hangs_while_exiting_after_a_bug_is_ended(lab: Lab, folder: Path) -> None:
    a = lab.add_audio(A)
    result = Supervised(
        "transcription",
        lab.job(a),
        workers.BuggyLoader(folder),
        entry=workers.hang_while_exiting,
        cancel_timeout_s=SHORT_S,
        terminate_timeout_s=SHORT_S,
    ).run()
    assert (result.outcome, type(result.error)) == ("failed", errors.WorkerCrashed)
    assert lab.status(a) == "pending"


def test_failure_stored_just_before_a_crash_is_reported(lab: Lab, folder: Path) -> None:
    a, b = lab.add_damaged(A), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription", lab.job(a, b), FakeLoader(folder), entry=workers.crash_after_mark_error
    ).run()
    assert (result.outcome, result.done) == ("completed", (b,))
    (failed,) = result.failed
    assert (failed.recording_id, failed.stored) == (a, True)
    assert type(failed.error) is errors.AudioDecodeFailed
    assert failed.error.detail == lab.stored_failure(a).detail


def test_requested_stop_is_honoured_when_the_worker_died_after_the_commit(
    lab: Lab, folder: Path
) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription",
        lab.job(a, b),
        FakeLoader(folder, {f"done:{a}": CRASHES_ONCE}),
        react=_interrupt("after_current", "RecordingStarted", a),
        entry=workers.crash_before_done,
    ).run()
    assert (result.outcome, result.done) == ("stopped", (a,))
    assert "2" not in attempts(folder)


def test_crash_after_the_commit_is_not_counted_against_the_next_recording(
    lab: Lab, folder: Path
) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = Supervised(
        "transcription",
        lab.job(a, b),
        FakeLoader(folder, {f"done:{a}": CRASHES_ONCE, 2: CRASHES_ONCE}),
        entry=workers.crash_before_done,
    ).run()
    assert (result.outcome, result.done, result.failed) == ("completed", (a, b), ())


def test_requested_stop_while_the_worker_was_starting_is_not_a_failure(
    lab: Lab, folder: Path
) -> None:
    """Ctrl+C in a terminal also ends a process that does not ignore it yet."""
    a = lab.add_audio(A)
    run = Supervised("transcription", lab.job(a), workers.CrashingLoader(folder))
    run.runner.interrupt("after_current")
    result = run.run()
    assert (result.outcome, result.error) == ("stopped", None)
