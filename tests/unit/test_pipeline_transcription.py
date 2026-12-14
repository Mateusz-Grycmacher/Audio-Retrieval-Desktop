"""Stage A: audio and ASR of every pending recording (LLD §6.5, §6.4; HLD §2.2; ADR-0033).

A real database, real PyAV on tiny WAV files and `FakeASR`. `stages.Lab` runs the stage and
checks the message protocol after every run. Synthetic data only.
"""

from __future__ import annotations

import dataclasses
import errno
import gc
import math
import os
import pickle
import shutil
import sqlite3
import sys
import weakref
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import av
import pytest

import media
from ard.core import errors
from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo
from ard.ingest import audio, messages
from dbdata import force_status, segment_count, snapshot
from fakes import CountingFlag, FakeASR, StateFlag
from stages import APP_VERSION, ASR_MODEL, PLENTY, SCRIPT, Lab, assert_clean, segment

A, B, C = "Sesja 1/a.wav", "Sesja 1/b.wav", "Sesja 2/c.wav"


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


def _is_root() -> bool:
    return sys.platform != "win32" and os.geteuid() == 0


needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or _is_root(), reason="file permissions are not enforced"
)


# --- job -------------------------------------------------------------------------------------


def test_job_is_frozen_and_picklable(lab: Lab) -> None:
    job = lab.job(lab.add_audio(A))
    assert pickle.loads(pickle.dumps(job)) == job  # noqa: S301 (own object, round trip)
    with pytest.raises(dataclasses.FrozenInstanceError):
        job.app_version = "other"


# --- happy path ------------------------------------------------------------------------------


def test_transcription_sends_the_documented_messages(lab: Lab) -> None:
    a, b = lab.add_audio(A, 1.0), lab.add_audio(B, 2.0)
    result = lab.transcribe(lab.job(a, b))
    assert lab.messages == [
        messages.StageStarted(stage="transcription", total_recordings=2),
        messages.RecordingStarted(recording_id=a, rel_path=A, duration_s=1.0),
        messages.Progress(recording_id=a, fraction=0.25),
        messages.Progress(recording_id=a, fraction=0.75),
        messages.RecordingDone(recording_id=a, status="transcribed"),
        messages.RecordingStarted(recording_id=b, rel_path=B, duration_s=2.0),
        messages.Progress(recording_id=b, fraction=0.125),
        messages.Progress(recording_id=b, fraction=0.375),
        messages.RecordingDone(recording_id=b, status="transcribed"),
        messages.StageFinished(
            stage="transcription", outcome="completed", done=(a, b), failed=(), error=None
        ),
    ]
    assert result == lab.messages[-1]


def test_transcription_stores_the_segments(lab: Lab) -> None:
    a = lab.add_audio(A)
    lab.transcribe(lab.job(a))
    assert [(s.idx, s.start_s, s.end_s, s.text) for s in lab.segments(a)] == [
        (0, 0.0, 0.25, "Pierwsze zdanie."),
        (1, 0.25, 0.75, "Drugie zdanie."),
    ]


def test_transcription_stores_media_model_and_version(lab: Lab) -> None:
    path = media.strip_index(
        media.avi_pcm(lab.root.parent / "tmp.avi", 2.0), _folder(lab, "Sesja 1") / "a.avi"
    )
    a = lab.register("Sesja 1/a.avi")
    lab.transcribe(lab.job(a))
    row = lab.row(a)
    expected = audio.load_audio(path, available_memory=lambda: None).media
    assert expected.seek_warning is True
    assert (
        row.duration_s,
        row.container,
        row.video_codec,
        row.audio_codec,
        row.seek_warning,
    ) == dataclasses.astuple(expected)
    assert (row.status, row.asr_model, row.asr_app_version, row.glossary_hash, row.error_msg) == (
        "transcribed",
        ASR_MODEL,
        APP_VERSION,
        None,
        None,
    )


def _folder(lab: Lab, name: str) -> Path:
    folder = lab.root / name
    folder.mkdir(exist_ok=True)
    return folder


def test_transcription_uses_the_batch_size_of_the_job_and_no_hotwords(lab: Lab) -> None:
    engine = FakeASR(script=SCRIPT)
    lab.transcribe(lab.job(lab.add_audio(A), batch_size=3), engine)
    assert [(c.batch_size, c.hotwords) for c in engine.calls] == [(3, None)]


def test_transcription_of_silence_is_finished_without_segments(lab: Lab) -> None:
    a = lab.add_audio(A)
    result = lab.transcribe(lab.job(a), FakeASR(script=[]))
    assert result.done == (a,)
    assert (lab.status(a), lab.segments(a)) == ("transcribed", [])


def test_transcription_leaves_the_source_folder_unchanged(lab: Lab) -> None:
    a = lab.add_audio(A)
    before = (media.sha256(lab.path(A)), lab.path(A).stat().st_mtime_ns)
    lab.transcribe(lab.job(a))
    assert (media.sha256(lab.path(A)), lab.path(A).stat().st_mtime_ns) == before
    assert sorted(p.name for p in lab.root.rglob("*")) == ["Sesja 1", "a.wav"]


def test_transcription_reports_done_only_after_the_commit(lab: Lab) -> None:
    a = lab.add_audio(A)
    seen: list[str] = []
    with closing(open_db(lab.db_path, read_only=True)) as other:

        def look(message: Any) -> None:
            if type(message).__name__ == "RecordingDone":
                row = repo.get_recording(other, a)
                seen.append("missing" if row is None else row.status)

        lab.on_message = look
        lab.transcribe(lab.job(a))
    assert seen == ["transcribed"]


# --- queue -----------------------------------------------------------------------------------


def test_transcription_follows_the_order_of_the_job(lab: Lab) -> None:
    a, b, c = lab.add_audio(A), lab.add_audio(B), lab.add_audio(C)
    result = lab.transcribe(lab.job(c, a, b))
    assert lab.started() == [c, a, b]
    assert result.done == (c, a, b)


@pytest.mark.parametrize("status", ["transcribed", "done", "error"])
def test_transcription_skips_recordings_that_are_not_pending(lab: Lab, status: str) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    force_status(lab.conn, a, status)
    before = lab.row(a)
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(lab.job(a, b), engine)
    assert lab.messages[0].total_recordings == 1
    assert (lab.started(), result.done) == ([b], (b,))
    assert lab.row(a) == before
    assert len(engine.calls) == 1


def test_transcription_leaves_recordings_outside_the_job_alone(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    lab.transcribe(lab.job(a))
    assert lab.status(b) == "pending"


def test_transcription_of_the_same_job_again_processes_nothing(lab: Lab) -> None:
    job = lab.job(lab.add_audio(A), lab.add_audio(B))
    lab.transcribe(job)
    before = snapshot(lab.conn)
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(job, engine)
    assert lab.messages == [messages.StageStarted("transcription", 0), result]
    assert (result.outcome, result.done) == ("completed", ())
    assert engine.calls == []
    assert snapshot(lab.conn) == before


# --- stopping after the current recording ----------------------------------------------------


def test_transcription_stop_after_current_still_processes_the_first(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    result = lab.transcribe(lab.job(a, b), stop=CountingFlag(0))
    assert (result.outcome, result.done, result.failed) == ("stopped", (a,), ())
    assert lab.started() == [a]
    assert (lab.status(a), lab.status(b)) == ("transcribed", "pending")


def test_transcription_stop_during_a_recording_finishes_it(lab: Lab) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B), lab.add_audio(C)]
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(lab.job(*ids), engine, stop=StateFlag(lambda: len(engine.calls) >= 2))
    assert (result.outcome, result.done) == ("stopped", (ids[0], ids[1]))


def test_transcription_stop_with_nothing_left_is_completed(lab: Lab) -> None:
    result = lab.transcribe(lab.job(lab.add_audio(A)), stop=CountingFlag(0))
    assert result.outcome == "completed"


# --- cancelling ------------------------------------------------------------------------------


def _content(lab: Lab, rid: int) -> tuple[Any, ...]:
    return (lab.row(rid), [(s.idx, s.start_s, s.end_s, s.text) for s in lab.segments(rid)])


def test_transcription_cancelled_at_any_checkpoint_keeps_recordings_whole(tmp_path: Path) -> None:
    minimum = math.inf
    for checks in range(200):
        lab = Lab(tmp_path / str(checks))
        with closing(lab):
            ids = [lab.add_audio(A, 0.5), lab.add_audio(B, 0.5)]
            job = lab.job(*ids)
            before = {rid: _content(lab, rid) for rid in ids}
            result = lab.transcribe(job, cancel=CountingFlag(checks))
            # Before the recording, in the fingerprint, per packet, per segment and before
            # the write.
            packets = media.audio_packet_count(lab.path(A))
            minimum = 2 * (1 + 1 + packets + len(SCRIPT) + 1 + 1)
            if result.outcome == "completed":
                break
            assert result.outcome == "cancelled"
            assert result.failed == ()
            for rid in ids:
                if rid in result.done:
                    assert lab.status(rid) == "transcribed"
                    assert segment_count(lab.conn, rid) == len(SCRIPT)
                else:
                    assert _content(lab, rid) == before[rid]
            assert not any(media.is_open(lab.path(p)) for p in (A, B))

            again = lab.transcribe(job)
            assert again.outcome == "completed"
            assert result.done + again.done == tuple(ids)
            assert [lab.status(rid) for rid in ids] == ["transcribed"] * 2
            assert [segment_count(lab.conn, rid) for rid in ids] == [len(SCRIPT)] * 2
    assert checks >= minimum


def test_transcription_cancelled_before_the_start_opens_nothing(lab: Lab) -> None:
    a = lab.add_audio(A)
    result = lab.transcribe(lab.job(a), cancel=CountingFlag(0))
    assert lab.messages == [messages.StageStarted("transcription", 1), result]
    assert (result.outcome, result.done, result.failed) == ("cancelled", (), ())


def test_transcription_cancelled_after_the_last_segment_is_not_written(lab: Lab) -> None:
    a = lab.add_audio(A)
    engine = FakeASR(script=SCRIPT)
    begun = lab.count_transactions()
    result = lab.transcribe(lab.job(a), engine, cancel=StateFlag(lambda: engine.closed > 0))
    assert engine.yielded == len(SCRIPT)
    assert (result.outcome, lab.status(a), begun) == ("cancelled", "pending", [])


def test_transcription_cancelled_recording_is_neither_done_nor_failed(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(lab.job(a, b), engine, cancel=StateFlag(lambda: engine.yielded >= 3))
    assert (result.outcome, result.done, result.failed) == ("cancelled", (a,), ())
    assert lab.started() == [a, b]
    assert lab.status(b) == "pending"


# --- failures of the recording itself --------------------------------------------------------


def test_transcription_damaged_recording_is_stored_and_the_next_processed(lab: Lab) -> None:
    a, b = lab.add_damaged("Sesja 1/a.avi"), lab.add_audio(B)
    result = lab.transcribe(lab.job(a, b))
    assert lab.failed() == [(a, errors.AudioDecodeFailed, True)]
    assert (result.outcome, result.done) == ("completed", (b,))
    assert (lab.status(a), lab.status(b)) == ("error", "transcribed")
    reason = lab.stored_failure(a)
    assert (reason.stage, reason.code) == ("transcription", "ingest.audio_decode")
    assert reason.detail


def test_transcription_failed_message_names_the_recording(lab: Lab) -> None:
    a = lab.add_damaged("Sesja 1/a.avi")
    result = lab.transcribe(lab.job(a))
    (failed,) = result.failed
    assert (failed.recording_id, failed.rel_path) == (a, "Sesja 1/a.avi")
    assert (failed.stage, failed.error.code) == ("transcription", "ingest.audio_decode")


def test_transcription_engine_error_is_stored_and_the_next_processed(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)

    def fail_first(index: int, _: Any) -> None:
        if index == 0:
            raise ValueError("bad input")

    result = lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=fail_first))
    assert lab.failed() == [(a, errors.AsrFailed, True)]
    assert result.done == (b,)
    assert lab.stored_failure(a).code == "ingest.asr"
    assert "bad input" in lab.stored_failure(a).detail


def test_transcription_data_the_database_rejects_is_asr_failed(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    broken = [segment("tekst \udc80", 0.0, 0.5)]  # not encodable: a ValueError from the write
    result = lab.transcribe(lab.job(a, b), FakeASR(scripts=[broken, SCRIPT]))
    assert lab.failed() == [(a, errors.AsrFailed, True)]
    assert result.done == (b,)
    assert (lab.status(a), lab.segments(a)) == ("error", [])


@pytest.mark.parametrize(
    "root_name",
    [
        "zrodlo",
        "źródło 'x'",
        # repr() doubles a backslash, as in every Windows path inside an error text
        pytest.param("dysk\\zrodlo", marks=pytest.mark.linux_only),
    ],
)
@pytest.mark.parametrize("kind", ["damaged_file", "engine_error"])
def test_transcription_stored_detail_has_no_absolute_path(
    tmp_path: Path, root_name: str, kind: str
) -> None:
    with closing(Lab(tmp_path / "lab", root_name=root_name)) as lab:
        engine = FakeASR(script=SCRIPT)
        if kind == "damaged_file":
            rel_path = "Sesja 1/a.avi"
            rid = lab.add_damaged(rel_path)
        else:
            rel_path = A
            rid = lab.add_audio(rel_path)
            engine.error = ValueError(f"cannot read {lab.path(rel_path)}")
        lab.transcribe(lab.job(rid), engine)
        detail = lab.stored_failure(rid).detail
        assert rel_path in detail
        for local in (lab.root, tmp_path, root_name):
            assert str(local) not in detail
            assert repr(str(local))[1:-1] not in detail


# --- temporary failures (ADR-0033): the status is kept ---------------------------------------


def _assert_temporary(lab: Lab, a: int, b: int, kind: type[Exception], result: Any) -> None:
    """`a` failed for now and keeps its status, `b` was still processed."""
    assert lab.failed() == [(a, kind, False)]
    assert (result.outcome, result.done) == ("completed", (b,))
    row = lab.row(a)
    assert (row.status, row.error_msg) == ("pending", None)
    assert lab.segments(a) == []


def test_transcription_missing_file_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    lab.path(A).unlink()
    result = lab.transcribe(lab.job(a, b))
    _assert_temporary(lab, a, b, errors.SourceFileUnavailable, result)


@needs_permissions
def test_transcription_unreadable_file_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    lab.path(A).chmod(0)
    result = lab.transcribe(lab.job(a, b))
    _assert_temporary(lab, a, b, errors.SourceFileUnavailable, result)


@pytest.mark.linux_only
def test_transcription_ambiguous_file_name_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    shutil.copyfile(lab.path(A), lab.path("Sesja 1/A.wav"))
    lab.path(A).rename(lab.path("Sesja 1/a.WAV"))
    result = lab.transcribe(lab.job(a, b))
    _assert_temporary(lab, a, b, errors.SourceFileUnavailable, result)


def test_transcription_file_with_another_fingerprint_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    media.gap_wav(lab.path(A), 1.5)  # replaced since the scan
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(lab.job(a, b), engine)
    _assert_temporary(lab, a, b, errors.FileChanged, result)
    assert len(engine.calls) == 1  # nothing of the changed file was transcribed


def _append(path: Path) -> None:
    with path.open("ab") as f:
        f.write(b"\0" * 64)


def _touch(path: Path) -> None:
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))


@pytest.mark.parametrize("change", [_append, _touch], ids=["size", "mtime"])
def test_transcription_file_changed_while_it_was_read_is_temporary(
    lab: Lab, change: Callable[[Path], None]
) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    changed = lab.path(A)
    engine = FakeASR(script=SCRIPT, on_call=lambda i, _: change(changed) if i == 0 else None)
    result = lab.transcribe(lab.job(a, b), engine)
    _assert_temporary(lab, a, b, errors.FileChanged, result)


@pytest.mark.linux_only  # Windows refuses to delete an open file
def test_transcription_file_deleted_while_it_was_read_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    gone = lab.path(A)
    engine = FakeASR(script=SCRIPT, on_call=lambda i, _: gone.unlink() if i == 0 else None)
    result = lab.transcribe(lab.job(a, b), engine)
    _assert_temporary(lab, a, b, errors.SourceFileUnavailable, result)


def test_transcription_without_enough_memory_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    job = lab.job(a, b)
    result = lab.transcribe(job, available_memory=lambda: 1024**2)
    assert lab.failed() == [(rid, errors.InsufficientMemory, False) for rid in (a, b)]
    assert result.outcome == "completed"
    assert result.failed[0].error.params["available_mb"] == 1
    assert (lab.status(a), lab.status(b)) == ("pending", "pending")
    assert lab.transcribe(job).done == (a, b)  # the next run tries them again


def test_transcription_engine_out_of_host_memory_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)

    def fail_first(index: int, _: Any) -> None:
        if index == 0:
            raise MemoryError

    result = lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=fail_first))
    _assert_temporary(lab, a, b, errors.OutOfMemory, result)


# --- the whole source folder is unavailable --------------------------------------------------


def _remove(root: Path) -> None:
    shutil.rmtree(root)


def _empty(root: Path) -> None:
    shutil.rmtree(root)
    root.mkdir()  # an unmounted drive often leaves its empty mount point


def _replace_by_file(root: Path) -> None:
    shutil.rmtree(root)
    root.write_bytes(b"x")


@pytest.mark.parametrize("spoil", [_remove, _empty, _replace_by_file])
def test_transcription_without_the_source_folder_stops_at_the_first_recording(
    lab: Lab, spoil: Callable[[Path], None]
) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B), lab.add_audio(C)]
    job = lab.job(*ids)
    spoil(lab.root)
    before = snapshot(lab.conn)
    result = lab.transcribe(job)
    assert type(result.error) is errors.SourceFolderUnavailable
    assert (result.outcome, result.done, result.failed) == ("failed", (), ())
    assert lab.started() in ([], [ids[0]])
    assert snapshot(lab.conn) == before


@needs_permissions
def test_transcription_source_folder_that_cannot_be_listed_fails_the_stage(lab: Lab) -> None:
    job = lab.job(lab.add_audio(A))
    lab.root.chmod(0)
    try:
        result = lab.transcribe(job)
    finally:
        lab.root.chmod(0o700)
    assert (result.outcome, type(result.error)) == ("failed", errors.SourceFolderUnavailable)


def test_transcription_source_folder_lost_during_the_run_keeps_finished_recordings(
    lab: Lab,
) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B), lab.add_audio(C)]
    away = lab.root.with_name("odlaczony")

    def disconnect(message: Any) -> None:
        if type(message).__name__ == "RecordingDone":
            lab.root.rename(away)

    lab.on_message = disconnect
    job = lab.job(*ids)
    result = lab.transcribe(job)
    assert (result.outcome, result.done, result.failed) == ("failed", (ids[0],), ())
    assert type(result.error) is errors.SourceFolderUnavailable
    assert [lab.status(rid) for rid in ids] == ["transcribed", "pending", "pending"]

    away.rename(lab.root)
    lab.on_message = None
    assert lab.transcribe(job).done == (ids[1], ids[2])


# --- the recording was reset, replaced or deleted meanwhile ----------------------------------


NEW_INFO = FileInfo(file_size=5, file_mtime=5.0, fingerprint="fp2:new")
Meanwhile = Callable[[sqlite3.Connection, int], None]
MEANWHILE: list[tuple[str, Meanwhile]] = [
    ("reset_with_a_new_file", lambda conn, rid: repo.reset_to_pending(conn, rid, NEW_INFO)),
    ("fingerprint_changed", lambda conn, rid: repo.refresh_file_info(conn, rid, NEW_INFO)),
    ("status_changed", lambda conn, rid: force_status(conn, rid, "done")),
    ("deleted", repo.delete_recording),
]


@pytest.mark.parametrize("meanwhile", [m[1] for m in MEANWHILE], ids=[m[0] for m in MEANWHILE])
def test_transcription_of_a_recording_changed_meanwhile_is_not_written(
    lab: Lab, meanwhile: Meanwhile
) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    after: list[Any] = []

    def change(index: int, _: Any) -> None:
        if index == 0:
            meanwhile(lab.conn, a)
            after.append(repo.get_recording(lab.conn, a))

    result = lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=change))
    assert lab.failed() == [(a, errors.InvalidTransition, False)]
    assert (result.outcome, result.done) == ("completed", (b,))
    assert [repo.get_recording(lab.conn, a)] == after
    assert segment_count(lab.conn, a) == 0


@pytest.mark.parametrize(  # mark_error is allowed from every status
    "meanwhile",
    [m[1] for m in MEANWHILE if m[0] != "status_changed"],
    ids=[m[0] for m in MEANWHILE if m[0] != "status_changed"],
)
def test_transcription_failure_of_a_recording_changed_meanwhile_is_not_stored(
    lab: Lab, meanwhile: Meanwhile
) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    after: list[Any] = []

    def change_and_fail(index: int, _: Any) -> None:
        if index == 0:
            meanwhile(lab.conn, a)
            after.append(repo.get_recording(lab.conn, a))
            raise ValueError("bad input")

    result = lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=change_and_fail))
    assert [(rid, stored) for rid, _, stored in lab.failed()] == [(a, False)]
    assert (result.outcome, result.done) == ("completed", (b,))
    assert [repo.get_recording(lab.conn, a)] == after


def test_transcription_recording_with_another_fingerprint_than_the_job_is_refused(
    lab: Lab,
) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    job = lab.job(a, b)
    repo.refresh_file_info(lab.conn, a, NEW_INFO)
    before = lab.row(a)
    engine = FakeASR(script=SCRIPT)
    result = lab.transcribe(job, engine)
    assert lab.failed() == [(a, errors.InvalidTransition, False)]
    assert result.done == (b,)
    assert lab.row(a) == before
    assert len(engine.calls) == 1


def test_transcription_later_recording_deleted_during_the_run_is_reported(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    job = lab.job(a, b)
    engine = FakeASR(
        script=SCRIPT, on_call=lambda i, _: repo.delete_recording(lab.conn, b) if i == 0 else None
    )
    result = lab.transcribe(job, engine)
    assert (result.outcome, result.done) == ("completed", (a,))
    assert lab.failed() == [(b, errors.InvalidTransition, False)]


# --- failures that end the stage -------------------------------------------------------------


def _assert_stage_failed(
    lab: Lab, ids: list[int], result: Any, kind: type[Exception], done: int
) -> None:
    """The first `done` recordings are finished, the next one kept its status, no more tried."""
    assert (result.outcome, type(result.error)) == ("failed", kind)
    assert (result.done, result.failed) == (tuple(ids[:done]), ())
    assert lab.started() in (ids[:done], ids[: done + 1])
    expected = ["transcribed"] * done + ["pending"] * (len(ids) - done)
    assert [lab.status(rid) for rid in ids] == expected
    assert [segment_count(lab.conn, rid) > 0 for rid in ids] == [s != "pending" for s in expected]


def test_transcription_gpu_failure_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B), lab.add_audio(C)]
    engine = FakeASR(script=SCRIPT, oom_at_batch_size=1, oom_from_call=1)
    result = lab.transcribe(lab.job(*ids), engine)
    _assert_stage_failed(lab, ids, result, errors.GpuFailure, done=1)


LONG = [segment(f"zdanie {i} " + "słowo " * 100, i / 1000, 0.9) for i in range(300)]


def test_transcription_full_database_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B)]
    job = lab.job(*ids)
    (pages,) = lab.conn.execute("PRAGMA page_count").fetchone()
    lab.conn.execute(f"PRAGMA max_page_count = {int(pages)}")
    result = lab.transcribe(job, FakeASR(script=LONG))
    _assert_stage_failed(lab, ids, result, errors.DbDiskFull, done=0)
    lab.conn.execute("PRAGMA max_page_count = 1000000")
    assert lab.transcribe(job, FakeASR(script=LONG)).done == tuple(ids)


def test_transcription_read_only_database_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B)]
    lab.conn.execute("PRAGMA query_only = ON")
    result = lab.transcribe(lab.job(*ids))
    _assert_stage_failed(lab, ids, result, errors.DbReadOnly, done=0)


def test_transcription_locked_database_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_audio(A), lab.add_audio(B)]
    lab.conn.execute("PRAGMA busy_timeout = 0")
    with closing(open_db(lab.db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        result = lab.transcribe(lab.job(*ids))
        other.execute("ROLLBACK")
    _assert_stage_failed(lab, ids, result, errors.DbBusy, done=0)


def test_transcription_failure_that_cannot_be_stored_ends_the_stage(lab: Lab) -> None:
    ids = [lab.add_damaged("Sesja 1/a.avi"), lab.add_audio(B)]
    lab.conn.execute("PRAGMA query_only = ON")  # mark_error fails
    result = lab.transcribe(lab.job(*ids))
    _assert_stage_failed(lab, ids, result, errors.DbReadOnly, done=0)


# --- bugs ------------------------------------------------------------------------------------


def test_transcription_unexpected_exception_propagates_and_writes_nothing(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    calls: list[int] = []

    def memory() -> int:
        calls.append(1)
        if lab.status(a) == "transcribed":
            raise KeyError("a bug")
        return PLENTY

    before = lab.row(b)
    with pytest.raises(KeyError):
        lab.transcribe(lab.job(a, b), available_memory=memory)
    assert calls
    assert lab.status(a) == "transcribed"
    assert lab.row(b) == before
    assert not lab.conn.in_transaction
    assert not media.is_open(lab.path(B))


def test_transcription_error_of_emit_is_not_a_failure_of_the_recording(lab: Lab) -> None:
    a = lab.add_audio(A)

    def broken(message: Any) -> None:
        if type(message).__name__ == "Progress":
            raise KeyError("queue")

    lab.on_message = broken
    with pytest.raises(KeyError):
        lab.transcribe(lab.job(a))
    assert lab.status(a) == "pending"


# --- messages cross the process boundary -----------------------------------------------------


def _one_failure(kind: str, lab: Lab) -> tuple[Any, FakeASR]:
    engine = FakeASR(script=SCRIPT)
    rid = lab.add_damaged("Sesja 1/a.avi") if kind == "damaged" else lab.add_audio(A)
    job = lab.job(rid)
    if kind == "missing":
        lab.add_audio(B)
        lab.path(A).unlink()
    elif kind == "no_folder":
        shutil.rmtree(lab.root)
    elif kind == "engine":
        engine.error = ValueError("bad input")
    elif kind == "rejected":
        engine.script = [segment("tekst \udc80", 0.0, 0.5)]
    elif kind == "gpu":
        engine.oom_at_batch_size = 1
    elif kind == "replaced":
        repo.refresh_file_info(lab.conn, rid, NEW_INFO)
    elif kind == "read_only":
        lab.conn.execute("PRAGMA query_only = ON")
    return job, engine


FAILURE_KINDS = [
    *("damaged", "missing", "engine", "rejected", "replaced"),  # RecordingFailed
    *("no_folder", "gpu", "read_only"),  # StageFinished.error
]


@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_transcription_emitted_error_keeps_no_frames(lab: Lab, kind: str) -> None:
    job, engine = _one_failure(kind, lab)
    result = lab.transcribe(job, engine)
    found = [f.error for f in result.failed] + [result.error] * (result.outcome == "failed")
    assert len(found) == 1
    assert_clean(found[0])


@pytest.mark.parametrize("kind", FAILURE_KINDS)
def test_transcription_messages_survive_pickling(lab: Lab, kind: str) -> None:
    job, engine = _one_failure(kind, lab)
    result = lab.transcribe(job, engine)
    back = pickle.loads(pickle.dumps(lab.messages))  # noqa: S301 (own objects, round trip)
    assert [type(m) for m in back] == [type(m) for m in lab.messages]
    errors_back = [f.error for f in back[-1].failed] + [back[-1].error]
    errors_sent = [f.error for f in result.failed] + [result.error]
    for received, sent in zip(errors_back, errors_sent, strict=True):
        assert type(received) is type(sent)
        if sent is not None:
            assert (received.detail, received.params) == (sent.detail, sent.params)


# --- progress --------------------------------------------------------------------------------


def _fractions(lab: Lab) -> list[float]:
    return [m.fraction for m in lab.of_type("Progress")]


def test_transcription_progress_never_goes_back(lab: Lab) -> None:
    script = [segment(f"Zdanie {i}.", 0.1, end) for i, end in enumerate((0.5, 0.2, 0.8))]
    lab.transcribe(lab.job(lab.add_audio(A)), FakeASR(script=script))
    fractions = _fractions(lab)
    assert fractions == sorted(fractions)
    assert (fractions[0], fractions[-1]) == pytest.approx((0.5, 0.8))


def test_transcription_progress_never_goes_back_after_out_of_memory(lab: Lab) -> None:
    script = [segment(f"Zdanie {i}.", i / 5, (i + 1) / 5) for i in range(5)]
    engine = FakeASR(script=script, oom_at_batch_size=4, oom_after=3)
    lab.transcribe(lab.job(lab.add_audio(A), batch_size=4), engine)
    assert len(engine.calls) == 2
    fractions = _fractions(lab)
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)


def test_transcription_progress_is_at_most_one(lab: Lab) -> None:
    source = media.avi_pcm(lab.root.parent / "tmp.avi", 3.0)
    media.set_avi_header_length(source, _folder(lab, "Sesja 1") / "a.avi", 1.0)
    a = lab.register("Sesja 1/a.avi")
    script = [segment("Pierwsze.", 0.0, 0.5), segment("Drugie.", 0.5, 2.5)]
    lab.transcribe(lab.job(a), FakeASR(script=script))
    assert _fractions(lab)[-1] == 1.0
    assert all(0 <= f <= 1 for f in _fractions(lab))


def test_transcription_with_unknown_length_sends_no_progress(lab: Lab) -> None:
    media.live_mkv(lab.path("Sesja 1/a.mkv"), 1.0)
    a = lab.register("Sesja 1/a.mkv")
    result = lab.transcribe(lab.job(a))
    assert result.done == (a,)
    assert lab.of_type("RecordingStarted")[0].duration_s is None
    assert _fractions(lab) == []


# --- CUDA out of memory (ADR-0004) -----------------------------------------------------------


def _reductions(lab: Lab) -> list[tuple[int, int, int]]:
    found = lab.of_type("BatchReduced")
    return [(m.recording_id, m.old_batch_size, m.new_batch_size) for m in found]


def test_transcription_reports_every_batch_reduction(lab: Lab) -> None:
    a = lab.add_audio(A)
    engine = FakeASR(script=SCRIPT, oom_at_batch_size=3)
    result = lab.transcribe(lab.job(a, batch_size=8), engine)
    assert _reductions(lab) == [(a, 8, 4), (a, 4, 2)]
    assert result.done == (a,)
    assert segment_count(lab.conn, a) == len(SCRIPT)


def test_transcription_reduced_batch_size_stays_for_the_next_recordings(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    engine = FakeASR(script=SCRIPT, oom_at_batch_size=4)
    lab.transcribe(lab.job(a, b, batch_size=4), engine)
    assert [c.batch_size for c in engine.calls] == [4, 2, 2]
    assert _reductions(lab) == [(a, 4, 2)]


def test_transcription_reduced_batch_size_stays_after_a_failed_recording(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)

    def fail_second_call(index: int, _: Any) -> None:
        if index == 1:
            raise ValueError("bad input")

    engine = FakeASR(script=SCRIPT, oom_at_batch_size=4, on_call=fail_second_call)
    result = lab.transcribe(lab.job(a, b, batch_size=4), engine)
    assert lab.failed() == [(a, errors.AsrFailed, True)]
    assert result.done == (b,)
    assert [c.batch_size for c in engine.calls] == [4, 2, 2]


# --- long recordings (ADR-0032) --------------------------------------------------------------


def _part_options() -> dict[str, Any]:
    """Limits and memory that split the audio into parts of at most 10 s."""
    needed = 10.0 * (audio.BYTES_PER_SECOND + audio.ASR_WORK_PER_SECOND) + audio.MEMORY_RESERVE
    return {
        "limits": audio.PartLimits(max_part_s=10.0, min_part_s=4.0, window_s=1.0),
        "available_memory": lambda: math.ceil(needed) + 16,
    }


def test_transcription_in_parts_gives_one_transcript_in_one_transaction(lab: Lab) -> None:
    a = lab.add_audio(A, 20.0)
    engine = FakeASR(scripts=[[segment(f"Część {i}.", 1.0, 3.0)] for i in range(10)])
    begun = lab.count_transactions()
    result = lab.transcribe(lab.job(a), engine, **_part_options())
    parts = len(engine.calls)
    assert parts > 1
    assert (result.done, len(begun)) == ((a,), 1)
    starts = [sum(c.samples_len for c in engine.calls[:i]) / 16_000 for i in range(parts)]
    stored = lab.segments(a)
    assert [s.text for s in stored] == [f"Część {i}." for i in range(parts)]
    assert [s.start_s for s in stored] == pytest.approx([s + 1.0 for s in starts])
    assert lab.row(a).duration_s == pytest.approx(20.0)
    assert _fractions(lab) == pytest.approx([(s + 3.0) / 20.0 for s in starts])


def test_transcription_failing_in_a_later_part_writes_no_segments(lab: Lab) -> None:
    a = lab.add_audio(A, 20.0)
    engine = FakeASR(script=SCRIPT, error=ValueError("bad input"), error_from_call=1)
    lab.transcribe(lab.job(a), engine, **_part_options())
    assert len(engine.calls) == 2
    assert (lab.status(a), lab.segments(a)) == ("error", [])


# --- resources -------------------------------------------------------------------------------


def test_transcription_closes_the_file_before_the_write(lab: Lab) -> None:
    a = lab.add_audio(A)
    open_at_begin: list[bool] = []

    def trace(sql: str) -> None:
        if sql.upper().startswith("BEGIN"):
            open_at_begin.append(media.is_open(lab.path(A)))

    lab.conn.set_trace_callback(trace)
    lab.transcribe(lab.job(a))
    assert open_at_begin == [False]


@pytest.mark.parametrize("first_fails", [False, True], ids=["after_done", "after_failed"])
def test_transcription_holds_one_recording_at_a_time(lab: Lab, first_fails: bool) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    buffers: list[weakref.ref[Any]] = []
    seen: list[tuple[bool, bool, bool]] = []

    def look(index: int, samples: Any) -> None:
        seen.append((media.is_open(lab.path(A)), media.is_open(lab.path(B)), _alive(buffers)))
        buffers.append(weakref.ref(samples if samples.base is None else samples.base))
        if first_fails and index == 0:
            raise ValueError("bad input")

    lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=look))
    assert seen == [(True, False, False), (False, True, False)]


def _alive(refs: list[weakref.ref[Any]]) -> bool:
    gc.collect()
    return any(ref() is not None for ref in refs)


# --- review findings (M2 S9) --------------------------------------------------------------------


def _av_memory_error() -> Exception:
    return av.error.MemoryError(errno.ENOMEM, "Cannot allocate memory")


@pytest.mark.parametrize("make", [_av_memory_error, MemoryError], ids=["pyav", "python"])
@pytest.mark.parametrize("calls_before", [0, 20], ids=["first_frame", "mid_file"])
def test_transcription_out_of_memory_while_decoding_never_stores_a_cut_recording(
    lab: Lab, monkeypatch: pytest.MonkeyPatch, make: Callable[[], Exception], calls_before: int
) -> None:
    path = lab.path("Sesja 1/a.avi")
    path.parent.mkdir(parents=True, exist_ok=True)
    media.avi_pcm(path, 10.0)
    a, b = lab.register("Sesja 1/a.avi"), lab.add_audio(B)
    original, calls = audio._drain, []

    def drain(resampler: Any, frame: Any) -> Any:
        calls.append(1)
        if len(calls) == calls_before + 1:
            raise make()
        return original(resampler, frame)

    monkeypatch.setattr(audio, "_drain", drain)
    result = lab.transcribe(lab.job(a, b))
    _assert_temporary(lab, a, b, errors.OutOfMemory, result)


def test_transcription_out_of_memory_while_opening_is_temporary(
    lab: Lab, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    original, opened = av.open, []

    def open_(*args: Any, **kwargs: Any) -> Any:
        opened.append(1)
        if len(opened) == 1:
            raise _av_memory_error()
        return original(*args, **kwargs)

    monkeypatch.setattr(audio.av, "open", open_)
    _assert_temporary(lab, a, b, errors.OutOfMemory, lab.transcribe(lab.job(a, b)))


def test_transcription_file_damaged_by_a_change_while_reading_is_temporary(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    changed = lab.path(A)

    def break_engine(index: int, _: Any) -> None:
        if index == 0:
            _append(changed)
            raise ValueError("garbage in the audio")

    result = lab.transcribe(lab.job(a, b), FakeASR(script=SCRIPT, on_call=break_engine))
    _assert_temporary(lab, a, b, errors.FileChanged, result)


def test_transcription_changed_content_the_scan_cannot_see_works_in_the_next_run(
    lab: Lab,
) -> None:
    # Same size and mtime: the scan answers "unchanged", so only stage A can notice it.
    a = lab.add_audio(A)
    path, stat = lab.path(A), lab.path(A).stat()
    data = bytearray(path.read_bytes())
    data[-2:] = b"\x01\x01"
    path.write_bytes(bytes(data))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    lab.transcribe(lab.job(a))
    assert lab.failed() == [(a, errors.FileChanged, False)]
    assert lab.transcribe(lab.job(a)).done == (a,)


def test_transcription_reason_with_an_unencodable_character_is_stored(lab: Lab) -> None:
    a, b = lab.add_audio(A), lab.add_audio(B)
    engine = FakeASR(script=SCRIPT, error=ValueError("odd \udc80 name"))
    result = lab.transcribe(lab.job(a, b), engine)
    assert [f.stored for f in result.failed] == [True, True]
    assert "odd" in lab.stored_failure(a).detail


@pytest.mark.parametrize(
    "path",
    [
        str(Path.home() / "apps" / "silero.onnx"),
        str(Path(sys.prefix) / "lib" / "silero.onnx"),
        r"C:\\Users\\konto1\\ard\\silero.onnx",
        r"D:\dane konto1\silero.onnx",
        r"\\serwer1\udzial konto1\silero.onnx",
        "/opt/konto1/silero.onnx",
    ],
    ids=["home", "installation", "windows_repr", "windows_space", "unc", "posix"],
)
@pytest.mark.parametrize("quote", ["'", ""], ids=["quoted", "bare"])
def test_transcription_stored_detail_has_no_other_local_path(
    lab: Lab, path: str, quote: str
) -> None:
    a = lab.add_audio(A)
    error = ValueError(f"Load model from {quote}{path}{quote} failed: 3/4 parts, and/or code 7")
    lab.transcribe(lab.job(a), FakeASR(script=SCRIPT, error=error))
    detail = lab.stored_failure(a).detail
    assert str(Path.home()) not in detail
    assert sys.prefix not in detail
    assert "konto1" not in detail
    assert detail.startswith("ASR failed: ValueError: Load model from ")
    if quote:
        assert detail.endswith(" failed: 3/4 parts, and/or code 7")


@pytest.mark.parametrize(
    "changes", [{"app_version": ""}, {"fingerprints": ()}], ids=["no_version", "fingerprints"]
)
def test_job_rejects_values_that_would_fail_every_recording(
    lab: Lab, changes: dict[str, Any]
) -> None:
    a = lab.add_audio(A)
    with pytest.raises(ValueError):
        lab.job(a, **changes)
