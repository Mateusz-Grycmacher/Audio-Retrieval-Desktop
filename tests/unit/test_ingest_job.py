"""From the source folder to the recordings of a job: `plan_job` (LLD §6.6, ADR-0002, 0029, 0033).

The files are a few KiB of seeded random bytes (nothing is decoded), the database is real.
Every refusal and cancellation is checked against the whole stored state: "nothing written".
"""

from __future__ import annotations

import os
import random
import sys
import threading
import unicodedata
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

import pytest

import media
from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.failures import Failure
from ard.core.db.types import ChunkIn, RecordingRow, SegmentIn
from ard.core.errors import PreflightFailed, ScanCancelled
from ard.core.paths import RootFolder
from ard.ingest.job import JobPlan, plan_job
from dbdata import DIM, chunk_count, meta_rows, segment_count, snapshot, unit_vectors
from stages import ASR_MODEL, INDEX, STORED_MEDIA, Lab

T0 = 1_700_000_000.25  # exactly representable; set on every file written
NFC = unicodedata.normalize("NFC", "Ćwiczenia")
NFD = unicodedata.normalize("NFD", NFC)
needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions"
)


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    made = Lab(tmp_path / "lab")
    try:
        yield made
    finally:
        made.close()


# --- helpers -------------------------------------------------------------------------------------


def put(lab: Lab, rel_path: str, seed: int, *, mtime: float = T0) -> Path:
    """A synthetic file; another seed is another content."""
    path = lab.path(rel_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(random.Random(seed).randbytes(2048))  # noqa: S311 (test data, not crypto)
    os.utime(path, (mtime, mtime))
    return path


def replace_content(lab: Lab, rel_path: str) -> None:
    put(lab, rel_path, 9999, mtime=T0 + 100)


def fail(lab: Lab, rid: int, stage: str) -> None:
    failure = Failure(stage=stage, code="ingest.asr", params={}, detail="synthetic")
    repo.mark_error(lab.conn, rid, failure, fingerprint=lab.row(rid).fingerprint)


def known(lab: Lab, rel_path: str, state: str, seed: int = 1) -> int:
    """A file on disk whose recording is in the database in `state`: a status, or
    "failed_index" for an error that kept its transcription ("error" has none)."""
    put(lab, rel_path, seed)
    rid = lab.register(rel_path)
    if state == "error":
        fail(lab, rid, "transcription")
    if state in ("pending", "error"):
        return rid
    fingerprint = lab.row(rid).fingerprint
    repo.commit_transcription(
        lab.conn,
        rid,
        [SegmentIn(0.0, 2.0, "Pierwsze zdanie."), SegmentIn(2.0, 4.0, "Drugie zdanie.")],
        fingerprint=fingerprint,
        media=STORED_MEDIA,
        asr_model=ASR_MODEL,
        glossary_hash=None,
        app_version="0.2.0-test",
    )
    if state == "failed_index":
        fail(lab, rid, "embedding")
    if state == "done":
        text = "Pierwsze zdanie. Drugie zdanie."
        repo.commit_index(
            lab.conn,
            rid,
            [ChunkIn(0.0, 4.0, 0, 1, text, text.casefold())],
            unit_vectors(1, seed, DIM),
            fingerprint=fingerprint,
            index=INDEX,
            chunking_params="{}",
            app_version="0.2.0-test",
        )
    return rid


def plan(lab: Lab, *sessions: str, root: Path | None = None, **options: Any) -> JobPlan:
    # The folder is under tmp_path: the checks of its location must not depend on the machine.
    folder = RootFolder(
        lab.root if root is None else root, home=lab.root.parent / "home", system_dirs=()
    )
    return plan_job(lab.conn, folder, sessions=sessions, **options)


def rels(rows: tuple[RecordingRow, ...]) -> list[str]:
    return [row.rel_path for row in rows]


def ids(rows: tuple[RecordingRow, ...]) -> list[int]:
    return [row.id for row in rows]


def stored_rels(lab: Lab) -> list[str]:
    return [row.rel_path for row in repo.list_recordings(lab.conn)]


def state(lab: Lab) -> tuple[Any, ...]:
    return snapshot(lab.conn), meta_rows(lab.conn), lab.conn.total_changes


def refused(lab: Lab, *sessions: str, **options: Any) -> list[str]:
    """The reasons of a `PreflightFailed` that wrote nothing."""
    before = state(lab)
    with pytest.raises(PreflightFailed) as info:
        plan(lab, *sessions, **options)
    assert state(lab) == before
    reasons: list[str] = info.value.params["reasons"]
    assert reasons
    assert all(isinstance(reason, str) and reason for reason in reasons)
    return reasons


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """`path` cannot be read (a file) or listed (a folder)."""
    mode = path.stat().st_mode
    path.chmod(0)
    try:
        yield
    finally:
        path.chmod(mode)


# --- selection -----------------------------------------------------------------------------------


def test_plan_job_adds_new_files_and_selects_them_by_rel_path(lab: Lab) -> None:
    names = ["Sesja B/a.avi", "Sesja A/część 2/c.mp4", "Sesja A/z.avi", "Sesja A/b.avi"]
    for seed, name in enumerate(names):
        put(lab, name, seed)
    made = plan(lab)
    assert rels(made.selected) == sorted(names)
    assert {row.status for row in made.selected} == {"pending"}
    assert {rel for rel, _ in made.report.new} == set(names)
    assert (made.failed, made.changed, made.missing, made.skipped_files) == ((), (), (), ())


def test_plan_job_selects_pending_and_transcribed_but_not_done(lab: Lab) -> None:
    known(lab, "Sesja/a.avi", "done", 1)
    waiting = known(lab, "Sesja/b.avi", "pending", 2)
    transcribed = known(lab, "Sesja/c.avi", "transcribed", 3)
    made = plan(lab)
    assert [(row.id, row.status) for row in made.selected] == [
        (waiting, "pending"),
        (transcribed, "transcribed"),
    ]


def test_plan_job_returns_the_rows_stored_after_the_scan(lab: Lab) -> None:
    put(lab, "Sesja/nowy.avi", 1)
    replaced = known(lab, "Sesja/podmieniony.avi", "pending", 2)
    old = lab.row(replaced).fingerprint
    replace_content(lab, "Sesja/podmieniony.avi")  # nothing was made from the old content
    made = plan(lab)
    assert list(made.selected) == repo.list_recordings(lab.conn)
    assert [row.fingerprint for row in made.selected] == [
        lab.info(rel).fingerprint for rel in ("Sesja/nowy.avi", "Sesja/podmieniony.avi")
    ]
    assert made.selected[1].fingerprint != old
    assert made.changed == ()


@pytest.mark.parametrize("options", [{}, {"retry_failed": True, "reprocess_changed": True}])
def test_plan_job_unchanged_folder_with_everything_done_writes_nothing(
    lab: Lab, options: dict[str, Any]
) -> None:
    done = {known(lab, "Sesja A/a.avi", "done", 1), known(lab, "Sesja B/b.avi", "done", 2)}
    before = state(lab)
    made = plan(lab, **options)
    assert made.selected == ()
    assert set(made.report.unchanged) == done
    assert state(lab) == before


# --- sessions ------------------------------------------------------------------------------------


def test_plan_job_with_sessions_selects_only_their_recordings(lab: Lab) -> None:
    for seed, name in enumerate(["A/a.avi", "B/b.avi", "C/c.avi"]):
        put(lab, name, seed)
    assert rels(plan(lab, "C", "A", "C").selected) == ["A/a.avi", "C/c.avi"]


def test_plan_job_records_the_files_of_the_other_sessions_too(lab: Lab) -> None:
    put(lab, "A/a.avi", 1)
    put(lab, "B/b.avi", 2)
    plan(lab, "A")
    assert stored_rels(lab) == ["A/a.avi", "B/b.avi"]


@pytest.mark.parametrize(("on_disk", "typed"), [(NFC, NFD), (NFD, NFC), (NFD, NFD)])
def test_plan_job_compares_session_names_as_nfc(lab: Lab, on_disk: str, typed: str) -> None:
    put(lab, f"{on_disk}/a.avi", 1)
    put(lab, "Inna/b.avi", 2)
    assert rels(plan(lab, typed).selected) == [f"{NFC}/a.avi"]


def test_plan_job_unknown_session_is_refused_and_named(lab: Lab) -> None:
    put(lab, "Sesja A/a.avi", 1)
    reasons = refused(lab, "Sesja A", "Nieznana")
    assert any("Nieznana" in reason for reason in reasons)
    assert not any("Sesja A" in reason for reason in reasons)


def test_plan_job_accepts_a_session_that_is_only_in_the_database(lab: Lab) -> None:
    put(lab, "Obecna/a.avi", 1)
    rid = lab.add_transcribed("Dawna/b.avi", ["Zdanie."])
    assert ids(plan(lab, "Dawna").selected) == [rid]


def test_plan_job_follows_a_recording_moved_to_another_session(lab: Lab) -> None:
    rid = known(lab, "A/a.avi", "transcribed", 1)
    put(lab, "A/zostaje.avi", 2)
    lab.path("B").mkdir()
    lab.path("A/a.avi").rename(lab.path("B/a.avi"))
    made = plan(lab, "B")
    assert [(row.id, row.rel_path) for row in made.selected] == [(rid, "B/a.avi")]


def test_plan_job_session_left_empty_by_a_move_selects_nothing(lab: Lab) -> None:
    known(lab, "A/a.avi", "pending", 1)
    lab.path("A").rename(lab.path("B"))
    assert plan(lab, "A").selected == ()
    assert stored_rels(lab) == ["B/a.avi"]


# --- refused before anything is written ----------------------------------------------------------


def test_plan_job_missing_root_is_refused(lab: Lab) -> None:
    lab.add_transcribed("Sesja/a.avi", ["Zdanie."])
    refused(lab, root=lab.root / "brak")


def test_plan_job_recordings_in_the_root_are_refused(lab: Lab) -> None:
    put(lab, "luzny.avi", 1)
    put(lab, "Sesja/a.avi", 2)
    refused(lab)


def test_plan_job_root_without_sessions_is_refused(lab: Lab) -> None:
    lab.path("Pusta").mkdir()
    refused(lab)


# Windows itself refuses or maps these names.
@pytest.mark.linux_only
@pytest.mark.parametrize("sessions", [(), ("Sesja",)], ids=["all", "selected"])
def test_plan_job_names_every_file_with_a_blocking_name(
    lab: Lab, sessions: tuple[str, ...]
) -> None:
    for seed, name in enumerate(["con.avi", "pytanie?.avi", "dobry.avi"]):
        put(lab, f"Sesja/{name}", seed)
    reasons = "\n".join(refused(lab, *sessions))
    assert "Sesja/con.avi" in reasons
    assert "Sesja/pytanie?.avi" in reasons
    assert "dobry.avi" not in reasons


@pytest.mark.linux_only
def test_plan_job_blocking_name_refuses_also_with_the_other_options(lab: Lab) -> None:
    known(lab, "Sesja/a.avi", "failed_index", 1)
    known(lab, "Sesja/b.avi", "done", 2)
    replace_content(lab, "Sesja/b.avi")
    put(lab, "Sesja/con.avi", 3)
    refused(lab, retry_failed=True, reprocess_changed=True)


@pytest.mark.linux_only
def test_plan_job_case_collision_is_refused(lab: Lab) -> None:
    put(lab, "Sesja/a.avi", 1)
    put(lab, "Sesja/A.avi", 2)
    if len(list(lab.path("Sesja").iterdir())) != 2:
        pytest.skip("case-insensitive file system")
    refused(lab)


@pytest.mark.linux_only
def test_plan_job_blocking_name_in_another_session_does_not_block(lab: Lab) -> None:
    put(lab, "Dobra/a.avi", 1)
    put(lab, "Inna/con.avi", 2)
    made = plan(lab, "Dobra")
    assert rels(made.selected) == ["Dobra/a.avi"]
    assert [issue.rel for issue in made.report.name_issues] == ["Inna/con.avi"]


@pytest.mark.linux_only  # Windows may be unable to create such a path
def test_plan_job_too_long_path_is_only_reported(lab: Lab) -> None:
    name = f"Sesja/{'d' * 100}/{'e' * 100}/{'f' * 80}.avi"
    put(lab, name, 1)
    made = plan(lab)
    assert rels(made.selected) == [name]
    assert [issue.kind for issue in made.report.name_issues] == ["path_too_long"]


# --- failed recordings ---------------------------------------------------------------------------


@pytest.mark.parametrize("failed", ["error", "failed_index"])
def test_plan_job_leaves_failed_recordings_out(lab: Lab, failed: str) -> None:
    rid = known(lab, "Sesja/a.avi", failed)
    before = state(lab)
    made = plan(lab)
    assert (made.selected, ids(made.failed)) == ((), [rid])
    assert state(lab) == before


@pytest.mark.parametrize(
    ("failed", "status", "segments"), [("error", "pending", 0), ("failed_index", "transcribed", 2)]
)
def test_plan_job_retry_failed_resumes_at_the_failed_stage(
    lab: Lab, failed: str, status: str, segments: int
) -> None:
    rid = known(lab, "Sesja/a.avi", failed)
    made = plan(lab, retry_failed=True)
    assert [(row.id, row.status) for row in made.selected] == [(rid, status)]
    assert made.failed == ()
    assert lab.status(rid) == status
    assert segment_count(lab.conn, rid) == segments


def test_plan_job_retry_failed_only_resets_the_selected_sessions(lab: Lab) -> None:
    mine, other = known(lab, "A/a.avi", "error", 1), known(lab, "B/b.avi", "error", 2)
    made = plan(lab, "A", retry_failed=True)
    assert (ids(made.selected), made.failed) == ([mine], ())
    assert lab.status(other) == "error"


def test_plan_job_retry_failed_keeps_one_to_transcribe_without_its_file(lab: Lab) -> None:
    rid = known(lab, "Sesja/a.avi", "error", 1)
    known(lab, "Sesja/b.avi", "done", 2)
    lab.path("Sesja/a.avi").unlink()
    made = plan(lab, retry_failed=True)
    assert (made.selected, ids(made.failed)) == ((), [rid])
    assert lab.status(rid) == "error"


def test_plan_job_retry_failed_indexes_a_transcription_without_its_file(lab: Lab) -> None:
    rid = known(lab, "Sesja/a.avi", "failed_index", 1)
    known(lab, "Sesja/b.avi", "done", 2)
    lab.path("Sesja/a.avi").unlink()
    made = plan(lab, retry_failed=True)
    assert [(row.id, row.status) for row in made.selected] == [(rid, "transcribed")]


# --- changed recordings (ADR-0029) ---------------------------------------------------------------

WITH_DATA = ["transcribed", "done", "error", "failed_index"]


@pytest.mark.parametrize("options", [{}, {"retry_failed": True}], ids=["plain", "retry_failed"])
@pytest.mark.parametrize("stored", WITH_DATA)
def test_plan_job_leaves_changed_recordings_out(
    lab: Lab, stored: str, options: dict[str, Any]
) -> None:
    rid = known(lab, "Sesja/a.avi", stored)
    replace_content(lab, "Sesja/a.avi")
    before = state(lab)
    made = plan(lab, **options)
    assert (made.selected, ids(made.changed)) == ((), [rid])
    assert state(lab) == before


@pytest.mark.parametrize("retry_failed", [False, True])
@pytest.mark.parametrize("stored", WITH_DATA)
def test_plan_job_reprocess_changed_starts_from_the_new_file(
    lab: Lab, stored: str, retry_failed: bool
) -> None:
    rid = known(lab, "Sesja/a.avi", stored)
    replace_content(lab, "Sesja/a.avi")
    made = plan(lab, reprocess_changed=True, retry_failed=retry_failed)
    (row,) = made.selected
    info = lab.info("Sesja/a.avi")
    assert (row.id, row.status) == (rid, "pending")
    assert (row.file_size, row.file_mtime, row.fingerprint) == (
        info.file_size,
        info.file_mtime,
        info.fingerprint,
    )
    assert row == lab.row(rid)
    assert (made.changed, made.failed) == ((), ())
    assert (segment_count(lab.conn, rid), chunk_count(lab.conn, rid)) == (0, 0)


def test_plan_job_reprocess_changed_only_resets_the_selected_sessions(lab: Lab) -> None:
    mine, other = known(lab, "A/a.avi", "done", 1), known(lab, "B/b.avi", "done", 2)
    replace_content(lab, "A/a.avi")
    put(lab, "B/b.avi", 8888, mtime=T0 + 100)
    made = plan(lab, "A", reprocess_changed=True)
    assert (ids(made.selected), made.changed) == ([mine], ())
    assert (lab.status(other), chunk_count(lab.conn, other)) == ("done", 1)


def test_plan_job_reprocess_changed_does_not_retry_failed_recordings(lab: Lab) -> None:
    rid = known(lab, "Sesja/a.avi", "error")
    made = plan(lab, reprocess_changed=True)
    assert (made.selected, ids(made.failed)) == ((), [rid])


def test_plan_job_lists_only_what_the_selected_sessions_leave_out(lab: Lab) -> None:
    known(lab, "A/a.avi", "pending", 1)
    known(lab, "B/bledny.avi", "error", 2)
    known(lab, "B/zmieniony.avi", "done", 3)
    replace_content(lab, "B/zmieniony.avi")
    known(lab, "B/usuniety.avi", "pending", 4)
    lab.path("B/usuniety.avi").unlink()
    made = plan(lab, "A")
    assert rels(made.selected) == ["A/a.avi"]
    assert (made.failed, made.changed, made.missing) == ((), (), ())


# --- missing files -------------------------------------------------------------------------------


def test_plan_job_pending_without_a_file_is_missing(lab: Lab) -> None:
    rid = known(lab, "Sesja/a.avi", "pending", 1)
    known(lab, "Sesja/b.avi", "done", 2)
    lab.path("Sesja/a.avi").unlink()
    made = plan(lab)
    assert (made.selected, ids(made.missing)) == ((), [rid])
    assert lab.status(rid) == "pending"


def test_plan_job_transcribed_without_a_file_is_selected(lab: Lab) -> None:
    rid = known(lab, "Sesja/a.avi", "transcribed", 1)
    known(lab, "Sesja/b.avi", "done", 2)
    lab.path("Sesja/a.avi").unlink()
    made = plan(lab)
    assert (ids(made.selected), made.missing) == ([rid], ())


# --- unreadable files and twins ------------------------------------------------------------------


@needs_permissions
@pytest.mark.parametrize(("stored", "selected"), [("pending", False), ("transcribed", True)])
def test_plan_job_unreadable_file_is_skipped_unless_it_is_not_needed(
    lab: Lab, stored: str, selected: bool
) -> None:
    rid = known(lab, "Sesja/a.avi", stored, 1)
    known(lab, "Sesja/b.avi", "done", 2)
    path = lab.path("Sesja/a.avi")
    os.utime(path, (T0 + 100, T0 + 100))  # otherwise the scan does not read it
    with locked(path):
        made = plan(lab)
    assert made.skipped_files == (path,)
    assert ids(made.selected) == ([rid] if selected else [])
    assert made.missing == ()


@needs_permissions
def test_plan_job_unreadable_new_file_is_skipped_only_in_the_selected_sessions(lab: Lab) -> None:
    mine, other = put(lab, "A/a.avi", 1), put(lab, "B/b.avi", 2)
    put(lab, "A/dobry.avi", 3)
    with locked(mine), locked(other):
        made = plan(lab, "A")
    assert made.skipped_files == (mine,)
    assert {path for path, _ in made.report.unreadable} == {mine, other}
    assert rels(made.selected) == ["A/dobry.avi"]


@needs_permissions
@pytest.mark.parametrize("folder", ["A", "A/część"], ids=["session", "subfolder"])
def test_plan_job_unreadable_folder_is_skipped_with_its_recordings(lab: Lab, folder: str) -> None:
    known(lab, f"{folder}/a.avi", "pending", 1)
    put(lab, "B/b.avi", 2)
    # Without another recording in it, a session of one unreadable subfolder would not be one.
    if folder != "A":
        known(lab, "A/zostaje.avi", "done", 3)
    with locked(lab.path(folder)):
        mine, other, both = plan(lab, "A"), plan(lab, "B"), plan(lab)
    assert (mine.selected, mine.missing) == ((), ())
    assert mine.skipped_files == both.skipped_files == (lab.path(folder),)
    assert (rels(other.selected), other.skipped_files) == (["B/b.avi"], ())
    assert rels(both.selected) == ["B/b.avi"]


@pytest.mark.linux_only
def test_plan_job_file_with_an_unrepresentable_name_is_skipped_in_its_session(lab: Lab) -> None:
    odd = put(lab, f"{NFD}/a\\b.avi", 1)
    put(lab, f"{NFD}/dobry.avi", 2)
    put(lab, "Inna/c.avi", 3)
    assert plan(lab, NFC).skipped_files == (odd,)
    assert plan(lab, "Inna").skipped_files == ()


def _twins(lab: Lab, stored: str) -> tuple[int, set[Path]]:
    """Two files that are one portable path; the recording is in the database."""
    rid = known(lab, f"Sesja/{NFC}.avi", stored, 1)
    put(lab, f"Sesja/{NFD}.avi", 2)
    paths = set(lab.path("Sesja").iterdir())
    if len(paths) != 2:
        pytest.skip("the file system normalizes Unicode names")
    return rid, paths


@pytest.mark.linux_only
@pytest.mark.parametrize(("stored", "selected"), [("pending", False), ("transcribed", True)])
def test_plan_job_twins_are_skipped_unless_the_file_is_not_needed(
    lab: Lab, stored: str, selected: bool
) -> None:
    rid, paths = _twins(lab, stored)
    made = plan(lab)
    assert (len(made.skipped_files), set(made.skipped_files)) == (2, paths)
    assert ids(made.selected) == ([rid] if selected else [])
    assert made.missing == ()


@pytest.mark.linux_only
def test_plan_job_twins_of_another_session_are_not_listed(lab: Lab) -> None:
    _twins(lab, "pending")
    put(lab, "Inna/a.avi", 3)
    made = plan(lab, "Inna")
    assert (rels(made.selected), made.skipped_files) == (["Inna/a.avi"], ())
    assert len(made.report.twins) == 1


# --- progress and cancellation -------------------------------------------------------------------


def test_plan_job_forwards_the_progress_of_the_scan(lab: Lab) -> None:
    for seed in range(3):
        put(lab, f"Sesja/{seed}.avi", seed)
    calls: list[tuple[int, int]] = []
    plan(lab, progress=lambda done, total: calls.append((done, total)))
    assert [call for call in calls if call[0] > 0] == [(1, 3), (2, 3), (3, 3)]


@pytest.mark.parametrize("after", [0, 1])
def test_plan_job_cancelled_scan_writes_nothing(lab: Lab, after: int) -> None:
    known(lab, "Sesja/a.avi", "error", 10)
    for seed in range(3):
        put(lab, f"Sesja/nowy {seed}.avi", seed)
    cancel = threading.Event()

    def progress(done: int, total: int) -> None:
        if done >= after:
            cancel.set()

    if after == 0:
        cancel.set()
    before = state(lab)
    with pytest.raises(ScanCancelled):
        plan(lab, cancel=cancel, progress=progress, retry_failed=True)
    assert state(lab) == before


def test_plan_job_does_not_leave_a_transaction_open(lab: Lab) -> None:
    put(lab, "Sesja/a.avi", 1)
    plan(lab)
    assert not lab.conn.in_transaction


@pytest.mark.linux_only
@pytest.mark.parametrize("name", ["zla\\sesja", "zla\nsesja"])
def test_session_folder_with_an_unusable_name_is_skipped_and_stops_nothing(
    tmp_path: Path, name: str
) -> None:
    root = tmp_path / "zrodlo"
    media.gap_wav(root / "S1" / "a.wav", 0.2)
    bad = media.gap_wav(root / name / "b.wav", 0.2)
    folder = RootFolder(root, home=tmp_path / "home", system_dirs=())
    with closing(open_db(tmp_path / "x.db", create=True)) as conn:
        assert plan_job(conn, folder, sessions=("S1",)).skipped_files == ()
        plan = plan_job(conn, folder)
    assert [r.rel_path for r in plan.selected] == ["S1/a.wav"]
    assert plan.skipped_files == (bad,)
