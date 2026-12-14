"""Source-folder scan: fingerprint, scan, apply_scan (LLD §6.2 Scan, HLD §6.2, ADR-0025, ADR-0029).

The scan compares the recordings found under the root folder (LLD §3.2) with the
database: new, unchanged, refreshed (same content, new file info), changed (different
content of a recording with derived data: flagged only, ADR-0029), moved, missing,
NFC/NFD twins, unreadable files and name issues (LLD §3.3). `scan` reads only;
`apply_scan` writes new / refreshed / moved. Covers the invariants "interruptible"
(ScanCancelled, no partial report), "DB consistency" (scan writes nothing; changed and
missing recordings keep their data) and "portable paths" (NFC/NFD twins, case
collisions, reserved names).

Synthetic files only (seeded random bytes, a few KiB; one sparse 17 MiB file for the
sampled fingerprint). Everything lives under tmp_path; ``home`` / ``system_dirs`` of the
RootFolder are injected so the location checks never fire. Times are set explicitly
with os.utime, so nothing depends on the wall clock.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import random
import sqlite3
import sys
import threading
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db import repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo, RecordingRow, Status
from ard.core.errors import ScanCancelled
from ard.core.paths import RootFolder, find_case_collisions, validate_rel
from ard.ingest import scan as scan_mod
from ard.ingest.scan import MTIME_TOLERANCE_S, ScanReport, apply_scan, fingerprint, scan
from dbdata import (
    force_status,
    insert_chunks,
    insert_segments,
    meta_rows,
    rel,
    segment_count,
    session_names,
    snapshot,
)

MIB = 1024 * 1024
T0 = 1_700_000_000.25  # exactly representable; set on every file written
POSIX_ROOT_USER = sys.platform != "win32" and os.geteuid() == 0
DERIVED: list[Status] = ["transcribed", "done", "error"]


# --- helpers ------------------------------------------------------------------------------------


def _content(seed: int, size: int = 4096) -> bytes:
    return random.Random(seed).randbytes(size)  # noqa: S311 (test data, not crypto)


def _write(root: Path, raw: str, data: bytes, mtime: float = T0) -> Path:
    path = root.joinpath(*raw.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, (mtime, mtime))
    return path


def _ref_fingerprint(path: Path) -> str:
    """The ADR-0025 formula, written independently of the code under test."""
    size = path.stat().st_size
    h = hashlib.sha256(size.to_bytes(8, "little"))
    with path.open("rb") as f:
        if size < 16 * MIB:
            h.update(f.read())
        else:
            for i in range(16):
                f.seek(round(i * (size - MIB) / 15))
                h.update(f.read(MIB))
    return "fp2:" + h.hexdigest()


def _info(path: Path) -> FileInfo:
    st = path.stat()
    return FileInfo(
        file_size=st.st_size, file_mtime=st.st_mtime, fingerprint=_ref_fingerprint(path)
    )


def _register(
    conn: sqlite3.Connection, raw: str, info: FileInfo, status: Status = "pending"
) -> int:
    """A database recording at `raw` with `info`; with derived data for statuses past pending."""
    rid = repo.add_recording(conn, rel(raw), info)
    if status != "pending":
        insert_segments(conn, rid, ["jeden", "dwa"])
    if status == "done":
        insert_chunks(conn, rid, "pomidor")
    force_status(conn, rid, status)
    return rid


def _row_info(conn: sqlite3.Connection, rid: int) -> FileInfo:
    row = repo.get_recording(conn, rid)
    assert row is not None
    return FileInfo(row.file_size, row.file_mtime, row.fingerprint)


def _empty_besides(report: ScanReport, *keep: str) -> None:
    for field in dataclasses.fields(report):
        if field.name not in keep and field.name != "name_issues":
            assert getattr(report, field.name) == [], field.name


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "root"
    path.mkdir()
    return path


@pytest.fixture
def folder(root: Path, tmp_path: Path) -> RootFolder:
    return RootFolder(root, home=tmp_path / "home", system_dirs=())


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def no_fingerprint(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Fails any call of the module's fingerprint: unchanged files must not be read."""
    calls: list[Path] = []

    def fail(path: Path, size: int, *, cancel: object = None) -> str:
        calls.append(path)
        raise AssertionError(f"fingerprint computed for {path}")

    monkeypatch.setattr(scan_mod, "fingerprint", fail)
    return calls


def _fresh(root: Path, tmp_path: Path) -> RootFolder:
    """A new RootFolder per scan (its listing cache must not outlive a scan, LLD §3.2)."""
    return RootFolder(root, home=tmp_path / "home", system_dirs=())


# --- fingerprint (ADR-0025) ---------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1, 4096, 16 * MIB - 1])
def test_fingerprint_small_file_is_sha256_of_size_and_whole_content(
    tmp_path: Path, size: int
) -> None:
    data = _content(size, size)
    path = _write(tmp_path, "f/a.bin", data)
    expected = "fp2:" + hashlib.sha256(size.to_bytes(8, "little") + data).hexdigest()
    assert fingerprint(path, size) == expected


def test_fingerprint_has_fp2_prefix_and_lowercase_sha256_hex(tmp_path: Path) -> None:
    path = _write(tmp_path, "f/a.bin", _content(1))
    fp = fingerprint(path, 4096)
    assert fp.startswith("fp2:")
    digest = fp.removeprefix("fp2:")
    assert len(digest) == 64
    assert digest == digest.lower()
    int(digest, 16)


def _sparse(path: Path, size: int, marks: dict[int, int]) -> Path:
    """A sparse file of `size` zero bytes with single bytes set at `marks` offsets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.truncate(size)
        for offset, value in marks.items():
            f.seek(offset)
            f.write(bytes([value]))
    return path


BIG = 17 * MIB
SAMPLE_STARTS = [round(i * (BIG - MIB) / 15) for i in range(16)]
# Bytes inside samples (start, middle, last byte of several samples)
IN_SAMPLE = [SAMPLE_STARTS[0], SAMPLE_STARTS[7] + MIB // 2, SAMPLE_STARTS[15] + MIB - 1]
# Byte in the gap between sample 0 (ends at 1 MiB) and sample 1 (starts at 1118481)
IN_GAP = MIB + 100
BASE_MARKS = {SAMPLE_STARTS[i] + 17: i + 1 for i in range(16)}


@pytest.mark.parametrize("size", [16 * MIB, BIG])
def test_fingerprint_large_file_is_sha256_of_size_and_16_samples(tmp_path: Path, size: int) -> None:
    path = _sparse(
        tmp_path / "f" / "big.bin", size, {o: v for o, v in BASE_MARKS.items() if o < size}
    )
    assert fingerprint(path, size) == _ref_fingerprint(path)


@pytest.mark.parametrize("offset", IN_SAMPLE)
def test_fingerprint_large_file_differs_when_a_sampled_byte_differs(
    tmp_path: Path, offset: int
) -> None:
    a = _sparse(tmp_path / "a" / "big.bin", BIG, BASE_MARKS)
    b = _sparse(tmp_path / "b" / "big.bin", BIG, {**BASE_MARKS, offset: 0xEE})
    assert fingerprint(a, BIG) != fingerprint(b, BIG)


def test_fingerprint_large_file_ignores_bytes_between_samples(tmp_path: Path) -> None:
    a = _sparse(tmp_path / "a" / "big.bin", BIG, BASE_MARKS)
    b = _sparse(tmp_path / "b" / "big.bin", BIG, {**BASE_MARKS, IN_GAP: 0xEE})
    assert fingerprint(a, BIG) == fingerprint(b, BIG)


def test_fingerprint_same_content_in_two_files_is_equal(tmp_path: Path) -> None:
    data = _content(5)
    a = _write(tmp_path, "x/pierwszy.avi", data)
    b = _write(tmp_path, "y/drugi ąę.avi", data, mtime=T0 + 500)
    assert fingerprint(a, len(data)) == fingerprint(b, len(data))


def test_fingerprint_small_file_differs_when_one_byte_differs(tmp_path: Path) -> None:
    data = _content(6)
    changed = bytearray(data)
    changed[2000] ^= 0xFF
    a = _write(tmp_path, "x/a.avi", data)
    b = _write(tmp_path, "x/b.avi", bytes(changed))
    assert fingerprint(a, len(data)) != fingerprint(b, len(data))


def test_fingerprint_with_cancel_set_raises_scan_cancelled(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "f" / "big.bin", BIG, BASE_MARKS)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ScanCancelled):
        fingerprint(path, BIG, cancel=cancel)


def test_fingerprint_of_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        fingerprint(tmp_path / "brak.avi", 10)


# --- scan: folder problems ----------------------------------------------------------------------


def test_scan_root_with_problems_returns_only_problems(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    _write(root, "luźne.avi", _content(1))
    _write(root, "Sesja A/wykład.avi", _content(2))
    _register(conn, "Sesja B/zniknięte.avi", FileInfo(10, T0, "fp2:" + "0" * 64))
    report = scan(folder, conn)
    assert [p.kind for p in report.problems] == ["recordings_in_root"]
    _empty_besides(report, "problems")
    assert report.name_issues == []


def test_scan_missing_root_returns_missing_problem(
    tmp_path: Path, conn: sqlite3.Connection
) -> None:
    folder = RootFolder(tmp_path / "brak", home=tmp_path / "home", system_dirs=())
    report = scan(folder, conn)
    assert [p.kind for p in report.problems] == ["missing"]
    _empty_besides(report, "problems")


# --- scan: new files ----------------------------------------------------------------------------


def test_scan_reports_new_files_with_file_info(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    a = _write(root, "Sesja Ż/wykład 1.avi", _content(1))
    b = _write(root, "Sesja Ż/część/nagranie.mp4", _content(2, 3000), mtime=T0 + 7)
    c = _write(root, "Ćwiczenia/zajęcia.mkv", _content(3, 100))
    _write(root, "Ćwiczenia/notatki.txt", b"not a recording")
    report = scan(folder, conn)
    assert report.problems == []
    assert dict(report.new) == {
        "Sesja Ż/wykład 1.avi": _info(a),
        "Sesja Ż/część/nagranie.mp4": _info(b),
        "Ćwiczenia/zajęcia.mkv": _info(c),
    }
    assert len(report.new) == 3
    _empty_besides(report, "new")


def test_scan_new_file_info_uses_stat_size_and_mtime(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/a.avi", _content(4, 1234), mtime=T0 + 42)
    report = scan(folder, conn)
    ((_, info),) = report.new
    assert (info.file_size, info.file_mtime) == (1234, path.stat().st_mtime)


# --- scan: unchanged (nothing read) -------------------------------------------------------------


def test_scan_after_apply_reports_every_file_unchanged(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _write(root, "Sesja A/jeden.avi", _content(1))
    _write(root, "Sesja B/dwa.avi", _content(2))
    apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    ids = sorted(r.id for r in repo.list_recordings(conn))
    report = scan(_fresh(root, tmp_path), conn)
    assert sorted(report.unchanged) == ids
    _empty_besides(report, "unchanged")


@pytest.mark.parametrize("delta", [0.0, 1.5, -1.5, MTIME_TOLERANCE_S, -MTIME_TOLERANCE_S])
def test_scan_same_size_mtime_within_tolerance_and_fp2_is_unchanged_without_reading(
    root: Path,
    folder: RootFolder,
    conn: sqlite3.Connection,
    no_fingerprint: list[Path],
    delta: float,
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    info = _info(path)
    rid = _register(
        conn, "Sesja/a.avi", dataclasses.replace(info, file_mtime=info.file_mtime + delta)
    )
    report = scan(folder, conn)
    assert report.unchanged == [rid]
    _empty_besides(report, "unchanged")
    assert no_fingerprint == []


@pytest.mark.skipif(sys.platform == "win32" or POSIX_ROOT_USER, reason="needs POSIX permissions")
def test_scan_unchanged_file_is_not_opened(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path))
    path.chmod(0)
    try:
        report = scan(folder, conn)
    finally:
        path.chmod(0o644)
    assert report.unchanged == [rid]
    assert report.unreadable == []


def test_scan_same_size_and_mtime_with_fp2_is_unchanged_even_if_content_differs(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, no_fingerprint: list[Path]
) -> None:
    # By design (ADR-0025) equal size + mtime means nothing is read.
    _write(root, "Sesja/a.avi", _content(1))
    other = _write(root, "Inne/b.avi", _content(2))
    rid = _register(conn, "Sesja/a.avi", _info(other))
    other.unlink()
    report = scan(folder, conn)
    assert report.unchanged == [rid]


# --- scan: refreshed ----------------------------------------------------------------------------


@pytest.mark.parametrize("delta", [3.0, -3.0])
@pytest.mark.parametrize("status", ["pending", *DERIVED])
def test_scan_mtime_beyond_tolerance_same_content_is_refreshed(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, delta: float, status: Status
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    stored = _info(path)
    rid = _register(conn, "Sesja/a.avi", stored, status)
    os.utime(path, (T0 + delta, T0 + delta))
    report = scan(folder, conn)
    assert report.refreshed == [(rid, _info(path))]
    _empty_besides(report, "refreshed")


def test_apply_scan_refreshed_stores_new_mtime_and_keeps_status_and_segments(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), "done")
    os.utime(path, (T0 + 3.0, T0 + 3.0))
    apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert row.file_mtime == path.stat().st_mtime
    assert row.status == "done"
    assert segment_count(conn, rid) == 2
    assert scan(_fresh(root, tmp_path), conn).unchanged == [rid]


@pytest.mark.parametrize("status", ["pending", *DERIVED])
def test_scan_old_format_fingerprint_with_same_size_and_mtime_is_refreshed_with_fp2(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, status: Status
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    info = _info(path)
    rid = _register(
        conn, "Sesja/a.avi", dataclasses.replace(info, fingerprint="9f86d081884c7d65"), status
    )
    report = scan(folder, conn)
    assert report.refreshed == [(rid, info)]
    assert report.refreshed[0][1].fingerprint.startswith("fp2:")
    _empty_besides(report, "refreshed")


def test_scan_pending_recording_with_changed_content_is_refreshed(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), "pending")
    _write(root, "Sesja/a.avi", _content(99), mtime=T0 + 10)
    report = scan(folder, conn)
    assert report.refreshed == [(rid, _info(path))]
    _empty_besides(report, "refreshed")


def test_apply_scan_pending_changed_content_stores_new_file_info(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), "pending")
    _write(root, "Sesja/a.avi", _content(99, 5000), mtime=T0 + 10)
    apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    assert _row_info(conn, rid) == _info(path)


# --- scan: changed (flagged only, ADR-0029) -----------------------------------------------------


@pytest.mark.parametrize("new_size", [4096, 5000])
@pytest.mark.parametrize("status", DERIVED)
def test_scan_recording_with_derived_data_and_changed_content_is_changed(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, status: Status, new_size: int
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), status)
    _write(root, "Sesja/a.avi", _content(99, new_size), mtime=T0 + 10)
    report = scan(folder, conn)
    assert report.changed == [(rid, _info(path))]
    _empty_besides(report, "changed")


@pytest.mark.parametrize("status", DERIVED)
def test_apply_scan_does_not_write_changed_recording(
    root: Path, tmp_path: Path, conn: sqlite3.Connection, status: Status
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), status)
    _write(root, "Sesja/a.avi", _content(99), mtime=T0 + 10)
    report = scan(_fresh(root, tmp_path), conn)
    before = snapshot(conn)
    assert apply_scan(conn, report) == 0
    assert snapshot(conn) == before
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert row.status == status
    assert segment_count(conn, rid) == 2


@pytest.mark.parametrize("status", DERIVED)
def test_scan_changed_recording_stays_changed_on_next_scan(
    root: Path, tmp_path: Path, conn: sqlite3.Connection, status: Status
) -> None:
    path = _write(root, "Sesja/a.avi", _content(1))
    rid = _register(conn, "Sesja/a.avi", _info(path), status)
    _write(root, "Sesja/a.avi", _content(99), mtime=T0 + 10)
    apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    assert scan(_fresh(root, tmp_path), conn).changed == [(rid, _info(path))]


# --- scan: moved --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Sesja A/stary.avi", "Sesja A/nowy.avi"),
        ("Sesja A/stary.avi", "Sesja A/podfolder/stary.avi"),
        ("Sesja A/stary.avi", "Sesja B/przeniesiony ż.avi"),
    ],
    ids=["rename", "into-subfolder", "across-sessions"],
)
def test_scan_same_content_under_new_path_is_moved(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, old: str, new: str
) -> None:
    data = _content(1)
    original = _write(root, old, data)
    rid = _register(conn, old, _info(original), "done")
    original.unlink()
    path = _write(root, new, data)
    report = scan(folder, conn)
    assert report.moved == [(rid, new, _info(path))]
    _empty_besides(report, "moved")


def test_scan_moved_file_with_new_mtime_is_moved_with_new_info(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    rid = _register(conn, "Sesja A/stary.avi", _info(_write(root, "Sesja A/stary.avi", data)))
    (root / "Sesja A" / "stary.avi").unlink()
    path = _write(root, "Sesja B/nowy.avi", data, mtime=T0 + 3600)
    assert scan(folder, conn).moved == [(rid, "Sesja B/nowy.avi", _info(path))]


@pytest.mark.parametrize("status", ["pending", *DERIVED])
def test_apply_scan_moved_updates_path_and_session_and_keeps_status_and_segments(
    root: Path, tmp_path: Path, conn: sqlite3.Connection, status: Status
) -> None:
    data = _content(1)
    original = _write(root, "Sesja A/stary.avi", data)
    rid = _register(conn, "Sesja A/stary.avi", _info(original), status)
    segments_before = segment_count(conn, rid)
    original.unlink()
    path = _write(root, "Sesja B/nowy.avi", data, mtime=T0 + 60)
    written = apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    assert written > 0
    row = repo.get_recording(conn, rid)
    assert row is not None
    assert (row.rel_path, row.status) == ("Sesja B/nowy.avi", status)
    assert FileInfo(row.file_size, row.file_mtime, row.fingerprint) == _info(path)
    assert segment_count(conn, rid) == segments_before
    assert session_names(conn) == ["Sesja B"]
    assert scan(_fresh(root, tmp_path), conn).unchanged == [rid]


def test_scan_two_identical_candidates_for_one_new_file_is_not_guessed(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    path = _write(root, "Sesja/nowy.avi", data)
    info = _info(path)
    a = _register(conn, "Sesja/kopia 1.avi", info, "done")
    b = _register(conn, "Sesja/kopia 2.avi", info, "done")
    report = scan(folder, conn)
    assert report.moved == []
    assert report.new == [("Sesja/nowy.avi", info)]
    assert sorted(report.missing) == sorted([a, b])


def test_scan_two_identical_new_files_for_one_candidate_is_not_guessed(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    p1 = _write(root, "Sesja/nowy 1.avi", data)
    p2 = _write(root, "Sesja B/nowy 2.avi", data)
    rid = _register(conn, "Sesja/stary.avi", _info(p1), "done")
    report = scan(folder, conn)
    assert report.moved == []
    assert dict(report.new) == {"Sesja/nowy 1.avi": _info(p1), "Sesja B/nowy 2.avi": _info(p2)}
    assert report.missing == [rid]


def test_scan_copy_of_a_present_recording_is_new_not_moved(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    original = _write(root, "Sesja/oryginał.avi", data)
    rid = _register(conn, "Sesja/oryginał.avi", _info(original), "done")
    copy = _write(root, "Sesja/kopia.avi", data)
    report = scan(folder, conn)
    assert report.unchanged == [rid]
    assert report.new == [("Sesja/kopia.avi", _info(copy))]
    assert report.moved == []


def test_scan_new_file_with_other_content_than_missing_recording_is_new_and_missing(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    old = _write(root, "Sesja/stary.avi", _content(1))
    rid = _register(conn, "Sesja/stary.avi", _info(old), "done")
    old.unlink()
    path = _write(root, "Sesja/nowy.avi", _content(2))
    report = scan(folder, conn)
    assert report.new == [("Sesja/nowy.avi", _info(path))]
    assert report.missing == [rid]
    assert report.moved == []


# --- scan: missing ------------------------------------------------------------------------------


def test_scan_deleted_file_is_missing(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    keep = _write(root, "Sesja/zostaje.avi", _content(1))
    gone = _write(root, "Sesja/usunięty.avi", _content(2))
    kept_id = _register(conn, "Sesja/zostaje.avi", _info(keep))
    gone_id = _register(conn, "Sesja/usunięty.avi", _info(gone), "done")
    gone.unlink()
    report = scan(folder, conn)
    assert report.missing == [gone_id]
    assert report.unchanged == [kept_id]


def test_apply_scan_keeps_missing_recording_and_its_data(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _write(root, "Sesja/zostaje.avi", _content(1))
    gone = _write(root, "Sesja/usunięty.avi", _content(2))
    _register(conn, "Sesja/zostaje.avi", _info(root / "Sesja" / "zostaje.avi"))
    gone_id = _register(conn, "Sesja/usunięty.avi", _info(gone), "done")
    gone.unlink()
    report = scan(_fresh(root, tmp_path), conn)
    before = snapshot(conn)
    assert apply_scan(conn, report) == 0
    assert snapshot(conn) == before
    row = repo.get_recording(conn, gone_id)
    assert row is not None and row.status == "done"


# --- scan: NFC/NFD twins (Linux file systems can hold both) -------------------------------------

NFC_NAME = unicodedata.normalize("NFC", "Zażółć gęślą.avi")
NFD_NAME = unicodedata.normalize("NFD", NFC_NAME)


def _twins(root: Path) -> tuple[Path, Path]:
    session = root / "Sesja"
    session.mkdir(parents=True, exist_ok=True)
    nfc = _write(root, f"Sesja/{NFC_NAME}", _content(1))
    nfd = _write(root, f"Sesja/{NFD_NAME}", _content(2))
    if len(list(session.iterdir())) != 2:
        pytest.skip("file system normalizes Unicode names; NFC/NFD twins cannot exist")
    return nfc, nfd


@pytest.mark.linux_only
def test_scan_nfc_nfd_twins_are_reported_and_skipped(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    nfc, nfd = _twins(root)
    other = _write(root, "Sesja/inne.avi", _content(3))
    report = scan(folder, conn)
    assert [frozenset(t) for t in report.twins] == [frozenset({nfc, nfd})]
    assert all(len(t) == 2 for t in report.twins)
    assert report.new == [("Sesja/inne.avi", _info(other))]


@pytest.mark.linux_only
def test_scan_twins_of_a_database_rel_are_not_missing(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    nfc, nfd = _twins(root)
    rid = _register(conn, f"Sesja/{NFC_NAME}", _info(nfc), "done")
    report = scan(folder, conn)
    assert [frozenset(t) for t in report.twins] == [frozenset({nfc, nfd})]
    assert rid not in report.missing
    _empty_besides(report, "twins")


@pytest.mark.linux_only
def test_apply_scan_writes_nothing_for_twins(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _twins(root)
    report = scan(_fresh(root, tmp_path), conn)
    before = snapshot(conn)
    assert apply_scan(conn, report) == 0
    assert snapshot(conn) == before


# --- scan: unreadable files ---------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32" or POSIX_ROOT_USER, reason="needs POSIX permissions")
def test_scan_unreadable_new_file_is_reported_and_skipped(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    locked = _write(root, "Sesja/zablokowany.avi", _content(1))
    ok = _write(root, "Sesja/dobry.avi", _content(2))
    locked.chmod(0)
    try:
        report = scan(folder, conn)
    finally:
        locked.chmod(0o644)
    assert [p for p, _ in report.unreadable] == [locked]
    assert all(isinstance(msg, str) and msg for _, msg in report.unreadable)
    assert report.new == [("Sesja/dobry.avi", _info(ok))]


@pytest.mark.skipif(sys.platform == "win32" or POSIX_ROOT_USER, reason="needs POSIX permissions")
def test_apply_scan_writes_nothing_for_unreadable_file(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    locked = _write(root, "Sesja/zablokowany.avi", _content(1))
    locked.chmod(0)
    try:
        report = scan(_fresh(root, tmp_path), conn)
    finally:
        locked.chmod(0o644)
    assert apply_scan(conn, report) == 0
    assert repo.list_recordings(conn) == []


# --- scan: name issues (LLD §3.3) ---------------------------------------------------------------


def test_scan_reports_reserved_name_and_still_lists_file_as_new(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "Sesja/con.avi", _content(1))
    report = scan(folder, conn)
    assert ("Sesja/con.avi", "reserved_name") in {(i.rel, i.kind) for i in report.name_issues}
    assert report.new == [("Sesja/con.avi", _info(path))]


def test_scan_name_issues_equal_validate_rel_plus_case_collisions_sorted_by_rel(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    raws = ["Sesja/con.avi", "Sesja/a.avi", "Sesja/A.avi", "Inna/nul.mp4", "Inna/zwykły.avi"]
    for i, raw in enumerate(raws):
        _write(root, raw, _content(i))
    if len(list((root / "Sesja").iterdir())) != 3:
        pytest.skip("case-insensitive file system; a case collision cannot be created")
    report = scan(folder, conn)
    rels = [rel(r) for r in raws]
    expected = [i for r in rels for i in validate_rel(r, root)] + find_case_collisions(rels)
    key = lambda i: (i.rel, i.kind, i.detail)  # noqa: E731
    assert sorted(report.name_issues, key=key) == sorted(expected, key=key)
    assert [i.rel for i in report.name_issues] == sorted(i.rel for i in report.name_issues)
    assert {(i.rel, i.kind) for i in report.name_issues} >= {
        ("Sesja/a.avi", "case_collision"),
        ("Sesja/A.avi", "case_collision"),
        ("Sesja/con.avi", "reserved_name"),
        ("Inna/nul.mp4", "reserved_name"),
    }


def test_scan_without_name_problems_has_no_name_issues(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    _write(root, "Sesja/wykład.avi", _content(1))
    assert scan(folder, conn).name_issues == []


# --- scan: progress and cancellation ------------------------------------------------------------


def test_scan_calls_progress_per_file_with_total_of_files_found(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    known = _write(root, "Sesja A/znany.avi", _content(1))
    _register(conn, "Sesja A/znany.avi", _info(known))
    _write(root, "Sesja A/nowy.avi", _content(2))
    _write(root, "Sesja B/inny.mp3", _content(3))
    calls: list[tuple[int, int]] = []
    scan(folder, conn, progress=lambda done, total: calls.append((done, total)))
    assert {total for _, total in calls} == {3}
    assert [c for c in calls if c[0] > 0] == [(1, 3), (2, 3), (3, 3)]


def test_scan_with_cancel_set_raises_scan_cancelled(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    _write(root, "Sesja/a.avi", _content(1))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ScanCancelled):
        scan(folder, conn, cancel=cancel)


def test_scan_cancelled_during_scan_raises_and_writes_nothing(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    for i in range(4):
        _write(root, f"Sesja/plik {i}.avi", _content(i))
    cancel = threading.Event()
    seen: list[tuple[int, int]] = []

    def progress(done: int, total: int) -> None:
        seen.append((done, total))
        if done >= 1:
            cancel.set()

    before = snapshot(conn)
    with pytest.raises(ScanCancelled):
        scan(folder, conn, cancel=cancel, progress=progress)
    assert max(d for d, _ in seen) < 4
    assert snapshot(conn) == before


# --- scan is read-only --------------------------------------------------------------------------


def test_scan_writes_nothing_to_the_database(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    unchanged = _write(root, "Sesja A/bez zmian.avi", _content(1))
    _register(conn, "Sesja A/bez zmian.avi", _info(unchanged), "done")
    touched = _write(root, "Sesja A/dotknięty.avi", _content(2))
    _register(conn, "Sesja A/dotknięty.avi", _info(touched), "done")
    os.utime(touched, (T0 + 100, T0 + 100))
    changed = _write(root, "Sesja A/zmieniony.avi", _content(3))
    _register(conn, "Sesja A/zmieniony.avi", _info(changed), "transcribed")
    _write(root, "Sesja A/zmieniony.avi", _content(33), mtime=T0 + 5)
    moved = _write(root, "Sesja A/przed.avi", _content(4))
    _register(conn, "Sesja A/przed.avi", _info(moved))
    moved.rename(root / "Sesja A" / "po.avi")
    _register(conn, "Sesja B/brak.avi", FileInfo(1, T0, "fp2:" + "1" * 64), "done")
    _write(root, "Sesja C/nowy.avi", _content(5))
    before, before_meta, changes = snapshot(conn), meta_rows(conn), conn.total_changes
    report = scan(folder, conn)
    assert (snapshot(conn), meta_rows(conn), conn.total_changes) == (before, before_meta, changes)
    assert not conn.in_transaction
    assert (len(report.unchanged), len(report.refreshed), len(report.changed)) == (1, 1, 1)
    assert (len(report.moved), len(report.missing), len(report.new)) == (1, 1, 1)


# --- apply_scan ---------------------------------------------------------------------------------


def test_apply_scan_adds_new_files_as_pending_with_reported_info(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    a = _write(root, "Sesja Ż/wykład.avi", _content(1))
    b = _write(root, "Ćwiczenia/zajęcia.mp4", _content(2))
    assert apply_scan(conn, scan(_fresh(root, tmp_path), conn)) == 2
    rows: dict[str, RecordingRow] = {r.rel_path: r for r in repo.list_recordings(conn)}
    assert set(rows) == {"Sesja Ż/wykład.avi", "Ćwiczenia/zajęcia.mp4"}
    assert {r.status for r in rows.values()} == {"pending"}
    assert _row_info(conn, rows["Sesja Ż/wykład.avi"].id) == _info(a)
    assert _row_info(conn, rows["Ćwiczenia/zajęcia.mp4"].id) == _info(b)
    assert session_names(conn) == ["Sesja Ż", "Ćwiczenia"]


def test_apply_scan_returns_count_of_new_and_refreshed_rows(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    touched = _write(root, "Sesja/dotknięty.avi", _content(1))
    _register(conn, "Sesja/dotknięty.avi", _info(touched), "done")
    os.utime(touched, (T0 + 100, T0 + 100))
    _write(root, "Sesja/nowy 1.avi", _content(2))
    _write(root, "Sesja/nowy 2.avi", _content(3))
    assert apply_scan(conn, scan(_fresh(root, tmp_path), conn)) == 3


def test_apply_scan_of_report_with_problems_writes_nothing(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _write(root, "luźne.avi", _content(1))
    _write(root, "Sesja/a.avi", _content(2))
    report = scan(_fresh(root, tmp_path), conn)
    assert apply_scan(conn, report) == 0
    assert repo.list_recordings(conn) == []


def _mixed_tree(root: Path, conn: sqlite3.Connection) -> None:
    touched = _write(root, "Sesja A/dotknięty.avi", _content(1))
    _register(conn, "Sesja A/dotknięty.avi", _info(touched), "done")
    os.utime(touched, (T0 + 100, T0 + 100))
    moved = _write(root, "Sesja A/przed.avi", _content(2))
    _register(conn, "Sesja A/przed.avi", _info(moved), "transcribed")
    (root / "Sesja B").mkdir()
    moved.rename(root / "Sesja B" / "po.avi")
    _write(root, "Sesja C/nowy.avi", _content(3))


def test_apply_scan_same_report_twice_writes_nothing_the_second_time(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _mixed_tree(root, conn)
    report = scan(_fresh(root, tmp_path), conn)
    assert apply_scan(conn, report) > 0
    after_first = snapshot(conn)
    assert apply_scan(conn, report) == 0
    assert snapshot(conn) == after_first


def test_scan_and_apply_after_apply_writes_nothing(
    root: Path, tmp_path: Path, conn: sqlite3.Connection
) -> None:
    _mixed_tree(root, conn)
    apply_scan(conn, scan(_fresh(root, tmp_path), conn))
    after_first = snapshot(conn)
    report = scan(_fresh(root, tmp_path), conn)
    assert apply_scan(conn, report) == 0
    assert snapshot(conn) == after_first
    assert len(report.unchanged) == 3
    _empty_besides(report, "unchanged")


# --- review findings (M2 S4): bad names, stale reports, stale listings, unlisted folders ---------


@pytest.mark.linux_only
@pytest.mark.parametrize(
    "name", [b"a\\b.mp4", b"z\nlinia.mp4", b"\xff\xfe.mp4"], ids=["backslash", "newline", "bytes"]
)
def test_scan_file_with_unrepresentable_name_is_unreadable_and_scan_goes_on(
    root: Path, folder: RootFolder, conn: sqlite3.Connection, name: bytes
) -> None:
    good = _write(root, "S1/dobry.avi", _content(1))
    session = os.fsencode(root / "S1")
    bad = os.fsdecode(os.path.join(session, name))  # noqa: PTH118 (bytes path)
    Path(bad).write_bytes(_content(2))
    report = scan(folder, conn)
    assert [r for r, _ in report.new] == [rel("S1/dobry.avi")]
    assert [p for p, _ in report.unreadable] == [Path(bad)]
    assert good.exists()
    assert apply_scan(conn, report) == 1


def test_apply_stale_refreshed_entry_does_not_overwrite_indexed_recording(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "S1/a.avi", _content(1))
    old = FileInfo(4096, T0 - 100, "fp2:" + "0" * 64)
    rid = _register(conn, "S1/a.avi", old)  # pending, content on disk differs
    report = scan(folder, conn)
    assert [r for r, _ in report.refreshed] == [rid]
    insert_segments(conn, rid, ["jeden"])  # the recording is processed meanwhile
    force_status(conn, rid, "done")
    assert apply_scan(conn, report) == 0
    assert _row_info(conn, rid) == old
    assert path.exists()


def test_scan_twice_with_the_same_root_folder_sees_a_rename(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    path = _write(root, "S1/a.avi", _content(1))
    apply_scan(conn, scan(folder, conn))
    rid = repo.find_recording(conn, rel("S1/a.avi"))
    assert rid is not None
    path.rename(root / "S1" / "b.avi")
    report = scan(folder, conn)
    assert [(i, r) for i, r, _ in report.moved] == [(rid.id, rel("S1/b.avi"))]
    assert report.unreadable == []
    assert report.missing == []


@pytest.mark.skipif(sys.platform == "win32" or POSIX_ROOT_USER, reason="needs POSIX permissions")
def test_unlisted_subfolder_is_unreadable_and_its_recordings_are_not_missing_or_moved(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    _write(root, "S1/x.avi", _content(9))
    _write(root, "S1/sub/a.avi", data)
    apply_scan(conn, scan(folder, conn))
    _write(root, "S2/kopia.avi", data)  # an identical copy elsewhere
    sub = root / "S1" / "sub"
    sub.chmod(0)
    try:
        report = scan(RootFolder(root, home=root.parent / "home", system_dirs=()), conn)
    finally:
        sub.chmod(0o755)
    assert [p for p, _ in report.unreadable] == [sub]
    assert report.missing == []
    assert report.moved == []
    assert [r for r, _ in report.new] == [rel("S2/kopia.avi")]


def test_apply_stale_move_onto_a_taken_path_is_skipped(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    data = _content(1)
    rid = _register(conn, "S1/a.avi", _info(_write(root, "S1/a.avi", data)), "done")
    (root / "S1" / "a.avi").rename(root / "S1" / "b.avi")
    report = scan(folder, conn)
    assert [r for _, r, _ in report.moved] == [rel("S1/b.avi")]
    other = repo.add_recording(conn, rel("S1/b.avi"), FileInfo(1, T0, "fp2:" + "1" * 64))
    assert apply_scan(conn, report) == 0
    row = repo.get_recording(conn, rid)
    assert row is not None and row.rel_path == rel("S1/a.avi")
    assert repo.get_recording(conn, other) is not None


@pytest.mark.skipif(sys.platform == "win32" or POSIX_ROOT_USER, reason="needs POSIX permissions")
def test_unlisted_session_hides_no_missing_recording_of_another_session(
    root: Path, folder: RootFolder, conn: sqlite3.Connection
) -> None:
    _write(root, "S1/jest.avi", _content(1))
    _write(root, "S2/ukryte.avi", _content(2))
    apply_scan(conn, scan(folder, conn))
    gone = repo.add_recording(conn, rel("S1/brak.avi"), FileInfo(1, T0, "fp2:" + "1" * 64))
    locked = root / "S2"
    locked.chmod(0)
    try:
        report = scan(folder, conn)
    finally:
        locked.chmod(0o755)
    assert report.missing == [gone]
