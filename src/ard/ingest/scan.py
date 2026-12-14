"""Source folder scan; LLD §6.2 (HLD §6.2, ADR-0025, ADR-0029)."""

from __future__ import annotations

import hashlib
import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ard.core.db import repo
from ard.core.db.types import FileInfo, RecordingRow
from ard.core.errors import ScanCancelled
from ard.core.paths import (
    FolderProblem,
    InvalidRelPath,
    NameIssue,
    RelPath,
    RootFolder,
    find_case_collisions,
    validate_rel,
)

__all__ = [
    "MTIME_TOLERANCE_S",
    "CancelFlag",
    "ScanCancelled",
    "ScanReport",
    "apply_scan",
    "fingerprint",
    "scan",
    "session_of_path",
]

MTIME_TOLERANCE_S = 2.0  # FAT/exFAT store modification times in 2 s steps
FP_PREFIX = "fp2:"
_SAMPLE = 1024 * 1024
_SAMPLES = 16
_WITH_DERIVED = frozenset({"transcribed", "done", "error"})


class CancelFlag(Protocol):
    """``threading.Event`` or ``multiprocessing.Event``."""

    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class ScanReport:
    problems: list[FolderProblem]
    new: list[tuple[RelPath, FileInfo]]
    unchanged: list[int]
    refreshed: list[tuple[int, FileInfo]]
    changed: list[tuple[int, FileInfo]]
    moved: list[tuple[int, RelPath, FileInfo]]
    missing: list[int]
    twins: list[tuple[Path, ...]]
    unreadable: list[tuple[Path, str]]
    name_issues: list[NameIssue]


def _check(cancel: CancelFlag | None) -> None:
    if cancel is not None and cancel.is_set():
        raise ScanCancelled("scan cancelled")


def fingerprint(path: Path, size: int, *, cancel: CancelFlag | None = None) -> str:
    """SHA-256 of the size and 16 evenly spread 1 MiB samples (whole file below 16 MiB)."""
    h = hashlib.sha256(size.to_bytes(8, "little"))
    with path.open("rb") as f:
        if size < _SAMPLES * _SAMPLE:
            _check(cancel)
            while chunk := f.read(_SAMPLE):
                h.update(chunk)
        else:
            span = size - _SAMPLE
            for i in range(_SAMPLES):
                _check(cancel)
                f.seek(round(i * span / (_SAMPLES - 1)))
                h.update(f.read(_SAMPLE))
    return FP_PREFIX + h.hexdigest()


def _empty(problems: list[FolderProblem]) -> ScanReport:
    return ScanReport(problems, [], [], [], [], [], [], [], [], [])


def scan(
    root: RootFolder,
    conn: sqlite3.Connection,
    *,
    cancel: CancelFlag | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> ScanReport:
    """Compare the source folder with the database; reads only (LLD §6.2)."""
    root.invalidate()  # a reused RootFolder must not serve listings from an earlier scan
    problems = root.problems()
    if problems:
        return _empty(problems)
    _check(cancel)
    by_rel: dict[RelPath, list[Path]] = defaultdict(list)
    bad_names: list[tuple[Path, str]] = []
    for session_dir in root.session_dirs():
        for path in root.recordings(session_dir):
            try:
                rel = root.to_rel(path)
                rel.encode("utf-8")  # undecodable bytes in a name (surrogate escapes)
            except (InvalidRelPath, UnicodeError) as exc:
                bad_names.append((path, f"unrepresentable name: {exc}"))
                continue
            by_rel[rel].append(path)
    unlisted = root.unlisted()
    unlisted_rels = [_rel_or_none(root, d) for d in unlisted]
    twins = [tuple(paths) for rel, paths in sorted(by_rel.items()) if len(paths) > 1]
    twin_rels = {rel for rel, paths in by_rel.items() if len(paths) > 1}
    files = {rel: paths[0] for rel, paths in by_rel.items() if len(paths) == 1}

    stored: dict[RelPath, RecordingRow] = {r.rel_path: r for r in repo.list_recordings(conn)}
    new_files: list[tuple[RelPath, FileInfo]] = []
    unchanged: list[int] = []
    refreshed: list[tuple[int, FileInfo]] = []
    changed: list[tuple[int, FileInfo]] = []
    unreadable: list[tuple[Path, str]] = list(bad_names)
    unreadable += [(d, "folder could not be listed") for d in unlisted]
    unreadable_rels: set[RelPath] = set()
    total = len(files)
    for done, rel in enumerate(sorted(files), start=1):
        _check(cancel)
        path = files[rel]
        try:
            st = path.stat()
            row = stored.get(rel)
            if row is not None and _same_file_info(row, st.st_size, st.st_mtime):
                unchanged.append(row.id)
            else:
                fp = fingerprint(path, st.st_size, cancel=cancel)
                info = FileInfo(file_size=st.st_size, file_mtime=st.st_mtime, fingerprint=fp)
                if row is None:
                    new_files.append((rel, info))
                elif (
                    fp == row.fingerprint
                    or row.status not in _WITH_DERIVED
                    or _old_format_same_file(row, st.st_size, st.st_mtime)
                ):
                    refreshed.append((row.id, info))
                else:
                    changed.append((row.id, info))
        except OSError as exc:
            unreadable.append((path, str(exc)))
            unreadable_rels.add(rel)
        if progress is not None:
            progress(done, total)

    found = set(files) | twin_rels | unreadable_rels
    candidates = [
        r for rel, r in stored.items() if rel not in found and not _under_any(rel, unlisted_rels)
    ]
    new, moved, missing = _match_moves(new_files, candidates)
    rels = sorted(by_rel)
    issues = [i for rel in rels for i in validate_rel(rel, root.path)]
    issues += find_case_collisions(rels)
    issues.sort(key=lambda i: i.rel)
    return ScanReport(
        problems=[],
        new=new,
        unchanged=unchanged,
        refreshed=refreshed,
        changed=changed,
        moved=moved,
        missing=missing,
        twins=twins,
        unreadable=unreadable,
        name_issues=issues,
    )


def session_of_path(root: RootFolder, path: Path) -> str | None:
    """The session of any path below the source folder, also one that has no RelPath."""
    try:
        parts = path.relative_to(root.path).parts
    except ValueError:
        return None
    return unicodedata.normalize("NFC", parts[0]) if parts else None


def _rel_or_none(root: RootFolder, folder: Path) -> RelPath | None:
    if folder.parent == root.path:  # a whole session; a RelPath needs a file below it
        name = session_of_path(root, folder)
        return None if name is None else RelPath(name)
    try:
        return root.to_rel(folder)
    except (InvalidRelPath, UnicodeError):
        return None


def _under_any(rel: RelPath, folders: list[RelPath | None]) -> bool:
    """True when ``rel`` lies in a folder that could not be listed (unknown names: always)."""
    return any(f is None or rel.startswith(f + "/") for f in folders)


def _same_file_info(row: RecordingRow, size: int, mtime: float) -> bool:
    return (
        row.file_size == size
        and abs(row.file_mtime - mtime) <= MTIME_TOLERANCE_S
        and row.fingerprint.startswith(FP_PREFIX)
    )


def _old_format_same_file(row: RecordingRow, size: int, mtime: float) -> bool:
    """A fingerprint from before schema 2 cannot be compared: equal size and mtime decide."""
    return (
        not row.fingerprint.startswith(FP_PREFIX)
        and row.file_size == size
        and abs(row.file_mtime - mtime) <= MTIME_TOLERANCE_S
    )


def _match_moves(
    new_files: list[tuple[RelPath, FileInfo]], candidates: list[RecordingRow]
) -> tuple[list[tuple[RelPath, FileInfo]], list[tuple[int, RelPath, FileInfo]], list[int]]:
    def key_of(size: int, fp: str) -> tuple[int, str]:
        return (size, fp)

    by_key_old: dict[tuple[int, str], list[RecordingRow]] = defaultdict(list)
    for row in candidates:
        by_key_old[key_of(row.file_size, row.fingerprint)].append(row)
    by_key_new: dict[tuple[int, str], list[tuple[RelPath, FileInfo]]] = defaultdict(list)
    for rel, info in new_files:
        by_key_new[key_of(info.file_size, info.fingerprint)].append((rel, info))
    moved: list[tuple[int, RelPath, FileInfo]] = []
    moved_ids: set[int] = set()
    moved_rels: set[RelPath] = set()
    for key, olds in by_key_old.items():
        news = by_key_new.get(key, [])
        if len(olds) == 1 and len(news) == 1:
            rel, info = news[0]
            moved.append((olds[0].id, rel, info))
            moved_ids.add(olds[0].id)
            moved_rels.add(rel)
    new = [(rel, info) for rel, info in new_files if rel not in moved_rels]
    missing = sorted(r.id for r in candidates if r.id not in moved_ids)
    moved.sort(key=lambda m: m[1])
    return new, moved, missing


def apply_scan(conn: sqlite3.Connection, report: ScanReport) -> int:
    """Write new, moved and refreshed recordings; each write is its own transaction.

    Idempotent: entries already in the database with the reported values are skipped, so a
    stale or repeated report writes nothing twice. Returns the number of recordings written.
    """
    if report.problems:
        return 0
    written = 0
    for rel, info in report.new:
        if repo.find_recording(conn, rel) is None:
            repo.add_recording(conn, rel, info)
            written += 1
    for rid, rel, info in report.moved:
        row = repo.get_recording(conn, rid)
        if row is None or row.fingerprint != info.fingerprint:
            continue  # gone or changed since the scan: the next scan decides
        target = repo.find_recording(conn, rel)
        if target is not None and target.id != rid:
            continue  # the path was taken since the scan
        touched = False
        if row.rel_path != rel:
            repo.move_recording(conn, rid, rel)
            touched = True
        if _info_of(row) != info:
            repo.refresh_file_info(conn, rid, info)
            touched = True
        written += touched
    for rid, info in report.refreshed:
        row = repo.get_recording(conn, rid)
        if row is None or _info_of(row) == info:
            continue
        if (
            row.fingerprint == info.fingerprint
            or row.status == "pending"
            or _old_format_same_file(row, info.file_size, info.file_mtime)
        ):  # re-checked: a stale report must not relabel a recording indexed since the scan
            repo.refresh_file_info(conn, rid, info)
            written += 1
    return written


def _info_of(row: RecordingRow) -> FileInfo:
    return FileInfo(file_size=row.file_size, file_mtime=row.file_mtime, fingerprint=row.fingerprint)
