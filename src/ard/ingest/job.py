"""From the source folder to the recordings of an ingestion job; LLD §6.6."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ard.core.db import repo
from ard.core.db.types import RecordingRow
from ard.core.errors import PreflightFailed
from ard.core.paths import FolderProblem, RootFolder, session_of
from ard.ingest.scan import CancelFlag, ScanReport, apply_scan, scan, session_of_path

__all__ = ["JobPlan", "plan_job", "problem_text"]


@dataclass(frozen=True)
class JobPlan:
    """What an indexing run processes and what it leaves out."""

    report: ScanReport
    selected: tuple[RecordingRow, ...]  # to process: pending or transcribed, by rel_path
    failed: tuple[RecordingRow, ...]  # status error, left out
    changed: tuple[RecordingRow, ...]  # another file content (ADR-0029), left out
    missing: tuple[RecordingRow, ...]  # pending and not on disk, left out
    skipped_files: tuple[Path, ...]  # twins and unreadable ones of the selected sessions


def plan_job(
    conn: sqlite3.Connection,
    root: RootFolder,
    *,
    sessions: Sequence[str] = (),
    retry_failed: bool = False,
    reprocess_changed: bool = False,
    cancel: CancelFlag | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> JobPlan:
    """Scan the folder, record it and select the recordings to process.

    Raises ``PreflightFailed(reasons=...)`` before anything is written, and
    ``ScanCancelled``.
    """
    report = scan(root, conn, cancel=cancel, progress=progress)
    wanted = {unicodedata.normalize("NFC", name) for name in sessions}
    reasons = _refusals(conn, root, report, wanted)
    if reasons:
        raise PreflightFailed("; ".join(reasons), reasons=reasons)

    apply_scan(conn, report)

    def stored() -> list[RecordingRow]:
        rows = repo.list_recordings(conn)
        return [r for r in rows if not wanted or session_of(r.rel_path) in wanted]

    skipped = [p for paths in report.twins for p in paths] + [p for p, _ in report.unreadable]
    skipped = [p for p in skipped if not wanted or session_of_path(root, p) in wanted]
    on_disk = {*report.unchanged, *(i for i, _ in report.refreshed), *(i for i, *_ in report.moved)}
    new = {rel for rel, _ in report.new}
    changed = dict(report.changed)
    for row in stored():
        if row.id in changed:
            if reprocess_changed:
                repo.reset_to_pending(conn, row.id, changed.pop(row.id))
                on_disk.add(row.id)
        elif (
            retry_failed
            and row.status == "error"
            # Without its file a recording can only be indexed, not transcribed.
            and (row.asr_model is not None or row.id in on_disk)
        ):
            repo.reset_failed(conn, row.id)

    missing = set(report.missing)
    rows = stored()  # ids, statuses and fingerprints from one read
    return JobPlan(
        report=report,
        selected=tuple(
            r
            for r in rows
            if r.id not in changed
            and (
                r.status == "transcribed"
                or (r.status == "pending" and (r.id in on_disk or r.rel_path in new))
            )
        ),
        failed=tuple(r for r in rows if r.status == "error" and r.id not in changed),
        changed=tuple(r for r in rows if r.id in changed),
        missing=tuple(r for r in rows if r.status == "pending" and r.id in missing),
        skipped_files=tuple(skipped),
    )


def _refusals(
    conn: sqlite3.Connection, root: RootFolder, report: ScanReport, wanted: set[str]
) -> list[str]:
    if report.problems:
        return [problem_text(p) for p in report.problems]
    known = {s.name for s in repo.list_sessions(conn)}
    known |= {s for d in root.session_dirs() if (s := session_of_path(root, d)) is not None}
    reasons = [f"unknown session: {name}" for name in sorted(wanted - known)]
    reasons += [
        f"{issue.rel}: {issue.kind} ({issue.detail})"
        for issue in report.name_issues
        if issue.severity == "blocking" and (not wanted or session_of(issue.rel) in wanted)
    ]
    return reasons


def problem_text(problem: FolderProblem) -> str:
    """English text of a refused source folder (ADR-0022)."""
    text = f"source folder refused: {problem.kind}"
    if problem.paths:
        text += f" ({len(problem.paths)} files, e.g. {problem.paths[0].name})"
    return text
