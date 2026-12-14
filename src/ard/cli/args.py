"""Arguments of the commands; imported by every start of the app, so nothing heavy here."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

__all__ = ["CHUNKING_PREFIX", "add_commands"]

CHUNKING_PREFIX = "chunking_"  # of the attributes that replace a key of [chunking]


def add_commands(sub: Any) -> None:
    """Add ``ingest``, ``rechunk`` and ``status`` to the subparsers of the app."""
    ingest = sub.add_parser(
        "ingest",
        help="index recordings (development CLI)",
        description="Transcribe and index the recordings of a source folder. Ctrl+C finishes "
        "the current recording and indexes what is transcribed; a second Ctrl+C stops now.",
    )
    ingest.add_argument("root", nargs="?", type=Path, metavar="ROOT", help="source folder")
    _common(ingest)
    ingest.add_argument(
        "--session",
        action="append",
        default=[],
        metavar="NAME",
        dest="sessions",
        help="index only this session (repeatable)",
    )
    ingest.add_argument(
        "--retry-failed", action="store_true", help="process recordings that failed before"
    )
    ingest.add_argument(
        "--reprocess-changed",
        action="store_true",
        help="discard and repeat the transcription of recordings whose file changed",
    )

    rechunk = sub.add_parser(
        "rechunk",
        help="index the stored transcripts again into a new database (development CLI)",
        description="Copy the database and make all chunks and vectors again with other "
        "parameters, without transcription. The source database is not changed. "
        "A killed run leaves FILE.<pid>.tmp, which the next run with the same FILE deletes.",
    )
    rechunk.add_argument("--out", type=Path, required=True, metavar="FILE", help="new database")
    _common(rechunk)
    for key, kind in (
        ("target_s", float),
        ("target_words", int),
        ("max_s", float),
        ("max_words", int),
        ("overlap_s", float),
        ("pause_s", float),
    ):
        rechunk.add_argument(
            "--" + key.replace("_", "-"), type=kind, dest=CHUNKING_PREFIX + key, metavar="N"
        )
    rechunk.add_argument(
        "--context-prefix",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest=CHUNKING_PREFIX + "context_prefix",
    )

    status = sub.add_parser("status", help="show what a database holds (development CLI)")
    status.add_argument("--db", type=Path, metavar="FILE", help="database")
    status.add_argument("--failed", action="store_true", help="list the failed recordings")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, metavar="FILE", help="database")
    parser.add_argument("--models", type=Path, metavar="DIR", help="folder of the model pack")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"))
