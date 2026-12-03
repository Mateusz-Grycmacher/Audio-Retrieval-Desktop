"""Portable relative paths of recordings (LLD §3, HLD §4.2).

A ``RelPath`` is the only form in which a recording's location is stored or passed
between modules: relative to the user-chosen root folder, NFC, ``/`` separators,
``<session>/<file>`` with deeper nesting allowed. It is identical on Linux and Windows.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import NewType

from ard.core.errors import InvalidRelPath, PathOutsideRoot

__all__ = [
    "InvalidRelPath",
    "PathOutsideRoot",
    "RelPath",
    "normalize_rel",
    "session_of",
    "to_abs",
    "to_rel",
]

RelPath = NewType("RelPath", str)

_DRIVE = re.compile(r"^[A-Za-z]:")
_CONTROL = re.compile(r"[\x00-\x1f]")


def normalize_rel(raw: str) -> RelPath:
    """Normalize to NFC and ``/``; raise InvalidRelPath for anything not portable-relative."""
    text = unicodedata.normalize("NFC", raw).replace("\\", "/")
    if _CONTROL.search(text):
        raise InvalidRelPath(f"control character in path: {raw!r}")
    if not text or text.startswith("/") or _DRIVE.match(text):
        raise InvalidRelPath(f"not a relative path: {raw!r}")
    segments = text.split("/")
    if len(segments) < 2:
        raise InvalidRelPath(f"needs <session>/<file>: {raw!r}")
    if any(seg in ("", ".", "..") for seg in segments):
        raise InvalidRelPath(f"empty or dot segment: {raw!r}")
    return RelPath(text)


def to_rel(abs_path: Path, root: Path) -> RelPath:
    """Path of a file under ``root`` as a RelPath; symlinks are not resolved."""
    # abspath, not resolve(): a symlinked session folder must stay inside the root.
    path_parts = Path(os.path.abspath(abs_path)).parts  # noqa: PTH100
    root_parts = Path(os.path.abspath(root)).parts  # noqa: PTH100
    n = len(root_parts)
    if len(path_parts) <= n or [_key(p) for p in path_parts[:n]] != [_key(p) for p in root_parts]:
        raise PathOutsideRoot(f"{abs_path} is not under {root}")
    rest = path_parts[n:]
    if os.sep == "/" and any("\\" in part for part in rest):
        # A POSIX name may contain "\"; converting it would silently rename the file.
        raise InvalidRelPath(f"backslash in a file or folder name: {abs_path}")
    return normalize_rel("/".join(rest))


def _key(part: str) -> str:
    return os.path.normcase(unicodedata.normalize("NFC", part))


def to_abs(rel: RelPath, root: Path) -> Path:
    """Absolute location of a RelPath; pure path arithmetic, no disk access.

    Every segment must be a plain name in the flavour of ``root``: on Windows a segment
    such as ``C:x`` would otherwise point outside the root.
    """
    segments = rel.split("/")
    for seg in segments:
        pure = root.with_segments(seg)
        if pure.drive or pure.root or len(pure.parts) != 1:
            raise InvalidRelPath(f"segment {seg!r} is not a plain name on this system")
    return root.joinpath(*segments)


def session_of(rel: RelPath) -> str:
    """The session (first-level folder) of a RelPath."""
    return rel.split("/", 1)[0]
