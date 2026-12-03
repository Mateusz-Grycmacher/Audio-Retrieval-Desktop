"""Portable relative paths of recordings (LLD §3, HLD §4.2).

A ``RelPath`` is the only form in which a recording's location is stored or passed
between modules: relative to the user-chosen root folder, NFC, ``/`` separators,
``<session>/<file>`` with deeper nesting allowed. It is identical on Linux and Windows.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NewType

from ard.core.errors import InvalidRelPath, PathOutsideRoot

__all__ = [
    "NON_SESSION_DIRS",
    "InvalidRelPath",
    "LocateResult",
    "NameIssue",
    "PathOutsideRoot",
    "RelPath",
    "RootFolder",
    "SampleCheck",
    "find_case_collisions",
    "normalize_rel",
    "session_of",
    "to_abs",
    "to_rel",
    "validate_rel",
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
        if seg in ("", ".", ".."):
            # A RelPath read from an imported DB is untrusted: ".." would leave the root.
            raise InvalidRelPath(f"empty or dot segment: {rel!r}")
        pure = root.with_segments(seg)
        if pure.drive or pure.root or len(pure.parts) != 1:
            raise InvalidRelPath(f"segment {seg!r} is not a plain name on this system")
    return root.joinpath(*segments)


def session_of(rel: RelPath) -> str:
    """The session (first-level folder) of a RelPath."""
    return rel.split("/", 1)[0]


@dataclass(frozen=True)
class NameIssue:
    """A portability problem of a recording's name (LLD §3.3, ADR-0002)."""

    rel: RelPath
    kind: Literal[
        "forbidden_char",
        "reserved_name",
        "trailing_dot_or_space",
        "segment_too_long",
        "path_too_long",
        "case_collision",
        "outside_session",
    ]
    severity: Literal["blocking", "warning", "info"]
    detail: str


_FORBIDDEN = re.compile(r'[<>:"\\|?*\x00-\x1f]')
# Win32 device names; COM/LPT also take 0 and the superscript digits ¹ ² ³.
_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"{dev}{d}" for dev in ("com", "lpt") for d in "0123456789¹²³"}
)
_BlockingKind = Literal[
    "forbidden_char", "reserved_name", "trailing_dot_or_space", "segment_too_long"
]


_MAX_SEGMENT_UTF16 = 255
_MAX_PATH_CHARS = 259


def _utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def validate_rel(rel: RelPath, root: Path) -> list[NameIssue]:
    """Windows portability issues of one RelPath, checked on every OS; no disk access.

    ``rel`` must come from ``normalize_rel``/``to_rel``. At most one issue per
    (segment, kind). ``case_collision`` needs the whole set of paths
    (``find_case_collisions``) and ``outside_session`` comes from the root scan.
    """
    issues: list[NameIssue] = []

    def add(kind: _BlockingKind, detail: str) -> None:
        issues.append(NameIssue(rel, kind, "blocking", detail))

    for seg in rel.split("/"):
        if _FORBIDDEN.search(seg):
            add("forbidden_char", f"forbidden character in {seg!r}")
        if seg.split(".", 1)[0].rstrip(" .").casefold() in _RESERVED:
            add("reserved_name", f"reserved Windows name {seg!r}")
        if seg.endswith((".", " ")):
            add("trailing_dot_or_space", f"trailing dot or space in {seg!r}")
        if _utf16_len(seg) > _MAX_SEGMENT_UTF16:
            add("segment_too_long", f"name longer than {_MAX_SEGMENT_UTF16} UTF-16 code units")
    try:
        length = _utf16_len(str(to_abs(rel, root)))
    except InvalidRelPath:
        length = 0  # a segment that is not a plain name is already reported above
    if length > _MAX_PATH_CHARS:
        issues.append(
            NameIssue(rel, "path_too_long", "warning", f"full path has {length} UTF-16 code units")
        )
    return issues


def _caseless(text: str) -> str:
    """Canonical caseless key (Unicode D145): NFC(casefold(NFD(text)))."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).casefold())


def find_case_collisions(rels: Iterable[RelPath]) -> list[NameIssue]:
    """Blocking ``case_collision`` issues for paths that would clash on a case-insensitive FS.

    Every prefix (folder or file) is compared by its canonical caseless key: two
    spellings of one key collide, so ``S/a.avi`` + ``S/A.avi``, ``Sesja/x`` + ``SESJA/y``
    and ``S/a`` + ``S/A/b`` all collide. Identical duplicates are not collisions. Each
    distinct colliding path gets one issue naming the others; sorted by path.
    """
    distinct = set(rels)
    # caseless key of a prefix -> spelling of that prefix -> paths having it
    spellings: dict[str, dict[str, set[RelPath]]] = {}
    for rel in distinct:
        segments = rel.split("/")
        for i in range(1, len(segments) + 1):
            prefix = "/".join(segments[:i])
            spellings.setdefault(_caseless(prefix), {}).setdefault(prefix, set()).add(rel)
    issues: list[NameIssue] = []
    for rel in distinct:
        segments = rel.split("/")
        others: set[RelPath] = set()
        for i in range(1, len(segments) + 1):
            prefix = "/".join(segments[:i])
            for spelling, owners in spellings[_caseless(prefix)].items():
                if spelling != prefix:
                    others |= owners
        others.discard(rel)
        if others:
            detail = "differs only in case from " + ", ".join(sorted(others))
            issues.append(NameIssue(rel, "case_collision", "blocking", detail))
    return sorted(issues, key=lambda issue: issue.rel)


# Plus names starting with "." or "$" (ADR-0001).
NON_SESSION_DIRS = frozenset({"System Volume Information"})


@dataclass(frozen=True)
class LocateResult:
    """Where a RelPath is on disk (LLD §3.2)."""

    path: Path | None
    match: Literal["exact", "normalized", "ambiguous", "missing"]


@dataclass(frozen=True)
class SampleCheck:
    """Result of the startup sample check (LLD §3.2, HLD §7.4)."""

    checked: int
    found: int


_LISTING_CACHE_SIZE = 256


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # Python 3.12 raises on EACCES
        return False


class RootFolder:
    """The user-chosen root folder: sessions and locating recordings (LLD §3.2).

    Not thread-safe: one instance per thread. Directory listings are cached for the
    lifetime of the instance; ``locate`` lists a folder again when a lookup misses.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        # directory -> (names of subdirectories, names of files); LRU by insertion order
        self._listings: OrderedDict[Path, tuple[list[str], list[str]]] = OrderedDict()

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_dir()

    def session_dirs(self) -> list[Path]:
        """Every first-level folder except hidden and OS folders (ADR-0001), sorted by name."""
        skip = {name.casefold() for name in NON_SESSION_DIRS}
        try:
            dirs, _ = self._list(self._path)
        except OSError:
            return []
        names = [n for n in dirs if not n.startswith((".", "$")) and n.casefold() not in skip]
        return [self._path / name for name in sorted(names)]

    def to_rel(self, abs_path: Path) -> RelPath:
        return to_rel(abs_path, self._path)

    def to_abs(self, rel: RelPath) -> Path:
        return to_abs(rel, self._path)

    def locate(self, rel: RelPath) -> LocateResult:
        """Find a recording: exact path first, then by caseless name per segment; never raises."""
        try:
            exact = to_abs(rel, self._path)
        except InvalidRelPath:
            return LocateResult(None, "missing")
        if _is_file(exact):
            return LocateResult(exact, "exact")
        result, visited = self._walk(rel)
        if result.match == "ambiguous" or (result.path is not None and _is_file(result.path)):
            return result
        # Missing or gone: the cached listings may be stale, so list those folders again.
        for directory in visited:
            self._listings.pop(directory, None)
        result, _ = self._walk(rel)
        return result

    def _walk(self, rel: RelPath) -> tuple[LocateResult, list[Path]]:
        current = self._path
        visited: list[Path] = []
        segments = rel.split("/")
        for i, seg in enumerate(segments):
            visited.append(current)
            try:
                dirs, files = self._list(current)
            except OSError:
                return LocateResult(None, "missing"), visited
            key = _caseless(seg)
            names = files if i == len(segments) - 1 else dirs
            candidates = [n for n in names if _caseless(n) == key]
            if not candidates:
                return LocateResult(None, "missing"), visited
            if len(candidates) > 1:
                return LocateResult(None, "ambiguous"), visited
            current = current / candidates[0]
        return LocateResult(current, "normalized"), visited

    def check_sample(self, rels: Sequence[RelPath], sample: int = 20) -> SampleCheck:
        """Locate a deterministic sample: indices ``i * n // sample`` of the sorted set."""
        if sample < 1:
            raise ValueError(f"sample must be at least 1, got {sample}")
        ordered = sorted(set(rels))
        n = len(ordered)
        chosen = ordered if n <= sample else [ordered[i * n // sample] for i in range(sample)]
        found = sum(self.locate(rel).match in ("exact", "normalized") for rel in chosen)
        return SampleCheck(len(chosen), found)

    def _list(self, directory: Path) -> tuple[list[str], list[str]]:
        cached = self._listings.get(directory)
        if cached is not None:
            self._listings.move_to_end(directory)
            return cached
        dirs: list[str] = []
        files: list[str] = []
        # scandir: the entry type comes with the listing (no stat per entry on SMB/USB).
        with os.scandir(directory) as entries:
            for entry in entries:
                try:
                    if entry.is_dir():
                        dirs.append(entry.name)
                    elif entry.is_file():
                        files.append(entry.name)
                except OSError:
                    continue  # e.g. a symlink whose target cannot be checked: skip only it
        self._listings[directory] = (dirs, files)
        if len(self._listings) > _LISTING_CACHE_SIZE:
            self._listings.popitem(last=False)
        return dirs, files
