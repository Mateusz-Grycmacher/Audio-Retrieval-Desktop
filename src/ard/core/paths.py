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
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NewType

from ard.core import platform
from ard.core.errors import InvalidRelPath, PathOutsideRoot

__all__ = [
    "DEFAULT_EXTENSIONS",
    "NON_SESSION_DIRS",
    "FolderProblem",
    "FolderProblemKind",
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
    ]
    severity: Literal["blocking", "warning"]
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
    (``find_case_collisions``).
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


# Default of IngestConfig.extensions (LLD §2): recordings are recognized by extension.
DEFAULT_EXTENSIONS: tuple[str, ...] = (
    ".avi", ".mp4", ".mkv", ".mov", ".wmv", ".webm", ".m4v", ".mp3", ".wav", ".m4a",
)  # fmt: skip

# Plus names starting with "." or "$" and found.NNN, skipped at every level (ADR-0022).
NON_SESSION_DIRS = frozenset({"System Volume Information", "lost+found"})
_SKIPPED_DIRS = frozenset(name.casefold() for name in NON_SESSION_DIRS)
_FOUND_DIR = re.compile(r"found\.\d{3}", re.IGNORECASE)

FolderProblemKind = Literal[
    "missing", "drive_root", "home", "system_dir", "recordings_in_root", "no_sessions"
]


@dataclass(frozen=True)
class FolderProblem:
    """Why a source folder is refused (LLD §3.2, ADR-0022)."""

    kind: FolderProblemKind
    paths: tuple[Path, ...] = ()


def _skipped_dir(name: str) -> bool:
    return (
        name.startswith((".", "$"))
        or name.casefold() in _SKIPPED_DIRS
        or _FOUND_DIR.fullmatch(name) is not None
    )


def _location_key(path: Path) -> tuple[str, ...]:
    """Parts of an absolute path, compared without resolving symlinks."""
    return Path(os.path.normcase(os.path.abspath(path))).parts  # noqa: PTH100


def _within(path: tuple[str, ...], parent: tuple[str, ...]) -> bool:
    return path[: len(parent)] == parent


def _ismount(path: Path) -> bool:
    try:
        return os.path.ismount(path)
    except (OSError, ValueError):  # ntpath.ismount does not catch volume errors
        return False


def _is_symlink(path: Path) -> bool:
    try:
        return path.is_symlink()
    except OSError:
        return False


def _realpath(path: Path) -> str:
    try:
        return os.path.realpath(path)
    except (OSError, ValueError):
        return os.path.abspath(path)  # noqa: PTH100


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

    def __init__(
        self,
        path: Path,
        extensions: Iterable[str] = DEFAULT_EXTENSIONS,
        *,
        system_dirs: Iterable[Path] | None = None,
        home: Path | None = None,
    ) -> None:
        self._path = path
        self._extensions = frozenset(
            ext.casefold() if ext.startswith(".") else "." + ext.casefold() for ext in extensions
        )
        self._system_dirs = None if system_dirs is None else tuple(system_dirs)
        self._home = home
        self._location: list[FolderProblem] | None = None
        # directory -> (names of subdirectories, names of files); LRU by insertion order
        self._listings: OrderedDict[Path, tuple[list[str], list[str]]] = OrderedDict()
        self._unlisted: set[Path] = set()  # folders whose listing failed (scan, §6.2)

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_dir()

    def problems(self) -> list[FolderProblem]:
        """Structure problems of the folder (ADR-0022); empty when it is accepted."""
        if not self.exists():
            return [FolderProblem("missing")]
        location = self._location_problems()
        if location:
            return location  # never walk a drive, the home folder or an OS folder
        found: list[FolderProblem] = []
        try:
            _, files = self._list(self._path)
        except OSError:
            files = []
        in_root = sorted(n for n in files if self._is_recording(n))
        if in_root:
            found.append(
                FolderProblem("recordings_in_root", tuple(self._path / n for n in in_root))
            )
        if not self.session_dirs():
            found.append(FolderProblem("no_sessions"))
        return found

    def _location_problems(self) -> list[FolderProblem]:
        if self._location is None:
            if self._system_dirs is None:
                self._system_dirs = platform.current().system_dirs()
            # The literal path and its target: a link to a drive or an OS folder is refused too.
            keys = {_location_key(self._path), _location_key(Path(_realpath(self._path)))}
            try:
                home: tuple[str, ...] | None = _location_key(
                    self._home if self._home is not None else Path.home()
                )
            except RuntimeError:  # no HOME / USERPROFILE: skip the home check
                home = None
            system = [_location_key(d) for d in self._system_dirs]
            location: list[FolderProblem] = []
            if _ismount(self._path) or any(len(key) == 1 for key in keys):
                location.append(FolderProblem("drive_root"))
            if home is not None and any(_within(home, key) for key in keys):
                location.append(FolderProblem("home"))
            if any(
                _within(key, d) and not (home is not None and _within(key, home))
                for key in keys
                for d in system
            ):  # a home folder under /var (Fedora Silverblue) stays usable
                location.append(FolderProblem("system_dir"))
            self._location = location
        return self._location

    def session_dirs(self) -> list[Path]:
        """First-level folders holding at least one recording (ADR-0022), sorted by name."""
        if self._location_problems():
            return []
        try:
            dirs, _ = self._list(self._path)
        except OSError:
            return []
        names = [
            n
            for n in dirs
            if not _skipped_dir(n)
            and not _ismount(self._path / n)  # e.g. drives under a chosen /media/<user>
            and self._has_recording(self._path / n)
        ]
        return [self._path / name for name in sorted(names)]

    def recordings(self, session_dir: Path) -> list[Path]:
        """Every recording inside ``session_dir``, subfolders included, sorted by rel path."""
        found = sorted(self._iter_recordings(session_dir), key=lambda item: item[0])
        return [path for _, path in found]

    def unlisted(self) -> list[Path]:
        """Folders below the root that could not be listed while looking for recordings."""
        return sorted(self._unlisted)

    def invalidate(self) -> None:
        """Forget cached listings and unlisted folders, e.g. before a new scan."""
        self._listings.clear()
        self._unlisted.clear()

    def _has_recording(self, folder: Path) -> bool:
        return next(self._iter_recordings(folder), None) is not None

    def _iter_recordings(self, top: Path) -> Iterator[tuple[str, Path]]:
        """(``/``-joined path relative to ``top``, path) of recordings.

        Real folders are walked before symlinked ones and each target only once, so a
        recording reachable by several paths always gets the same (real, if any) path.
        Link loops end, and folders that are mount points are not entered.
        """
        seen: set[str] = set()
        stack: list[tuple[str, Path]] = [("", top)]
        links: list[tuple[str, Path]] = []  # deferred until the real tree is done
        while stack or links:
            prefix, folder = stack.pop() if stack else links.pop(0)
            real = _realpath(folder)
            if real in seen or (folder != top and _ismount(folder)):
                continue
            seen.add(real)
            try:
                dirs, files = self._list(folder)
            except OSError:
                self._unlisted.add(folder)
                continue  # unreadable or gone: skip only this folder, reported by unlisted()
            for name in files:
                if self._is_recording(name):
                    yield prefix + name, folder / name
            children = [(prefix + n + "/", folder / n) for n in sorted(dirs) if not _skipped_dir(n)]
            stack.extend(reversed([c for c in children if not _is_symlink(c[1])]))
            links.extend(c for c in children if _is_symlink(c[1]))

    def _is_recording(self, name: str) -> bool:
        return not name.startswith(".") and Path(name).suffix.casefold() in self._extensions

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
