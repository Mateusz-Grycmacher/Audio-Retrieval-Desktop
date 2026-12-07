"""Model registry and pack manifest; LLD §5.2."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, get_args

from ard.core.errors import ModelMissing, PackInvalid
from ard.core.paths import _FORBIDDEN, _RESERVED, _caseless

__all__ = [
    "MANIFEST_FORMAT",
    "MANIFEST_NAME",
    "MAX_MANIFEST_BYTES",
    "ROLES",
    "ModelEntry",
    "ModelFile",
    "ModelKind",
    "ModelRegistry",
    "ModelRole",
    "PackProblem",
    "ProblemKind",
    "RegistryReport",
    "parse_manifest",
]

ModelRole = Literal["asr", "asr_light", "embedding", "reranker"]
ROLES: tuple[ModelRole, ...] = get_args(ModelRole)
ModelKind = Literal["ct2", "onnx"]
_KINDS: tuple[ModelKind, ...] = get_args(ModelKind)
ProblemKind = Literal[
    "manifest_missing",
    "manifest_invalid",
    "role_missing",
    "file_missing",
    "size_mismatch",
    "hash_mismatch",
]

MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1
MAX_MANIFEST_BYTES = 1 << 20
_BLOCK = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MANIFEST_KINDS = ("manifest_missing", "manifest_invalid")


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelEntry:
    role: ModelRole
    id: str
    kind: ModelKind
    precision: str
    vram_mb: int
    source_repo: str
    source_revision: str
    dim: int | None
    path: Path
    files: tuple[ModelFile, ...]


@dataclass(frozen=True)
class PackProblem:
    kind: ProblemKind
    role: ModelRole | None
    detail: str


@dataclass(frozen=True)
class RegistryReport:
    pack_version: str | None
    full: bool
    cancelled: bool
    problems: tuple[PackProblem, ...]

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def manifest_ok(self) -> bool:
        return not any(p.kind in _MANIFEST_KINDS for p in self.problems)

    def usable(self, role: ModelRole) -> bool:
        return self.manifest_ok and not any(p.role == role for p in self.problems)


# --- manifest parsing ---------------------------------------------------------


def _bad(detail: str) -> PackInvalid:
    return PackInvalid(f"invalid manifest: {detail}")


def _text(obj: dict[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise _bad(f"{where}: '{key}' must be a non-empty string")
    return value


def _positive(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _bad(f"{what} must be a positive integer")
    return value


def _safe_rel(value: object, what: str) -> str:
    if not isinstance(value, str) or not value:
        raise _bad(f"{what} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise _bad(f"{what} is not valid Unicode: {value!r}") from None
    for part in value.split("/"):
        if (
            part in ("", ".", "..")
            or _FORBIDDEN.search(part)
            or part.endswith((".", " "))
            or part.split(".", 1)[0].rstrip(" .").casefold() in _RESERVED
        ):
            raise _bad(f"{what} is not a safe portable relative path: {value!r}")
    return value


def _parse_file(raw: object, where: str) -> ModelFile:
    if not isinstance(raw, dict):
        raise _bad(f"{where}: a file entry must be an object")
    obj = cast(dict[str, Any], raw)
    path = _safe_rel(obj.get("path"), f"{where}: file path")
    size = obj.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise _bad(f"{where}: size of {path!r} must be a non-negative integer")
    sha = obj.get("sha256")
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
        raise _bad(f"{where}: sha256 of {path!r} must be 64 lowercase hex digits")
    return ModelFile(path, size, sha)


def _parse_entry(raw: object, index: int, models_dir: Path) -> ModelEntry:
    where = f"models[{index}]"
    if not isinstance(raw, dict):
        raise _bad(f"{where} must be an object")
    obj = cast(dict[str, Any], raw)
    role = obj.get("role")
    if role not in ROLES:
        raise _bad(f"{where}: unknown role {role!r}")
    where = f"model {role!r}"
    kind = obj.get("kind")
    if kind not in _KINDS:
        raise _bad(f"{where}: unknown kind {kind!r}")
    source = obj.get("source")
    if not isinstance(source, dict):
        raise _bad(f"{where}: 'source' must be an object")
    src = cast(dict[str, Any], source)
    dim_raw = obj.get("dim")
    dim = None if dim_raw is None else _positive(dim_raw, f"{where}: 'dim'")
    if role == "embedding" and dim is None:
        raise _bad(f"{where}: 'dim' is required")
    path = _safe_rel(obj.get("path"), f"{where}: path")
    files_raw = obj.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise _bad(f"{where}: 'files' must be a non-empty list")
    files = tuple(_parse_file(f, where) for f in cast(list[object], files_raw))
    if len({_caseless(f.path) for f in files}) != len(files):
        raise _bad(f"{where}: a file is listed twice")
    return ModelEntry(
        role=cast(ModelRole, role),
        id=_text(obj, "id", where),
        kind=cast(ModelKind, kind),
        precision=_text(obj, "precision", where),
        vram_mb=_positive(obj.get("vram_mb"), f"{where}: 'vram_mb'"),
        source_repo=_text(src, "repo", f"{where} source"),
        source_revision=_text(src, "revision", f"{where} source"),
        dim=dim,
        path=models_dir / path,
        files=files,
    )


def parse_manifest(data: bytes, models_dir: Path) -> tuple[str, dict[ModelRole, ModelEntry]]:
    """Parse and validate an untrusted ``manifest.json``; raises ``PackInvalid``."""
    if len(data) > MAX_MANIFEST_BYTES:
        raise _bad(f"larger than {MAX_MANIFEST_BYTES} bytes")
    try:
        top = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise _bad(f"not UTF-8 JSON ({type(exc).__name__})") from None
    if not isinstance(top, dict):
        raise _bad("top level must be an object")
    obj = cast(dict[str, Any], top)
    fmt = obj.get("format")
    if type(fmt) is not int or fmt != MANIFEST_FORMAT:
        raise _bad(f"format {fmt!r} is not supported (expected {MANIFEST_FORMAT})")
    pack_version = _text(obj, "pack_version", "manifest")
    models = obj.get("models")
    if not isinstance(models, list):
        raise _bad("'models' must be a list")
    entries: dict[ModelRole, ModelEntry] = {}
    keys: list[tuple[str, ...]] = []
    for index, raw in enumerate(cast(list[object], models)):
        entry = _parse_entry(raw, index, models_dir)
        if entry.role in entries:
            raise _bad(f"role {entry.role!r} is listed twice")
        rel = entry.path.relative_to(models_dir).as_posix()
        key = tuple(_caseless(part) for part in rel.split("/"))
        for other in keys:
            n = min(len(key), len(other))
            if key[:n] == other[:n]:
                raise _bad(f"the path {rel!r} overlaps the path of another model")
        keys.append(key)
        entries[entry.role] = entry
    return pack_version, entries


# --- checking -----------------------------------------------------------------


class _Cancelled(Exception):
    pass


class _Progress:
    def __init__(
        self, total: int, callback: Callable[[float], None] | None, cancel: threading.Event | None
    ) -> None:
        self._total = total
        self._done = 0
        self._callback = callback
        self._cancel = cancel
        self._last = 0.0

    def check_cancel(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            raise _Cancelled

    def advance(self, nbytes: int) -> None:
        self._done += nbytes
        self.report(min(self._done / self._total, 1.0) if self._total else 0.0)

    def report(self, fraction: float) -> None:
        fraction = max(fraction, self._last)
        self._last = fraction
        if self._callback is not None:
            self._callback(fraction)


def _within(path: str, root: str) -> bool:
    path, root = os.path.normcase(path), os.path.normcase(root)
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _check_file(
    entry: ModelEntry, f: ModelFile, root: str, full: bool, progress: _Progress
) -> PackProblem | None:
    def problem(kind: ProblemKind, why: str) -> PackProblem:
        return PackProblem(kind, entry.role, f"{entry.role}: {f.path}: {why}")

    try:
        real = Path(os.path.realpath(entry.path.joinpath(*f.path.split("/"))))
        inside = _within(str(real), root)
        st = real.stat() if inside else None
    except (OSError, ValueError):
        progress.advance(f.size)
        return problem("file_missing", "missing")
    if st is None:
        progress.advance(f.size)
        return problem("file_missing", "outside the models directory")
    if not stat.S_ISREG(st.st_mode):
        progress.advance(f.size)
        return problem("file_missing", "not a regular file")
    if st.st_size != f.size:
        progress.advance(f.size)
        return problem("size_mismatch", f"size {st.st_size} != {f.size}")
    if not full:
        progress.advance(f.size)
        return None
    digest = hashlib.sha256()
    read = 0
    try:
        with real.open("rb") as fh:
            while True:
                progress.check_cancel()
                block = fh.read(_BLOCK)
                if not block:
                    break
                digest.update(block)
                read += len(block)
                progress.advance(len(block))
    except OSError as exc:
        progress.advance(max(f.size - read, 0))
        return problem("file_missing", f"unreadable ({type(exc).__name__})")
    if digest.hexdigest() != f.sha256:
        return problem("hash_mismatch", "SHA-256 differs")
    return None


class ModelRegistry:
    """The installed model pack in ``models_dir`` (LLD §5.2)."""

    def __init__(self, models_dir: Path) -> None:
        self._dir = models_dir
        self._state: tuple[RegistryReport, dict[ModelRole, ModelEntry]] | None = None
        self._lock = threading.Lock()

    @property
    def last_report(self) -> RegistryReport | None:
        state = self._state
        return None if state is None else state[0]

    def check(
        self,
        *,
        full: bool = False,
        progress: Callable[[float], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> RegistryReport:
        """Check the pack; never raises for its content. Problems are per role.

        Checks run one at a time: a second call waits for the running one.
        """
        with self._lock:
            return self._check(full, progress, cancel)

    def _check(
        self,
        full: bool,
        progress: Callable[[float], None] | None,
        cancel: threading.Event | None,
    ) -> RegistryReport:
        manifest = self._dir / MANIFEST_NAME
        try:
            if not stat.S_ISREG(manifest.stat().st_mode):
                raise IsADirectoryError(f"not a regular file: {MANIFEST_NAME}")
            with manifest.open("rb") as fh:
                data = fh.read(MAX_MANIFEST_BYTES + 1)
        except FileNotFoundError:
            return self._store(
                None, full, PackProblem("manifest_missing", None, "no manifest.json")
            )
        except OSError as exc:
            return self._store(
                None,
                full,
                PackProblem("manifest_invalid", None, f"unreadable ({type(exc).__name__})"),
            )
        try:
            pack_version, entries = parse_manifest(data, self._dir)
        except PackInvalid as exc:
            return self._store(None, full, PackProblem("manifest_invalid", None, exc.detail))

        problems = [
            PackProblem("role_missing", role, f"{role}: not in the manifest")
            for role in ROLES
            if role not in entries
        ]
        total = sum(f.size for e in entries.values() for f in e.files)
        tracker = _Progress(total, progress, cancel)
        root = os.path.realpath(self._dir)
        try:
            for entry in entries.values():
                for f in entry.files:
                    tracker.check_cancel()
                    found = _check_file(entry, f, root, full, tracker)
                    if found is not None:
                        problems.append(found)
        except _Cancelled:
            return RegistryReport(pack_version, full, True, tuple(problems))
        tracker.report(1.0)
        report = RegistryReport(pack_version, full, False, tuple(problems))
        self._state = (report, entries)
        return report

    def _store(self, version: str | None, full: bool, problem: PackProblem) -> RegistryReport:
        report = RegistryReport(version, full, False, (problem,))
        self._state = (report, {})
        return report

    def _current(self) -> tuple[RegistryReport, dict[ModelRole, ModelEntry]]:
        state = self._state
        if state is None:
            with self._lock:  # waits for a running check instead of racing it
                if self._state is None:
                    self._check(False, None, None)
                state = self._state
        if state is None:  # unreachable: an uncancelled check always stores its report
            raise PackInvalid("model pack not checked")
        report, entries = state
        if not report.manifest_ok:
            raise PackInvalid("; ".join(p.detail for p in report.problems))
        return report, entries

    def model(self, role: ModelRole) -> ModelEntry:
        """The entry of ``role``; ``PackInvalid`` or ``ModelMissing(role=...)``."""
        report, entries = self._current()
        if not report.usable(role):
            detail = "; ".join(p.detail for p in report.problems if p.role == role)
            raise ModelMissing(detail or f"{role}: unusable", role=role)
        return entries[role]

    @property
    def pack_version(self) -> str:
        report, _ = self._current()
        if report.pack_version is None:
            raise PackInvalid("model pack has no version")
        return report.pack_version
