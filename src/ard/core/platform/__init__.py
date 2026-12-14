"""Platform layer: selects the Linux or Windows implementation; LLD §3.4."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal, Protocol

__all__ = [
    "CudaLibsReport",
    "FileLock",
    "Platform",
    "current",
    "default_cuda_roots",
    "load_cuda_packages",
    "resolve_cuda_roots",
]


@dataclass(frozen=True)
class CudaLibsReport:
    loaded: tuple[str, ...]  # file names loaded successfully, in load order
    missing: tuple[str, ...]  # package names with no library directory in any root
    error: str | None  # text of the first failure, None when every load succeeded


class FileLock:
    """An exclusive OS lock on a lock file; released by ``close()`` or on process exit."""

    def __init__(self, path: Path, fd: int, release: Callable[[int], None] | None = None) -> None:
        self._path = path
        self._fd: int | None = fd
        self._release = release

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if self._release is not None:
                self._release(fd)
        except OSError:
            pass  # closing the handle below releases the lock anyway
        finally:
            os.close(fd)

    def __enter__(self) -> FileLock:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class Platform(Protocol):
    name: Literal["linux", "windows"]

    def prepare_cuda_libs(self) -> CudaLibsReport: ...
    def atomic_replace(self, src: Path, dst: Path) -> None: ...
    def lock_file(self, path: Path) -> FileLock: ...  # raises DbLocked if held elsewhere
    def system_dirs(self) -> tuple[Path, ...]: ...
    def available_memory(self) -> int | None: ...
    def children_without_ctrl_c(self) -> AbstractContextManager[None]: ...


_instance: Platform | None = None


def current() -> Platform:
    """The platform of this process, chosen once by ``sys.platform``.

    Cached in ``_instance``; tests may set it to inject a fake.
    """
    global _instance
    if _instance is None:
        if sys.platform == "win32":
            from ard.core.platform.windows import WindowsPlatform

            _instance = WindowsPlatform()
        else:
            from ard.core.platform.linux import LinuxPlatform

            _instance = LinuxPlatform()
    return _instance


def default_cuda_roots() -> list[Path]:
    """Folders holding the ``nvidia-*-cu12`` wheel packages: bundled first, then the venv."""
    roots: list[Path] = []
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None:
        roots.append(Path(bundle) / "nvidia")
    try:
        import nvidia  # namespace package of the nvidia-*-cu12 wheels

        roots += [Path(p) for p in nvidia.__path__]
    except ImportError:
        pass
    return roots


def resolve_cuda_roots(roots: Sequence[Path] | None) -> tuple[Sequence[Path], str | None]:
    """The given roots, or the default ones; a failing discovery gives no roots and its error."""
    if roots is not None:
        return roots, None
    try:
        return default_cuda_roots(), None
    except Exception as exc:
        return [], f"CUDA library discovery: {exc}"


def load_cuda_packages(
    roots: Sequence[Path],
    packages: Sequence[str],
    subdir: str,
    libraries: Callable[[Path], list[Path]],
    load: Callable[[str], object],
    add_dir: Callable[[str], object] | None = None,
) -> CudaLibsReport:
    """Load the libraries of each package from every root, in order; never raises."""
    loaded: list[str] = []
    missing: list[str] = []
    errors: list[str] = []
    for pkg in packages:
        found = False
        for root in roots:
            lib_dir = root / pkg / subdir
            # Never raises: every failure is recorded for the diagnostics and the CPU fallback.
            try:
                if not lib_dir.is_dir():
                    continue
                found = True
                if add_dir is not None:
                    add_dir(str(lib_dir))
                libs = libraries(lib_dir)
            except Exception as exc:
                errors.append(f"{lib_dir}: {exc}")
                continue
            for lib in libs:
                try:
                    load(str(lib))
                except Exception as exc:
                    errors.append(f"{lib.name}: {exc}")
                else:
                    loaded.append(lib.name)
        if not found:
            missing.append(pkg)
    return CudaLibsReport(tuple(loaded), tuple(missing), errors[0] if errors else None)
