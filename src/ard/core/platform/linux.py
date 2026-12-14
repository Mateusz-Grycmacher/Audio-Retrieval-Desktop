"""Linux implementation of the platform layer; LLD §3.4.

Importable on every OS: ``fcntl`` is imported inside ``lock_file``.
"""

from __future__ import annotations

import ctypes
import errno
import os
import signal
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from ard.core.errors import DbLocked
from ard.core.platform import CudaLibsReport, FileLock, load_cuda_packages, resolve_cuda_roots

CUDA_PACKAGES = ("cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn")
SYSTEM_DIRS = tuple(
    Path(p)
    for p in (
        "/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64",
        "/proc", "/sbin", "/sys", "/usr", "/var",
    )
)  # fmt: skip


def _load_global(path: str) -> object:
    return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


def _shared_libraries(folder: Path) -> list[Path]:
    return sorted(folder.glob("lib*.so*"))


class LinuxPlatform:
    name: Literal["linux", "windows"] = "linux"

    def __init__(
        self,
        cuda_roots: Sequence[Path] | None = None,
        load: Callable[[str], object] | None = None,
        meminfo: Path | None = None,
    ) -> None:
        self._cuda_roots = cuda_roots
        self._load = load or _load_global
        self._meminfo = meminfo or Path("/proc/meminfo")

    @contextmanager
    def children_without_ctrl_c(self) -> Iterator[None]:
        """Processes started inside never get SIGINT; they inherit the blocked signal.

        One that arrives meanwhile reaches this process at the end.
        """
        set_mask = signal.pthread_sigmask  # type: ignore[attr-defined,unused-ignore]
        before = set_mask(signal.SIG_BLOCK, {signal.SIGINT})  # type: ignore[attr-defined,unused-ignore]
        try:
            yield
        finally:
            set_mask(signal.SIG_SETMASK, before)  # type: ignore[attr-defined,unused-ignore]

    def available_memory(self) -> int | None:
        """``MemAvailable`` in bytes; ``None`` when it cannot be read (ADR-0030)."""
        try:
            text = self._meminfo.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            return None
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            if key.strip() == "MemAvailable":
                parts = rest.split()
                if parts and parts[0].isdigit():
                    return int(parts[0]) * 1024
                return None
        return None

    def prepare_cuda_libs(self) -> CudaLibsReport:
        """Preload the bundled CUDA libraries with RTLD_GLOBAL (M0 order); never raises."""
        roots, error = resolve_cuda_roots(self._cuda_roots)
        if error is not None:
            return CudaLibsReport((), CUDA_PACKAGES, error)
        return load_cuda_packages(roots, CUDA_PACKAGES, "lib", _shared_libraries, self._load)

    def atomic_replace(self, src: Path, dst: Path) -> None:
        src.replace(dst)

    def lock_file(self, path: Path) -> FileLock:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        if sys.platform != "win32":
            import fcntl

            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                os.close(fd)
                if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
                    raise DbLocked(f"lock held elsewhere: {path}", path=str(path)) from exc
                raise  # e.g. ENOLCK on a file system without locks: not "held elsewhere"
        return FileLock(path, fd)

    def system_dirs(self) -> tuple[Path, ...]:
        return SYSTEM_DIRS
