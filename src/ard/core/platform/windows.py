"""Windows implementation of the platform layer; LLD §3.4.

Importable on every OS: Windows-only modules (``msvcrt``) are imported inside methods,
so the pure logic can be tested on Linux with injected callables.
"""

from __future__ import annotations

import ctypes
import errno
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from ard.core.errors import DbLocked
from ard.core.platform import CudaLibsReport, FileLock, load_cuda_packages, resolve_cuda_roots

CUDA_PACKAGES = (
    "cuda_runtime", "nvjitlink", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn",
)  # fmt: skip
SYSTEM_DIR_VARIABLES = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")
REPLACE_ATTEMPTS = 10
REPLACE_DELAY_S = 0.1


def _load_dll(path: str) -> object:
    if sys.platform == "win32":
        return ctypes.WinDLL(path)
    raise OSError("WinDLL is only available on Windows")


def _add_dll_directory(path: str) -> object:
    if sys.platform == "win32":
        return os.add_dll_directory(path)
    raise OSError("add_dll_directory is only available on Windows")


def _dlls(folder: Path) -> list[Path]:
    # Dependencies first: ONNX Runtime fails with error 126 unless cublasLt is loaded (M0 S8).
    return sorted(folder.glob("*.dll"), key=lambda p: (not p.name.startswith("cublasLt"), p.name))


def _unlock(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class WindowsPlatform:
    name: Literal["linux", "windows"] = "windows"

    def __init__(
        self,
        cuda_roots: Sequence[Path] | None = None,
        load: Callable[[str], object] | None = None,
        add_dll_directory: Callable[[str], object] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._cuda_roots = cuda_roots
        self._load = load or _load_dll
        self._add_dll_directory = add_dll_directory or _add_dll_directory
        self._sleep = sleep or time.sleep
        self._dll_dirs: list[object] = []  # the handles keep the directories registered
        self._cuda_report: CudaLibsReport | None = None

    @contextmanager
    def children_without_ctrl_c(self) -> Iterator[None]:
        """Processes started inside ignore Ctrl+C of the console; they inherit that.

        This process ignores it meanwhile too, which takes milliseconds.
        """
        ignore = ctypes.windll.kernel32.SetConsoleCtrlHandler  # type: ignore[attr-defined,unused-ignore]
        ignore(None, True)
        try:
            yield
        finally:
            ignore(None, False)

    def available_memory(self) -> int | None:
        """Free RAM within the commit limit (``GlobalMemoryStatusEx``); ``None`` on failure.

        ADR-0030: ``min(ullAvailPhys, ullAvailPageFile)``.
        """
        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined,unused-ignore]
                return None
            # Allocations are bounded by the commit charge too (small or no page file).
            return int(min(status.ullAvailPhys, status.ullAvailPageFile))
        except (AttributeError, OSError):
            return None

    def prepare_cuda_libs(self) -> CudaLibsReport:
        """Register each bundled ``nvidia/*/bin`` and load its DLLs by full path; never raises."""
        if self._cuda_report is not None:
            return self._cuda_report  # the DLL directories are registered once per process
        roots, error = resolve_cuda_roots(self._cuda_roots)
        if error is not None:
            return CudaLibsReport((), CUDA_PACKAGES, error)

        def add_dir(path: str) -> object:
            handle = self._add_dll_directory(path)
            self._dll_dirs.append(handle)
            return handle

        self._cuda_report = load_cuda_packages(
            roots, CUDA_PACKAGES, "bin", _dlls, self._load, add_dir
        )
        return self._cuda_report

    def atomic_replace(self, src: Path, dst: Path) -> None:
        """``os.replace``, retried while antivirus or the search indexer holds the file."""
        for attempt in range(1, REPLACE_ATTEMPTS + 1):
            try:
                src.replace(dst)
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS:
                    raise
                self._sleep(REPLACE_DELAY_S)
            else:
                return

    def lock_file(self, path: Path) -> FileLock:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        if sys.platform == "win32":
            import msvcrt

            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                os.close(fd)
                if exc.errno in (errno.EACCES, errno.EDEADLOCK):
                    raise DbLocked(f"lock held elsewhere: {path}", path=str(path)) from exc
                raise
        return FileLock(path, fd, _unlock)

    def system_dirs(self) -> tuple[Path, ...]:
        dirs: list[Path] = []
        for var in SYSTEM_DIR_VARIABLES:
            value = os.environ.get(var)
            if value and Path(value) not in dirs:
                dirs.append(Path(value))
        return tuple(dirs)
