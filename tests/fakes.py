"""Fakes for expensive or OS-level dependencies (LLD §10.3)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ard.core.platform import CudaLibsReport, FileLock


@dataclass(frozen=True)
class ReplaceCall:
    src: Path
    dst: Path
    src_bytes: bytes  # content of src at the moment atomic_replace was called


@dataclass
class FakePlatform:
    """A `Platform` that records `atomic_replace` and `lock_file` calls and can fail them.

    Without `fail_with`, `atomic_replace` really replaces `dst` with `src`, like the
    real implementations do. Without `lock_fail_with`, `lock_file` opens (creating) the
    file and returns a `FileLock` on it, but takes no OS lock.
    """

    name: Literal["linux", "windows"] = "linux"
    fail_with: BaseException | None = None
    replace_calls: list[ReplaceCall] = field(default_factory=list)
    lock_fail_with: BaseException | None = None
    lock_calls: list[Path] = field(default_factory=list)

    def prepare_cuda_libs(self) -> CudaLibsReport:
        return CudaLibsReport(loaded=(), missing=(), error=None)

    def atomic_replace(self, src: Path, dst: Path) -> None:
        self.replace_calls.append(ReplaceCall(src, dst, src.read_bytes()))
        if self.fail_with is not None:
            raise self.fail_with
        src.replace(dst)

    def lock_file(self, path: Path) -> FileLock:
        self.lock_calls.append(path)
        if self.lock_fail_with is not None:
            raise self.lock_fail_with
        return FileLock(path, os.open(path, os.O_RDWR | os.O_CREAT))

    def system_dirs(self) -> tuple[Path, ...]:
        return ()
