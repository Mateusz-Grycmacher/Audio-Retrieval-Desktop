"""Fakes for expensive or OS-level dependencies (LLD §10.3)."""

from __future__ import annotations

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
    """A `Platform` that records `atomic_replace` calls and can be told to fail them.

    Without `fail_with`, `atomic_replace` really replaces `dst` with `src`, like the
    real implementations do.
    """

    name: Literal["linux", "windows"] = "linux"
    fail_with: BaseException | None = None
    replace_calls: list[ReplaceCall] = field(default_factory=list)

    def prepare_cuda_libs(self) -> CudaLibsReport:
        return CudaLibsReport(loaded=(), missing=(), error=None)

    def atomic_replace(self, src: Path, dst: Path) -> None:
        self.replace_calls.append(ReplaceCall(src, dst, src.read_bytes()))
        if self.fail_with is not None:
            raise self.fail_with
        src.replace(dst)

    def lock_file(self, path: Path) -> FileLock:
        raise NotImplementedError("FakePlatform.lock_file is not scripted yet")

    def system_dirs(self) -> tuple[Path, ...]:
        return ()
