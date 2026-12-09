"""Fakes for expensive or OS-level dependencies (LLD §10.3)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ard.core.models.device import GpuInfo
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
    cuda_report: CudaLibsReport = field(
        default_factory=lambda: CudaLibsReport(loaded=(), missing=(), error=None)
    )
    cuda_calls: int = 0
    memory: int | None = None  # what available_memory() reports (bytes; None = unknown)
    memory_calls: int = 0

    def prepare_cuda_libs(self) -> CudaLibsReport:
        self.cuda_calls += 1
        return self.cuda_report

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

    def available_memory(self) -> int | None:
        self.memory_calls += 1
        return self.memory


@dataclass
class FakeClock:
    """A virtual `Clock` (LLD §5.1): `sleep` advances `now` and records the duration; no waiting."""

    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass
class FakeGpuProbe:
    """A scripted `GpuProbe` (LLD §5.1).

    `gpu_info()` returns `info`. `free_mb()` returns the next value of `free_values`; the
    last value repeats, and an empty script gives `None`. With `clock` set, the virtual
    time of every `free_mb()` call is recorded in `free_call_times`.
    """

    info: GpuInfo | None = None
    free_values: list[int | None] = field(default_factory=list)
    clock: FakeClock | None = None
    gpu_info_calls: int = 0
    free_calls: int = 0
    free_call_times: list[float] = field(default_factory=list)

    def gpu_info(self) -> GpuInfo | None:
        self.gpu_info_calls += 1
        return self.info

    def free_mb(self) -> int | None:
        index = min(self.free_calls, len(self.free_values) - 1)
        self.free_calls += 1
        if self.clock is not None:
            self.free_call_times.append(self.clock.monotonic())
        return self.free_values[index] if self.free_values else None
