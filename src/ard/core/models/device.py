"""Device detection (pynvml, CUDA / CPU fallback); LLD §5.1."""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ard.core import platform
from ard.core.config import Device
from ard.core.platform import CudaLibsReport

__all__ = [
    "MIN_DRIVER",
    "Clock",
    "DeviceReport",
    "Fallback",
    "GpuInfo",
    "GpuProbe",
    "NvmlProbe",
    "SystemClock",
    "detect_device",
    "free_vram_mb",
    "parse_driver_version",
    "wait_for_vram",
]

MIN_DRIVER: dict[str, tuple[int, int]] = {"linux": (525, 60), "windows": (528, 33)}  # HLD §8.1
Fallback = Literal["requested_cpu", "no_gpu", "old_driver", "cuda_libs"]


@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver_version: str  # as NVML reports it, e.g. "595.99" or "525.60.13"
    total_mb: int
    free_mb: int


@dataclass(frozen=True)
class DeviceReport:
    requested: Device
    chosen: Literal["cuda", "cpu"]
    fallback: Fallback | None
    reason: str
    min_driver: str
    gpu: GpuInfo | None
    cuda_libs: CudaLibsReport | None


class GpuProbe(Protocol):
    def gpu_info(self) -> GpuInfo | None: ...
    def free_mb(self) -> int | None: ...


class NvmlProbe:
    """The real probe: pynvml, GPU index 0 (NVML order); any failure gives ``None``."""

    def gpu_info(self) -> GpuInfo | None:
        def query(pynvml: Any) -> GpuInfo:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return GpuInfo(
                name=str(pynvml.nvmlDeviceGetName(handle)),
                driver_version=str(pynvml.nvmlSystemGetDriverVersion()),
                total_mb=int(mem.total) // _MB,
                free_mb=int(mem.free) // _MB,
            )

        return _with_nvml(query)

    def free_mb(self) -> int | None:
        def query(pynvml: Any) -> int:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free) // _MB

        return _with_nvml(query)


_MB = 2**20


def _with_nvml[T](query: Callable[[Any], T]) -> T | None:
    """Run ``query`` between ``nvmlInit`` and ``nvmlShutdown``; ``None`` on any failure."""
    # Never raises: a missing pynvml, an NVML error or a ctypes failure all mean "no GPU".
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        return query(pynvml)
    except Exception:
        return None
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _safe[T](call: Callable[[], T | None]) -> T | None:
    """A probe call that raises counts as ``None`` (no GPU / not measured)."""
    try:
        return call()
    except Exception:
        return None


class Clock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def parse_driver_version(text: str) -> tuple[int, int] | None:
    """The first two dot-separated parts as non-negative integers; ``None`` otherwise."""
    parts = text.strip().split(".")
    if len(parts) < 2 or not all(p.isascii() and p.isdigit() for p in parts[:2]):
        return None
    return int(parts[0]), int(parts[1])


def detect_device(requested: Device, *, probe: GpuProbe | None = None) -> DeviceReport:
    """Choose ``cuda`` or ``cpu``; never raises. Rules in LLD §5.1, in order."""
    plat = platform.current()
    minimum = MIN_DRIVER[plat.name]
    min_text = f"{minimum[0]}.{minimum[1]:02d}"
    gpu = _safe((probe or NvmlProbe()).gpu_info)

    def cpu(fallback: Fallback, reason: str, libs: CudaLibsReport | None = None) -> DeviceReport:
        return DeviceReport(requested, "cpu", fallback, reason, min_text, gpu, libs)

    if requested == "cpu":
        return cpu("requested_cpu", "CPU requested in the configuration")
    if gpu is None:
        return cpu("no_gpu", "no NVIDIA GPU found by NVML")
    version = parse_driver_version(gpu.driver_version)
    if version is None:
        return cpu("old_driver", f"driver {gpu.driver_version!r} unreadable, need >= {min_text}")
    if version < minimum:
        return cpu("old_driver", f"driver {gpu.driver_version} < {min_text}")
    libs = plat.prepare_cuda_libs()
    if libs.missing:
        return cpu("cuda_libs", f"CUDA libraries missing: {', '.join(libs.missing)}", libs)
    if libs.error is not None:
        return cpu("cuda_libs", f"CUDA libraries failed to load: {libs.error}", libs)
    return DeviceReport(
        requested, "cuda", None, f"driver {gpu.driver_version} >= {min_text}", min_text, gpu, libs
    )


def free_vram_mb(*, probe: GpuProbe | None = None) -> int | None:
    """Free VRAM of GPU 0 in MB; ``None`` without an NVIDIA GPU or NVML."""
    return _safe((probe or NvmlProbe()).free_mb)


def wait_for_vram(
    target_free_mb: int,
    timeout_s: float = 5.0,
    poll_s: float = 0.2,
    *,
    probe: GpuProbe | None = None,
    clock: Clock | None = None,
) -> bool:
    """Poll until free VRAM is at least ``target_free_mb``; ``False`` after ``timeout_s``.

    ``None`` (no GPU, NVML failure) counts as not freed: callers skip the check without a
    GPU. Never sleeps past the deadline; the bound excludes the latency of the probe calls.
    """
    if not (poll_s > 0 and math.isfinite(poll_s)):
        raise ValueError(f"poll_s must be positive and finite, got {poll_s}")
    if not math.isfinite(timeout_s):
        raise ValueError(f"timeout_s must be finite, got {timeout_s}")
    probe = probe or NvmlProbe()
    clock = clock or SystemClock()
    deadline = clock.monotonic() + timeout_s
    while True:
        free = _safe(probe.free_mb)
        if free is not None and free >= target_free_mb:
            return True
        now = clock.monotonic()
        if now >= deadline:
            return False
        clock.sleep(min(poll_s, deadline - now))
