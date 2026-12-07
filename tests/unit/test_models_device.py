"""Device detection: driver check, CUDA / CPU fallback, VRAM polling (LLD §5.1, HLD §8.1).

Everything runs offline without a GPU: the GPU is a scripted `FakeGpuProbe`, the platform
(and its CUDA library report) is the injected `FakePlatform`, time is a virtual
`FakeClock`, and the `NvmlProbe` tests replace the pynvml functions with fakes.
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

import pytest

from ard.core.config import Device
from ard.core.models import device
from ard.core.models.device import (
    MIN_DRIVER,
    GpuInfo,
    NvmlProbe,
    SystemClock,
    detect_device,
    free_vram_mb,
    parse_driver_version,
    wait_for_vram,
)
from ard.core.platform import CudaLibsReport
from fakes import FakeClock, FakeGpuProbe, FakePlatform

MB = 2**20
REQUESTED_GPU = ("auto", "cuda")  # "cuda" behaves like "auto" (LLD §5.1)


def gpu(driver: str = "595.99") -> GpuInfo:
    return GpuInfo(name="Synthetic GPU", driver_version=driver, total_mb=6144, free_mb=5000)


@pytest.fixture
def linux(fake_platform: FakePlatform) -> FakePlatform:
    fake_platform.name = "linux"
    return fake_platform


@pytest.fixture
def windows(fake_platform: FakePlatform) -> FakePlatform:
    fake_platform.name = "windows"
    return fake_platform


# --- parse_driver_version ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("595.99", (595, 99)),
        ("525.60.13", (525, 60)),
        ("528.33", (528, 33)),
        ("0.0", (0, 0)),
    ],
)
def test_parse_driver_version_takes_first_two_parts(text: str, expected: tuple[int, int]) -> None:
    assert parse_driver_version(text) == expected


@pytest.mark.parametrize(
    "text", ["", "abc", "525", "525.", ".60", "525.x", "x.60", "-1.2", "525.-1"]
)
def test_parse_driver_version_returns_none_for_invalid_text(text: str) -> None:
    assert parse_driver_version(text) is None


def test_min_driver_matches_hld_per_platform() -> None:
    assert MIN_DRIVER == {"linux": (525, 60), "windows": (528, 33)}


# --- detect_device: rule order ----------------------------------------------------------


def test_detect_device_requested_cpu_chooses_cpu_without_loading_cuda(linux: FakePlatform) -> None:
    probe = FakeGpuProbe(info=gpu())

    report = detect_device("cpu", probe=probe)

    assert report.requested == "cpu"
    assert report.chosen == "cpu"
    assert report.fallback == "requested_cpu"
    assert report.gpu == gpu()  # still probed, for Diagnostics
    assert report.cuda_libs is None
    assert linux.cuda_calls == 0


def test_detect_device_requested_cpu_reports_no_gpu_when_probe_finds_none(
    linux: FakePlatform,
) -> None:
    report = detect_device("cpu", probe=FakeGpuProbe(info=None))

    assert report.chosen == "cpu"
    assert report.fallback == "requested_cpu"
    assert report.gpu is None
    assert linux.cuda_calls == 0


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_no_gpu_falls_back_to_cpu(linux: FakePlatform, requested: Device) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=None))

    assert report.requested == requested
    assert report.chosen == "cpu"
    assert report.fallback == "no_gpu"
    assert report.gpu is None
    assert report.cuda_libs is None
    assert linux.cuda_calls == 0


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_old_driver_falls_back_with_both_versions_in_reason(
    linux: FakePlatform, requested: Device
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu("510.47")))

    assert report.chosen == "cpu"
    assert report.fallback == "old_driver"
    assert "510.47" in report.reason
    assert "525.60" in report.reason
    assert report.min_driver == "525.60"
    assert report.gpu == gpu("510.47")
    assert report.cuda_libs is None
    assert linux.cuda_calls == 0


@pytest.mark.parametrize("driver", ["525.59", "524.99.1", "100.0"])
@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_driver_below_linux_minimum_is_old_driver(
    linux: FakePlatform, requested: Device, driver: str
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu(driver)))

    assert report.fallback == "old_driver"
    assert linux.cuda_calls == 0


@pytest.mark.parametrize("driver", ["", "unknown", "525", "525.x"])
@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_unparsable_driver_is_old_driver(
    linux: FakePlatform, requested: Device, driver: str
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu(driver)))

    assert report.chosen == "cpu"
    assert report.fallback == "old_driver"
    assert report.cuda_libs is None
    assert linux.cuda_calls == 0


@pytest.mark.parametrize("driver", ["525.60", "525.60.13", "526.0", "595.99"])
@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_driver_at_or_above_linux_minimum_chooses_cuda(
    linux: FakePlatform, requested: Device, driver: str
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu(driver)))

    assert report.chosen == "cuda"
    assert report.fallback is None


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_windows_uses_windows_minimum(
    windows: FakePlatform, requested: Device
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu("527.99")))

    assert report.fallback == "old_driver"
    assert "527.99" in report.reason
    assert "528.33" in report.reason
    assert report.min_driver == "528.33"
    assert windows.cuda_calls == 0


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_same_driver_is_enough_on_linux(
    linux: FakePlatform, requested: Device
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu("527.99")))

    assert report.chosen == "cuda"
    assert report.fallback is None


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_driver_at_windows_minimum_chooses_cuda(
    windows: FakePlatform, requested: Device
) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=gpu("528.33")))

    assert report.chosen == "cuda"
    assert report.fallback is None


@pytest.mark.parametrize(
    ("platform_name", "expected"), [("linux", "525.60"), ("windows", "528.33")]
)
@pytest.mark.parametrize("requested", ["auto", "cuda", "cpu"])
def test_detect_device_min_driver_string_follows_platform(
    fake_platform: FakePlatform,
    platform_name: Literal["linux", "windows"],
    expected: str,
    requested: Device,
) -> None:
    fake_platform.name = platform_name

    report = detect_device(requested, probe=FakeGpuProbe(info=gpu()))

    assert report.min_driver == expected


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_missing_cuda_package_falls_back_with_package_in_reason(
    linux: FakePlatform, requested: Device
) -> None:
    linux.cuda_report = CudaLibsReport(loaded=("libcudart.so.12",), missing=("cudnn",), error=None)

    report = detect_device(requested, probe=FakeGpuProbe(info=gpu()))

    assert report.chosen == "cpu"
    assert report.fallback == "cuda_libs"
    assert "cudnn" in report.reason
    assert report.cuda_libs == linux.cuda_report
    assert report.gpu == gpu()
    assert linux.cuda_calls == 1


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_cuda_load_error_falls_back_with_error_in_reason(
    linux: FakePlatform, requested: Device
) -> None:
    error = "libsynthetic.so.1: cannot open shared object file"
    linux.cuda_report = CudaLibsReport(loaded=(), missing=(), error=error)

    report = detect_device(requested, probe=FakeGpuProbe(info=gpu()))

    assert report.chosen == "cpu"
    assert report.fallback == "cuda_libs"
    assert error in report.reason
    assert report.cuda_libs == linux.cuda_report
    assert linux.cuda_calls == 1


@pytest.mark.parametrize("requested", REQUESTED_GPU)
def test_detect_device_all_good_chooses_cuda(linux: FakePlatform, requested: Device) -> None:
    linux.cuda_report = CudaLibsReport(loaded=("libcudart.so.12",), missing=(), error=None)

    report = detect_device(requested, probe=FakeGpuProbe(info=gpu("595.99")))

    assert report.requested == requested
    assert report.chosen == "cuda"
    assert report.fallback is None
    assert report.cuda_libs == linux.cuda_report
    assert report.gpu == gpu("595.99")
    assert report.min_driver == "525.60"
    assert linux.cuda_calls == 1


@pytest.mark.parametrize("requested", ["auto", "cuda", "cpu"])
def test_detect_device_never_raises_without_gpu(linux: FakePlatform, requested: Device) -> None:
    report = detect_device(requested, probe=FakeGpuProbe(info=None))

    assert report.chosen == "cpu"
    assert report.fallback is not None


# --- free_vram_mb -----------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 4321, None])
def test_free_vram_mb_passes_probe_value_through(value: int | None) -> None:
    probe = FakeGpuProbe(free_values=[value])

    assert free_vram_mb(probe=probe) == value
    assert probe.free_calls == 1


# --- wait_for_vram ----------------------------------------------------------------------


def test_wait_for_vram_returns_true_at_once_when_already_free() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[5000], clock=clock)

    assert wait_for_vram(4000, timeout_s=5.0, poll_s=0.2, probe=probe, clock=clock) is True
    assert clock.sleeps == []
    assert probe.free_calls == 1


def test_wait_for_vram_returns_true_when_target_exactly_reached() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[4000], clock=clock)

    assert wait_for_vram(4000, probe=probe, clock=clock) is True
    assert clock.sleeps == []


def test_wait_for_vram_returns_true_after_value_rises() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000, 2500, 4500], clock=clock)

    assert wait_for_vram(4000, timeout_s=5.0, poll_s=0.25, probe=probe, clock=clock) is True
    assert probe.free_calls == 3
    assert clock.sleeps == [0.25, 0.25]


def test_wait_for_vram_returns_false_after_timeout_when_never_freed() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is False
    assert sum(clock.sleeps) <= 1.0
    assert probe.free_call_times[-1] >= 1.0  # one more check at the deadline


def test_wait_for_vram_never_sleeps_past_deadline() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000], clock=clock)

    assert wait_for_vram(4000, timeout_s=0.875, poll_s=0.25, probe=probe, clock=clock) is False
    assert sum(clock.sleeps) <= 0.875
    assert probe.free_call_times[-1] >= 0.875


def test_wait_for_vram_sleeps_poll_interval_with_shorter_last_sleep() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000], clock=clock)

    wait_for_vram(4000, timeout_s=0.875, poll_s=0.25, probe=probe, clock=clock)

    assert clock.sleeps[:-1] == [0.25] * (len(clock.sleeps) - 1)
    assert 0 < clock.sleeps[-1] <= 0.25
    assert clock.sleeps == [0.25, 0.25, 0.25, 0.125]


def test_wait_for_vram_measures_deadline_from_current_clock() -> None:
    clock = FakeClock(now=1000.0)
    probe = FakeGpuProbe(free_values=[1000], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is False
    assert sum(clock.sleeps) == pytest.approx(1.0)
    assert probe.free_call_times[-1] >= 1001.0


def test_wait_for_vram_value_reached_at_deadline_check_returns_true() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000, 1000, 1000, 1000, 4000], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is True
    assert probe.free_call_times[-1] == pytest.approx(1.0)


def test_wait_for_vram_without_gpu_counts_as_not_freed() -> None:
    # "Could not measure" must not look like "freed"; callers skip the check without a GPU.
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[None], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is False
    assert sum(clock.sleeps) == pytest.approx(1.0)


def test_wait_for_vram_none_after_gpu_counts_as_not_freed() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000, None], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is False
    assert probe.free_calls > 2
    assert sum(clock.sleeps) <= 1.0


def test_wait_for_vram_none_then_freed_returns_true() -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000, None, 4500], clock=clock)

    assert wait_for_vram(4000, timeout_s=1.0, poll_s=0.25, probe=probe, clock=clock) is True
    assert probe.free_calls == 3


# --- NvmlProbe (pynvml replaced by fakes; no real NVML calls) ---------------------------


@dataclass
class _MemoryInfo:
    total: int
    free: int
    used: int = 0


@dataclass
class _FakeNvml:
    driver: str = "595.99"
    name: str = "Synthetic GPU"
    memory: _MemoryInfo = field(default_factory=lambda: _MemoryInfo(6144 * MB + 123, 5000 * MB + 7))
    calls: list[str] = field(default_factory=list)

    def init(self) -> None:
        self.calls.append("init")

    def shutdown(self) -> None:
        self.calls.append("shutdown")

    def handle(self, index: int) -> object:
        self.calls.append(f"handle:{index}")
        return object()

    def get_name(self, handle: object) -> str:
        return self.name

    def get_driver(self) -> str:
        return self.driver

    def get_memory(self, handle: object, *args: object, **kwargs: object) -> _MemoryInfo:
        return self.memory


@pytest.fixture
def fake_nvml(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeNvml]:
    pynvml = importlib.import_module("pynvml")
    fake = _FakeNvml()
    monkeypatch.setattr(pynvml, "nvmlInit", fake.init)
    monkeypatch.setattr(pynvml, "nvmlShutdown", fake.shutdown)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", fake.handle)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetName", fake.get_name)
    monkeypatch.setattr(pynvml, "nvmlSystemGetDriverVersion", fake.get_driver)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMemoryInfo", fake.get_memory)
    yield fake


@pytest.fixture
def nvml_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    pynvml = importlib.import_module("pynvml")

    def fail() -> None:
        raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)

    monkeypatch.setattr(pynvml, "nvmlInit", fail)


@pytest.mark.usefixtures("nvml_missing")
def test_nvml_probe_gpu_info_returns_none_when_nvml_init_fails() -> None:
    assert NvmlProbe().gpu_info() is None


@pytest.mark.usefixtures("nvml_missing")
def test_nvml_probe_free_mb_returns_none_when_nvml_init_fails() -> None:
    assert NvmlProbe().free_mb() is None


def test_nvml_probe_gpu_info_maps_nvml_values_to_megabytes(fake_nvml: _FakeNvml) -> None:
    info = NvmlProbe().gpu_info()

    assert info == GpuInfo(
        name="Synthetic GPU", driver_version="595.99", total_mb=6144, free_mb=5000
    )
    assert "handle:0" in fake_nvml.calls
    assert fake_nvml.calls[-1] == "shutdown"


def test_nvml_probe_free_mb_maps_bytes_to_megabytes(fake_nvml: _FakeNvml) -> None:
    assert NvmlProbe().free_mb() == 5000
    assert fake_nvml.calls[-1] == "shutdown"


@pytest.mark.usefixtures("nvml_missing")
def test_detect_device_with_default_probe_falls_back_when_nvml_missing(linux: FakePlatform) -> None:
    report = detect_device("auto")

    assert report.chosen == "cpu"
    assert report.fallback == "no_gpu"
    assert linux.cuda_calls == 0


# --- SystemClock ------------------------------------------------------------------------


def test_system_clock_satisfies_clock_protocol() -> None:
    clock: device.Clock = SystemClock()

    first = clock.monotonic()
    second = clock.monotonic()

    assert isinstance(first, float)
    assert second >= first


def _nvml_error() -> Exception:
    pynvml = importlib.import_module("pynvml")
    return pynvml.NVMLError(pynvml.NVML_ERROR_GPU_IS_LOST)  # type: ignore[no-any-return]


@pytest.mark.parametrize("call", ["gpu_info", "free_mb"])
def test_nvml_probe_returns_none_and_shuts_down_when_query_fails(
    fake_nvml: _FakeNvml, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    pynvml = importlib.import_module("pynvml")

    def lost(index: int) -> object:
        raise _nvml_error()

    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lost)

    assert getattr(NvmlProbe(), call)() is None
    assert fake_nvml.calls == ["init", "shutdown"]


@pytest.mark.parametrize("call", ["gpu_info", "free_mb"])
def test_nvml_probe_ignores_shutdown_error(
    fake_nvml: _FakeNvml, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    pynvml = importlib.import_module("pynvml")

    def broken_shutdown() -> None:
        raise _nvml_error()

    monkeypatch.setattr(pynvml, "nvmlShutdown", broken_shutdown)

    assert getattr(NvmlProbe(), call)() is not None


class _RaisingProbe:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    def gpu_info(self) -> GpuInfo | None:
        raise self.exc

    def free_mb(self) -> int | None:
        raise self.exc


@pytest.mark.parametrize("exc", [ImportError("no pynvml"), OSError("ctypes"), RuntimeError("x")])
@pytest.mark.parametrize(
    ("requested", "fallback"),
    [("auto", "no_gpu"), ("cuda", "no_gpu"), ("cpu", "requested_cpu")],
)
def test_detect_device_treats_raising_probe_as_no_gpu(
    linux: FakePlatform, exc: BaseException, requested: Device, fallback: str
) -> None:
    report = detect_device(requested, probe=_RaisingProbe(exc))

    assert report.chosen == "cpu"
    assert report.fallback == fallback
    assert report.gpu is None
    assert linux.cuda_calls == 0


def test_free_vram_mb_treats_raising_probe_as_none() -> None:
    assert free_vram_mb(probe=_RaisingProbe(OSError("ctypes"))) is None


def test_wait_for_vram_treats_raising_probe_as_not_freed() -> None:
    clock = FakeClock()

    assert (
        wait_for_vram(
            4000, timeout_s=0.5, poll_s=0.25, probe=_RaisingProbe(OSError("x")), clock=clock
        )
        is False
    )


@pytest.mark.parametrize("poll_s", [0.0, -1.0, math.nan, math.inf])
def test_wait_for_vram_rejects_bad_poll_interval(poll_s: float) -> None:
    with pytest.raises(ValueError):
        wait_for_vram(4000, poll_s=poll_s, probe=FakeGpuProbe(free_values=[1]), clock=FakeClock())


@pytest.mark.parametrize("timeout_s", [math.nan, math.inf, -math.inf])
def test_wait_for_vram_rejects_non_finite_timeout(timeout_s: float) -> None:
    with pytest.raises(ValueError):
        wait_for_vram(
            4000, timeout_s=timeout_s, probe=FakeGpuProbe(free_values=[1]), clock=FakeClock()
        )


@pytest.mark.parametrize("timeout_s", [0.0, -1.0])
def test_wait_for_vram_zero_or_negative_timeout_checks_once(timeout_s: float) -> None:
    clock = FakeClock()
    probe = FakeGpuProbe(free_values=[1000], clock=clock)

    assert wait_for_vram(4000, timeout_s=timeout_s, probe=probe, clock=clock) is False
    assert probe.free_calls == 1
    assert clock.sleeps == []


@pytest.mark.parametrize("text", ["595.99 ", " 595.99", "595.99\n"])
def test_parse_driver_version_ignores_surrounding_whitespace(text: str) -> None:
    assert parse_driver_version(text) == (595, 99)


@pytest.mark.parametrize("call", ["gpu_info", "free_mb"])
def test_nvml_probe_returns_none_on_non_nvml_error(
    fake_nvml: _FakeNvml, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    pynvml = importlib.import_module("pynvml")

    def broken(index: int) -> object:
        raise OSError("ctypes failure")

    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", broken)

    assert getattr(NvmlProbe(), call)() is None
    assert fake_nvml.calls == ["init", "shutdown"]


@pytest.mark.parametrize("call", ["gpu_info", "free_mb"])
def test_nvml_probe_returns_none_when_pynvml_cannot_be_imported(
    monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` raise ImportError

    assert getattr(NvmlProbe(), call)() is None
