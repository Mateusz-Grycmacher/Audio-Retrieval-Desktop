"""Platform layer: current(), CUDA preloading, atomic replace, file lock, system dirs (LLD §3.4).

Covers HLD §8.4 (all OS-specific code in ``ard.core.platform``), the M0 findings on
CUDA library loading (LLD §3.4 table), ``atomic_replace`` retries on Windows file locks
and the single-writer DB lock (LLD §4.2). The CUDA and Windows logic is tested on every
OS through injected callables over fake library trees under tmp_path; no real CUDA,
no real DLLs. ``system_dirs`` feeds the source folder check (ADR-0022).
"""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest

from ard.core import platform
from ard.core.errors import DbLocked
from ard.core.platform import CudaLibsReport, FileLock
from ard.core.platform.linux import LinuxPlatform
from ard.core.platform.windows import WindowsPlatform

LINUX_PACKAGES = ("cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn")
WINDOWS_PACKAGES = (
    "cuda_runtime",
    "nvjitlink",
    "cublas",
    "cufft",
    "curand",
    "cuda_nvrtc",
    "cudnn",
)
WINDOWS_ENV_VARS = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData")


# --- helpers ------------------------------------------------------------------


def _touch(directory: Path, names: Iterable[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"")


class RecordingLoader:
    """Fake ``ctypes`` loader: records every call; raises for names in ``fail``."""

    def __init__(
        self,
        fail: dict[str, BaseException] | None = None,
        events: list[tuple[str, str]] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.fail = fail or {}
        self.events = events if events is not None else []

    def __call__(self, path: str) -> object:
        self.calls.append(path)
        self.events.append(("load", path))
        exc = self.fail.get(Path(path).name)
        if exc is not None:
            raise exc
        return object()


class RecordingAddDllDirectory:
    def __init__(
        self,
        events: list[tuple[str, str]],
        fail: dict[str, BaseException] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.events = events
        self.fail = fail or {}

    def __call__(self, path: str) -> object:
        self.calls.append(path)
        self.events.append(("dir", path))
        exc = self.fail.get(path)
        if exc is not None:
            raise exc
        return object()


def _windows(
    roots: list[Path],
    loader: RecordingLoader,
    add_dir: RecordingAddDllDirectory | None = None,
    sleep: Callable[[float], None] | None = None,
) -> WindowsPlatform:
    if add_dir is None:
        add_dir = RecordingAddDllDirectory(loader.events)
    return WindowsPlatform(
        cuda_roots=roots,
        load=loader,
        add_dll_directory=add_dir,
        sleep=sleep if sleep is not None else (lambda _s: None),
    )


def _native() -> type[LinuxPlatform] | type[WindowsPlatform]:
    return WindowsPlatform if sys.platform == "win32" else LinuxPlatform


# --- current() ----------------------------------------------------------------


def test_current_returns_injected_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = LinuxPlatform(cuda_roots=[], load=RecordingLoader())
    monkeypatch.setattr(platform, "_instance", fake)
    assert platform.current() is fake


@pytest.mark.parametrize(
    ("sys_platform", "cls", "name"),
    [
        ("linux", LinuxPlatform, "linux"),
        ("win32", WindowsPlatform, "windows"),
    ],
)
def test_current_builds_class_matching_sys_platform(
    monkeypatch: pytest.MonkeyPatch, sys_platform: str, cls: type, name: str
) -> None:
    monkeypatch.setattr(platform, "_instance", None)
    monkeypatch.setattr(sys, "platform", sys_platform)
    result = platform.current()
    assert isinstance(result, cls)
    assert result.name == name


def test_current_returns_same_instance_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "_instance", None)
    assert platform.current() is platform.current()


def test_current_name_matches_running_os(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platform, "_instance", None)
    expected = "windows" if sys.platform == "win32" else "linux"
    assert platform.current().name == expected


@pytest.mark.parametrize(("cls", "name"), [(LinuxPlatform, "linux"), (WindowsPlatform, "windows")])
def test_platform_class_name(cls: type, name: str) -> None:
    assert cls().name == name


# --- prepare_cuda_libs: Linux -------------------------------------------------


def test_linux_cuda_libs_loaded_in_package_order(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    # Create in reverse order so directory creation order cannot drive the result.
    for pkg in reversed(LINUX_PACKAGES):
        _touch(root / pkg / "lib", [f"lib{pkg}.so.1"])
    loader = RecordingLoader()

    report = LinuxPlatform(cuda_roots=[root], load=loader).prepare_cuda_libs()

    expected = [str(root / pkg / "lib" / f"lib{pkg}.so.1") for pkg in LINUX_PACKAGES]
    assert loader.calls == expected
    assert report == CudaLibsReport(
        loaded=tuple(f"lib{pkg}.so.1" for pkg in LINUX_PACKAGES), missing=(), error=None
    )


def test_linux_cuda_libs_in_one_package_loaded_sorted_by_name(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    lib = root / "cudnn" / "lib"
    _touch(lib, ["libcudnn_ops.so.9", "libcudnn.so.9", "libcudnn_adv.so.9"])
    loader = RecordingLoader()

    LinuxPlatform(cuda_roots=[root], load=loader).prepare_cuda_libs()

    assert loader.calls == [
        str(lib / "libcudnn.so.9"),
        str(lib / "libcudnn_adv.so.9"),
        str(lib / "libcudnn_ops.so.9"),
    ]


@pytest.mark.parametrize(
    ("name", "loaded"),
    [
        ("libfoo.so", True),
        ("libfoo.so.1", True),
        ("libfoo.so.12.3.4", True),
        ("libfoo.a", False),
        ("README", False),
        ("foo.so", False),
        ("libfoo.txt", False),
    ],
)
def test_linux_cuda_libs_only_lib_so_files_loaded(tmp_path: Path, name: str, loaded: bool) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cublas" / "lib", [name])
    loader = RecordingLoader()

    report = LinuxPlatform(cuda_roots=[root], load=loader).prepare_cuda_libs()

    assert (report.loaded == (name,)) is loaded
    assert bool(loader.calls) is loaded


def test_linux_cuda_libs_missing_packages_reported_in_order(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cublas" / "lib", ["libcublas.so.12"])
    _touch(root / "curand" / "lib", ["libcurand.so.10"])
    (root / "cudnn").mkdir(parents=True)  # package folder without lib/ counts as missing

    report = LinuxPlatform(cuda_roots=[root], load=RecordingLoader()).prepare_cuda_libs()

    assert report.missing == ("cuda_runtime", "cufft", "cuda_nvrtc", "cudnn")
    assert report.loaded == ("libcublas.so.12", "libcurand.so.10")
    assert report.error is None


def test_linux_cuda_libs_empty_lib_dir_is_not_missing(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    for pkg in LINUX_PACKAGES:
        (root / pkg / "lib").mkdir(parents=True)

    report = LinuxPlatform(cuda_roots=[root], load=RecordingLoader()).prepare_cuda_libs()

    assert report == CudaLibsReport(loaded=(), missing=(), error=None)


def test_linux_cuda_libs_no_roots_loads_nothing(tmp_path: Path) -> None:
    loader = RecordingLoader()

    report = LinuxPlatform(cuda_roots=[], load=loader).prepare_cuda_libs()

    assert loader.calls == []
    assert report == CudaLibsReport(loaded=(), missing=LINUX_PACKAGES, error=None)


def test_linux_cuda_libs_every_root_searched_per_package(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _touch(first / "cublas" / "lib", ["libcublas.so.12"])
    _touch(second / "cuda_runtime" / "lib", ["libcudart.so.12"])
    _touch(second / "cublas" / "lib", ["libcublasLt.so.12"])
    loader = RecordingLoader()

    report = LinuxPlatform(cuda_roots=[first, second], load=loader).prepare_cuda_libs()

    assert loader.calls == [
        str(second / "cuda_runtime" / "lib" / "libcudart.so.12"),
        str(first / "cublas" / "lib" / "libcublas.so.12"),
        str(second / "cublas" / "lib" / "libcublasLt.so.12"),
    ]
    assert report.loaded == ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
    assert report.missing == ("cufft", "curand", "cuda_nvrtc", "cudnn")


def test_linux_cuda_libs_failed_load_recorded_and_loading_continues(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cuda_runtime" / "lib", ["libcudart.so.12"])
    _touch(root / "cublas" / "lib", ["libcublas.so.12", "libcublasLt.so.12"])
    _touch(root / "cudnn" / "lib", ["libcudnn.so.9"])
    loader = RecordingLoader(
        fail={
            "libcublas.so.12": OSError("undefined symbol: first_failure"),
            "libcudnn.so.9": OSError("second failure"),
        }
    )

    report = LinuxPlatform(cuda_roots=[root], load=loader).prepare_cuda_libs()

    assert len(loader.calls) == 4
    assert report.loaded == ("libcudart.so.12", "libcublasLt.so.12")
    assert report.error is not None
    assert "libcublas.so.12" in report.error
    assert "undefined symbol: first_failure" in report.error


@pytest.mark.parametrize("exc", [OSError("boom"), RuntimeError("boom"), ValueError("boom")])
def test_linux_cuda_libs_never_raises(tmp_path: Path, exc: Exception) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cuda_runtime" / "lib", ["libcudart.so.12"])
    loader = RecordingLoader(fail={"libcudart.so.12": exc})

    report = LinuxPlatform(cuda_roots=[root], load=loader).prepare_cuda_libs()

    assert report.loaded == ()
    assert report.error is not None
    assert "boom" in report.error


# --- prepare_cuda_libs: Windows logic (runs on every OS) -----------------------


def test_windows_cuda_libs_loaded_in_package_order(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    for pkg in reversed(WINDOWS_PACKAGES):
        _touch(root / pkg / "bin", [f"{pkg}64.dll"])
    loader = RecordingLoader()

    report = _windows([root], loader).prepare_cuda_libs()

    expected = [str(root / pkg / "bin" / f"{pkg}64.dll") for pkg in WINDOWS_PACKAGES]
    assert loader.calls == expected
    assert report == CudaLibsReport(
        loaded=tuple(f"{pkg}64.dll" for pkg in WINDOWS_PACKAGES), missing=(), error=None
    )


def test_windows_cuda_libs_dll_directory_added_before_its_dlls(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    runtime = root / "cuda_runtime" / "bin"
    cublas = root / "cublas" / "bin"
    _touch(runtime, ["cudart64_12.dll"])
    _touch(cublas, ["cublas64_12.dll"])
    loader = RecordingLoader()

    _windows([root], loader).prepare_cuda_libs()

    assert loader.events == [
        ("dir", str(runtime)),
        ("load", str(runtime / "cudart64_12.dll")),
        ("dir", str(cublas)),
        ("load", str(cublas / "cublas64_12.dll")),
    ]


def test_windows_cuda_libs_cublaslt_loaded_before_other_dlls(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    bin_dir = root / "cublas" / "bin"
    # Plain name order would put cublas64_12.dll before cublasLt64_12.dll.
    _touch(bin_dir, ["nvblas64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"])
    loader = RecordingLoader()

    report = _windows([root], loader).prepare_cuda_libs()

    assert loader.calls == [
        str(bin_dir / "cublasLt64_12.dll"),
        str(bin_dir / "cublas64_12.dll"),
        str(bin_dir / "nvblas64_12.dll"),
    ]
    assert report.loaded == ("cublasLt64_12.dll", "cublas64_12.dll", "nvblas64_12.dll")


@pytest.mark.parametrize(
    ("name", "loaded"),
    [
        ("cudnn64_9.dll", True),
        ("README.txt", False),
        ("cudnn64_9.lib", False),
        ("libcudnn.so.9", False),
    ],
)
def test_windows_cuda_libs_only_dll_files_loaded(tmp_path: Path, name: str, loaded: bool) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cudnn" / "bin", [name])
    loader = RecordingLoader()

    report = _windows([root], loader).prepare_cuda_libs()

    assert (report.loaded == (name,)) is loaded
    assert bool(loader.calls) is loaded


def test_windows_cuda_libs_missing_packages_reported_in_order(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "nvjitlink" / "bin", ["nvJitLink_120_0.dll"])
    _touch(root / "cudnn" / "bin", ["cudnn64_9.dll"])
    _touch(root / "cublas" / "lib", ["cublas.lib"])  # lib/ is not bin/: still missing
    loader = RecordingLoader()
    add_dir = RecordingAddDllDirectory(loader.events)

    report = _windows([root], loader, add_dir).prepare_cuda_libs()

    assert report.missing == ("cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc")
    assert report.loaded == ("nvJitLink_120_0.dll", "cudnn64_9.dll")
    assert add_dir.calls == [str(root / "nvjitlink" / "bin"), str(root / "cudnn" / "bin")]


def test_windows_cuda_libs_no_roots_loads_nothing(tmp_path: Path) -> None:
    loader = RecordingLoader()
    add_dir = RecordingAddDllDirectory(loader.events)

    report = _windows([], loader, add_dir).prepare_cuda_libs()

    assert loader.events == []
    assert report == CudaLibsReport(loaded=(), missing=WINDOWS_PACKAGES, error=None)


def test_windows_cuda_libs_every_root_searched_per_package(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _touch(first / "cublas" / "bin", ["cublas64_12.dll"])
    _touch(second / "cuda_runtime" / "bin", ["cudart64_12.dll"])
    _touch(second / "cublas" / "bin", ["cublasLt64_12.dll"])
    loader = RecordingLoader()
    add_dir = RecordingAddDllDirectory(loader.events)

    _windows([first, second], loader, add_dir).prepare_cuda_libs()

    assert add_dir.calls == [
        str(second / "cuda_runtime" / "bin"),
        str(first / "cublas" / "bin"),
        str(second / "cublas" / "bin"),
    ]
    assert loader.calls == [
        str(second / "cuda_runtime" / "bin" / "cudart64_12.dll"),
        str(first / "cublas" / "bin" / "cublas64_12.dll"),
        str(second / "cublas" / "bin" / "cublasLt64_12.dll"),
    ]


def test_windows_cuda_libs_failed_load_recorded_and_loading_continues(tmp_path: Path) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cublas" / "bin", ["cublasLt64_12.dll", "cublas64_12.dll"])
    _touch(root / "cudnn" / "bin", ["cudnn64_9.dll"])
    loader = RecordingLoader(
        fail={
            "cublasLt64_12.dll": OSError("[WinError 126] first failure"),
            "cudnn64_9.dll": OSError("second failure"),
        }
    )

    report = _windows([root], loader).prepare_cuda_libs()

    assert len(loader.calls) == 3
    assert report.loaded == ("cublas64_12.dll",)
    assert report.error is not None
    assert "cublasLt64_12.dll" in report.error
    assert "first failure" in report.error


@pytest.mark.parametrize("exc", [OSError("boom"), RuntimeError("boom")])
def test_windows_cuda_libs_failing_add_dll_directory_skips_directory(
    tmp_path: Path, exc: Exception
) -> None:
    root = tmp_path / "nvidia"
    runtime = root / "cuda_runtime" / "bin"
    cublas = root / "cublas" / "bin"
    _touch(runtime, ["cudart64_12.dll"])
    _touch(cublas, ["cublas64_12.dll"])
    loader = RecordingLoader()
    add_dir = RecordingAddDllDirectory(loader.events, fail={str(runtime): exc})

    report = _windows([root], loader, add_dir).prepare_cuda_libs()

    assert loader.calls == [str(cublas / "cublas64_12.dll")]
    assert report.loaded == ("cublas64_12.dll",)
    assert report.error is not None
    assert "boom" in report.error


@pytest.mark.parametrize("exc", [OSError("boom"), RuntimeError("boom")])
def test_windows_cuda_libs_never_raises(tmp_path: Path, exc: Exception) -> None:
    root = tmp_path / "nvidia"
    _touch(root / "cuda_runtime" / "bin", ["cudart64_12.dll"])
    loader = RecordingLoader(fail={"cudart64_12.dll": exc})

    report = _windows([root], loader).prepare_cuda_libs()

    assert report.loaded == ()
    assert report.error is not None
    assert "boom" in report.error


# --- atomic_replace -----------------------------------------------------------

BOTH_CLASSES = pytest.mark.parametrize("cls", [LinuxPlatform, WindowsPlatform])


@BOTH_CLASSES
def test_atomic_replace_overwrites_existing_destination(tmp_path: Path, cls: type) -> None:
    src = tmp_path / "config.toml.tmp"
    dst = tmp_path / "config.toml"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")

    cls().atomic_replace(src, dst)

    assert dst.read_text(encoding="utf-8") == "new"
    assert not src.exists()


@BOTH_CLASSES
def test_atomic_replace_creates_missing_destination(tmp_path: Path, cls: type) -> None:
    src = tmp_path / "config.toml.tmp"
    dst = tmp_path / "config.toml"
    src.write_text("new", encoding="utf-8")

    cls().atomic_replace(src, dst)

    assert dst.read_text(encoding="utf-8") == "new"
    assert not src.exists()


class FlakyReplace:
    """Stand-in for ``os.replace``: raises ``errors`` in turn, then does the real replace."""

    def __init__(self, errors: list[BaseException]) -> None:
        self.errors = list(errors)
        self.calls = 0
        self._real = os.replace

    def __call__(self, src: object, dst: object) -> None:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        self._real(src, dst)  # type: ignore[arg-type]


def _pair(tmp_path: Path) -> tuple[Path, Path]:
    src = tmp_path / "db.tmp"
    dst = tmp_path / "db.sqlite"
    src.write_text("new", encoding="utf-8")
    dst.write_text("old", encoding="utf-8")
    return src, dst


def test_linux_atomic_replace_permission_error_propagates_without_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = _pair(tmp_path)
    flaky = FlakyReplace([PermissionError(errno.EACCES, "locked")])
    monkeypatch.setattr(os, "replace", flaky)

    with pytest.raises(PermissionError):
        LinuxPlatform().atomic_replace(src, dst)
    assert flaky.calls == 1


@pytest.mark.parametrize("failures", [1, 3, 9])
def test_windows_atomic_replace_retries_permission_error_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    src, dst = _pair(tmp_path)
    flaky = FlakyReplace([PermissionError(errno.EACCES, "locked")] * failures)
    monkeypatch.setattr(os, "replace", flaky)
    sleeps: list[float] = []

    WindowsPlatform(sleep=sleeps.append).atomic_replace(src, dst)

    assert flaky.calls == failures + 1
    assert sleeps == [0.1] * failures
    assert dst.read_text(encoding="utf-8") == "new"
    assert not src.exists()


def test_windows_atomic_replace_gives_up_after_ten_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = _pair(tmp_path)
    errors: list[BaseException] = [PermissionError(errno.EACCES, f"locked {i}") for i in range(11)]
    flaky = FlakyReplace(errors)
    monkeypatch.setattr(os, "replace", flaky)
    sleeps: list[float] = []

    with pytest.raises(PermissionError, match="locked 9"):
        WindowsPlatform(sleep=sleeps.append).atomic_replace(src, dst)
    assert flaky.calls == 10
    assert sleeps == [0.1] * 9
    assert dst.read_text(encoding="utf-8") == "old"


@pytest.mark.parametrize(
    "exc",
    [
        FileNotFoundError(errno.ENOENT, "gone"),
        OSError(errno.EXDEV, "cross-device"),
    ],
)
def test_windows_atomic_replace_other_oserror_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: OSError
) -> None:
    src, dst = _pair(tmp_path)
    flaky = FlakyReplace([exc])
    monkeypatch.setattr(os, "replace", flaky)
    sleeps: list[float] = []

    with pytest.raises(type(exc)):
        WindowsPlatform(sleep=sleeps.append).atomic_replace(src, dst)
    assert flaky.calls == 1
    assert sleeps == []


# --- lock_file (real OS lock of the running OS) ---------------------------------


@pytest.fixture
def native() -> platform.Platform:
    """The implementation for the running OS (what ``current()`` returns), with real OS locks."""
    return _native()()


def test_lock_file_creates_file_and_returns_lock(tmp_path: Path, native: platform.Platform) -> None:
    path = tmp_path / "ard.db.lock"

    lock = native.lock_file(path)
    try:
        assert isinstance(lock, FileLock)
        assert lock.path == path
        assert path.is_file()
    finally:
        lock.close()


def test_lock_file_held_lock_raises_db_locked(tmp_path: Path, native: platform.Platform) -> None:
    path = tmp_path / "ard.db.lock"

    with native.lock_file(path), pytest.raises(DbLocked) as info:
        native.lock_file(path)
    assert info.value.code == "db.locked"
    assert info.value.params["path"] == str(path)


def test_lock_file_can_be_locked_again_after_close(
    tmp_path: Path, native: platform.Platform
) -> None:
    path = tmp_path / "ard.db.lock"
    native.lock_file(path).close()

    second = native.lock_file(path)
    second.close()


def test_lock_file_released_when_with_block_ends(tmp_path: Path, native: platform.Platform) -> None:
    path = tmp_path / "ard.db.lock"
    lock = native.lock_file(path)
    with lock as entered:
        assert entered is lock

    native.lock_file(path).close()


def test_lock_file_close_is_idempotent(tmp_path: Path, native: platform.Platform) -> None:
    lock = native.lock_file(tmp_path / "ard.db.lock")
    lock.close()
    lock.close()


def test_lock_file_not_deleted_on_close(tmp_path: Path, native: platform.Platform) -> None:
    path = tmp_path / "ard.db.lock"
    native.lock_file(path).close()
    assert path.is_file()


def test_lock_file_existing_lock_file_can_be_locked(
    tmp_path: Path, native: platform.Platform
) -> None:
    path = tmp_path / "ard.db.lock"
    path.write_bytes(b"")  # left behind by an earlier run

    with native.lock_file(path) as lock:
        assert lock.path == path


def test_lock_file_different_paths_lock_independently(
    tmp_path: Path, native: platform.Platform
) -> None:
    with native.lock_file(tmp_path / "a.db.lock"), native.lock_file(tmp_path / "b.db.lock"):
        pass


# --- system_dirs (ADR-0022) ---------------------------------------------------


def test_linux_system_dirs_are_fixed_os_folders() -> None:
    expected = tuple(
        Path(p)
        for p in (
            "/bin",
            "/boot",
            "/dev",
            "/etc",
            "/lib",
            "/lib32",
            "/lib64",
            "/proc",
            "/sbin",
            "/sys",
            "/usr",
            "/var",
        )
    )
    assert LinuxPlatform().system_dirs() == expected


@pytest.mark.parametrize(
    "allowed",
    ["/", "/home", "/tmp", "/media", "/mnt", "/run", "/run/media"],  # noqa: S108
)
def test_linux_system_dirs_exclude_user_locations(allowed: str) -> None:
    assert Path(allowed) not in LinuxPlatform().system_dirs()


def _set_windows_env(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> None:
    for var in WINDOWS_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    for var, value in values.items():
        monkeypatch.setenv(var, value)


def test_windows_system_dirs_from_environment_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "SystemRoot": "C:\\Windows",
        "ProgramFiles": "C:\\Program Files",
        "ProgramFiles(x86)": "C:\\Program Files (x86)",
        "ProgramData": "C:\\ProgramData",
    }
    _set_windows_env(monkeypatch, values)

    result = WindowsPlatform().system_dirs()

    assert isinstance(result, tuple)
    assert result == tuple(Path(values[var]) for var in WINDOWS_ENV_VARS)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, ()),
        ({"SystemRoot": "C:\\Windows"}, ("C:\\Windows",)),
        (
            {"SystemRoot": "", "ProgramData": "D:\\ProgramData"},
            ("D:\\ProgramData",),
        ),
        (
            {"ProgramFiles": "C:\\Program Files", "ProgramFiles(x86)": ""},
            ("C:\\Program Files",),
        ),
    ],
)
def test_windows_system_dirs_skip_unset_or_empty_variables(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, str], expected: tuple[str, ...]
) -> None:
    _set_windows_env(monkeypatch, values)
    assert WindowsPlatform().system_dirs() == tuple(Path(v) for v in expected)


def test_windows_system_dirs_without_duplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_windows_env(
        monkeypatch,
        {
            "SystemRoot": "C:\\Windows",
            "ProgramFiles": "C:\\Program Files",
            "ProgramFiles(x86)": "C:\\Program Files",
            "ProgramData": "C:\\ProgramData",
        },
    )
    assert WindowsPlatform().system_dirs() == (
        Path("C:\\Windows"),
        Path("C:\\Program Files"),
        Path("C:\\ProgramData"),
    )


def test_default_cuda_roots_put_the_bundle_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    roots = platform.default_cuda_roots()
    assert roots[0] == tmp_path / "nvidia"


def test_default_cuda_roots_without_bundle_are_the_venv_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    roots = platform.default_cuda_roots()
    assert all(root.name == "nvidia" for root in roots)


# --- review fixes: never raising, lock error mapping, close -----------------------


def _raise(exc: BaseException) -> Callable[..., object]:
    def fail(*_args: object, **_kwargs: object) -> object:
        raise exc

    return fail


def test_load_cuda_packages_survives_failing_listing(tmp_path: Path) -> None:
    (tmp_path / "cublas" / "lib").mkdir(parents=True)
    report = platform.load_cuda_packages(
        [tmp_path],
        ["cublas", "cudnn"],
        "lib",
        _raise(PermissionError("denied")),  # type: ignore[arg-type]
        lambda _p: None,
    )
    assert report.loaded == ()
    assert report.missing == ("cudnn",)
    assert report.error is not None
    assert "denied" in report.error


@pytest.mark.parametrize("cls", [LinuxPlatform, WindowsPlatform])
def test_prepare_cuda_libs_survives_failing_root_discovery(
    cls: type[LinuxPlatform] | type[WindowsPlatform], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platform, "default_cuda_roots", _raise(RuntimeError("broken nvidia")))
    report = cls(load=lambda _p: None).prepare_cuda_libs()
    assert report.loaded == ()
    assert report.error is not None
    assert "broken nvidia" in report.error


def test_windows_prepare_cuda_libs_registers_directories_once(tmp_path: Path) -> None:
    (tmp_path / "cublas" / "bin").mkdir(parents=True)
    added: list[str] = []
    win = WindowsPlatform(
        cuda_roots=[tmp_path], load=lambda _p: None, add_dll_directory=added.append
    )
    first = win.prepare_cuda_libs()
    second = win.prepare_cuda_libs()
    assert first == second
    assert added == [str(tmp_path / "cublas" / "bin")]


@pytest.mark.linux_only
def test_linux_lock_file_other_os_errors_are_not_db_locked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fcntl

    monkeypatch.setattr(fcntl, "flock", _raise(OSError(errno.ENOLCK, "no locks")))
    with pytest.raises(OSError) as info:
        LinuxPlatform().lock_file(tmp_path / "x.lock")
    assert not isinstance(info.value, DbLocked)
    assert info.value.errno == errno.ENOLCK


def test_file_lock_close_ignores_release_failure(tmp_path: Path) -> None:
    fd = os.open(tmp_path / "x.lock", os.O_RDWR | os.O_CREAT)
    lock = FileLock(tmp_path / "x.lock", fd, _raise(OSError("unlock failed")))  # type: ignore[arg-type]
    lock.close()  # closing the handle releases the lock anyway
    with pytest.raises(OSError):
        os.fstat(fd)


# --- available_memory (M2 S5, ADR-0030) -----------------------------------------
#
# LinuxPlatform takes the meminfo path as a test-only constructor parameter
# (`meminfo`, default /proc/meminfo), like `cuda_roots` and `load`.

MEMINFO = """\
MemTotal:       32617844 kB
MemFree:         1234567 kB
MemAvailable:   20123456 kB
Buffers:          345678 kB
Cached:         12345678 kB
SwapTotal:       8388604 kB
"""


def _meminfo(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "meminfo"
    path.write_text(text, encoding="utf-8")
    return path


def test_linux_available_memory_reads_mem_available_in_bytes(tmp_path: Path) -> None:
    linux = LinuxPlatform(meminfo=_meminfo(tmp_path, MEMINFO))
    assert linux.available_memory() == 20123456 * 1024


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("MemTotal:       32617844 kB\nMemFree:         1234567 kB\n", id="no_line"),
        pytest.param("MemAvailable:   lots kB\n", id="not_a_number"),
        pytest.param("MemAvailable:\n", id="no_value"),
        pytest.param("", id="empty"),
        pytest.param("\x00\xff garbage", id="garbage"),
    ],
)
def test_linux_available_memory_unparsable_gives_none(tmp_path: Path, text: str) -> None:
    linux = LinuxPlatform(meminfo=_meminfo(tmp_path, text))
    assert linux.available_memory() is None


def test_linux_available_memory_unreadable_file_gives_none(tmp_path: Path) -> None:
    assert LinuxPlatform(meminfo=tmp_path / "missing").available_memory() is None


def test_linux_available_memory_directory_gives_none(tmp_path: Path) -> None:
    assert LinuxPlatform(meminfo=tmp_path).available_memory() is None


@pytest.mark.linux_only
def test_linux_available_memory_real_system_is_positive_int() -> None:
    value = LinuxPlatform().available_memory()
    assert isinstance(value, int)
    assert value > 0


@pytest.mark.windows_only
def test_windows_available_memory_real_system_is_positive_int() -> None:
    value = WindowsPlatform().available_memory()
    assert isinstance(value, int)
    assert value > 0


@pytest.mark.linux_only
def test_windows_available_memory_off_windows_gives_none() -> None:
    # GlobalMemoryStatusEx is unavailable off Windows: the failure gives None, never a crash.
    assert WindowsPlatform().available_memory() is None


# --- children without Ctrl+C (M2 S11 review) ----------------------------------------------------


@pytest.mark.linux_only
def test_child_started_without_ctrl_c_never_gets_it() -> None:
    code = "import os, signal; os.kill(os.getpid(), signal.SIGINT); print('alive')"
    with LinuxPlatform().children_without_ctrl_c():
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)  # noqa: S603
    assert (done.returncode, done.stdout.strip()) == (0, "alive"), done.stderr


@pytest.mark.linux_only
def test_ctrl_c_of_the_parent_is_only_delayed() -> None:
    seen: list[str] = []
    before = signal.signal(signal.SIGINT, lambda *_: seen.append("SIGINT"))
    try:
        with LinuxPlatform().children_without_ctrl_c():
            os.kill(os.getpid(), signal.SIGINT)
            assert seen == []
        assert seen == ["SIGINT"]
    finally:
        signal.signal(signal.SIGINT, before)


def test_children_without_ctrl_c_works_on_this_system() -> None:
    with pytest.raises(KeyError), _native()().children_without_ctrl_c():
        raise KeyError("passes through")
