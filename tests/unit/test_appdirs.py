"""Application directories: ARD_HOME and platformdirs mapping (LLD §2.1, HLD §4.1)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import platformdirs
import pytest

from ard.core import appdirs
from ard.core.appdirs import APP_NAME

ALL_FUNCTIONS: list[Callable[[], Path]] = [
    appdirs.config_dir,
    appdirs.data_dir,
    appdirs.state_dir,
    appdirs.logs_dir,
    appdirs.models_dir,
    appdirs.temp_dir,
    appdirs.default_db_path,
]

# (function, path relative to ARD_HOME)
ARD_HOME_TABLE: list[tuple[Callable[[], Path], Path]] = [
    (appdirs.config_dir, Path("config")),
    (appdirs.data_dir, Path("data")),
    (appdirs.state_dir, Path("state")),
    (appdirs.temp_dir, Path("temp")),
    (appdirs.logs_dir, Path("state", "logs")),
    (appdirs.models_dir, Path("data", "models")),
    (appdirs.default_db_path, Path("data", "index.db")),
]

# (derived function, base function, child name)
DERIVED_TABLE: list[tuple[Callable[[], Path], Callable[[], Path], str]] = [
    (appdirs.logs_dir, appdirs.state_dir, "logs"),
    (appdirs.models_dir, appdirs.data_dir, "models"),
    (appdirs.default_db_path, appdirs.data_dir, "index.db"),
]


def _ids(
    table: Sequence[tuple[Callable[[], Path], object] | tuple[Callable[[], Path], object, object]],
) -> list[str]:
    return [row[0].__name__ for row in table]


def test_app_name_is_audio_retrieval() -> None:
    assert APP_NAME == "AudioRetrieval"


@pytest.mark.parametrize(("func", "rel"), ARD_HOME_TABLE, ids=_ids(ARD_HOME_TABLE))
def test_appdirs_placed_under_ard_home_when_set(
    func: Callable[[], Path], rel: Path, ard_home: Path
) -> None:
    result = func()
    assert isinstance(result, Path)
    assert result == ard_home / rel


@pytest.mark.parametrize(("func", "base", "name"), DERIVED_TABLE, ids=_ids(DERIVED_TABLE))
def test_appdirs_derived_path_follows_base_without_ard_home(
    func: Callable[[], Path], base: Callable[[], Path], name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ARD_HOME", raising=False)
    assert func() == base() / name


@pytest.mark.parametrize(("func", "base", "name"), DERIVED_TABLE, ids=_ids(DERIVED_TABLE))
def test_appdirs_derived_path_follows_base_with_ard_home(
    func: Callable[[], Path], base: Callable[[], Path], name: str
) -> None:
    assert func() == base() / name


def _platform_expected() -> dict[str, Path]:
    return {
        "config_dir": Path(platformdirs.user_config_dir(APP_NAME, appauthor=False, roaming=True)),
        "data_dir": Path(platformdirs.user_data_dir(APP_NAME, appauthor=False)),
        "state_dir": Path(platformdirs.user_state_dir(APP_NAME, appauthor=False)),
        "temp_dir": Path(tempfile.gettempdir()) / APP_NAME,
    }


BASE_FUNCTIONS: list[Callable[[], Path]] = [
    appdirs.config_dir,
    appdirs.data_dir,
    appdirs.state_dir,
    appdirs.temp_dir,
]


@pytest.mark.parametrize("func", BASE_FUNCTIONS, ids=lambda f: f.__name__)
def test_appdirs_uses_platformdirs_when_ard_home_unset(
    func: Callable[[], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ARD_HOME", raising=False)
    assert func() == _platform_expected()[func.__name__]


@pytest.mark.parametrize("func", BASE_FUNCTIONS, ids=lambda f: f.__name__)
def test_appdirs_treats_empty_ard_home_as_unset(
    func: Callable[[], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ARD_HOME", "")
    assert func() == _platform_expected()[func.__name__]


@pytest.mark.parametrize(("func", "rel"), ARD_HOME_TABLE, ids=_ids(ARD_HOME_TABLE))
def test_appdirs_makes_relative_ard_home_absolute(
    func: Callable[[], Path], rel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARD_HOME", "rel_home")
    result = func()
    assert result.is_absolute()
    assert result.resolve() == (tmp_path / "rel_home" / rel).resolve()


@pytest.mark.parametrize(("func", "rel"), ARD_HOME_TABLE, ids=_ids(ARD_HOME_TABLE))
def test_appdirs_reads_ard_home_at_call_time(
    func: Callable[[], Path], rel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "home_a"
    second = tmp_path / "home_b"
    monkeypatch.setenv("ARD_HOME", str(first))
    assert func() == first / rel
    monkeypatch.setenv("ARD_HOME", str(second))
    assert func() == second / rel


def test_appdirs_does_not_create_directories_under_ard_home(ard_home: Path) -> None:
    for func in ALL_FUNCTIONS:
        func()
    assert not ard_home.exists()


def test_appdirs_does_not_create_directories_for_relative_ard_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ARD_HOME", "rel_home")
    for func in ALL_FUNCTIONS:
        func()
    assert not (tmp_path / "rel_home").exists()


@pytest.mark.linux_only
def test_appdirs_does_not_create_platform_directories_without_ard_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Redirect XDG locations and the system temp dir into tmp_path so the real home is untouched.
    monkeypatch.delenv("ARD_HOME", raising=False)
    for var, sub in [
        ("XDG_CONFIG_HOME", "xdg_config"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_STATE_HOME", "xdg_state"),
    ]:
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "sys_tmp"))
    (tmp_path / "sys_tmp").mkdir()
    for func in ALL_FUNCTIONS:
        func()
    created = sorted(p.name for p in tmp_path.iterdir())
    assert created == ["sys_tmp"]
    assert not any((tmp_path / "sys_tmp").iterdir())


@pytest.mark.windows_only
def test_appdirs_windows_locations_without_ard_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """HLD §4.1: config in roaming %APPDATA%, data/models/DB and logs in %LOCALAPPDATA%."""
    monkeypatch.delenv("ARD_HOME", raising=False)
    local = Path(os.environ["LOCALAPPDATA"])
    assert appdirs.config_dir() == Path(os.environ["APPDATA"]) / APP_NAME
    assert appdirs.data_dir() == local / APP_NAME
    assert appdirs.logs_dir() == local / APP_NAME / "logs"
