"""`ConfigStore`: loaded configuration plus validated, atomically saved updates (LLD §2.4).

Real files in tmp_path; the autouse `ard_home` fixture isolates `config_dir()`. The
`fake_platform` fixture (tests/conftest.py) records or fails `atomic_replace`.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ard.core import appdirs
from ard.core.config import (
    AsrConfig,
    Config,
    ConfigStore,
    IngestConfig,
    load_config,
)
from ard.core.errors import ConfigSaveFailed
from fakes import FakePlatform

BROKEN_TOML = "top_n = 10\n[asr\nbatch_size = = 1\n"


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _tmp_file(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


# --- construction -----------------------------------------------------------------------


def test_config_store_missing_file_gives_defaults_and_is_writable(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "config.toml")
    assert store.config == Config()
    assert store.issues == ()
    assert store.read_only is False


def test_config_store_loads_immediately_like_load_config(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", b"top_n = 7\nfoo = 1\n[asr]\nbatch_size = 1\n")
    expected = load_config(path)
    store = ConfigStore(path)
    path.unlink()  # the constructor must already have read the file
    assert store.config == expected.config == Config(top_n=7, asr=AsrConfig(batch_size=1))
    assert store.issues == expected.issues
    assert store.read_only is False


def test_config_store_default_path_is_config_dir_config_toml() -> None:
    target = appdirs.config_dir() / "config.toml"
    _write(target, b"top_n = 7\n")
    store = ConfigStore()
    assert store.config == Config(top_n=7)


# --- update -----------------------------------------------------------------------------


def test_config_store_update_returns_and_stores_new_config(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    new = store.update(top_n=7)
    assert new == Config(top_n=7)
    assert store.config == new


def test_config_store_update_saves_file_that_loads_back(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    new = store.update(top_n=7)
    assert _read_toml(path) == {"version": 1, "top_n": 7}
    assert load_config(path).config == new


def test_config_store_update_default_path_creates_config_file() -> None:
    store = ConfigStore()
    store.update(device="cpu")
    assert _read_toml(appdirs.config_dir() / "config.toml") == {"version": 1, "device": "cpu"}


def test_config_store_update_nested_section(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    new = store.update(asr=replace(store.config.asr, batch_size=1))
    assert new == Config(asr=AsrConfig(batch_size=1))
    assert store.config == new
    assert load_config(path).config == new


def test_config_store_successive_updates_accumulate(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    store.update(top_n=7)
    store.update(device="cpu")
    assert store.config == Config(top_n=7, device="cpu")
    assert load_config(path).config == Config(top_n=7, device="cpu")


def test_config_store_update_returns_normalized_extensions(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path / "config.toml")
    new = store.update(ingest=IngestConfig(extensions=("AVI", "mp4", ".avi")))
    assert new.ingest.extensions == (".avi", ".mp4")
    assert store.config == new


def test_config_store_update_returns_relative_path_joined_to_file_dir(tmp_path: Path) -> None:
    path = tmp_path / "cfg" / "config.toml"
    store = ConfigStore(path)
    new = store.update(db_path=Path("index-dir/index.db"))
    assert new.db_path == path.parent / "index-dir" / "index.db"
    assert store.config == new


def test_config_store_update_uses_atomic_replace(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    store.update(top_n=7)
    assert [(c.src, c.dst) for c in fake_platform.replace_calls] == [
        (path.with_name("config.toml.tmp"), path)
    ]


# --- invalid updates ----------------------------------------------------------------------

INVALID_CHANGES: list[tuple[str, dict[str, Any]]] = [
    ("unknown_field", {"foo": 1}),
    ("asr_not_section", {"asr": 5}),
    ("ui_not_section", {"ui": "x"}),
    ("ingest_wrong_section_type", {"ingest": AsrConfig()}),
    ("top_n_zero", {"top_n": 0}),
    ("device_gpu", {"device": "gpu"}),
    ("batch_size_bool", {"asr": AsrConfig(batch_size=True)}),
    ("top_n_none", {"top_n": None}),
    ("device_none", {"device": None}),
]


@pytest.mark.parametrize(
    "changes", [c for _, c in INVALID_CHANGES], ids=[n for n, _ in INVALID_CHANGES]
)
def test_config_store_invalid_update_raises_and_creates_no_file(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    directory = tmp_path / "cfg"
    directory.mkdir()
    store = ConfigStore(directory / "config.toml")
    with pytest.raises(ValueError):
        store.update(**changes)
    assert store.config == Config()
    assert sorted(p.name for p in directory.iterdir()) == []


@pytest.mark.parametrize(
    "changes", [c for _, c in INVALID_CHANGES], ids=[n for n, _ in INVALID_CHANGES]
)
def test_config_store_invalid_update_keeps_config_and_file(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    path = _write(tmp_path / "config.toml", b"top_n = 7\n")
    store = ConfigStore(path)
    with pytest.raises(ValueError):
        store.update(**changes)
    assert store.config == Config(top_n=7)
    assert path.read_bytes() == b"top_n = 7\n"
    assert not _tmp_file(path).exists()


# --- read-only store ------------------------------------------------------------------------


def test_config_store_newer_version_file_is_read_only(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", b"version = 2\ntop_n = 7\n")
    store = ConfigStore(path)
    assert [i.kind for i in store.issues] == ["newer_version"]
    assert store.read_only is True


def test_config_store_read_only_update_changes_memory_but_not_file(tmp_path: Path) -> None:
    data = b"version = 2\ntop_n = 7\n"
    path = _write(tmp_path / "config.toml", data)
    store = ConfigStore(path)
    new = store.update(top_n=8)
    assert new == Config(top_n=8)
    assert store.config == new
    assert path.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_config_store_read_only_update_still_validates(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", b"version = 2\n")
    store = ConfigStore(path)
    with pytest.raises(ValueError):
        store.update(top_n=0)
    assert store.config == Config()


def test_config_store_read_only_never_calls_atomic_replace(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = _write(tmp_path / "config.toml", b"version = 2\n")
    store = ConfigStore(path)
    store.update(top_n=8)
    assert fake_platform.replace_calls == []


def test_config_store_undecodable_file_is_read_only_and_untouched(tmp_path: Path) -> None:
    data = b"\xff\xfe"
    path = _write(tmp_path / "config.toml", data)
    store = ConfigStore(path)
    assert [i.kind for i in store.issues] == ["parse_error"]
    assert store.read_only is True
    assert store.update(top_n=8) == Config(top_n=8)
    assert store.config == Config(top_n=8)
    assert path.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_config_store_directory_at_path_is_read_only_and_untouched(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.mkdir()
    (path / "inner.txt").write_bytes(b"keep")
    store = ConfigStore(path)
    assert [i.kind for i in store.issues] == ["parse_error"]
    assert store.read_only is True
    assert store.update(top_n=8) == Config(top_n=8)
    assert path.is_dir()
    assert sorted(p.name for p in path.iterdir()) == ["inner.txt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_config_store_broken_toml_set_aside_is_writable(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", BROKEN_TOML.encode("utf-8"))
    store = ConfigStore(path)
    assert [i.kind for i in store.issues] == ["parse_error"]
    assert store.read_only is False
    broken = sorted(tmp_path.glob("config.toml.broken-*"))
    assert len(broken) == 1
    store.update(top_n=7)
    assert _read_toml(path) == {"version": 1, "top_n": 7}
    assert broken[0].read_bytes() == BROKEN_TOML.encode("utf-8")


def test_config_store_file_with_invalid_value_is_writable(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", b"top_n = 0\n")
    store = ConfigStore(path)
    assert [(i.kind, i.key) for i in store.issues] == [("invalid_value", "top_n")]
    assert store.read_only is False
    store.update(device="cpu")
    assert _read_toml(path) == {"version": 1, "device": "cpu"}


# --- save failure -------------------------------------------------------------------------


def test_config_store_save_failure_raises_and_keeps_config(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = _write(tmp_path / "config.toml", b"top_n = 7\n")
    store = ConfigStore(path)
    fake_platform.fail_with = PermissionError("file in use")
    with pytest.raises(ConfigSaveFailed) as exc_info:
        store.update(device="cpu")
    assert exc_info.value.params["path"] == str(path)
    assert store.config == Config(top_n=7)
    assert path.read_bytes() == b"top_n = 7\n"
    assert not _tmp_file(path).exists()


# --- issues -------------------------------------------------------------------------------


def test_config_store_issues_stay_those_of_initial_load(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", b"top_n = 0\nfoo = 1\n")
    store = ConfigStore(path)
    initial = store.issues
    assert [(i.kind, i.key) for i in initial] == [
        ("invalid_value", "top_n"),
        ("unknown_key", "foo"),
    ]
    store.update(device="cpu")
    store.update(top_n=5)
    assert store.issues == initial


# --- S8 review: broken file that could not be set aside -------------------------------------

_IS_ROOT = bool(getattr(os, "geteuid", lambda: -1)() == 0)


@pytest.mark.linux_only
@pytest.mark.skipif(_IS_ROOT, reason="root ignores permissions")
def test_config_store_broken_file_not_set_aside_is_read_only(tmp_path: Path) -> None:
    directory = tmp_path / "ro"
    path = _write(directory / "config.toml", BROKEN_TOML.encode("utf-8"))
    original = path.read_bytes()
    directory.chmod(0o555)  # readable, but the rename to .broken-* fails
    try:
        store = ConfigStore(path)
        assert store.read_only is True
        new = store.update(top_n=7)
    finally:
        directory.chmod(0o755)
    assert new.top_n == 7
    assert store.config.top_n == 7
    assert path.read_bytes() == original
    assert sorted(p.name for p in directory.iterdir()) == ["config.toml"]


def test_config_store_optional_field_can_be_cleared_with_none(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    store.update(root_folder=tmp_path / "Recordings")
    cleared = store.update(root_folder=None)
    assert cleared.root_folder is None
    assert "root_folder" not in _read_toml(path)
