"""`load_config`: reading config.toml, never failing (LLD §2.3, §2.4, HLD §4.1).

Real files in tmp_path; the autouse `ard_home` fixture isolates `config_dir()`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core import appdirs
from ard.core.config import (
    CONFIG_VERSION,
    AsrConfig,
    Config,
    LoadResult,
    UiConfig,
    load_config,
)

BROKEN_NAME = re.compile(r"^config\.toml\.broken-\d{8}-\d{6}(-\d+)?$")

VALID_TOML = """\
version = 1
root_folder = "{root}"
db_path = "index-dir/index.db"
device = "cpu"
top_n = 12

[asr]
batch_size = 1

[ui]
selected_sessions = ["Session_A", "Sesja_ż"]
"""

_IS_ROOT = bool(getattr(os, "geteuid", lambda: -1)() == 0)

BROKEN_TOML = "top_n = 10\n[asr\nbatch_size = = 1\n"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _broken_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("config.toml.broken-*"))


# --- no file ------------------------------------------------------------------------


def test_load_config_missing_default_file_gives_defaults_without_issues() -> None:
    result = load_config()
    assert isinstance(result, LoadResult)
    assert result.config == Config()
    assert result.issues == ()


def test_load_config_missing_explicit_file_gives_defaults_without_issues(tmp_path: Path) -> None:
    result = load_config(tmp_path / "nowhere" / "config.toml")
    assert result.config == Config()
    assert result.issues == ()


# --- valid file ---------------------------------------------------------------------


def test_load_config_default_path_is_config_dir_config_toml() -> None:
    _write(appdirs.config_dir() / "config.toml", "top_n = 7\n")
    result = load_config()
    assert result.issues == ()
    assert result.config == Config(top_n=7)


def test_load_config_explicit_path_loads_values(tmp_path: Path) -> None:
    root = tmp_path / "Recordings"
    path = _write(tmp_path / "cfg" / "my.toml", VALID_TOML.format(root=root.as_posix()))
    result = load_config(path)
    assert result.issues == ()
    assert result.config == Config(
        version=CONFIG_VERSION,
        root_folder=root,
        db_path=tmp_path / "cfg" / "index-dir" / "index.db",
        device="cpu",
        top_n=12,
        asr=AsrConfig(batch_size=1),
        ui=UiConfig(selected_sessions=("Session_A", "Sesja_ż")),
    )


def test_load_config_relative_path_resolved_against_file_directory(tmp_path: Path) -> None:
    path = _write(tmp_path / "somewhere" / "config.toml", 'models_dir = "pack"\n')
    result = load_config(path)
    assert result.issues == ()
    assert result.config.models_dir == tmp_path / "somewhere" / "pack"


def test_load_config_valid_file_left_untouched(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", VALID_TOML.format(root=tmp_path.as_posix()))
    before = path.read_bytes()
    load_config(path)
    assert path.read_bytes() == before
    assert _broken_files(tmp_path) == []


# --- syntax error ---------------------------------------------------------------------


def test_load_config_syntax_error_gives_defaults_and_parse_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", BROKEN_TOML)
    result = load_config(path)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert result.issues[0].detail


def test_load_config_syntax_error_renames_file_to_broken_copy(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", BROKEN_TOML)
    original = path.read_bytes()
    load_config(path)
    assert not path.exists()
    broken = _broken_files(tmp_path)
    assert len(broken) == 1
    assert BROKEN_NAME.match(broken[0].name), broken[0].name
    assert broken[0].read_bytes() == original


def test_load_config_second_broken_file_does_not_overwrite_first(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", BROKEN_TOML)
    first = path.read_bytes()
    load_config(path)
    _write(path, "this is = = not toml either\n")
    second = path.read_bytes()
    result = load_config(path)
    assert [i.kind for i in result.issues] == ["parse_error"]
    broken = _broken_files(tmp_path)
    assert len(broken) == 2
    assert all(BROKEN_NAME.match(p.name) for p in broken), [p.name for p in broken]
    assert sorted(p.read_bytes() for p in broken) == sorted([first, second])
    assert not path.exists()


def test_load_config_after_broken_rename_next_load_gives_defaults(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", BROKEN_TOML)
    load_config(path)
    result = load_config(path)
    assert result.config == Config()
    assert result.issues == ()


@pytest.mark.linux_only
@pytest.mark.skipif(_IS_ROOT, reason="root ignores permissions")
def test_load_config_rename_failure_still_parse_error_and_file_stays(tmp_path: Path) -> None:
    directory = tmp_path / "ro"
    path = _write(directory / "config.toml", BROKEN_TOML)
    original = path.read_bytes()
    directory.chmod(0o555)  # readable, but no rename possible inside
    try:
        result = load_config(path)
    finally:
        directory.chmod(0o755)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert path.read_bytes() == original
    assert _broken_files(directory) == []


# --- unreadable / undecodable --------------------------------------------------------


def test_load_config_utf8_bom_is_accepted(tmp_path: Path) -> None:
    # Older Windows editors save UTF-8 with a BOM; that is not a broken file.
    path = tmp_path / "config.toml"
    path.write_bytes(b"\xef\xbb\xbftop_n = 7\n")
    result = load_config(path)
    assert result.config.top_n == 7
    assert result.issues == ()
    assert _broken_files(tmp_path) == []


def test_load_config_not_utf8_gives_parse_error_and_leaves_file(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    data = b'top_n = 7\nroot_folder = "\xff\xfe\xfa"\n'
    path.write_bytes(data)
    result = load_config(path)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert path.read_bytes() == data
    assert _broken_files(tmp_path) == []


def test_load_config_path_is_directory_gives_parse_error(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.mkdir()
    result = load_config(path)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert path.is_dir()
    assert _broken_files(tmp_path) == []


@pytest.mark.linux_only
@pytest.mark.skipif(_IS_ROOT, reason="root ignores permissions")
def test_load_config_unreadable_file_gives_parse_error_and_leaves_file(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "top_n = 7\n")
    path.chmod(0o000)
    try:
        result = load_config(path)
    finally:
        path.chmod(0o644)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert path.read_text(encoding="utf-8") == "top_n = 7\n"
    assert _broken_files(tmp_path) == []


# --- version, unknown and invalid keys ----------------------------------------------------


def test_load_config_newer_version_gives_defaults_and_leaves_file(tmp_path: Path) -> None:
    text = f"version = {CONFIG_VERSION + 1}\ntop_n = 7\nfuture_key = 1\n"
    path = _write(tmp_path / "config.toml", text)
    result = load_config(path)
    assert result.config == Config()
    assert [i.kind for i in result.issues] == ["newer_version"]
    assert path.read_text(encoding="utf-8") == text
    assert _broken_files(tmp_path) == []


def test_load_config_unknown_and_invalid_keys_passed_through(tmp_path: Path) -> None:
    text = 'foo = 1\ntop_n = 0\ndevice = "cpu"\n\n[asr]\nbar = true\nbatch_size = true\n'
    path = _write(tmp_path / "config.toml", text)
    result = load_config(path)
    assert result.config == Config(device="cpu")
    assert [(i.kind, i.key) for i in result.issues] == [
        ("unknown_key", "foo"),
        ("invalid_value", "top_n"),
        ("unknown_key", "asr.bar"),
        ("invalid_value", "asr.batch_size"),
    ]
    assert isinstance(result.issues, tuple)
    assert path.read_text(encoding="utf-8") == text
    assert _broken_files(tmp_path) == []


# --- review fixes: content that makes tomllib raise something else (S7 review) ----


@pytest.mark.parametrize(
    "text",
    [
        "top_n = 1" + "0" * 5000 + "\n",  # tomllib: ValueError (int digit limit)
        "x = " + "[" * 5000 + "]" * 5000 + "\n",  # tomllib: RecursionError
    ],
    ids=["huge-int", "deep-nesting"],
)
def test_load_config_pathological_toml_is_set_aside_as_parse_error(
    tmp_path: Path, text: str
) -> None:
    path = _write(tmp_path / "config.toml", text)
    result = load_config(path)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("parse_error", "")]
    assert not path.exists()
    assert len(_broken_files(tmp_path)) == 1


def test_load_config_overflowing_number_is_invalid_value(tmp_path: Path) -> None:
    path = _write(tmp_path / "config.toml", "[retrieval]\npreroll_s = 1" + "0" * 400 + "\n")
    result = load_config(path)
    assert result.config == Config()
    assert [(i.kind, i.key) for i in result.issues] == [("invalid_value", "retrieval.preroll_s")]


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=50)
@given(data=st.one_of(st.binary(max_size=200), st.text(max_size=200).map(str.encode)))
def test_load_config_never_raises_on_arbitrary_content(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(data)
    result = load_config(path)
    assert isinstance(result, LoadResult)
    assert isinstance(result.config, Config)
