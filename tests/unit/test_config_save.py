"""`save_config`: validated, normalized, atomic writing of config.toml (LLD §2.3, §2.4).

Real files in tmp_path; the autouse `ard_home` fixture isolates `config_dir()`. The
`fake_platform` fixture (tests/conftest.py) records `atomic_replace` calls.
"""

from __future__ import annotations

import math
import os
import pickle
import tomllib
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core import appdirs
from ard.core.config import (
    AsrConfig,
    Config,
    IngestConfig,
    RetrievalConfig,
    UiConfig,
    load_config,
    save_config,
)
from ard.core.errors import ArdError, ConfigError, ConfigSaveFailed
from fakes import FakePlatform

_IS_ROOT = bool(getattr(os, "geteuid", lambda: -1)() == 0)

OLD_CONTENT = b"version = 1\ntop_n = 12\n\n[asr]\nbatch_size = 1\n"


def _read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _tmp_file(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


# --- defaults and location -----------------------------------------------------------


def test_save_config_defaults_write_only_version(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(), path)
    assert _read_toml(path) == {"version": 1}


def test_save_config_default_path_is_config_dir_config_toml() -> None:
    target = appdirs.config_dir() / "config.toml"
    assert not target.parent.exists()
    save_config(Config(top_n=7))
    assert _read_toml(target) == {"version": 1, "top_n": 7}


def test_save_config_creates_missing_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "config.toml"
    save_config(Config(device="cpu"), path)
    assert _read_toml(path) == {"version": 1, "device": "cpu"}


def test_save_config_file_is_utf8(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(ui=UiConfig(selected_sessions=("Sesja_żółw",))), path)
    assert "Sesja_żółw" in path.read_bytes().decode("utf-8")


def test_save_config_replaces_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(OLD_CONTENT)
    save_config(Config(device="cpu"), path)
    assert _read_toml(path) == {"version": 1, "device": "cpu"}
    assert not _tmp_file(path).exists()


# --- only non-default keys -------------------------------------------------------------


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (Config(top_n=7), {"version": 1, "top_n": 7}),
        (Config(asr=AsrConfig(batch_size=1)), {"version": 1, "asr": {"batch_size": 1}}),
        (
            Config(retrieval=RetrievalConfig(preroll_s=0.5)),
            {"version": 1, "retrieval": {"preroll_s": 0.5}},
        ),
        (
            Config(ingest=IngestConfig(term_post_correction=False)),
            {"version": 1, "ingest": {"term_post_correction": False}},
        ),
        (
            Config(ui=UiConfig(window_geometry="AdnQywADAAA=")),
            {"version": 1, "ui": {"window_geometry": "AdnQywADAAA="}},
        ),
        (
            Config(device="cuda", asr=AsrConfig(model="large-v3-turbo", beam_size=3)),
            {"version": 1, "device": "cuda", "asr": {"model": "large-v3-turbo", "beam_size": 3}},
        ),
    ],
    ids=["top_n", "asr", "retrieval", "ingest", "ui", "mixed"],
)
def test_save_config_writes_only_non_default_keys(
    tmp_path: Path, config: Config, expected: dict[str, Any]
) -> None:
    path = tmp_path / "config.toml"
    save_config(config, path)
    assert _read_toml(path) == expected


def test_save_config_values_equal_to_defaults_are_omitted(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    config = Config(
        device="auto",
        top_n=10,
        asr=AsrConfig(model="large-v3", batch_size=2, beam_size=5),
        retrieval=RetrievalConfig(candidates=50, rrf_k=60, preroll_s=3.0),
        ui=UiConfig(selected_sessions=(), window_geometry=None),
    )
    save_config(config, path)
    assert _read_toml(path) == {"version": 1}


def test_save_config_section_table_only_when_it_has_non_default_key(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(ui=UiConfig(last_seen_version="1.2.3")), path)
    data = _read_toml(path)
    assert set(data) == {"version", "ui"}


def test_save_config_none_values_are_omitted(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(root_folder=None, db_path=None, ui=UiConfig(last_export_dir=None)), path)
    assert _read_toml(path) == {"version": 1}


def test_save_config_paths_written_as_posix_strings(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    root = tmp_path / "Recordings"
    db = tmp_path / "index-dir" / "index.db"
    models = tmp_path / "pack"
    export = tmp_path / "exports"
    config = Config(
        root_folder=root, db_path=db, models_dir=models, ui=UiConfig(last_export_dir=export)
    )
    save_config(config, path)
    assert _read_toml(path) == {
        "version": 1,
        "root_folder": root.as_posix(),
        "db_path": db.as_posix(),
        "models_dir": models.as_posix(),
        "ui": {"last_export_dir": export.as_posix()},
    }


def test_save_config_tuples_written_as_arrays(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    config = Config(
        ingest=IngestConfig(extensions=(".avi", ".wav")),
        ui=UiConfig(selected_sessions=("Session_A", "Session_B")),
    )
    save_config(config, path)
    assert _read_toml(path) == {
        "version": 1,
        "ingest": {"extensions": [".avi", ".wav"]},
        "ui": {"selected_sessions": ["Session_A", "Session_B"]},
    }


# --- round trip ------------------------------------------------------------------------


def test_save_config_round_trips_through_load_config(tmp_path: Path) -> None:
    path = tmp_path / "cfg" / "config.toml"
    config = Config(
        root_folder=tmp_path / "Recordings",
        db_path=tmp_path / "index-dir" / "index.db",
        models_dir=tmp_path / "models pack",
        device="cpu",
        top_n=25,
        asr=AsrConfig(model="large-v3-turbo", batch_size=1, beam_size=3),
        ingest=IngestConfig(extensions=(".avi", ".mp3"), term_post_correction=False),
        retrieval=RetrievalConfig(candidates=100, rrf_k=30, preroll_s=1.25),
        ui=UiConfig(
            selected_sessions=("Session_A", "Sesja_ż"),
            last_export_dir=tmp_path / "exports",
            window_geometry="AdnQywADAAA=",
            last_seen_version="1.2.3",
        ),
    )
    save_config(config, path)
    result = load_config(path)
    assert result.issues == ()
    assert result.config == config


# --- normalization ---------------------------------------------------------------------


def test_save_config_extensions_written_normalized(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(ingest=IngestConfig(extensions=("AVI", "mp4"))), path)
    assert _read_toml(path) == {"version": 1, "ingest": {"extensions": [".avi", ".mp4"]}}


def test_save_config_sessions_written_nfc_and_deduplicated(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    nfd = unicodedata.normalize("NFD", "Sesja_é_1")
    nfc = unicodedata.normalize("NFC", "Sesja_é_1")
    assert nfd != nfc
    save_config(Config(ui=UiConfig(selected_sessions=(nfd, "Session_A", nfc))), path)
    assert _read_toml(path) == {"version": 1, "ui": {"selected_sessions": [nfc, "Session_A"]}}


def test_save_config_relative_path_written_joined_to_file_directory(tmp_path: Path) -> None:
    path = tmp_path / "cfg" / "config.toml"
    save_config(Config(root_folder=Path("rel")), path)
    assert _read_toml(path) == {"version": 1, "root_folder": (path.parent / "rel").as_posix()}


# --- invalid config: ValueError, nothing written ---------------------------------------


INVALID_CONFIGS: list[tuple[str, Config]] = [
    ("top_n_zero", Config(top_n=0)),
    ("top_n_too_big", Config(top_n=51)),
    ("batch_size_bool", Config(asr=AsrConfig(batch_size=True))),
    ("device_gpu", Config(device="gpu")),  # type: ignore[arg-type]
    ("version_zero", Config(version=0)),
    ("version_newer", Config(version=2)),
    ("extensions_empty", Config(ingest=IngestConfig(extensions=()))),
    ("session_empty", Config(ui=UiConfig(selected_sessions=("",)))),
    ("session_separator", Config(ui=UiConfig(selected_sessions=("a/b",)))),
    ("preroll_nan", Config(retrieval=RetrievalConfig(preroll_s=math.nan))),
    ("root_folder_nul", Config(root_folder=Path("/x/a\x00b"))),
    ("root_folder_surrogate", Config(root_folder=Path("/x/\udcff"))),
    ("window_geometry_surrogate", Config(ui=UiConfig(window_geometry="Adn\udcff"))),
    ("session_surrogate", Config(ui=UiConfig(selected_sessions=("Session_\udcff",)))),
    # None only means "default" for optional fields; elsewhere it is a bug (S8 review)
    ("top_n_none", Config(top_n=None)),  # type: ignore[arg-type]
    ("device_none", Config(device=None)),  # type: ignore[arg-type]
    ("sessions_none", Config(ui=UiConfig(selected_sessions=None))),  # type: ignore[arg-type]
    ("preroll_none", Config(retrieval=RetrievalConfig(preroll_s=None))),  # type: ignore[arg-type]
]


@pytest.mark.parametrize(
    "config", [c for _, c in INVALID_CONFIGS], ids=[n for n, _ in INVALID_CONFIGS]
)
def test_save_config_invalid_config_raises_and_writes_nothing(
    tmp_path: Path, config: Config
) -> None:
    directory = tmp_path / "cfg"
    directory.mkdir()
    with pytest.raises(ValueError):
        save_config(config, directory / "config.toml")
    assert sorted(p.name for p in directory.iterdir()) == []


@pytest.mark.parametrize(
    "config", [c for _, c in INVALID_CONFIGS], ids=[n for n, _ in INVALID_CONFIGS]
)
def test_save_config_invalid_config_leaves_existing_file_unchanged(
    tmp_path: Path, config: Config
) -> None:
    directory = tmp_path / "cfg"
    directory.mkdir()
    path = directory / "config.toml"
    path.write_bytes(OLD_CONTENT)
    with pytest.raises(ValueError):
        save_config(config, path)
    assert path.read_bytes() == OLD_CONTENT
    assert sorted(p.name for p in directory.iterdir()) == ["config.toml"]


# --- property: save then load round-trips ----------------------------------------------

_NAME_CHARS = "abcXYZ019_- ąćęłńóśźżĄŻé"
_name = st.text(alphabet=_NAME_CHARS, min_size=1, max_size=10).filter(
    lambda s: s.strip(" ") == s and s not in {".", ".."}
)
_free_text = st.text(alphabet=st.characters(codec="utf-8"), max_size=20)
_extension = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=5).map(
    lambda s: "." + s
)


@st.composite
def _configs(draw: st.DrawFn, base: Path) -> Config:
    def opt_path() -> Path | None:
        parts = draw(st.lists(_name, min_size=1, max_size=3))
        return draw(st.one_of(st.none(), st.just(base.joinpath(*parts))))

    return Config(
        root_folder=opt_path(),
        db_path=opt_path(),
        models_dir=opt_path(),
        device=draw(st.sampled_from(["auto", "cuda", "cpu"])),
        top_n=draw(st.integers(1, 50)),
        asr=AsrConfig(
            model=draw(st.sampled_from(["large-v3", "large-v3-turbo"])),
            batch_size=draw(st.integers(1, 32)),
            beam_size=draw(st.integers(1, 10)),
        ),
        ingest=IngestConfig(
            extensions=tuple(draw(st.lists(_extension, min_size=1, max_size=4, unique=True))),
            term_post_correction=draw(st.booleans()),
        ),
        retrieval=RetrievalConfig(
            candidates=draw(st.integers(10, 200)),
            rrf_k=draw(st.integers(1, 1000)),
            preroll_s=draw(st.floats(0.0, 30.0, allow_nan=False, allow_infinity=False)),
        ),
        ui=UiConfig(
            selected_sessions=tuple(draw(st.lists(_name, max_size=4, unique=True))),
            last_export_dir=opt_path(),
            window_geometry=draw(st.one_of(st.none(), _free_text)),
            last_seen_version=draw(st.one_of(st.none(), _free_text)),
        ),
    )


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(data=st.data())
def test_save_config_then_load_config_round_trips_valid_configs(
    tmp_path: Path, data: st.DataObject
) -> None:
    path = tmp_path / "prop" / "config.toml"
    config = data.draw(_configs(tmp_path / "base"))
    save_config(config, path)
    result = load_config(path)
    assert result.issues == ()
    assert result.config == config


# --- atomic save -----------------------------------------------------------------------


def test_save_config_writes_tmp_in_same_directory_then_atomic_replace(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    config = Config(top_n=7, asr=AsrConfig(batch_size=1))
    save_config(config, path)
    assert len(fake_platform.replace_calls) == 1
    call = fake_platform.replace_calls[0]
    assert call.src == path.with_name("config.toml.tmp")
    assert call.dst == path


def test_save_config_tmp_holds_complete_toml_at_replace_time(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(top_n=7, asr=AsrConfig(batch_size=1)), path)
    call = fake_platform.replace_calls[0]
    expected = {"version": 1, "top_n": 7, "asr": {"batch_size": 1}}
    assert tomllib.loads(call.src_bytes.decode("utf-8")) == expected
    assert path.read_bytes() == call.src_bytes
    assert not _tmp_file(path).exists()


def test_save_config_replace_failure_raises_config_save_failed(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(OLD_CONTENT)
    fake_platform.fail_with = PermissionError("file in use")
    with pytest.raises(ConfigSaveFailed) as exc_info:
        save_config(Config(top_n=7), path)
    assert exc_info.value.params["path"] == str(path)


def test_save_config_replace_failure_keeps_old_file_and_removes_tmp(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    path.write_bytes(OLD_CONTENT)
    fake_platform.fail_with = PermissionError("file in use")
    with pytest.raises(ConfigSaveFailed):
        save_config(Config(top_n=7), path)
    assert path.read_bytes() == OLD_CONTENT
    assert not _tmp_file(path).exists()


def test_save_config_replace_failure_without_old_file_leaves_nothing(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    fake_platform.fail_with = OSError("disk full")
    with pytest.raises(ConfigSaveFailed):
        save_config(Config(top_n=7), path)
    assert not path.exists()
    assert not _tmp_file(path).exists()


def test_save_config_parent_is_regular_file_raises_config_save_failed(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_bytes(b"not a directory")
    path = blocker / "config.toml"
    with pytest.raises(ConfigSaveFailed) as exc_info:
        save_config(Config(top_n=7), path)
    assert exc_info.value.params["path"] == str(path)
    assert blocker.read_bytes() == b"not a directory"


@pytest.mark.linux_only
@pytest.mark.skipif(_IS_ROOT, reason="root ignores permissions")
def test_save_config_unwritable_directory_raises_and_keeps_old_file(tmp_path: Path) -> None:
    directory = tmp_path / "ro"
    directory.mkdir()
    path = directory / "config.toml"
    path.write_bytes(OLD_CONTENT)
    directory.chmod(0o555)  # no new file (config.toml.tmp) can be created inside
    try:
        with pytest.raises(ConfigSaveFailed):
            save_config(Config(top_n=7), path)
    finally:
        directory.chmod(0o755)
    assert path.read_bytes() == OLD_CONTENT
    assert sorted(p.name for p in directory.iterdir()) == ["config.toml"]


# --- the error class -------------------------------------------------------------------


def test_config_save_failed_is_config_error_with_code() -> None:
    assert issubclass(ConfigSaveFailed, ConfigError)
    assert issubclass(ConfigSaveFailed, ArdError)
    assert ConfigSaveFailed.code == "config.save_failed"


def test_config_save_failed_survives_pickle() -> None:
    err = ConfigSaveFailed("cannot write", path="/x/config.toml")
    back = pickle.loads(pickle.dumps(err))  # noqa: S301 (own object, round trip)
    assert type(back) is ConfigSaveFailed
    assert back.detail == "cannot write"
    assert back.params == {"path": "/x/config.toml"}
    assert back.code == "config.save_failed"


def test_save_config_rejects_object_that_is_not_a_config(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    with pytest.raises(ValueError):
        save_config({"top_n": 7}, path)  # type: ignore[arg-type]
    assert not path.exists()


# --- S8 review: symlinks, stale tmp, cleanup on any exception ------------------------------


def _symlink_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not permitted: {exc}")


def test_save_config_through_symlink_updates_target_and_keeps_link(tmp_path: Path) -> None:
    target = tmp_path / "dotfiles" / "ard.toml"
    target.parent.mkdir()
    target.write_text("top_n = 7\n", encoding="utf-8")
    link = tmp_path / "cfg" / "config.toml"
    link.parent.mkdir()
    _symlink_or_skip(link, target)
    save_config(Config(top_n=12), link)
    assert link.is_symlink()
    assert tomllib.loads(target.read_text(encoding="utf-8")) == {"version": 1, "top_n": 12}
    assert list(link.parent.iterdir()) == [link]


def test_save_config_through_dangling_symlink_creates_target(tmp_path: Path) -> None:
    target = tmp_path / "dotfiles" / "ard.toml"
    target.parent.mkdir()
    link = tmp_path / "config.toml"
    _symlink_or_skip(link, target)
    save_config(Config(top_n=12), link)
    assert link.is_symlink()
    assert load_config(link).config == Config(top_n=12)


def test_save_config_stale_tmp_symlink_is_not_followed(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me", encoding="utf-8")
    path = tmp_path / "config.toml"
    _symlink_or_skip(path.with_name("config.toml.tmp"), victim)
    save_config(Config(top_n=12), path)
    assert victim.read_text(encoding="utf-8") == "keep me"
    assert not path.is_symlink()
    assert load_config(path).config == Config(top_n=12)
    assert not path.with_name("config.toml.tmp").exists()


def test_save_config_stale_tmp_file_is_replaced(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.with_name("config.toml.tmp").write_text("half written", encoding="utf-8")
    save_config(Config(top_n=12), path)
    assert load_config(path).config == Config(top_n=12)
    assert not path.with_name("config.toml.tmp").exists()


def test_save_config_non_oserror_during_replace_removes_tmp_and_propagates(
    tmp_path: Path, fake_platform: FakePlatform
) -> None:
    path = tmp_path / "config.toml"
    path.write_text("top_n = 7\n", encoding="utf-8")
    fake_platform.fail_with = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        save_config(Config(top_n=12), path)
    assert path.read_text(encoding="utf-8") == "top_n = 7\n"
    assert not path.with_name("config.toml.tmp").exists()
