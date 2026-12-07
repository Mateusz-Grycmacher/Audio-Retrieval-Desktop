"""Configuration data model and `validate` (LLD §2.2, §2.4 "Validation rules", HLD §4.1).

Synthetic values only. `validate` must never raise, whatever the raw mapping holds.
"""

from __future__ import annotations

import dataclasses
import math
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ard.core import appdirs
from ard.core.config import (
    CONFIG_VERSION,
    AsrConfig,
    Config,
    ConfigIssue,
    IngestConfig,
    RetrievalConfig,
    UiConfig,
    validate,
)
from ard.core.paths import DEFAULT_EXTENSIONS

ISSUE_KINDS = {"parse_error", "unknown_key", "invalid_value", "newer_version"}


def _kinds_and_keys(issues: list[ConfigIssue]) -> list[tuple[str, str]]:
    return [(i.kind, i.key) for i in issues]


# --- Data model ---------------------------------------------------------------


def test_config_defaults_match_lld() -> None:
    cfg = Config()
    assert cfg.version == CONFIG_VERSION == 1
    assert cfg.root_folder is None
    assert cfg.db_path is None
    assert cfg.models_dir is None
    assert cfg.device == "auto"
    assert cfg.top_n == 10
    assert cfg.asr == AsrConfig(model="large-v3", batch_size=2, beam_size=5)
    assert cfg.ingest == IngestConfig(extensions=DEFAULT_EXTENSIONS, term_post_correction=True)
    assert cfg.retrieval == RetrievalConfig(candidates=50, rrf_k=60, preroll_s=3.0)
    assert cfg.ui == UiConfig(
        selected_sessions=(), last_export_dir=None, window_geometry=None, last_seen_version=None
    )
    assert cfg.ingest.extensions == DEFAULT_EXTENSIONS


@pytest.mark.parametrize(
    ("obj", "attr"),
    [
        (Config(), "top_n"),
        (AsrConfig(), "batch_size"),
        (IngestConfig(), "extensions"),
        (RetrievalConfig(), "rrf_k"),
        (UiConfig(), "selected_sessions"),
    ],
)
def test_config_dataclasses_are_frozen(obj: object, attr: str) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, attr, 1)


def test_config_resolved_db_path_defaults_to_appdirs_at_call_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Config()
    assert cfg.resolved_db_path() == appdirs.default_db_path()
    monkeypatch.setenv("ARD_HOME", str(tmp_path / "other_home"))
    assert cfg.resolved_db_path() == tmp_path / "other_home" / "data" / "index.db"


def test_config_resolved_models_dir_defaults_to_appdirs_at_call_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Config()
    assert cfg.resolved_models_dir() == appdirs.models_dir()
    monkeypatch.setenv("ARD_HOME", str(tmp_path / "other_home"))
    assert cfg.resolved_models_dir() == tmp_path / "other_home" / "data" / "models"


def test_config_resolved_paths_return_set_fields(tmp_path: Path) -> None:
    cfg = Config(db_path=tmp_path / "x" / "index.db", models_dir=tmp_path / "m")
    assert cfg.resolved_db_path() == tmp_path / "x" / "index.db"
    assert cfg.resolved_models_dir() == tmp_path / "m"


# --- validate: happy path -------------------------------------------------------


def test_validate_empty_dict_gives_defaults_without_issues() -> None:
    cfg, issues = validate({})
    assert cfg == Config()
    assert issues == []


def test_validate_full_valid_dict_applies_every_value(tmp_path: Path) -> None:
    root = tmp_path / "root"
    db = tmp_path / "db" / "index.db"
    models = tmp_path / "models"
    export = tmp_path / "export"
    raw: dict[str, Any] = {
        "version": 1,
        "root_folder": root.as_posix(),
        "db_path": db.as_posix(),
        "models_dir": models.as_posix(),
        "device": "cpu",
        "top_n": 25,
        "asr": {"model": "large-v3-turbo", "batch_size": 4, "beam_size": 3},
        "ingest": {"extensions": [".avi", ".mp3"], "term_post_correction": False},
        "retrieval": {"candidates": 100, "rrf_k": 30, "preroll_s": 5},
        "ui": {
            "selected_sessions": ["Session_A", "Session_B"],
            "last_export_dir": export.as_posix(),
            "window_geometry": "AdnQywADAAA=",
            "last_seen_version": "1.2.3",
        },
    }
    cfg, issues = validate(raw)
    assert issues == []
    assert cfg == Config(
        version=1,
        root_folder=root,
        db_path=db,
        models_dir=models,
        device="cpu",
        top_n=25,
        asr=AsrConfig(model="large-v3-turbo", batch_size=4, beam_size=3),
        ingest=IngestConfig(extensions=(".avi", ".mp3"), term_post_correction=False),
        retrieval=RetrievalConfig(candidates=100, rrf_k=30, preroll_s=5.0),
        ui=UiConfig(
            selected_sessions=("Session_A", "Session_B"),
            last_export_dir=export,
            window_geometry="AdnQywADAAA=",
            last_seen_version="1.2.3",
        ),
    )
    assert isinstance(cfg.root_folder, Path)
    assert isinstance(cfg.db_path, Path)
    assert isinstance(cfg.models_dir, Path)
    assert isinstance(cfg.ui.last_export_dir, Path)
    assert type(cfg.retrieval.preroll_s) is float
    assert isinstance(cfg.ingest.extensions, tuple)
    assert isinstance(cfg.ui.selected_sessions, tuple)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ({"top_n": 1}, Config(top_n=1)),
        ({"top_n": 50}, Config(top_n=50)),
        ({"asr": {"batch_size": 1}}, Config(asr=AsrConfig(batch_size=1))),
        ({"asr": {"batch_size": 32}}, Config(asr=AsrConfig(batch_size=32))),
        ({"asr": {"beam_size": 1}}, Config(asr=AsrConfig(beam_size=1))),
        ({"asr": {"beam_size": 10}}, Config(asr=AsrConfig(beam_size=10))),
        ({"retrieval": {"candidates": 10}}, Config(retrieval=RetrievalConfig(candidates=10))),
        ({"retrieval": {"candidates": 200}}, Config(retrieval=RetrievalConfig(candidates=200))),
        ({"retrieval": {"rrf_k": 1}}, Config(retrieval=RetrievalConfig(rrf_k=1))),
        ({"retrieval": {"rrf_k": 1000}}, Config(retrieval=RetrievalConfig(rrf_k=1000))),
        ({"retrieval": {"preroll_s": 0}}, Config(retrieval=RetrievalConfig(preroll_s=0.0))),
        ({"retrieval": {"preroll_s": 30}}, Config(retrieval=RetrievalConfig(preroll_s=30.0))),
        ({"retrieval": {"preroll_s": 30.0}}, Config(retrieval=RetrievalConfig(preroll_s=30.0))),
        ({"retrieval": {"preroll_s": 0.5}}, Config(retrieval=RetrievalConfig(preroll_s=0.5))),
        ({"device": "auto"}, Config(device="auto")),
        ({"device": "cuda"}, Config(device="cuda")),
        ({"asr": {"model": "large-v3"}}, Config(asr=AsrConfig(model="large-v3"))),
        ({"ingest": {"term_post_correction": True}}, Config()),
        ({"ui": {"window_geometry": ""}}, Config(ui=UiConfig(window_geometry=""))),
        ({"ui": {"selected_sessions": []}}, Config()),
    ],
)
def test_validate_accepts_range_boundaries_and_literals(
    raw: dict[str, Any], expected: Config
) -> None:
    cfg, issues = validate(raw)
    assert issues == []
    assert cfg == expected


def test_validate_preroll_int_is_stored_as_float() -> None:
    cfg, _ = validate({"retrieval": {"preroll_s": 5}})
    assert cfg.retrieval.preroll_s == 5.0
    assert type(cfg.retrieval.preroll_s) is float


# --- validate: invalid values ---------------------------------------------------

# (raw, dotted key of the single expected invalid_value issue)
INVALID_CASES: list[tuple[dict[str, Any], str]] = [
    # top-level paths
    ({"root_folder": 5}, "root_folder"),
    ({"root_folder": ""}, "root_folder"),
    ({"root_folder": "a\x00b"}, "root_folder"),
    ({"root_folder": ["a"]}, "root_folder"),
    ({"db_path": ""}, "db_path"),
    ({"db_path": "x\x00.db"}, "db_path"),
    ({"db_path": True}, "db_path"),
    ({"models_dir": ""}, "models_dir"),
    ({"models_dir": 1.5}, "models_dir"),
    ({"models_dir": "m\x00"}, "models_dir"),
    # device
    ({"device": "gpu"}, "device"),
    ({"device": "CUDA"}, "device"),
    ({"device": ""}, "device"),
    ({"device": 1}, "device"),
    # top_n
    ({"top_n": 0}, "top_n"),
    ({"top_n": 51}, "top_n"),
    ({"top_n": -1}, "top_n"),
    ({"top_n": "10"}, "top_n"),
    ({"top_n": 10.0}, "top_n"),
    ({"top_n": True}, "top_n"),
    # asr
    ({"asr": {"model": "large-v2"}}, "asr.model"),
    ({"asr": {"model": ""}}, "asr.model"),
    ({"asr": {"model": 3}}, "asr.model"),
    ({"asr": {"batch_size": 0}}, "asr.batch_size"),
    ({"asr": {"batch_size": 33}}, "asr.batch_size"),
    ({"asr": {"batch_size": "2"}}, "asr.batch_size"),
    ({"asr": {"batch_size": 2.0}}, "asr.batch_size"),
    ({"asr": {"batch_size": True}}, "asr.batch_size"),
    ({"asr": {"beam_size": 0}}, "asr.beam_size"),
    ({"asr": {"beam_size": 11}}, "asr.beam_size"),
    ({"asr": {"beam_size": False}}, "asr.beam_size"),
    # ingest
    ({"ingest": {"term_post_correction": 1}}, "ingest.term_post_correction"),
    ({"ingest": {"term_post_correction": "true"}}, "ingest.term_post_correction"),
    # retrieval
    ({"retrieval": {"candidates": 9}}, "retrieval.candidates"),
    ({"retrieval": {"candidates": 201}}, "retrieval.candidates"),
    ({"retrieval": {"candidates": True}}, "retrieval.candidates"),
    ({"retrieval": {"candidates": 50.0}}, "retrieval.candidates"),
    ({"retrieval": {"rrf_k": 0}}, "retrieval.rrf_k"),
    ({"retrieval": {"rrf_k": 1001}}, "retrieval.rrf_k"),
    ({"retrieval": {"rrf_k": "60"}}, "retrieval.rrf_k"),
    ({"retrieval": {"preroll_s": -0.1}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": -1}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": 30.01}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": 31}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": math.nan}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": math.inf}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": -math.inf}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": True}}, "retrieval.preroll_s"),
    ({"retrieval": {"preroll_s": "3"}}, "retrieval.preroll_s"),
    # ui
    ({"ui": {"last_export_dir": ""}}, "ui.last_export_dir"),
    ({"ui": {"last_export_dir": "e\x00"}}, "ui.last_export_dir"),
    ({"ui": {"last_export_dir": 7}}, "ui.last_export_dir"),
    ({"ui": {"window_geometry": 5}}, "ui.window_geometry"),
    ({"ui": {"window_geometry": ["a"]}}, "ui.window_geometry"),
    ({"ui": {"last_seen_version": 1.0}}, "ui.last_seen_version"),
    ({"ui": {"last_seen_version": True}}, "ui.last_seen_version"),
    # version
    ({"version": 0}, "version"),
    ({"version": -3}, "version"),
    ({"version": "1"}, "version"),
    ({"version": True}, "version"),
    ({"version": 1.0}, "version"),
]


@pytest.mark.parametrize(("raw", "key"), INVALID_CASES, ids=[repr(c[0]) for c in INVALID_CASES])
def test_validate_invalid_value_keeps_default_and_reports_one_issue(
    raw: dict[str, Any], key: str
) -> None:
    cfg, issues = validate(raw)
    assert cfg == Config()
    assert _kinds_and_keys(issues) == [("invalid_value", key)]
    assert all(isinstance(i, ConfigIssue) and i.detail for i in issues)


@pytest.mark.parametrize(
    ("raw", "key", "expected"),
    [
        (
            {"top_n": 0, "device": "cpu", "asr": {"beam_size": 3}},
            "top_n",
            Config(device="cpu", asr=AsrConfig(beam_size=3)),
        ),
        (
            {"top_n": 7, "asr": {"batch_size": 99, "beam_size": 3}},
            "asr.batch_size",
            Config(top_n=7, asr=AsrConfig(beam_size=3)),
        ),
        (
            {"retrieval": {"preroll_s": math.nan, "rrf_k": 10}, "ui": {"window_geometry": "g"}},
            "retrieval.preroll_s",
            Config(retrieval=RetrievalConfig(rrf_k=10), ui=UiConfig(window_geometry="g")),
        ),
    ],
)
def test_validate_invalid_value_does_not_affect_other_valid_keys(
    raw: dict[str, Any], key: str, expected: Config
) -> None:
    cfg, issues = validate(raw)
    assert cfg == expected
    assert _kinds_and_keys(issues) == [("invalid_value", key)]


def test_validate_issue_order_follows_key_order_in_raw() -> None:
    _, issues = validate({"top_n": 0, "device": "gpu", "asr": {"beam_size": 0}})
    assert [i.key for i in issues] == ["top_n", "device", "asr.beam_size"]
    _, issues = validate({"asr": {"beam_size": 0}, "device": "gpu", "top_n": 0})
    assert [i.key for i in issues] == ["asr.beam_size", "device", "top_n"]


# --- ingest.extensions ----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (["AVI", ".Mp4", "avi"], (".avi", ".mp4")),
        ([".wav"], (".wav",)),
        (["mkv", ".MKV", "webm", "mkv"], (".mkv", ".webm")),
    ],
)
def test_validate_extensions_normalized_and_deduplicated(
    value: list[str], expected: tuple[str, ...]
) -> None:
    cfg, issues = validate({"ingest": {"extensions": value}})
    assert issues == []
    assert cfg.ingest.extensions == expected


@pytest.mark.parametrize(
    "value",
    [[], ".avi", None, 5, [".avi", 3], [""], ["."], ["a/b"], ["a\\b"], [".avi", "x\x00"]],
    ids=repr,
)
def test_validate_extensions_invalid_list_keeps_default(value: object) -> None:
    cfg, issues = validate({"ingest": {"extensions": value}})
    assert cfg.ingest.extensions == DEFAULT_EXTENSIONS
    assert _kinds_and_keys(issues) == [("invalid_value", "ingest.extensions")]


# --- ui.selected_sessions -------------------------------------------------------


def test_validate_selected_sessions_nfc_normalized() -> None:
    nfd = unicodedata.normalize("NFD", "Sesja_é_1")
    nfc = unicodedata.normalize("NFC", "Sesja_é_1")
    assert nfd != nfc
    cfg, issues = validate({"ui": {"selected_sessions": [nfd]}})
    assert issues == []
    assert cfg.ui.selected_sessions == (nfc,)


def test_validate_selected_sessions_duplicates_dropped_keeping_first() -> None:
    nfd = unicodedata.normalize("NFD", "Sesja_é_1")
    nfc = unicodedata.normalize("NFC", "Sesja_é_1")
    cfg, issues = validate(
        {"ui": {"selected_sessions": ["Session_B", nfc, "Session_A", "Session_B", nfd]}}
    )
    assert issues == []
    assert cfg.ui.selected_sessions == ("Session_B", nfc, "Session_A")


@pytest.mark.parametrize(
    "value",
    [["Session_A", ""], ["Session_A", 5], [None], "Session_A", 3, [["Session_A"]]],
    ids=repr,
)
def test_validate_selected_sessions_invalid_list_keeps_default(value: object) -> None:
    cfg, issues = validate({"ui": {"selected_sessions": value}})
    assert cfg.ui.selected_sessions == ()
    assert _kinds_and_keys(issues) == [("invalid_value", "ui.selected_sessions")]


# --- sections and unknown keys --------------------------------------------------


@pytest.mark.parametrize("section", ["asr", "ingest", "retrieval", "ui"])
@pytest.mark.parametrize("value", [5, "x", [1, 2], True], ids=repr)
def test_validate_section_not_a_table_keeps_section_defaults(section: str, value: object) -> None:
    cfg, issues = validate({section: value, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("invalid_value", section)]


def test_validate_unknown_top_level_key_reported_and_ignored() -> None:
    cfg, issues = validate({"foo": 1, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("unknown_key", "foo")]


def test_validate_unknown_nested_key_reported_and_ignored() -> None:
    cfg, issues = validate({"asr": {"foo": "bar", "beam_size": 3}})
    assert cfg == Config(asr=AsrConfig(beam_size=3))
    assert _kinds_and_keys(issues) == [("unknown_key", "asr.foo")]


def test_validate_unknown_keys_in_every_section() -> None:
    raw: dict[str, Any] = {
        "ingest": {"x": 1},
        "retrieval": {"y": 2},
        "ui": {"z": 3},
        "bar": {},
    }
    cfg, issues = validate(raw)
    assert cfg == Config()
    assert _kinds_and_keys(issues) == [
        ("unknown_key", "ingest.x"),
        ("unknown_key", "retrieval.y"),
        ("unknown_key", "ui.z"),
        ("unknown_key", "bar"),
    ]


# --- paths ------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["root_folder", "db_path", "models_dir"])
def test_validate_relative_path_joined_to_base_dir(tmp_path: Path, key: str) -> None:
    base = tmp_path / "base"
    cfg, issues = validate({key: "sub/item"}, base_dir=base)
    assert issues == []
    assert getattr(cfg, key) == base / "sub" / "item"


def test_validate_relative_last_export_dir_joined_to_base_dir(tmp_path: Path) -> None:
    base = tmp_path / "base"
    cfg, issues = validate({"ui": {"last_export_dir": "exports"}}, base_dir=base)
    assert issues == []
    assert cfg.ui.last_export_dir == base / "exports"


def test_validate_relative_path_default_base_dir_is_config_dir() -> None:
    cfg, issues = validate({"db_path": "sub/index.db"})
    assert issues == []
    assert cfg.db_path == appdirs.config_dir() / "sub" / "index.db"


def test_validate_absolute_path_kept(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere" / "index.db"
    cfg, issues = validate({"db_path": target.as_posix()}, base_dir=tmp_path / "base")
    assert issues == []
    assert cfg.db_path == target


def test_validate_missing_root_folder_directory_is_accepted(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    cfg, issues = validate({"root_folder": missing.as_posix()})
    assert issues == []
    assert cfg.root_folder == missing


# --- version ------------------------------------------------------------------------


def test_validate_version_missing_is_ok() -> None:
    cfg, issues = validate({"top_n": 7})
    assert issues == []
    assert cfg.version == 1


def test_validate_version_current_is_ok() -> None:
    cfg, issues = validate({"version": CONFIG_VERSION, "top_n": 7})
    assert issues == []
    assert cfg == Config(top_n=7)


def test_validate_newer_version_gives_defaults_and_only_newer_version_issue() -> None:
    raw: dict[str, Any] = {
        "top_n": 7,
        "device": "gpu",
        "foo": 1,
        "version": CONFIG_VERSION + 1,
        "asr": {"bar": 2},
    }
    cfg, issues = validate(raw)
    assert cfg == Config()
    assert [i.kind for i in issues] == ["newer_version"]


# --- property: never raises ----------------------------------------------------------

KNOWN_TOP = ["version", "root_folder", "db_path", "models_dir", "device", "top_n"]
KNOWN_SECTIONS = ["asr", "ingest", "retrieval", "ui"]
KNOWN_NESTED = [
    "model",
    "batch_size",
    "beam_size",
    "extensions",
    "term_post_correction",
    "candidates",
    "rrf_k",
    "preroll_s",
    "selected_sessions",
    "last_export_dir",
    "window_geometry",
    "last_seen_version",
]

_keys = st.one_of(st.sampled_from(KNOWN_TOP + KNOWN_SECTIONS + KNOWN_NESTED), st.text(max_size=8))
_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    # Overflow float / beyond the int-to-str limit; built lazily so Hypothesis can repr it.
    st.sampled_from([400, 5000]).map(lambda n: 10**n),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(alphabet=st.characters(codec="utf-8"), max_size=12),
    st.sampled_from(["\x00", "", ".", "a/b", "a\\b", "AVI", "auto", "large-v3"]),
)
_values = st.recursive(
    _scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(_keys, children, max_size=4),
    ),
    max_leaves=20,
)
_raw = st.dictionaries(_keys, _values, max_size=8)


@given(raw=_raw)
def test_validate_never_raises_on_arbitrary_input(raw: dict[str, Any]) -> None:
    cfg, issues = validate(raw)
    assert isinstance(cfg, Config)
    assert isinstance(issues, list)
    assert all(isinstance(i, ConfigIssue) for i in issues)
    assert {i.kind for i in issues} <= ISSUE_KINDS
    assert "parse_error" not in {i.kind for i in issues}


# --- review fixes: huge integers and session names (invariant review of S7) ---------


@pytest.mark.parametrize(
    "raw,key",
    [
        ({"retrieval": {"preroll_s": 10**400}}, "retrieval.preroll_s"),  # float overflow
        ({"top_n": 10**5000}, "top_n"),  # beyond the int-to-str limit
        ({"device": 10**5000}, "device"),
        ({"ui": {"window_geometry": [10**5000]}}, "ui.window_geometry"),
    ],
)
def test_validate_huge_integers_are_invalid_values(raw: dict[str, Any], key: str) -> None:
    cfg, issues = validate(raw)
    assert cfg == Config()
    assert [(i.kind, i.key) for i in issues] == [("invalid_value", key)]


def test_validate_huge_newer_version_does_not_raise() -> None:
    cfg, issues = validate({"version": 10**5000})
    assert cfg == Config()
    assert [i.kind for i in issues] == ["newer_version"]


@pytest.mark.parametrize("name", ["a/b", "a\\b", "a\x00b"])
def test_validate_selected_sessions_with_separator_is_invalid(name: str) -> None:
    cfg, issues = validate({"ui": {"selected_sessions": ["Session_A", name]}})
    assert cfg.ui.selected_sessions == ()
    assert [(i.kind, i.key) for i in issues] == [("invalid_value", "ui.selected_sessions")]


# --- strings must be encodable as UTF-8 (lone surrogates; protects save_config) -------

_SURROGATE = "\udcff"  # e.g. a Linux file name byte decoded with surrogateescape

SURROGATE_CASES: list[tuple[dict[str, Any], str]] = [
    ({"root_folder": "/x/" + _SURROGATE}, "root_folder"),
    ({"db_path": "/x/" + _SURROGATE + ".db"}, "db_path"),
    ({"models_dir": _SURROGATE}, "models_dir"),
    ({"ui": {"last_export_dir": "/x/" + _SURROGATE}}, "ui.last_export_dir"),
    ({"ui": {"window_geometry": "Adn" + _SURROGATE}}, "ui.window_geometry"),
    ({"ui": {"last_seen_version": "1.0" + _SURROGATE}}, "ui.last_seen_version"),
    ({"ui": {"selected_sessions": ["Session_A", "Session_" + _SURROGATE]}}, "ui.selected_sessions"),
    ({"ingest": {"extensions": [".avi", ".m" + _SURROGATE]}}, "ingest.extensions"),
]


@pytest.mark.parametrize(("raw", "key"), SURROGATE_CASES, ids=[c[1] for c in SURROGATE_CASES])
def test_validate_lone_surrogate_string_is_invalid_value(raw: dict[str, Any], key: str) -> None:
    cfg, issues = validate(raw)
    assert cfg == Config()
    assert _kinds_and_keys(issues) == [("invalid_value", key)]


def test_validate_lone_surrogate_does_not_affect_other_keys() -> None:
    cfg, issues = validate({"root_folder": _SURROGATE, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("invalid_value", "root_folder")]
