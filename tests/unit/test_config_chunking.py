"""The `[chunking]` configuration section (LLD §2.2, §2.4 "Validation rules", ADR-0026).

Single-key ranges, the cross-key rule of the whole section, saving and `ConfigStore.update`.
Real files in tmp_path; the autouse `ard_home` fixture isolates `config_dir()`.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from pathlib import Path
from typing import Any

import pytest

from ard.core.config import (
    ChunkingConfig,
    Config,
    ConfigIssue,
    ConfigStore,
    load_config,
    save_config,
    validate,
)


def _kinds_and_keys(issues: list[ConfigIssue]) -> list[tuple[str, str]]:
    return [(i.kind, i.key) for i in issues]


# --- data model ----------------------------------------------------------------------------


def test_config_chunking_defaults_match_lld() -> None:
    assert Config().chunking == ChunkingConfig()
    assert ChunkingConfig() == ChunkingConfig(
        target_s=45.0,
        target_words=180,
        max_s=60.0,
        max_words=300,
        overlap_s=10.0,
        pause_s=1.5,
        context_prefix=True,
    )


def test_chunking_config_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        ChunkingConfig().target_s = 1.0  # type: ignore[misc]


# --- single keys: accepted values -------------------------------------------------------------

ACCEPTED: list[dict[str, Any]] = [
    # each table also satisfies the cross-key rule
    {"target_s": 10, "overlap_s": 5},  # overlap_s <= target_s / 2
    {"target_s": 120, "max_s": 180},
    {"target_s": 60.0},
    {"target_words": 30},
    {"target_words": 400, "max_words": 500},
    {"max_s": 10, "target_s": 10, "overlap_s": 5},
    {"max_s": 180},
    {"max_words": 30, "target_words": 30},
    {"max_words": 500},
    {"overlap_s": 0},
    {"overlap_s": 22.5},  # == default target_s / 2
    {"overlap_s": 60, "target_s": 120, "max_s": 180},
    {"pause_s": 0.3},
    {"pause_s": 10},
    {"context_prefix": False},
    {"context_prefix": True},
]


@pytest.mark.parametrize("table", ACCEPTED, ids=repr)
def test_validate_chunking_accepts_range_boundaries(table: dict[str, Any]) -> None:
    cfg, issues = validate({"chunking": table})
    assert issues == []
    assert cfg.chunking == dataclasses.replace(ChunkingConfig(), **table)


@pytest.mark.parametrize("key", ["target_s", "max_s", "overlap_s", "pause_s"])
def test_validate_chunking_seconds_int_is_stored_as_float(key: str) -> None:
    cfg, issues = validate({"chunking": {key: 5 if key in ("overlap_s", "pause_s") else 50}})
    assert issues == []
    value = getattr(cfg.chunking, key)
    assert type(value) is float


# --- single keys: rejected values --------------------------------------------------------------

REJECTED: list[tuple[str, Any]] = [
    ("target_s", 9.99),
    ("target_s", 120.5),
    ("target_s", True),
    ("target_s", "45"),
    ("target_s", math.nan),
    ("target_s", math.inf),
    ("target_words", 29),
    ("target_words", 401),
    ("target_words", 180.0),
    ("target_words", True),
    ("max_s", 9),
    ("max_s", 180.5),
    ("max_s", False),
    ("max_s", -math.inf),
    ("max_words", 29),
    ("max_words", 501),
    ("max_words", "300"),
    ("overlap_s", -0.5),
    ("overlap_s", 60.5),
    ("overlap_s", True),
    ("overlap_s", math.nan),
    ("pause_s", 0.29),
    ("pause_s", 10.01),
    ("pause_s", None),
    ("context_prefix", 1),
    ("context_prefix", "true"),
    ("target_s", 10**400),
]


@pytest.mark.parametrize(("key", "value"), REJECTED, ids=repr)
def test_validate_chunking_invalid_value_keeps_default_and_reports_one_issue(
    key: str, value: Any
) -> None:
    cfg, issues = validate({"chunking": {key: value}, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("invalid_value", f"chunking.{key}")]


def test_validate_chunking_invalid_key_does_not_affect_other_keys() -> None:
    cfg, issues = validate({"chunking": {"pause_s": 0.1, "overlap_s": 5, "target_words": 100}})
    assert cfg.chunking == ChunkingConfig(overlap_s=5.0, target_words=100)
    assert _kinds_and_keys(issues) == [("invalid_value", "chunking.pause_s")]


# --- the section as a whole --------------------------------------------------------------------

CROSS_BROKEN: list[dict[str, Any]] = [
    {"target_s": 70},  # > default max_s 60
    {"max_s": 40},  # < default target_s 45
    {"target_words": 350},  # > default max_words 300
    {"max_words": 100},  # < default target_words 180
    {"overlap_s": 31},  # > default max_s / 2
    {"max_s": 50, "overlap_s": 26},  # > 25
    {"target_s": 15, "overlap_s": 10},  # > target_s / 2
    {"overlap_s": 23},  # > default target_s / 2 (22.5)
    {"target_s": 100, "max_s": 60, "pause_s": 2.0, "context_prefix": False},
]


@pytest.mark.parametrize("table", CROSS_BROKEN, ids=repr)
def test_validate_chunking_cross_key_rule_resets_whole_section(table: dict[str, Any]) -> None:
    cfg, issues = validate({"chunking": table, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("invalid_value", "chunking")]


def test_validate_chunking_cross_key_rule_checked_on_resulting_values() -> None:
    # target_s 200 is out of range and falls back to 45, which is then > max_s 40.
    cfg, issues = validate({"chunking": {"target_s": 200, "max_s": 40}})
    assert cfg.chunking == ChunkingConfig()
    assert _kinds_and_keys(issues) == [
        ("invalid_value", "chunking.target_s"),
        ("invalid_value", "chunking"),
    ]


def test_validate_chunking_invalid_single_key_can_restore_cross_key_rule() -> None:
    # max_s 300 is out of range and falls back to 60, so target_s 50 is fine.
    cfg, issues = validate({"chunking": {"target_s": 50, "max_s": 300}})
    assert cfg.chunking == ChunkingConfig(target_s=50.0)
    assert _kinds_and_keys(issues) == [("invalid_value", "chunking.max_s")]


@pytest.mark.parametrize("value", [5, "x", [1, 2], True], ids=repr)
def test_validate_chunking_not_a_table_keeps_section_defaults(value: object) -> None:
    cfg, issues = validate({"chunking": value, "top_n": 7})
    assert cfg == Config(top_n=7)
    assert _kinds_and_keys(issues) == [("invalid_value", "chunking")]


def test_validate_chunking_unknown_key_reported_and_ignored() -> None:
    cfg, issues = validate({"chunking": {"foo": 1, "max_words": 400}})
    assert cfg.chunking == ChunkingConfig(max_words=400)
    assert _kinds_and_keys(issues) == [("unknown_key", "chunking.foo")]


# --- saving and ConfigStore --------------------------------------------------------------------


def _read_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_save_config_writes_only_changed_chunking_keys_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    config = Config(
        chunking=ChunkingConfig(target_s=40.0, overlap_s=7.5, max_words=400, context_prefix=False)
    )
    save_config(config, path)
    assert _read_toml(path) == {
        "version": 1,
        "chunking": {
            "target_s": 40.0,
            "overlap_s": 7.5,
            "max_words": 400,
            "context_prefix": False,
        },
    }
    result = load_config(path)
    assert result.issues == ()
    assert result.config == config


def test_save_config_default_chunking_writes_no_section(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    save_config(Config(chunking=ChunkingConfig()), path)
    assert "chunking" not in _read_toml(path)


def test_save_config_rejects_chunking_breaking_cross_key_rule(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    with pytest.raises(ValueError):
        save_config(Config(chunking=ChunkingConfig(target_s=100.0, max_s=60.0)), path)
    assert not path.exists()


def test_config_store_update_chunking_saves_and_returns_new_config(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    new = store.update(chunking=ChunkingConfig(target_s=30.0, max_s=40.0, overlap_s=15.0))
    assert new == Config(chunking=ChunkingConfig(target_s=30.0, max_s=40.0, overlap_s=15.0))
    assert store.config == new
    assert load_config(path).config == new


@pytest.mark.parametrize(
    "chunking",
    [
        ChunkingConfig(target_s=100, max_s=60),
        ChunkingConfig(target_words=400, max_words=300),
        ChunkingConfig(overlap_s=40.0),
        ChunkingConfig(pause_s=0.0),
    ],
    ids=["target_s>max_s", "target_words>max_words", "overlap>max_s/2", "pause_s_range"],
)
def test_config_store_update_rejects_invalid_chunking(
    tmp_path: Path, chunking: ChunkingConfig
) -> None:
    path = tmp_path / "config.toml"
    store = ConfigStore(path)
    with pytest.raises(ValueError):
        store.update(chunking=chunking)
    assert store.config == Config()
    assert not path.exists()
