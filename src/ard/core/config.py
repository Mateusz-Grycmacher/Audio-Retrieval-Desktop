"""User configuration: data model, validation, loading and saving of config.toml (LLD §2.2-§2.4).

Loading never fails: a broken file gives defaults plus a list of issues that the GUI
shows once. ``validate`` is the single place with the rules for every key; saving runs
the config through it too, so nothing is written that loading would reject.
"""

from __future__ import annotations

import contextlib
import math
import os
import tomllib
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, Literal, get_args

import tomli_w

from ard.core import appdirs, platform
from ard.core.errors import ConfigSaveFailed
from ard.core.paths import DEFAULT_EXTENSIONS

__all__ = [
    "CONFIG_VERSION",
    "AsrConfig",
    "AsrModel",
    "ChunkingConfig",
    "Config",
    "ConfigIssue",
    "ConfigSaveFailed",
    "ConfigStore",
    "Device",
    "IngestConfig",
    "LoadResult",
    "RetrievalConfig",
    "UiConfig",
    "load_config",
    "save_config",
    "validate",
]

CONFIG_VERSION = 1

Device = Literal["auto", "cuda", "cpu"]
AsrModel = Literal["large-v3", "large-v3-turbo"]


@dataclass(frozen=True)
class AsrConfig:
    model: AsrModel = "large-v3"
    batch_size: int = 2  # 1..32; fits 6 GB in fp16; 4 does not (ADR-0013)
    beam_size: int = 5  # 1..10


@dataclass(frozen=True)
class IngestConfig:
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS  # ard.core.paths (LLD §3.2)
    term_post_correction: bool = True  # HLD §11


@dataclass(frozen=True)
class ChunkingConfig:  # ADR-0026; advanced settings; stored per recording (LLD §4.3, §6.3)
    target_s: float = 45.0  # 10..120; a chunk may close once it reaches this length ...
    target_words: int = 180  # 30..400; ... or this many words
    max_s: float = 60.0  # target_s..180; hard limit
    max_words: int = 300  # target_words..500; hard limit
    overlap_s: float = 10.0  # 0..target_s/2; trailing whole units repeated in the next chunk
    pause_s: float = 1.5  # 0.3..10; a gap this long is a preferred boundary
    context_prefix: bool = True  # embed "<session> / <file>: " + text (HLD §6.4)


@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int = 50  # per branch, 10..200
    rrf_k: int = 60  # 1..1000
    preroll_s: float = 3.0  # 0..30


@dataclass(frozen=True)
class UiConfig:
    selected_sessions: tuple[str, ...] = ()  # session NAMES; empty = all sessions
    last_export_dir: Path | None = None
    window_geometry: str | None = None  # base64 of QWidget.saveGeometry()
    last_seen_version: str | None = None  # app version whose "Co nowego" was shown (ADR-0008)


@dataclass(frozen=True)
class Config:
    version: int = CONFIG_VERSION  # config file format version
    root_folder: Path | None = None  # None until chosen ("Wybierz folder źródłowy")
    db_path: Path | None = None  # None = appdirs.default_db_path()
    models_dir: Path | None = None  # None = appdirs.models_dir()
    device: Device = "auto"
    top_n: int = 10  # 1..50
    asr: AsrConfig = field(default_factory=AsrConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path is not None else appdirs.default_db_path()

    def resolved_models_dir(self) -> Path:
        return self.models_dir if self.models_dir is not None else appdirs.models_dir()


@dataclass(frozen=True)
class ConfigIssue:
    key: str  # dotted key, e.g. "asr.batch_size"; "" for the whole file
    kind: Literal["parse_error", "unknown_key", "invalid_value", "newer_version"]
    detail: str  # English, for the log


@dataclass(frozen=True)
class LoadResult:
    config: Config
    issues: tuple[ConfigIssue, ...]


class _Invalid(Exception):
    """A value breaks its rule; the message is the English detail."""


def _show(value: Any) -> str:
    """repr() for issue details: short, and safe for integers too long to print."""
    if isinstance(value, int) and abs(value) > 10**30:
        return f"an integer of {value.bit_length()} bits"
    try:
        text = repr(value)
    except ValueError:  # a huge integer nested in a list or table
        return f"a {type(value).__name__} with a value too long to print"
    return text if len(text) <= 80 else text[:77] + "..."


def _int(lo: int, hi: int) -> Callable[[Any], int]:
    def check(value: Any) -> int:
        if type(value) is not int or not lo <= value <= hi:
            raise _Invalid(f"expected an integer {lo}..{hi}, got {_show(value)}")
        return value

    return check


def _float(lo: float, hi: float) -> Callable[[Any], float]:
    def check(value: Any) -> float:
        # Range first: math.isfinite overflows on huge ints; NaN fails every comparison.
        if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
            raise _Invalid(f"expected a number {lo}..{hi}, got {_show(value)}")
        return float(value) + 0.0  # -0.0 -> 0.0

    return check


def _literal(choices: tuple[str, ...]) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if not isinstance(value, str) or value not in choices:
            raise _Invalid(f"expected one of {choices}, got {_show(value)}")
        return value

    return check


def _bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise _Invalid(f"expected true or false, got {_show(value)}")
    return value


def _encodable(value: str) -> bool:
    """False for a lone surrogate (e.g. a file name decoded with surrogateescape)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _str(value: Any) -> str:
    if not isinstance(value, str) or not _encodable(value):
        raise _Invalid(f"expected a UTF-8 string, got {_show(value)}")
    return value


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and _encodable(v) for v in value):
        raise _Invalid(f"expected a list of UTF-8 strings, got {_show(value)}")
    return value


def _dedupe(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


def _extensions(value: Any) -> tuple[str, ...]:
    items = _str_list(value)
    if not items:
        raise _Invalid("the extension list is empty")
    result = []
    for item in items:
        ext = item.lower()
        if not ext.startswith("."):
            ext = "." + ext
        if ext == "." or any(c in ext for c in "/\\\0"):
            raise _Invalid(f"invalid extension {_show(item)}")
        result.append(ext)
    return _dedupe(result)


def _sessions(value: Any) -> tuple[str, ...]:
    items = _str_list(value)
    if not all(item and not any(c in item for c in "/\\\0") for item in items):
        raise _Invalid("a session name is empty or contains a separator")
    return _dedupe([unicodedata.normalize("NFC", item) for item in items])


def _path(base_dir: Path) -> Callable[[Any], Path]:
    def check(value: Any) -> Path:
        if not isinstance(value, str) or not value or "\0" in value or not _encodable(value):
            raise _Invalid(f"expected a non-empty path, got {_show(value)}")
        return base_dir / value  # an absolute value replaces base_dir

    return check


def _rules(base_dir: Path) -> dict[str, dict[str, Callable[[Any], Any]]]:
    """Section name ("" = top level) -> key -> check returning the stored value."""
    path = _path(base_dir)
    return {
        "": {
            "root_folder": path,
            "db_path": path,
            "models_dir": path,
            "device": _literal(get_args(Device)),
            "top_n": _int(1, 50),
        },
        "asr": {
            "model": _literal(get_args(AsrModel)),
            "batch_size": _int(1, 32),
            "beam_size": _int(1, 10),
        },
        "ingest": {"extensions": _extensions, "term_post_correction": _bool},
        "chunking": {
            "target_s": _float(10.0, 120.0),
            "target_words": _int(30, 400),
            "max_s": _float(10.0, 180.0),
            "max_words": _int(30, 500),
            "overlap_s": _float(0.0, 60.0),
            "pause_s": _float(0.3, 10.0),
            "context_prefix": _bool,
        },
        "retrieval": {
            "candidates": _int(10, 200),
            "rrf_k": _int(1, 1000),
            "preroll_s": _float(0.0, 30.0),
        },
        "ui": {
            "selected_sessions": _sessions,
            "last_export_dir": path,
            "window_geometry": _str,
            "last_seen_version": _str,
        },
    }


_SECTIONS: dict[str, type] = {
    "asr": AsrConfig,
    "ingest": IngestConfig,
    "chunking": ChunkingConfig,
    "retrieval": RetrievalConfig,
    "ui": UiConfig,
}


def validate(
    raw: Mapping[str, Any], *, base_dir: Path | None = None
) -> tuple[Config, list[ConfigIssue]]:
    """Build a Config from parsed TOML; never raises (LLD §2.4, "Validation rules")."""
    version = raw.get("version", CONFIG_VERSION)
    if type(version) is int and version > CONFIG_VERSION:
        detail = f"config version {_show(version)} is newer than supported {CONFIG_VERSION}"
        return Config(), [ConfigIssue("version", "newer_version", detail)]

    rules = _rules(base_dir if base_dir is not None else appdirs.config_dir())
    issues: list[ConfigIssue] = []
    top: dict[str, Any] = {}
    sections: dict[str, dict[str, Any]] = {name: {} for name in _SECTIONS}

    def check(prefix: str, table: Mapping[Any, Any], out: dict[str, Any]) -> None:
        section_rules = rules[prefix]
        for key, value in table.items():
            dotted = f"{prefix}.{key}" if prefix else str(key)
            if not prefix and key in sections:
                if isinstance(value, Mapping):
                    check(key, value, sections[key])
                else:
                    issues.append(ConfigIssue(dotted, "invalid_value", "expected a table"))
            elif not prefix and key == "version":
                if type(version) is not int or version < 1:
                    detail = f"expected a positive integer, got {_show(value)}"
                    issues.append(ConfigIssue(dotted, "invalid_value", detail))
            elif key in section_rules:
                try:
                    out[key] = section_rules[key](value)
                except _Invalid as exc:
                    issues.append(ConfigIssue(dotted, "invalid_value", str(exc)))
            else:
                issues.append(ConfigIssue(dotted, "unknown_key", "unknown key ignored"))

    check("", raw, top)
    nested = {name: cls(**sections[name]) for name, cls in _SECTIONS.items()}
    problem = _chunking_problem(nested["chunking"])
    if problem is not None:
        nested["chunking"] = ChunkingConfig()
        issues.append(ConfigIssue("chunking", "invalid_value", problem))
    return Config(**top, **nested), issues


def _chunking_problem(c: ChunkingConfig) -> str | None:
    """The cross-key rule of [chunking] (LLD §2.4); None when it holds."""
    if c.target_s > c.max_s:
        return f"target_s {c.target_s} exceeds max_s {c.max_s}; section reset to defaults"
    if c.target_words > c.max_words:
        return (
            f"target_words {c.target_words} exceeds max_words {c.max_words}; "
            "section reset to defaults"
        )
    if c.overlap_s > c.target_s / 2:
        return f"overlap_s {c.overlap_s} exceeds target_s / 2; section reset to defaults"
    return None


_CONFIG_FILE = "config.toml"


def _set_aside(path: Path) -> None:
    """Rename a broken file to config.toml.broken-<stamp>[-n], never overwriting one."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = f"{path.name}.broken-{stamp}"
    target = path.with_name(base)
    n = 1
    while target.exists():
        target = path.with_name(f"{base}-{n}")
        n += 1
    path.rename(target)


def load_config(path: Path | None = None) -> LoadResult:
    """Load config.toml; never fails (LLD §2.4). No file means defaults and no issues."""
    if path is None:
        path = appdirs.config_dir() / _CONFIG_FILE
    try:
        text = path.read_bytes().decode("utf-8-sig")  # tolerate a BOM (Windows editors)
    except FileNotFoundError:
        return LoadResult(Config(), ())
    except (OSError, UnicodeDecodeError) as exc:
        return LoadResult(Config(), (ConfigIssue("", "parse_error", f"cannot read {path}: {exc}"),))
    try:
        raw = tomllib.loads(text)
    except (ValueError, RecursionError) as exc:
        # TOMLDecodeError is a ValueError; tomllib also raises a plain ValueError for an
        # integer beyond the digit limit and RecursionError for very deep nesting.
        detail = f"invalid TOML in {path}: {exc}"
        try:
            _set_aside(path)
        except OSError as rename_exc:
            detail += f"; could not set the file aside: {rename_exc}"
        return LoadResult(Config(), (ConfigIssue("", "parse_error", detail),))
    config, issues = validate(raw, base_dir=path.parent)
    return LoadResult(config, tuple(issues))


# --- saving (LLD §2.4) -----------------------------------------------------------------


def _plain(value: Any) -> Any:
    """A config value as TOML data: paths as posix strings, tuples as arrays."""
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    return value


def _to_raw(obj: Any, defaults: Any = None) -> dict[str, Any]:
    """TOML data for a Config or a section; with ``defaults``, only keys that differ."""
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if f.name in _SECTIONS and isinstance(obj, Config):
            cls = _SECTIONS[f.name]
            if type(value) is not cls:
                raise ValueError(f"{f.name} must be {cls.__name__}, got {_show(value)}")
            table = _to_raw(value, None if defaults is None else getattr(defaults, f.name))
            if table:
                out[f.name] = table
        elif value is None and f.default is None:
            continue  # TOML has no null; elsewhere None reaches validate and is rejected
        elif defaults is None or f.name == "version" or value != getattr(defaults, f.name):
            out[f.name] = _plain(value)
    return out


def _prepare(config: Config, path: Path) -> tuple[Config, bytes]:
    """Validate and normalize ``config`` as ``load_config(path)`` would; the bytes to write."""
    if type(config) is not Config:
        raise ValueError(f"expected a Config, got {_show(config)}")
    normalized, issues = validate(_to_raw(config), base_dir=path.parent)
    if issues:
        raise ValueError(
            "invalid configuration: " + "; ".join(f"{i.key}: {i.detail}" for i in issues)
        )
    return normalized, tomli_w.dumps(_to_raw(normalized, Config())).encode("utf-8")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write ``<name>.tmp`` next to the file, fsync, then replace; never a half-written file.

    A symlinked config file is written through: the link stays, its target is replaced.
    """
    if path.is_symlink():
        path = Path(os.path.realpath(path))
    tmp = path.with_name(path.name + ".tmp")
    replaced = False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.unlink(missing_ok=True)  # a stale tmp, or a link that must not be followed
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
        with os.fdopen(os.open(tmp, flags, 0o666), "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        platform.current().atomic_replace(tmp, path)
        replaced = True
    except OSError as exc:
        raise ConfigSaveFailed(f"cannot save {path}: {exc}", path=str(path)) from exc
    finally:
        if not replaced:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


def save_config(config: Config, path: Path | None = None) -> None:
    """Validate, normalize and atomically write config.toml (LLD §2.4).

    Raises ValueError for a config that ``load_config`` would not read back as is
    (nothing is written), ConfigSaveFailed when writing fails.
    """
    if path is None:
        path = appdirs.config_dir() / _CONFIG_FILE
    _, data = _prepare(config, path)
    _write_atomic(path, data)


class ConfigStore:
    """The loaded configuration plus validated, atomically saved updates (LLD §2.4).

    Read-only when the file at the path must not be overwritten: it is from a newer
    version, or it could not be read or set aside. Updates then stay in memory.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path if path is not None else appdirs.config_dir() / _CONFIG_FILE
        result = load_config(self._path)
        self._config = result.config
        self._issues = result.issues
        kinds = {issue.kind for issue in result.issues}
        self._read_only = "newer_version" in kinds or (
            "parse_error" in kinds and os.path.lexists(self._path)
        )

    @property
    def config(self) -> Config:
        return self._config

    @property
    def issues(self) -> tuple[ConfigIssue, ...]:
        return self._issues

    @property
    def read_only(self) -> bool:
        return self._read_only

    def update(self, **changes: Any) -> Config:
        """Apply top-level field changes; ValueError if invalid, ConfigSaveFailed if not saved."""
        try:
            candidate = replace(self._config, **changes)
        except TypeError as exc:  # unknown field name
            raise ValueError(str(exc)) from exc
        normalized, data = _prepare(candidate, self._path)
        if not self._read_only:
            _write_atomic(self._path, data)
        self._config = normalized
        return normalized
