# Audio Retrieval Desktop — Low Level Design

| | |
|---|---|
| Version | 0.4 (M1a) |
| Date | 2026-12-09 |
| Related | [`HLD.md`](HLD.md): requirements and architecture decisions (referenced as "HLD §x") |

This document describes the **implementation**: modules, classes, interfaces, data flows, formats and contracts between components. It must reflect the **current state of the code**. Every code change that changes anything described here requires an update of this file in the same commit.

Conventions:
- **Section status:**
  - `[design]`: designed, no code yet;
  - `[in progress]`: partially implemented;
  - `[implemented]`: matches the code.
- Signatures are given in Python with type annotations. Names match the modules in `src/ard/`.
- High-level decisions (what and why) belong in `HLD.md`; this document describes how they are implemented.
- User-facing GUI text is Polish (HLD R10). All other text (code, identifiers, logs, docs) is English.

---

## 1. Package structure `[in progress]`

The skeleton exists (M0): every module below is present, with a docstring only unless its section is marked `[implemented]` or `[in progress]` (M1 so far: `core/errors.py`, §9.1; `core/appdirs.py`, §2.1; the data model, validation, loading and saving in `core/config.py`, §2.2–§2.4; the relative paths, root folder and name validation in `core/paths.py`, §3.1–§3.3; the platform layer in `core/platform/`, §3.4; the database connections, lock, schema, migrations, backups and repositories in `core/db/connection.py`, `lock.py`, `schema.py`, `migrations/`, `backups.py`, `types.py`, `failures.py` (§6.4) and `repo.py`, §4.1–§4.4, §4.6; device detection and the model registry in `core/models/device.py` and `registry.py`, §5.1–§5.2; the embedding model in `core/models/onnx.py`, §5.4; the text normalization and lemmatization in `core/text/normalize.py` and `lemma.py`, §7.1; the source folder scan in `ingest/scan.py`, audio extraction in `ingest/audio.py` and ASR with the hallucination filter in `ingest/asr.py`, §6.2; the session script passages and their alignment in `ingest/script.py` (S16), §6.2; chunking in `ingest/chunking.py`, §6.3; the stages and their messages in `ingest/pipeline.py` and `ingest/messages.py`, §6.1, §6.5; the worker process and its supervisor in `ingest/worker.py` and `ingest/supervisor.py`, §6.1; the job, the quality report and the development commands in `ingest/job.py`, `ingest/quality.py` and `cli/`, §6.6; logging in `core/logs.py`, §9.3; the error messages in `ui/strings.py`, §9.2). `__main__.py` parses the commands, prints the version (`--version`), runs `selftest` (§11.3), `ingest`, `rechunk` and `status` (§6.6), and opens the placeholder window for `gui` (§8.2); `search`, `export` and `import` are reported as not implemented. The import directions are enforced by `lint-imports` (contracts in `pyproject.toml`).

```
src/ard/
├── __main__.py          # argument parsing: GUI (default) | ingest | rechunk | status | search | export | import | selftest; --version
├── cli/                 # args.py, commands.py, console.py: the development commands (§6.6)
├── selftest.py          # build self-test (§11.3)
├── core/
│   ├── appdirs.py       # application directories (platformdirs, ARD_HOME)
│   ├── errors.py        # ArdError hierarchy
│   ├── logs.py          # logging setup, worker log forwarding
│   ├── diagnostics.py   # diagnostic report
│   ├── config.py        # Config (dataclass) ↔ config.toml
│   ├── paths.py         # RelPath, RootFolder, locate, name validation
│   ├── platform/        # __init__.py (implementation selection), linux.py, windows.py
│   ├── db/              # connection.py, lock.py, schema.py, migrations/, backups.py, types.py, failures.py, repo.py, transfer.py
│   ├── text/            # normalize.py, lemma.py, highlight.py
│   └── models/          # registry.py, mode_manager.py, onnx.py, device.py (no Qt)
├── ingest/              # scan.py, audio.py, asr.py, glossary.py, script.py, chunking.py, pipeline.py, messages.py, worker.py, supervisor.py, job.py, quality.py
├── retrieval/           # search.py, fusion.py, rerank.py, locate.py
└── ui/                  # main_window.py, mode_bridge.py, state_map.py, search_tab.py, ingest_tab.py, player.py, dialogs/, strings.py
```

Dependencies between packages (allowed import directions):

```
ui ──► retrieval ──► core
 │                    ▲
 └────► ingest ───────┤
          ▲           │
cli ──────┴───────────┘
```

`cli` is on the level of `ui`: it uses `ingest` and `core`, and neither imports the other.

`ingest` and `retrieval` do not import each other. `core` imports nothing from the other packages.

## 2. Configuration (`ard.core.appdirs`, `ard.core.config`) `[implemented]`

Neither module imports Qt: both are also used by the worker process and the CLI.

### 2.1 Application directories (`ard.core.appdirs`) `[implemented]`

All locations from HLD §4.1 are resolved in one place. No other module computes application paths.

```python
APP_NAME = "AudioRetrieval"

def config_dir() -> Path: ...   # Linux ~/.config/AudioRetrieval;      Windows %APPDATA%\AudioRetrieval
def data_dir() -> Path: ...     # Linux ~/.local/share/AudioRetrieval; Windows %LOCALAPPDATA%\AudioRetrieval
def state_dir() -> Path: ...    # Linux ~/.local/state/AudioRetrieval; Windows %LOCALAPPDATA%\AudioRetrieval
def logs_dir() -> Path: ...     # state_dir() / "logs"
def models_dir() -> Path: ...   # data_dir() / "models"
def temp_dir() -> Path: ...     # <system temp> / "AudioRetrieval"
def default_db_path() -> Path: ...  # data_dir() / "index.db"
```

- Implemented with `platformdirs`: `appauthor=False` (no vendor subfolder on Windows), `roaming=True` only for `config_dir()`.
- **`ARD_HOME` environment variable:** when set and non-empty, the base directories are placed under it: `$ARD_HOME/config`, `/data`, `/state`, `/temp`. The derived ones follow them (`state/logs`, `data/models`, `data/index.db`). A relative value is made absolute against the current directory; an empty value counts as unset. The variable is read at every call. It is used by tests (with `tmp_path`, so they never touch the real home) and allows a portable setup.
- Without `ARD_HOME`, `temp_dir()` is `Path(tempfile.gettempdir()) / APP_NAME`, computed at call time. On Windows `data_dir()` and `state_dir()` are the same folder (`%LOCALAPPDATA%\AudioRetrieval`), so `logs/`, `models/` and `index.db` are siblings there.
- The functions only compute paths. Directories are created lazily, by the code that writes into them (`mkdir(parents=True, exist_ok=True)`).

### 2.2 Data model `[implemented]`

Frozen dataclasses. A changed configuration is a new object, created with `dataclasses.replace`.

```python
Device = Literal["auto", "cuda", "cpu"]
AsrModel = Literal["large-v3", "large-v3-turbo"]

@dataclass(frozen=True)
class AsrConfig:
    model: AsrModel = "large-v3"
    batch_size: int = 2                 # 1..32; fits 6 GB in fp16; 4 does not (ADR-0013)
    beam_size: int = 5                  # 1..10

@dataclass(frozen=True)
class IngestConfig:
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS   # ard.core.paths (§3.2)
    term_post_correction: bool = True   # HLD §11

@dataclass(frozen=True)
class ChunkingConfig:                   # ADR-0026; advanced settings; stored per recording (§4.3)
    target_s: float = 45.0              # 10..120; a chunk may close once it reaches this length …
    target_words: int = 180             # 30..400; … or this many words
    max_s: float = 60.0                 # target_s..180; hard limit
    max_words: int = 300                # target_words..500; hard limit
    overlap_s: float = 10.0             # 0..target_s/2; trailing whole units (segments or split pieces) repeated in the next chunk
    pause_s: float = 1.5                # 0.3..10; a gap this long is a preferred boundary
    context_prefix: bool = True         # embed "<session> / <file>: " + text (HLD §6.4)

@dataclass(frozen=True)
class RetrievalConfig:
    candidates: int = 50                # per branch, 10..200
    rrf_k: int = 60                     # 1..1000
    preroll_s: float = 3.0              # 0..30

@dataclass(frozen=True)
class UiConfig:
    selected_sessions: tuple[str, ...] = ()   # session NAMES; empty = all sessions
    last_export_dir: Path | None = None
    window_geometry: str | None = None        # base64 of QWidget.saveGeometry()
    last_seen_version: str | None = None      # app version whose „Co nowego” was shown (ADR-0008)

@dataclass(frozen=True)
class Config:
    version: int = CONFIG_VERSION       # config file format version (§2.4)
    root_folder: Path | None = None     # None until chosen ("Wybierz folder źródłowy")
    db_path: Path | None = None         # None = appdirs.default_db_path()
    models_dir: Path | None = None      # None = appdirs.models_dir()
    device: Device = "auto"
    top_n: int = 10                     # 1..50
    asr: AsrConfig = field(default_factory=AsrConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    def resolved_db_path(self) -> Path: ...
    def resolved_models_dir(self) -> Path: ...
```

- `selected_sessions` stores session **names**, not database IDs. IDs change after an import (merge renumbers them, HLD §6.6), but names are stable.
- Values that are not user settings (ASR language `pl`, VAD parameters, hallucination thresholds, the embedding model's 512-token limit) are **not** in the configuration. They are constants in their modules, because changing them affects data compatibility or quality, which is controlled by evaluation (HLD §10).
- `ChunkingConfig` (`[chunking]`, M2 S7; ADR-0026) is the exception: the chunking parameters are advanced settings for experiments. Their canonical JSON with the algorithm version (`chunking.params_json`, §6.3; ADR-0031) is stored with every indexed recording (§4.3), so a database may mix parameter sets; the defaults are the values chosen by evaluation (M3).

### 2.3 File format `[implemented]`

`config_dir() / "config.toml"`, UTF-8. Default values are not written, so the file only contains what the user changed.

```toml
version = 1
root_folder = "D:/Recordings"
db_path = "D:/Recordings-index/index.db"
device = "cpu"

[asr]
batch_size = 1

[ui]
selected_sessions = ["Session_2026-01-15"]
```

- Paths are written with `/` (`Path.as_posix()`) and read back with `Path(...)`, so a file edited on Windows stays readable. A relative path in the file is joined (not resolved) to the directory of the file, which is `config_dir()` for the default location (`base_dir` in §2.4). The configuration is per machine, so a Windows drive path read on Linux is simply a relative name.
- Reading uses `tomllib` (standard library); writing uses `tomli-w`.

### 2.4 Loading, validation and saving `[implemented]`

```python
@dataclass(frozen=True)
class ConfigIssue:
    key: str                     # dotted key, e.g. "asr.batch_size"; "" for the whole file
    kind: Literal["parse_error", "unknown_key", "invalid_value", "newer_version"]
    detail: str                  # English, for the log

@dataclass(frozen=True)
class LoadResult:
    config: Config
    issues: tuple[ConfigIssue, ...]

CONFIG_VERSION = 1

def validate(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> tuple[Config, list[ConfigIssue]]: ...
def load_config(path: Path | None = None) -> LoadResult: ...
def save_config(config: Config, path: Path | None = None) -> None: ...

class ConfigStore:
    def __init__(self, path: Path | None = None) -> None: ...   # loads immediately
    @property
    def config(self) -> Config: ...
    @property
    def issues(self) -> tuple[ConfigIssue, ...]: ...           # from the initial load
    @property
    def read_only(self) -> bool: ...                           # True: changes are kept in memory only
    def update(self, **changes: Any) -> Config: ...            # validate, save atomically, return new config

# ard.core.errors (§9.1)
class ConfigSaveFailed(ConfigError): ...                       # code "config.save_failed"; param path
```

**Loading never fails.** A broken configuration must not prevent the app from starting:

| Situation | Result |
|---|---|
| No file | Defaults, no issues (first start) |
| TOML syntax error | File renamed to `config.toml.broken-<YYYYMMDD-HHMMSS>`, defaults, issue `parse_error` |
| `version` greater than supported | File left untouched, defaults in memory, issue `newer_version`; the `ConfigStore` is `read_only`: `update` keeps changes in memory only (so an older app never overwrites a newer file) |
| Unknown key | Ignored, issue `unknown_key` |
| Wrong type or out of range | That key uses its default, issue `invalid_value`; the other keys load normally |
| `root_folder` points to a missing directory | Loaded as is. Checking existence is the job of the UI and `paths` (HLD §7.4), not of the configuration |

- The GUI maps issues to Polish messages through `ard.ui.strings` (by `kind`) and shows them once after startup. The log always gets the English `detail`.
- `ConfigStore.update(**changes)` takes top-level fields. Nested sections are passed as whole objects: `store.update(asr=replace(store.config.asr, batch_size=1))`. An unknown field, a section of the wrong type or an invalid value raises `ValueError`; nothing is saved and `config` is unchanged. Otherwise the stored and returned config is the **normalized** one (as `load_config` would read it back: extensions lowercased with a dot, sessions NFC and deduplicated, relative paths joined to the directory of the file).
- **Read-only store.** `read_only` is `True` when the initial load gave `newer_version`, or gave `parse_error` and a file (or directory) is still at the path (it could not be read, decoded or set aside). Then `update` validates and changes `config` in memory, but never writes, so an older app or a transient read error never overwrites the user's file. A file that was set aside as `.broken-…` leaves the path free, so the store is writable.
- **Save failure.** An `OSError` while writing gives `ConfigSaveFailed` (`config.save_failed`, param `path`); the temporary file is removed, the old file stays as it was, and `ConfigStore.config` keeps the previous value.
- **`save_config(config, path)`** (default `appdirs.config_dir() / "config.toml"`) converts the config to TOML data and runs it through `validate` with `base_dir = path.parent`, so a value `load_config` would reject is never written: any issue, or an object that is not a `Config`, raises `ValueError` and nothing is written. It writes the normalized result: `version` always, every other key only when it differs from its default, a section table only when it has such a key; `None` is omitted for the optional keys (default `None`; TOML has no null), and is an invalid value for any other key; paths as `Path.as_posix()`; tuples as arrays. A missing parent directory is created. Unknown keys and invalid values from the file are not carried over: the first save of a writable store drops them (they were reported as issues at startup). Saving and loading round-trips: `load_config(path).config` equals the normalized config.
- **Atomic save:** write the UTF-8 bytes to `config.toml.tmp` in the same directory, `flush` + `os.fsync`, then `platform.current().atomic_replace` (§3.4). Never leaves a half-written file, also on Windows. A stale `.tmp` (also a symlink) is removed first and the new one is created with `O_EXCL`, so a link is never followed. On any failure or interruption before the replace (any exception, not only `OSError`) the `.tmp` is removed. A `config.toml` that is a symlink is written through: the link stays and its target (resolved with `os.path.realpath`, also when dangling) is replaced, with the `.tmp` next to the target.
- Validation lives in one function `validate(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> tuple[Config, list[ConfigIssue]]`, used by loading and by saving (`save_config` and `ConfigStore.update`), so the rules cannot drift apart. It never raises, whatever `raw` contains. `base_dir` (default `appdirs.config_dir()`; `load_config` passes the directory of the file) resolves relative paths.

**Validation rules** (`validate`). A value that breaks its rule keeps the default and gives one `invalid_value` issue with the dotted key; issues are ordered as the keys appear in `raw`.

| Key | Accepted |
|---|---|
| `version` | `int` ≥ 1 (missing = 1); anything else is `invalid_value` and the result keeps version 1. Greater than `CONFIG_VERSION` (= 1): the whole result is `Config()` and the only issue is `newer_version` with key `"version"`; nothing else is checked |
| `root_folder`, `db_path`, `models_dir`, `ui.last_export_dir` | non-empty `str` without NUL. `/` and `\` both work as separators on Windows; a relative path is joined to `base_dir` (not resolved: no `resolve()`, symlinks kept; `~` is not expanded; on Windows a rooted `\x` or drive-relative `C:x` value follows `pathlib` joining). Existence is not checked |
| `device` | `"auto"`, `"cuda"`, `"cpu"` |
| `top_n` | `int` 1..50 |
| `asr.model` | `"large-v3"`, `"large-v3-turbo"` |
| `asr.batch_size`, `asr.beam_size` | `int` 1..32, 1..10 |
| `ingest.extensions` | non-empty list of `str`; each is lowercased and gets a leading `.` if missing; a value that is empty after that, is only `.`, or contains `/`, `\` or NUL makes the whole list invalid; duplicates are dropped, first occurrence kept |
| `ingest.term_post_correction` | `bool` |
| `chunking.target_s`, `chunking.max_s`, `chunking.overlap_s`, `chunking.pause_s` | `int` or `float`, finite, 10..120, 10..180, 0..60, 0.3..10; stored as `float` (`-0.0` as `0.0`) |
| `chunking.target_words`, `chunking.max_words` | `int` 30..400, 30..500 |
| `chunking.context_prefix` | `bool` |
| `retrieval.candidates`, `retrieval.rrf_k` | `int` 10..200, 1..1000 |
| `retrieval.preroll_s` | `int` or `float`, finite, 0..30; stored as `float` |
| `ui.selected_sessions` | list of non-empty `str` without `/`, `\` or NUL; NFC-normalized (like `rel_path`, §3.1), duplicates dropped, first occurrence kept; any other element makes the whole list invalid |
| `ui.window_geometry`, `ui.last_seen_version` | `str` |

- Every string (also path values, list elements and extensions) must be encodable as UTF-8: a lone surrogate (e.g. a Linux file name with invalid bytes, decoded with `surrogateescape`) is `invalid_value`. `load_config` never produces one; the rule protects `save_config`.
- `bool` is never accepted where an `int` or `float` is expected (TOML `true` is not `1`).
- Integers of any size are handled: one too large for a `float` is out of range, and issue details describe a value too long to print instead of formatting it.
- **`[chunking]` as a whole** must also satisfy `target_s ≤ max_s`, `target_words ≤ max_words` and `overlap_s ≤ target_s / 2` (so the carried-over overlap alone never reaches the target and closes every chunk after one new segment) (checked after the single keys, on the resulting values). Otherwise the whole section keeps its defaults and gives one `invalid_value` issue with key `"chunking"`. `ConfigStore.update` rejects such a change with `ValueError`, like any invalid value.
- A section (`asr`, `ingest`, `chunking`, `retrieval`, `ui`) that is not a table is one `invalid_value` issue for the section key; the whole section keeps its defaults.
- Unknown keys, at the top level (`"foo"`) or inside a section (`"asr.foo"`), give `unknown_key` and are ignored.
- `load_config` decodes the file as UTF-8 and accepts a leading BOM (written by some Windows editors).
- `load_config` treats a file it cannot read (`OSError`, e.g. a directory or no permission) or decode (not UTF-8) like a syntax error, but leaves it untouched: defaults, issue `parse_error`. Only a file that was read but is not valid TOML is renamed; this includes content on which `tomllib` raises `ValueError` (an integer beyond Python's digit limit) or `RecursionError` (very deep nesting). If the rename fails, the issue is still `parse_error` and the file stays. A name already taken by an earlier broken file gets a `-<n>` suffix.
- `Config.resolved_db_path()` / `resolved_models_dir()` return the field, or `appdirs.default_db_path()` / `appdirs.models_dir()` when it is `None` (computed at call time, so `ARD_HOME` is respected).
- Format migrations: `version` exists from the start. When the format changes, `load_config` upgrades older files in memory, and the next save writes the new version.

## 3. Paths and platform (`ard.core.paths`, `ard.core.platform`) `[in progress]`

Implemented: §3.1–§3.3. In progress: §3.4 (desktop integration still `[design]`).

### 3.1 Relative paths (`ard.core.paths`) `[implemented]`

A `RelPath` is the only form in which a recording's location is stored or passed between modules (HLD §4.2). It is portable: identical on Linux and Windows.

```python
RelPath = NewType("RelPath", str)

# InvalidRelPath, PathOutsideRoot: defined in ard.core.errors (§9.1), re-exported here

def normalize_rel(raw: str) -> RelPath: ...
def to_rel(abs_path: Path, root: Path) -> RelPath: ...
def to_abs(rel: RelPath, root: Path) -> Path: ...
def session_of(rel: RelPath) -> str: ...
```

**`RelPath` invariants** (enforced by `normalize_rel`; every other constructor goes through it):
- Unicode **NFC**.
- Separator `/` only. `\` from Windows input is converted.
- No leading `/`, no drive letter (`C:/…`, `C:\…`, also drive-relative `C:x`), no UNC prefix, no control characters (`\x00`–`\x1f`), no empty segments, no `.` or `..` segments, no trailing `/`.
- At least two segments: `<session>/<file>` (deeper nesting allowed).

Violations raise `InvalidRelPath`. Leading or trailing spaces in a segment and Windows-forbidden names are not checked here; that is name validation (§3.3). `normalize_rel` is idempotent.

**Functions:**
- **`to_rel(abs_path, root)`:** makes both paths absolute **without resolving symlinks** (`os.path.abspath`), so a session folder that is a symlink stays inside the root. `..` inside the input is collapsed first. Raises `PathOutsideRoot` if `abs_path` is not strictly under `root` (the root itself, a parent, or a sibling whose name only starts with the root's name); segments are compared after NFC and `os.path.normcase` (case-insensitive on Windows), so a root typed in NFC matches a path listed in NFD and the reverse. On POSIX a `\` inside a file or folder name raises `InvalidRelPath` instead of being turned into a separator (which would silently point at another file). The case of the remainder is taken from the input, so callers pass paths from directory enumeration, not typed by the user. Extended-length (`\\?\`) prefixes are not handled; inputs must not carry them. The remainder then goes through `normalize_rel`, so a file directly in the root raises `InvalidRelPath`. The file does not need to exist.
- **`to_abs(rel, root)`:** `root.joinpath(*rel.split("/"))`. Pure path arithmetic, no disk access. Each segment must be a plain name in the flavour of `root` (not empty, `.` or `..`; no drive, no anchor, one part, checked via `root.with_segments(seg)`), otherwise `InvalidRelPath`. A RelPath read from an imported DB is untrusted, so `..` must never leave the root, and on Windows a segment such as `C:x`, legal on Linux, would point outside the root.
- **`session_of(rel)`:** the first segment.

### 3.2 Root folder and locating files on disk `[implemented]`

```python
DEFAULT_EXTENSIONS: tuple[str, ...] = (".avi", ".mp4", ".mkv", ".mov", ".wmv", ".webm", ".m4v",
                                       ".mp3", ".wav", ".m4a")   # default of IngestConfig.extensions (§2)
NON_SESSION_DIRS = frozenset({"System Volume Information", "lost+found"})
# plus names starting with "." or "$" and found.NNN (three digits), skipped at every level (ADR-0022)

FolderProblemKind = Literal["missing", "drive_root", "home", "system_dir",
                            "recordings_in_root", "no_sessions"]

@dataclass(frozen=True)
class FolderProblem:
    kind: FolderProblemKind
    paths: tuple[Path, ...] = ()     # recordings_in_root: the offending files, sorted by name (string order)

class RootFolder:
    def __init__(self, path: Path, extensions: Iterable[str] = DEFAULT_EXTENSIONS, *,
                 system_dirs: Iterable[Path] | None = None, home: Path | None = None) -> None: ...
    @property
    def path(self) -> Path: ...
    def exists(self) -> bool: ...
    def problems(self) -> list[FolderProblem]: ...   # empty = the folder is accepted (ADR-0022)
    def session_dirs(self) -> list[Path]: ...        # first-level folders holding >= 1 recording
    def recordings(self, session_dir: Path) -> list[Path]: ...
    def unlisted(self) -> list[Path]: ...            # folders whose listing failed while searching recordings
    def invalidate(self) -> None: ...                # drop cached listings and unlisted folders
    def to_rel(self, abs_path: Path) -> RelPath: ...
    def to_abs(self, rel: RelPath) -> Path: ...
    def locate(self, rel: RelPath) -> LocateResult: ...
    def check_sample(self, rels: Sequence[RelPath], sample: int = 20) -> SampleCheck: ...

@dataclass(frozen=True)
class LocateResult:
    path: Path | None
    match: Literal["exact", "normalized", "ambiguous", "missing"]

@dataclass(frozen=True)
class SampleCheck:               # counts of the sample, not the whole DB (HLD §7.4)
    checked: int
    found: int
```

**Structure rules (ADR-0022).**
- **Skipped entries**, at every level (root, session, subfolders): folders whose name starts with `.` or `$`, matches `found.NNN` (three digits, case-insensitive) or is in `NON_SESSION_DIRS` (compared with `casefold`); files whose name starts with `.` (e.g. `._x.avi` resource forks from macOS). They are never sessions, never searched and never reported.
- **Recording:** a file whose suffix, compared with `casefold`, is in `extensions` (normalized to lower case with a leading dot). The file name does not matter. `extensions` comes from `IngestConfig.extensions` (§2); `DEFAULT_EXTENSIONS` is its default.
- **Session:** a first-level folder (not skipped) with at least one recording anywhere inside it, subfolders included. Other first-level folders are ignored silently.
- **`problems()`** never raises and checks in this order:
  1. `missing`: the path is not a directory (only this problem is returned).
  2. Location (cheap, no listing; when any applies, the root is not scanned, so a whole drive is never walked): `drive_root` when `os.path.ismount(path)` or the path equals its anchor; `home` when the path equals the home folder or contains it (e.g. `/home`); `system_dir` when the path equals or lies inside one of `system_dirs`, unless it also lies inside the home folder (Fedora Silverblue keeps homes under `/var/home`). Both the literal path and its `os.path.realpath` are checked, so a link to a drive or an OS folder is refused too; paths are compared after `os.path.abspath` and `os.path.normcase`. Each applying kind is reported once. An error of `ismount` counts as "not a mount", and when `Path.home()` raises `RuntimeError` (no `HOME`/`USERPROFILE`) the home check is skipped.
  3. Contents: `recordings_in_root` when recordings lie directly in the root (`paths` = those files); `no_sessions` when `session_dirs()` is empty. An `OSError` while listing the root gives `no_sessions`.

  `system_dirs` defaults to `platform.current().system_dirs()` (§3.4), called on the first check, and `home` to `Path.home()`; tests inject both. The location result is computed once per instance. `problems()` lists folders (possibly on a network share), so the GUI calls it off the GUI thread.
- **`session_dirs`** returns `root / name` for every session, sorted by name (plain string order), with names spelled as on disk (possibly NFD: compare with `session_of` via NFC or the caseless key). It returns `[]` when the location is refused (`drive_root`, `home`, `system_dir`) or the root cannot be listed. First-level folders that are mount points are skipped (choosing e.g. `/media/<user>` must not turn every drive into a session). A symlink to a directory counts; an entry whose type cannot be checked (`OSError`) is skipped on its own. Checking whether a first-level folder is a session stops at its first recording found.
- **`recordings(session_dir)`** lists every recording inside `session_dir`, subfolders included, sorted by the path relative to `session_dir` (`/`-joined). Subfolders are visited in sorted name order, real folders before symlinked ones, and a folder already visited (same `os.path.realpath`) is not entered again: a recording reachable by several paths always gets the same path, the real one when it lies inside the session, and a link loop terminates. Subfolders (or link targets) that are mount points are not entered. Two session folders linked to the same target are both sessions with the same files; the fingerprint (§6) sees the duplicate. Unreadable folders and entries are skipped (a folder whose listing failed is remembered and returned by `unlisted()`, sorted, until `invalidate()`), and a missing `session_dir` gives `[]`; a first-level folder that cannot be listed is therefore not a session. This is the input of the scan (§6).
- **`to_rel` / `to_abs`** delegate to the module functions (§3.1) with the root.
- **`locate`** never raises. It first tries the exact path (`to_abs(rel).is_file()`): `exact`, with the rel's own spelling (on Windows the file system is case-insensitive, so this also covers a case difference there). Otherwise it walks segment by segment and compares directory entries by the canonical caseless key `NFC(casefold(NFD(name)))` (the same key as `find_case_collisions`, §3.3); intermediate segments match only directories, the last segment only files. This finds files whose case differs (a Windows copy) or whose names are stored in NFD (copied from macOS or through Samba). It runs on **both** systems.
  - Exactly one candidate per segment: `normalized`, with the on-disk path.
  - More than one: `ambiguous` and `path=None`. The UI then reports the conflict instead of guessing.
  - No candidate, an invalid rel (`to_abs` raises `InvalidRelPath`, e.g. a `..` segment), a missing root or an `OSError` while listing or checking (e.g. no permission): `missing` and `path=None`.
  - Directory listings (subdirectory and file names) are cached per directory (LRU, 256 entries) for the lifetime of a `RootFolder`. The scan calls `invalidate()` first (§6.2), so a reused instance never serves listings from an earlier scan. `session_dirs` uses the same cache. Listings come from `os.scandir`, so the entry type needs no extra `stat` per entry (SMB shares, USB drives). When a walk ends `missing`, or its `normalized` file no longer exists, `locate` drops the cached listings of the folders on that walk and walks once more, so a long-lived instance sees files copied in or renamed later. A `RootFolder` is not thread-safe: one instance per thread.
- **`check_sample`** checks a deterministic sample of `sorted(set(rels))`: all of them when there are at most `sample`, otherwise the indices `i * n // sample` for `i` in `range(sample)`. `found` counts `exact` and `normalized` results. `sample < 1` raises `ValueError`. This keeps the startup check (HLD §7.4) fast for 500 h. The GUI shows the result and, when `found < checked`, suggests changing the folder. After a folder change, where HLD §7.4 shows „Znaleziono X z Y nagrań” for the whole DB, the GUI passes `sample=len(rels)`.
- The GUI refuses a folder with `problems()` in „Wybierz folder źródłowy”, naming the reason (HLD §7.4), and the scan (§6) and indexing stay blocked while an already chosen folder has problems. Other files are ignored silently (ADR-0022).

### 3.3 Name validation (portability) `[implemented]`

```python
@dataclass(frozen=True)
class NameIssue:
    rel: RelPath
    kind: Literal["forbidden_char", "reserved_name", "trailing_dot_or_space",
                  "segment_too_long", "path_too_long", "case_collision"]
    severity: Literal["blocking", "warning"]
    detail: str

def validate_rel(rel: RelPath, root: Path) -> list[NameIssue]: ...
def find_case_collisions(rels: Iterable[RelPath]) -> list[NameIssue]: ...
```

Rules, applied on **every** OS (the database must work on Windows even when it is built on Linux):

| Kind | Rule |
|---|---|
| `forbidden_char` | A segment contains any of `< > : " \ \| ? *` or a control character U+0000–U+001F |
| `reserved_name` | A segment's stem (the part before the first `.`, with trailing spaces and dots removed), case-insensitive, is `CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, or `COM`/`LPT` followed by one of `0`–`9`, `¹`, `²`, `³`. This also covers names with an extension, e.g. `nul.avi`, `con .avi`; `com10` and `console` are allowed |
| `trailing_dot_or_space` | A segment ends with `.` or a space |
| `segment_too_long` | A segment is longer than 255 UTF-16 code units (as NTFS counts; a character outside the BMP counts twice) |
| `path_too_long` | `str(to_abs(rel, root))` is longer than 259 UTF-16 code units: a warning only, because Windows long-path support is not guaranteed on the client machine. Skipped when `to_abs` raises `InvalidRelPath` (such a segment is already a `forbidden_char`) |
| `case_collision` | Two different spellings of the same file or folder prefix have the same canonical caseless key `NFC(casefold(NFD(...)))`: `S/a.avi` + `S/A.avi` would overwrite each other on Windows, `Sesja/…` + `SESJA/…` would merge into one session, `S/a` + `S/A/b.avi` cannot exist on NTFS. `casefold` is deliberately stricter than NTFS (e.g. `ß` and `SS` collide) |

Severity: `path_too_long` is a `warning`, all other kinds are `blocking`. Recordings lying directly in the root are not a name issue but a folder problem (`recordings_in_root`, §3.2, ADR-0022).

- **`validate_rel(rel, root)`** checks one path, which must come from `normalize_rel`/`to_rel`: pure string and path arithmetic, no disk access, so `root` may be any path of the target flavour. It reports at most one issue per (segment, kind); the order of the list is unspecified. It never reports `case_collision` (needs the whole set).
- **`find_case_collisions(rels)`** compares every prefix (`S`, `S/a`, `S/a/b.avi`) of every distinct path by its caseless key. Identical duplicates are ignored. Every path with a prefix spelled differently in another path gets one `blocking` issue whose `detail` names those other paths; the result is sorted by `rel`.

**Blocking rule (ADR-0002).** `start_ingestion` (§5) refuses to start when any recording **selected for indexing** has a `blocking` issue. This includes a case collision between a selected recording and any other file. The „Indeksowanie” tab always lists all issues in the root with their reason, and the confirmation dialog names the blocking ones. Issues in recordings that are not selected do not block the run. Files on disk are never renamed by the app. Enforcement in `start_ingestion` is not implemented yet (§5 `[design]`).

### 3.4 Platform layer (`ard.core.platform`) `[in progress]`

All OS-specific code lives here (HLD §8.4). Other modules call only the interface below. Implemented (M1): `current`, `prepare_cuda_libs`, `atomic_replace`, `lock_file`, `system_dirs`; (M2 S11) `children_without_ctrl_c`; (M2 S5) `available_memory`. Still `[design]` (M5/M7): `install_desktop_entry`, `remove_desktop_entry`, `register_uri_scheme`, `open_in_vlc`, `show_in_folder`.

```python
class Platform(Protocol):
    name: Literal["linux", "windows"]

    def prepare_cuda_libs(self) -> CudaLibsReport: ...
    def atomic_replace(self, src: Path, dst: Path) -> None: ...
    def lock_file(self, path: Path) -> FileLock: ...        # raises DbLocked if held elsewhere
    def system_dirs(self) -> tuple[Path, ...]: ...           # OS folders, never a source folder (ADR-0022)
    def available_memory(self) -> int | None: ...
    def children_without_ctrl_c(self) -> AbstractContextManager[None]: ...            # bytes of RAM available without swapping; None if unknown (ADR-0030)
    # [design], M5/M7:
    def install_desktop_entry(self, executable: Path, icon: Path) -> None: ...
    def remove_desktop_entry(self) -> None: ...
    def register_uri_scheme(self, executable: Path) -> None: ...
    def open_in_vlc(self, path: Path, start_s: float | None) -> bool: ...
    def show_in_folder(self, path: Path) -> bool: ...

def current() -> Platform: ...       # WindowsPlatform if sys.platform == "win32", else LinuxPlatform;
                                     # cached in the module attribute _instance, which tests may set to a fake

@dataclass(frozen=True)
class CudaLibsReport:
    loaded: tuple[str, ...]          # file names loaded, in load order
    missing: tuple[str, ...]         # package names with no library folder in any root
    error: str | None                # the first failure ("<file name or folder path>: <message>"), None if all loaded

class FileLock:                      # context manager; close() is idempotent and keeps the file
    def __init__(self, path: Path, fd: int, release: Callable[[int], None] | None = None) -> None: ...
                                     # release(fd) runs before os.close(fd)
    path: Path
    def close(self) -> None: ...     # an error from release(fd) is ignored: closing the handle releases the lock

class LinuxPlatform:                 # linux.py
    def __init__(self, cuda_roots: Sequence[Path] | None = None,
                 load: Callable[[str], object] | None = None,
                 meminfo: Path | None = None) -> None: ...

class WindowsPlatform:               # windows.py
    def __init__(self, cuda_roots: Sequence[Path] | None = None,
                 load: Callable[[str], object] | None = None,
                 add_dll_directory: Callable[[str], object] | None = None,
                 sleep: Callable[[float], None] | None = None) -> None: ...

def default_cuda_roots() -> list[Path]: ...    # <sys._MEIPASS>/nvidia when frozen, then nvidia.__path__
def resolve_cuda_roots(roots: Sequence[Path] | None) -> tuple[Sequence[Path], str | None]: ...
                                               # None -> the defaults; a failing discovery -> ([], error)
def load_cuda_packages(roots, packages, subdir, libraries, load, add_dir=None) -> CudaLibsReport: ...
```

The constructor parameters exist for tests: `None` means the real roots, `ctypes` loader, `os.add_dll_directory`, `time.sleep` and `/proc/meminfo`. Both modules import on every OS (`fcntl` and `msvcrt` are imported inside the methods), so the Windows logic is tested on Linux with injected callables. Off its own OS, an implementation's `lock_file` opens the file but takes no OS lock, and the real Windows loader and `add_dll_directory` raise `OSError`, which ends up in the report; only `current()` picks the implementation used at runtime.

| Method | Linux (`linux.py`) | Windows (`windows.py`) |
|---|---|---|
| `prepare_cuda_libs` | Preloads the libraries of the bundled `nvidia-*-cu12` wheels with `ctypes.CDLL(..., RTLD_GLOBAL)`, in the order used in M0: `cuda_runtime`, `cublas`, `cufft`, `curand`, `cuda_nvrtc`, `cudnn`; in each `<root>/<package>/lib/` every `lib*.so*`, sorted by name | `os.add_dll_directory()` for `<root>/<package>/bin/` of each package in the order `cuda_runtime`, `nvjitlink`, `cublas`, `cufft`, `curand`, `cuda_nvrtc`, `cudnn`, and every `*.dll` there loaded with `ctypes.WinDLL` by full path (`cublasLt*` first, the rest sorted by name); the directory handles are kept on the instance. The directory alone is not enough: ONNX Runtime then fails with error 126 on `cublasLt64_12.dll` (M0 S8). |
| `atomic_replace` | `Path.replace` (`os.replace`) | `Path.replace`, 10 attempts in total, 100 ms apart, on `PermissionError` only (antivirus or the search indexer holding the file); then the last `PermissionError` is raised |
| `lock_file` | Creates the lock file (mode `0o600`) if needed, then exclusive `fcntl.flock(LOCK_EX \| LOCK_NB)`; only `EWOULDBLOCK`/`EAGAIN` become `DbLocked`, other errors (e.g. `ENOLCK` on a file system without locks) propagate; released on close or process exit | Creates the lock file if needed, then `msvcrt.locking(LK_NBLCK)` on the first byte; only `EACCES`/`EDEADLOCK` become `DbLocked`, other errors propagate; `LK_UNLCK` on close; released on process exit, possibly with a short delay after a hard kill, so callers that just killed the holder retry briefly |
| `system_dirs` | `/bin /boot /dev /etc /lib /lib32 /lib64 /proc /sbin /sys /usr /var` (not `/`, `/home`, `/tmp`, `/media`, `/mnt`, `/run`: removable drives mount under `/run/media/<user>` and GNOME network shares under `/run/user/<uid>/gvfs`) | `%SystemRoot%`, `%ProgramFiles%`, `%ProgramFiles(x86)%`, `%ProgramData%`, those that are set, without duplicates |
| `available_memory` (ADR-0030) | `MemAvailable` from `/proc/meminfo`, kB × 1024 | `min(ullAvailPhys, ullAvailPageFile)` from `GlobalMemoryStatusEx` through `ctypes` (allocations are also bounded by the commit charge; off Windows: `None`) |
| `children_without_ctrl_c` | `SIGINT` blocked in the calling thread; the mask is inherited, and a signal that arrives meanwhile is delivered at the end | `SetConsoleCtrlHandler(NULL, TRUE)`, which child processes inherit; this process ignores Ctrl+C during those milliseconds too |
| `install_desktop_entry` | Writes `~/.local/share/applications/ard.desktop` (with `MimeType=x-scheme-handler/ard;`) and the icon into `~/.local/share/icons/hicolor/256x256/apps/ard.png`. `executable` = the AppImage path from the `APPIMAGE` environment variable | No-op: the Inno Setup installer creates the shortcuts |
| `remove_desktop_entry` | Deletes the files above and the `mimeapps.list` entry | No-op: the uninstaller handles it |
| `register_uri_scheme` | Sets `x-scheme-handler/ard=ard.desktop` in `~/.config/mimeapps.list`, editing the file directly, preserving other entries and saving atomically (no `xdg-mime` subprocess) | Checks or repairs `HKCU\Software\Classes\ard` via `winreg`, which the installer normally creates |
| `open_in_vlc` | VLC from `shutil.which("vlc")`, started with `--start-time=<s>` (`subprocess.Popen`, detached, argument list, no shell) | VLC path from the registry (`HKLM\SOFTWARE\VideoLAN\VLC`) or `%ProgramFiles%\VideoLAN\VLC\vlc.exe` |
| `show_in_folder` | Returns `False`; the UI opens the parent folder with `QDesktopServices` | `explorer.exe /select,<path>` |

- **`prepare_cuda_libs` never raises.** A failing load or `add_dll_directory` goes into `error` and loading continues with the next library; when `add_dll_directory` fails, that folder's DLLs are skipped. A failing folder check or listing (e.g. `PermissionError`) and a failing root discovery (`report.missing` = every package) are recorded the same way. An existing but empty library folder is not `missing`. `WindowsPlatform` caches its report, so the DLL directories are registered once per instance. It must run **before** the first import of `ctranslate2` or `onnxruntime`: in the GUI process at startup, and in the worker in `ModelLoader`, through `detect_device` (§5.1), before the model is loaded (§6.1). `ard.ingest.asr` and `ard.core.models.onnx` therefore import `faster_whisper` and `onnxruntime` only when a model is constructed. Its report feeds the device detection (§5) and the „Pomoc → Diagnostyka” report.
- Methods that start external programs return `False` when the program is not available. The UI then falls back to its default behaviour (HLD §7.2). They never pass user data through a shell.
- `atomic_replace` is the single implementation of atomic file replacement. It is used for `config.toml` (§2.4), the database import in „Zastąp” mode (§4) and `mimeapps.list`.
- `ard.core.platform` does not import Qt. Qt-based fallbacks live in `ard.ui`.
- **`available_memory` never raises.** Any read or parse failure gives `None`, and the audio memory check is then skipped and logged (§6.2). No third-party dependency.

## 4. Database (`ard.core.db`) `[in progress]`

Plain `sqlite3` from the standard library, no ORM. Vectors are stored and searched with the `sqlite-vec` extension from the start (Python package `sqlite-vec`, loaded per connection).

Implemented (M1 S9–S12, M2 S2): connections and transactions (§4.1), the database lock (§4.2), the schema, meta and migrations including schema 2 (§4.3), the repositories, stage writes, the embedding meta check and the per-recording app versions and chunking parameters (§4.4), `create_backup` (§4.6). Missing: export/import (§4.5; it must carry the schema-2 columns) and `list_backups`/`restore_backup` (§4.6).

### 4.1 Connections (`connection.py`) `[implemented]`

```python
def open_db(path: Path, *, create: bool = False, read_only: bool = False) -> sqlite3.Connection: ...

@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]: ...   # BEGIN IMMEDIATE … COMMIT / ROLLBACK

@contextmanager
def db_errors() -> Iterator[None]: ...   # sqlite3 errors as DbDiskFull, DbBusy, DbReadOnly, CorruptDatabase (§6.4)
```

- Every connection:
  - `isolation_level=None` (transactions only through `transaction()`);
  - `sqlite_vec.load(conn)` between `enable_load_extension(True)` and `enable_load_extension(False)` (checked in M0 on Linux and in the Windows VM);
  - `PRAGMA foreign_keys=ON`, `busy_timeout=5000`, `trusted_schema=OFF` (an imported file is untrusted: functions with side effects cannot run from its triggers or views);
  - for a writable connection, after the `meta` checks below: `PRAGMA journal_mode=WAL`, `synchronous=NORMAL`.
- One connection per thread and per process. Connections are never shared across processes: the worker opens its own.
- **Opening, in this order** (nothing is written to a file that fails a check):
  1. `create=True` together with `read_only=True` raises `ValueError`.
  2. A missing file raises `FileNotFoundError`, unless `create=True` (then the parent directory is created).
  3. `read_only=True` connects with a `file:` URI with `?mode=ro` (`uri=True`), built from `Path.absolute().as_posix()` with percent-encoding (`file:///C:/…` for a drive, `file:////server/share/…` for a UNC path: `as_uri()` would put the server into the URI authority, which SQLite rejects). It is used to validate and plan imports from `.ardb` files and to read backups, which are never modified.
  - A writable open of an existing non-empty file first runs steps 4–5 on such a read-only connection and closes it; only then the writable connection is opened and checked again. Closing the last writable connection would checkpoint a hot `-wal` (a copy taken while the app ran, or a crash) into a file that fails the checks.
  4. `meta` is checked (§4.3, §4.7): SQLite error `SQLITE_NOTADB`, no `meta` table, or a `schema_version` that is not a canonical positive integer (TEXT matching `[1-9][0-9]{0,8}`: ASCII digits, no sign, spaces or leading zero; only a 16-character prefix is read, since the file may be untrusted) raises `NotAnArdDatabase`; `SQLITE_CORRUPT` raises `CorruptDatabase`. A database with no tables at all is new: with `create=True` it is initialized (DDL and `meta` in one transaction, so an interrupted creation leaves an empty file that the next `create=True` initializes again), otherwise `NotAnArdDatabase`.
  5. `schema_version` greater than `CURRENT_SCHEMA_VERSION` raises `SchemaTooNew(found, supported)`; the file is not touched (the journal mode is not changed yet).
  6. An older `schema_version`: a writable connection backs the database up (§4.6) and runs the migrations (§4.3); a read-only one is returned as it is, and the caller reads `schema_version(conn)` (an import migrates a temporary copy, §4.5).
- On any failure after connecting, the connection is closed before the exception propagates (Windows file locks).
- `integrity_check` is not run on open (seconds for a large file); it is part of import and restore (§4.5, §4.6).
- `transaction(conn)`: `BEGIN IMMEDIATE`, then `COMMIT` when the block ends normally, `ROLLBACK` on any exception (also `KeyboardInterrupt`), which is re-raised. A `transaction` inside another one raises `RuntimeError` (SQLite has no nested `BEGIN`; there are no savepoints in the design).

### 4.2 Database lock and single instance (`lock.py`) `[implemented]`

```python
def lock_path(db_path: Path) -> Path: ...   # <real path of the database>.lock
def lock_db(db_path: Path, *, create: bool = False) -> FileLock: ...  # DbLocked(path=str(db_path)) when held elsewhere
```

- Only **one instance of the application** runs per user (ADR-0003, HLD R13). See §8.1.
- In addition, the GUI process holds an OS-level lock on `<db>.lock` while the database is open (`platform.lock_file`, §3.4: `fcntl.flock` on Linux, `msvcrt.locking` on Windows). It takes the lock with `lock_db` **before** `open_db` (which may back up and migrate) and closes it after the last connection. A second process that tries to take the lock gets `DbLocked`, also when it runs as another user on the same machine. Across machines the lock is best-effort: `flock` and `msvcrt.locking` do not see each other through Samba, and NFS emulates `flock` with per-process locks. A live database on a network share is not supported anyway (WAL needs shared memory on one host); shares are only for `.ardb` transfer (HLD §6.6).
- `lock_path` resolves the database path first (`os.path.realpath`, also for a file that does not exist yet), so two paths to the same database (a symlink, `..`, on Windows also another case, `/` separators, an 8.3 short name, a junction, `subst` or a mapped drive) lock the same file. Hard links to one file get different lock files (not handled). The lock file sits beside the database file and is never deleted: deleting it while another process waits to open it would let two processes lock different files.
- `create` mirrors `open_db`: without it, a database file that does not exist (e.g. on an unplugged drive) raises `FileNotFoundError(ENOENT, …, str(db_path))` and nothing is created; with it, a missing parent directory is created. Then `lock_db` calls `platform.current().lock_file(lock_path(db_path))`. A `DbLocked` from the platform is re-raised with `path=str(db_path)` (the path the user knows, not the `.lock` file) and the original as its cause. Other `OSError`s propagate.
- The lock is per open handle: a second `lock_db` for the same database in the same process also raises `DbLocked`.
- The lock is released on `FileLock.close()` or when the process exits, also after a hard kill. On Windows the release after a kill may take a moment (§3.4), so a caller that has just killed the holder retries briefly.
- The worker process is started by the lock owner and opens the database without taking the lock. Read-only opens (`.ardb` files, backups) take no lock.
- `ard ingest` and `ard rechunk` (for its output) call `lock_db` (§6.6); the GUI startup (§8) does not exist yet. `StageRunner` and the worker (§6.1) rely on the lock of their caller and do not check it.

### 4.3 Schema (`schema.py`, `migrations/`) `[implemented]`

DDL, meta access, creation and migrations. The index keys (`embedding_model`, `embedding_model_revision`, `embedding_dim`) are written and checked by `commit_index` and `check_embedding` (§4.4). Schema 2 (M2 S2): per-recording app versions and chunking parameters (ADR-0025, ADR-0026). Schema 3 (M2 S3): the full-text index folds diacritics (ADR-0028).

```python
CURRENT_SCHEMA_VERSION = 3
DDL: str                                            # the current schema, below

def read_meta(conn: sqlite3.Connection) -> dict[str, str]: ...
def schema_version(conn: sqlite3.Connection) -> int: ...   # NotAnArdDatabase when missing or invalid
def statements(script: str) -> Iterator[str]: ...          # complete statements, so a script runs in one transaction (executescript would COMMIT first)
def utc_now() -> str: ...                                   # "YYYY-MM-DDTHH:MM:SS.ffffffZ" (UTC, microseconds)
def app_version() -> str: ...                               # installed "ard" distribution version, "0.0.0+unknown" without metadata

# ard.core.db.migrations
@dataclass(frozen=True)
class Migration:
    version: int                                    # the schema_version it produces
    name: str
    upgrade: Callable[[sqlite3.Connection], None]
    foreign_keys_off: bool = False                  # True for a table rebuild (see below)

MIGRATIONS: tuple[Migration, ...] = ()              # versions 2..CURRENT_SCHEMA_VERSION, in order
def migrate(conn: sqlite3.Connection) -> list[int]: ...   # versions applied
```

```sql
CREATE TABLE meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE sessions (
  id    INTEGER PRIMARY KEY,
  name  TEXT NOT NULL UNIQUE                -- first-level folder name, NFC
);

CREATE TABLE recordings (
  id            INTEGER PRIMARY KEY,
  session_id    INTEGER NOT NULL REFERENCES sessions(id),
  rel_path      TEXT NOT NULL UNIQUE,       -- RelPath (§3.1)
  file_size     INTEGER NOT NULL,
  file_mtime    REAL NOT NULL,
  fingerprint   TEXT NOT NULL,              -- sha1(size + 3 samples of 1 MB: start/middle/end)
  duration_s    REAL,                       -- from decoded audio, not from the header
  container     TEXT,
  video_codec   TEXT,
  audio_codec   TEXT,
  seek_warning  INTEGER NOT NULL DEFAULT 0, -- 1 = missing AVI index / duration mismatch
  status        TEXT NOT NULL CHECK (status IN ('pending', 'transcribed', 'done', 'error')),
  error_msg     TEXT,
  asr_model     TEXT,
  glossary_hash TEXT,
  processed_at  TEXT,                       -- UTC ISO-8601; resolves merge conflicts
  origin_host   TEXT,
  origin_db_id  TEXT,
  asr_app_version   TEXT,          -- schema 2: app version of the stage A write (ADR-0025)
  index_app_version TEXT,          -- schema 2: app version of the stage B write
  chunking_params   TEXT           -- schema 2: canonical JSON of the chunking parameters of its chunks (ADR-0026); NULL unless indexed
);
CREATE INDEX ix_recordings_session ON recordings(session_id);

CREATE TABLE segments (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  text          TEXT NOT NULL,
  words_json    TEXT                        -- [[word, start, end, prob], ...]
);
CREATE INDEX ix_segments_rec ON segments(recording_id, idx);

CREATE TABLE chunks (
  id            INTEGER PRIMARY KEY,
  recording_id  INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  idx           INTEGER NOT NULL,
  start_s       REAL NOT NULL,
  end_s         REAL NOT NULL,
  seg_from      INTEGER NOT NULL,
  seg_to        INTEGER NOT NULL,
  text          TEXT NOT NULL,
  text_stem     TEXT NOT NULL               -- surface forms and lemmas (§7.1)
);
CREATE INDEX ix_chunks_rec ON chunks(recording_id);

CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text_stem, content='chunks', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 2'   -- schema 3 (ADR-0028); 0 in schemas 1–2
);

CREATE VIRTUAL TABLE chunks_vec USING vec0(
  chunk_id   INTEGER PRIMARY KEY,
  session_id INTEGER,                       -- metadata column, for the session filter
  embedding  float[1024] distance_metric=cosine
);
```

- **`meta` keys** (all values are text):
  - written when the database is created: `db_id` (`uuid4().hex`), `host_name` (`platform.node()`), `schema_version`, `created_at` and `updated_at` (`utc_now()`: UTC ISO-8601 with microseconds and `Z`, e.g. `2026-12-04T10:15:30.123456Z`), `app_version` (the installed `ard` distribution version, `0.0.0+unknown` when it has no metadata);
  - after each migration: `schema_version`, `updated_at`, `app_version`;
  - written later by other functions: `embedding_model`, `embedding_model_revision` and `embedding_dim`, by `commit_index` when the database has no chunks (§4.4; `open_db` does not know the model, `check_embedding` compares them).
- Filtered KNN: `WHERE embedding MATCH ? AND k = ? AND session_id IN (…)`, with every session id bound as a parameter. M0 confirmed that `IN` works on `vec0` metadata columns (sqlite-vec 0.1.9); a 50k-vector brute-force KNN takes ~0.1 s on the dev machine.
- FTS rows (`chunks_fts`, external content) are written explicitly in the same transaction as `chunks`, without triggers.
- **Migrations** (`db-migration` skill): one module per step, `migrations/v<NNNN>_<name>.py` with `upgrade(conn)`, registered by hand in `MIGRATIONS` (no module discovery, which is fragile in a PyInstaller bundle). A fresh database is created from `DDL` directly at `CURRENT_SCHEMA_VERSION`. `migrate` runs every migration with a version above the stored one (and not above `CURRENT_SCHEMA_VERSION`), **each in its own `transaction`**, which also sets `schema_version`, `updated_at` and `app_version`; a failing migration rolls back its step and propagates, leaving the database at the last completed version. Inside each step's transaction the stored version is read again (a step applied meanwhile by another connection is skipped). A step that ends the transaction itself (e.g. `executescript`, which COMMITs first; use `schema.statements` instead) raises `RuntimeError`. A step with `foreign_keys_off=True` (SQLite's table rebuild: new table, copy, `DROP` old, rename; with foreign keys on, `DROP TABLE` would cascade-delete `segments` and `chunks`) runs with `PRAGMA foreign_keys=OFF` set around its transaction (the pragma is a no-op inside one), and a non-empty `PRAGMA foreign_key_check` before the commit raises `sqlite3.IntegrityError` and rolls the step back; foreign keys are switched on again afterwards. `MIGRATIONS` must be contiguous from 2 to `CURRENT_SCHEMA_VERSION` (checked by a test). `open_db` makes the backup (§4.6) before the first step; `migrate` makes none itself. Migrations:
  - **v0002 `app_versions_chunking_params`** (M2 S2; additive; `migrations/v0002_app_versions_chunking_params.py`): adds `asr_app_version`, `index_app_version` and `chunking_params` to `recordings` (all `NULL`, so existing rows mean "unknown version"); every recording that has chunks gets `chunking_params = '{"legacy_chunking_version": "<old meta.chunking_version>"}'` (`"unknown"` when the key is missing), so the mixed-parameters check (§6.4) reports it as different from the current settings (a `done` recording without chunks keeps `NULL`, counted under `""` by `chunking_summary`); the `meta` key `chunking_version` is deleted. Stored fingerprints are not touched: the scan recomputes old-format ones (§6.2).
  - **v0003 `fts_fold_diacritics`** (M2 S3; `migrations/v0003_fts_fold_diacritics.py`): drops `chunks_fts` and creates it again with `remove_diacritics 2` (ADR-0028), then fills it with `INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')` from `chunks.text_stem`. Plain SQL; `text_stem` itself is not recomputed (no released version wrote it, ADR-0028). 
  Fixtures: `tests/fixtures/db/schema_v1.sql`, `schema_v2.sql` and `schema_v3.sql`, loaded by `tests/dbdata.py::build_schema_db`; a chain test migrates every stored fixture to the current schema.

### 4.4 Repositories and stage transactions (`repo.py`, `types.py`) `[implemented]`

Implemented (M1 S11–S12, M2 S2): sessions and recordings, segments, the stage writes `commit_transcription`, `commit_index` and `mark_error`, every status transition, the index `meta` keys with the embedding check, the per-recording app versions and chunking parameters, and `chunking_summary`, and `refresh_file_info` for the scan (§6.2).

Plain module functions over one connection (no repository classes). Input and output types are frozen dataclasses in `ard.core.db.types`. **Every write function is one transaction of its own** (`transaction()`, §4.1): it raises `RuntimeError` if the caller is already inside one, and on any error nothing is written. The current status is read and checked inside that transaction (`BEGIN IMMEDIATE`), so the check and the write are atomic.

```python
# ard.core.db.types
Status = Literal["pending", "transcribed", "done", "error"]

@dataclass(frozen=True)
class FileInfo:                       # what the scan knows about a file on disk
    file_size: int
    file_mtime: float
    fingerprint: str

@dataclass(frozen=True)
class MediaInfo:                      # from audio extraction in stage A (§6.2)
    duration_s: float
    container: str | None
    video_codec: str | None
    audio_codec: str | None
    seek_warning: bool

@dataclass(frozen=True)
class Word:
    text: str
    start_s: float
    end_s: float
    prob: float

@dataclass(frozen=True)
class SegmentIn:
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] | None = None

@dataclass(frozen=True)
class SegmentRow:
    id: int
    recording_id: int
    idx: int
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] | None

@dataclass(frozen=True)
class SessionRow:
    id: int
    name: str

@dataclass(frozen=True)
class ChunkIn:                        # from chunking in stage B (§6.2)
    start_s: float
    end_s: float
    seg_from: int                     # segment idx range, inclusive
    seg_to: int
    text: str
    text_stem: str                    # index_text(text, lemmatizer) (§7.1)

@dataclass(frozen=True)
class IndexInfo:                      # what the vectors and chunks were made with
    embedding_model: str
    embedding_model_revision: str
    embedding_dim: int

@dataclass(frozen=True)
class RecordingRow:                   # every column of `recordings` (§4.3)
    id: int
    session_id: int
    rel_path: RelPath
    file_size: int
    file_mtime: float
    fingerprint: str
    duration_s: float | None
    container: str | None
    video_codec: str | None
    audio_codec: str | None
    seek_warning: bool
    status: Status
    error_msg: str | None
    asr_model: str | None
    glossary_hash: str | None
    processed_at: str | None
    origin_host: str | None
    origin_db_id: str | None
    asr_app_version: str | None       # schema 2
    index_app_version: str | None
    chunking_params: str | None

# ard.core.db.failures (§6.4)
Stage = Literal["transcription", "embedding"]

@dataclass(frozen=True)
class Failure:
    stage: str | None                 # None for an older plain-text reason
    code: str | None
    params: Mapping[str, Any]         # default {}
    detail: str = ""

def dump_failure(failure: Failure) -> str: ...
def load_failure(text: str | None) -> Failure: ...   # never raises

# ard.core.db.repo
ERROR_MSG_MAX = 2000                  # defined in ard.core.db.failures, re-exported
VEC_DIM = 1024                        # fixed by `chunks_vec` in the schema (§4.3)

def list_sessions(conn) -> list[SessionRow]: ...                               # by name
def add_recording(conn, rel: RelPath, info: FileInfo) -> int: ...              # new id, status pending
def get_recording(conn, recording_id: int) -> RecordingRow | None: ...
def find_recording(conn, rel: RelPath) -> RecordingRow | None: ...
def list_recordings(conn, *, statuses: Iterable[Status] | None = None,
                    session_ids: Iterable[int] | None = None) -> list[RecordingRow]: ...   # by rel_path
def list_segments(conn, recording_id: int) -> list[SegmentRow]: ...           # by idx
def list_chunks(conn, recording_id: int) -> list[ChunkIn]: ...                # by idx
def move_recording(conn, recording_id: int, new_rel: RelPath) -> None: ...
def delete_recording(conn, recording_id: int) -> None: ...
def reset_to_pending(conn, recording_id: int, info: FileInfo | None = None) -> None: ...
def reset_to_transcribed(conn, recording_id: int) -> None: ...
def commit_transcription(conn, recording_id: int, segments: Sequence[SegmentIn], *, fingerprint: str,
                         media: MediaInfo, asr_model: str, glossary_hash: str | None,
                         app_version: str) -> None: ...
def commit_index(conn, recording_id: int, chunks: Sequence[ChunkIn], vectors: np.ndarray, *,
                 fingerprint: str, index: IndexInfo, chunking_params: str, app_version: str) -> None: ...
def chunking_summary(conn) -> dict[str, int]: ...                             # done recordings per chunking_params
def refresh_file_info(conn, recording_id: int, info: FileInfo) -> None: ...  # size, mtime, fingerprint; status kept (§6.2)
def read_index_info(conn) -> IndexInfo | None: ...                            # None until the first commit_index
def check_embedding(conn, local: IndexInfo) -> None: ...                      # EmbeddingMismatch
def mark_error(conn, recording_id: int, failure: Failure, *, fingerprint: str) -> None: ...   # §6.4
def reset_failed(conn, recording_id: int) -> Status: ...                      # error -> transcribed or pending (ADR-0033)
```

**Status transitions** (HLD §5 "Consistency"). A write function called on a recording that does not exist, or whose status is not in "From", raises `InvalidTransition(recording_id=…, status=<current status or "missing">)` (§4.7) and writes nothing. The stage writes (`commit_transcription`, `commit_index`, `mark_error`) also take the `fingerprint` the worker's job was built with and raise `InvalidTransition` when the stored one differs. The status alone does not identify the job: SQLite reuses the highest `id` after a delete, and `reset_to_pending` of a `pending` recording keeps its status. Together they stop a late write of a worker whose recording was reset to another stage, replaced or deleted meanwhile (a stage B job overtaken by a full reprocess of the same unchanged file is not detected; exclusive modes allow only one worker at a time, HLD §2.1); the worker reports it as `RecordingFailed` only, without `mark_error` (§6.1, §9.1).

| Function | From | To | Also, in the same transaction |
|---|---|---|---|
| `add_recording` | — (scan finds a new file) | `pending` | session created if needed |
| `commit_transcription` | `pending` | `transcribed` | derived data replaced by the segments; `MediaInfo`, `asr_model`, `glossary_hash`, `asr_app_version` stored; `error_msg` cleared |
| `commit_index` | `transcribed` | `done` | chunks, FTS rows and vectors replaced; `processed_at`, `origin_host`, `origin_db_id`, `index_app_version`, `chunking_params`; the index `meta` keys written when the database has no chunks |
| `mark_error` | any | `error` | `error_msg` set; chunks, FTS rows and vectors deleted, the stage B results cleared; segments kept (§6.4) |
| `reset_failed` | `error` | `transcribed` or `pending` | `error_msg` cleared; with a finished transcription (`asr_model` stored) the segments and stage A results are kept, otherwise as `reset_to_pending` (ADR-0033) |
| `reset_to_pending` | any | `pending` | derived data deleted; stage results cleared; with `info`, the file columns replaced |
| `reset_to_transcribed` | `done` | `transcribed` | chunks, FTS rows and vectors deleted; `processed_at`, `origin_*`, `index_app_version`, `chunking_params` cleared; segments kept |
| `refresh_file_info` | any | unchanged | `file_size`, `file_mtime`, `fingerprint` replaced; derived data and stage results kept |
| `move_recording` | any | unchanged | `rel_path`, session and the vectors' `session_id` updated |
| `delete_recording` | any | — | the recording and all derived rows deleted |

- **Derived data** of a recording: its segments, chunks, `chunks_fts` rows and `chunks_vec` rows. `chunks_fts` is an external-content table, so its rows are deleted explicitly with `INSERT INTO chunks_fts(chunks_fts, rowid, text_stem) SELECT 'delete', id, text_stem FROM chunks WHERE recording_id = ?` before the chunks; `chunks_vec` rows are deleted by `chunk_id`. Segments and chunks then go by `DELETE` (the foreign keys also cascade).
- **Stage results** cleared by `reset_to_pending`: `duration_s`, `container`, `video_codec`, `audio_codec`, `seek_warning` (back to 0), `error_msg`, `asr_model`, `glossary_hash`, `processed_at`, `origin_host`, `origin_db_id`, `asr_app_version`, `index_app_version`, `chunking_params`. Used by „Przetwórz ponownie” for a recording that is not in `error` (a failed one uses `reset_failed`), and for any recording the scan reports as `changed`, then with the new `FileInfo` after the user confirms (§6.2, ADR-0029); the scan itself never resets a recording.
- **`reset_to_transcribed`** is the re-embedding step (the embedding model or the chunking parameters changed). It is not allowed from `error`; a failed recording is reset with `reset_failed`, which keeps a finished transcription (ADR-0033).
- **`rel` arguments** must be normalized (`normalize_rel(rel) == rel`, §3.1): `add_recording` and `move_recording` raise `InvalidRelPath` otherwise, before the transaction opens (`RelPath` is a `NewType`, so mypy is the only other check).
- **Sessions** are derived from the path: `add_recording` and `move_recording` use `session_of(rel)` (§3.1) and create the session row when it is missing. A session left without recordings by `move_recording` or `delete_recording` is deleted in the same transaction, so `list_sessions` only lists sessions that have recordings.
- **`move_recording`** is a file moved or renamed within the root with an unchanged fingerprint (HLD §6.2): the status and the derived data stay. Moving onto a `rel_path` that another recording has raises `sqlite3.IntegrityError`, like `add_recording` with an existing `rel_path`.
- **`commit_transcription` validation**, before the transaction opens and before the status check (`ValueError`, nothing written): every time is finite, `0 <= start_s <= end_s` for segments and words, segment `start_s` does not decrease, and word `prob` is in `[0, 1]`. An empty sequence is valid (a recording with no speech). Words are not required to lie inside their segment. `idx` is the position in the sequence. Words are stored as `words_json` (`[[text, start, end, prob], ...]`, `json.dumps(ensure_ascii=False, allow_nan=False)`); `None` stays `NULL` and `()` stays `[]`.
- **`commit_index`** (stage B):
  - Validation before the transaction opens (`ValueError`, nothing written): `index.embedding_dim == VEC_DIM`; `vectors` is a 2-D real floating-point array of shape `(len(chunks), VEC_DIM)` whose values are finite and within the float32 range (checked before the cast, stored as little-endian float32); chunk times as for segments (finite, `0 <= start_s <= end_s`, `start_s` not decreasing); `0 <= seg_from <= seg_to`. Inside the transaction, after the status and fingerprint check, `seg_to` must be below the recording's segment count (`ValueError`, rolled back). An empty `chunks` with a `(0, VEC_DIM)` array is valid (a recording with no speech is `done` with no chunks).
  - **Index `meta`** (`embedding_model`, `embedding_model_revision`, `embedding_dim`, all text): when the database has no chunks at all (a new database, or every recording was reset by re-embedding), `commit_index` writes `index` there in the same transaction, replacing older values. "No chunks" is checked after the recording's own previous chunks are deleted. Otherwise all three must equal the stored ones, or `EmbeddingMismatch(local=…, other=…)` is raised and nothing is written; chunks without the index keys (a foreign or damaged database) also raise it, with `other="unknown"`, so they are never labelled with the local model. Vectors of two models therefore never mix, and a model change works by resetting every `done` recording with `reset_to_transcribed` and running stage B again.
  - `chunking_params` must be the text of a JSON object (`json.loads` gives a `dict`) and `app_version` must be non-empty (`ValueError` before the transaction); both are stored as given. The caller passes `chunking.params_json(config.chunking)` (§6.3: the canonical JSON of the parameters plus `algorithm`, ADR-0031), so equal parameters and algorithm give equal text. Recordings may differ in `chunking_params`; only the embedding keys must match (ADR-0026).
  - Then the chunks are inserted (`idx` = position), each FTS row with `INSERT INTO chunks_fts(rowid, text_stem)` and each vector with the recording's `session_id`; `processed_at = utc_now()`, `origin_host = platform.node()`, `origin_db_id = meta.db_id`.
- **`read_index_info`** returns the stored index `meta`, or `None` when any of the three keys is missing or `embedding_dim` is not a canonical positive integer (`[1-9][0-9]{0,8}`); such a database counts as "unknown". **`check_embedding`** (to be called when a database is opened in the GUI or CLI) raises `EmbeddingMismatch` when the database has chunks **and** their stored embedding model, revision or dimension differ from `local` or are unknown (`other="unknown"`); chunking parameters are not compared (old chunks stay searchable; re-chunking is offered separately, §6.4). The params are `"<model>@<revision> (<dim>)"`, from both functions.
- **`chunking_summary`** counts `done` recordings per `chunking_params` (`""` for a `done` recording without parameters); the mixed-parameters check (§6.4) compares its keys with the current settings.
- **`commit_transcription`** also requires a non-empty `app_version` (`ValueError` before the transaction).
- **`mark_error`** stores the `Failure` as JSON (§6.4), its `detail` cut to `ERROR_MSG_MAX` characters. Recordings in `error` are **not** retried automatically by „Uruchom indeksowanie → wszystkie nowe”, so a broken file does not slow down every run; „Przetwórz ponownie” resets them (`reset_failed`).
- An interrupted stage writes nothing, so the recording keeps its status and the next run resumes from the right stage (HLD §2.2). A `GpuFailure` likewise leaves the previous status (§6.1).
- Search reads only `done` recordings.
- A file missing from disk keeps its status. "Missing" is computed by the scan and by `RootFolder.locate` (§3.2), not stored.
- **Deleting a recording** from the database ("removed from disk, delete from database") deletes the recording and all its derived rows. No tombstone is kept: a later „Scal” import from a database that still has the recording adds it back (HLD §6.6, the user's decision).
- Values are always bound as parameters; the `IN (…)` lists of `list_recordings` use one placeholder per value, and an empty filter returns `[]` without a query.
- Repository writes do not touch `meta` (`updated_at` changes only with the schema, §4.3).

### 4.5 Export and import (`transfer.py`) `[design]`

```python
def export_db(conn, dst: Path, sessions: Collection[str] | None = None) -> ExportReport: ...
def import_replace(current: Path, src: Path) -> None: ...
def plan_merge(conn, src: Path) -> MergePlan: ...
def apply_merge(conn, plan: MergePlan) -> MergeReport: ...
```

**Export:**
1. Online backup (`conn.backup`) into a temporary file next to `dst`, safe during indexing: only committed recordings are included.
2. If `sessions` is given, the other sessions are deleted from the temporary copy.
3. `VACUUM INTO dst`, then the temporary file is deleted.

The result is a standalone `.ardb`, i.e. an SQLite file with the same schema.

**Common validation of `src`,** done on a temporary **copy** of `src`, so the source file is never modified:
1. `PRAGMA integrity_check` must pass. Otherwise `CorruptDatabase` is raised.
2. A copy with an older schema is migrated.
3. A newer schema raises `SchemaTooNew`.
4. `embedding_model`, `embedding_model_revision` and `embedding_dim` must equal the local values. Otherwise `EmbeddingMismatch` is raised, with the option to re-embed (HLD §6.6).

**„Zastąp” (replace):**
1. The current database is backed up as `<db>.bak-<YYYYMMDD-HHMMSS>`; the 3 newest backups are kept.
2. All connections in the GUI process are closed.
3. The validated copy is moved in with `platform.atomic_replace`.
4. The database is reopened.

**„Scal” (merge), in two steps:**
1. **`plan_merge`** attaches the validated copy (`ATTACH DATABASE … AS src`) and computes a `MergePlan`. It writes nothing.
   - Each source recording is matched to a local one by `rel_path`, or else by `fingerprint` (a moved file).
   - The action follows the HLD §6.6 table: `add`, `replace`, `keep_local` or `skip`.
   - The "version matching the file on the local disk" is decided by comparing each side's `fingerprint` with a fingerprint computed from the local file (§6.2), when the file exists.
   - The GUI shows the summary from the plan („+12 nagrań, 3 zaktualizowane, 0 konfliktów”) and asks for confirmation.
2. **`apply_merge`** first backs up the database (as for „Zastąp”). Then, in **one transaction**:
   - sessions are upserted by name;
   - for every `replace`, the local recording and its derived rows are deleted;
   - for every `add`/`replace`, the recording is inserted with a new local ID (with every column, including the schema-2 `asr_app_version`, `index_app_version` and `chunking_params`, copied unchanged: they travel with the winning row; a schema-1 source is migrated first, so its indexed recordings arrive with the legacy `chunking_params`), then its segments and chunks are copied with ID remapping (`old_chunk_id → new_chunk_id`), and the FTS rows and vectors are written for the new chunk IDs and the local `session_id`.

   The plan carries a hash of the source copy and of the local `meta.updated_at`. If either changed since planning, `apply_merge` refuses (`StalePlan`).

```python
@dataclass(frozen=True)
class MergeReport:
    added: int
    replaced: int
    kept_local: int
    skipped: int
    backup_path: Path
```

Import is not available outside the RETRIEVAL mode (HLD §6.5). `ModeManager` (§5) enforces this.

### 4.6 Backups and restore (ADR-0008) `[in progress]`

```python
def list_backups(db_path: Path) -> list[BackupInfo]: ...          # newest first
def restore_backup(db_path: Path, backup: Path) -> Path: ...      # returns the backup of the replaced database
```

- `BackupInfo` holds `path`, `created_at`, `schema_version`, `app_version` and the number of recordings. They are read from the backup in read-only mode. A backup with a newer schema than the app supports is listed, but marked as not restorable.
- `restore_backup`:
  1. backs up the current database first, so a restore can itself be undone;
  2. closes all connections;
  3. copies the backup to a temporary file and validates it (`integrity_check`, schema);
  4. moves it in with `platform.atomic_replace`.

  It is available only in the RETRIEVAL mode.
- Backups are created before every migration, „Zastąp” import and merge (§4.5). The 3 newest are kept.
- Implemented so far (M1 S9), in `backups.py`: `KEEP_BACKUPS = 3` and `create_backup(conn: sqlite3.Connection, db_path: Path) -> Path`. From M2 S11 also `copy_db(conn, target: Path, *, check: Callable[[], None] | None = None) -> None`, which `create_backup` uses (one consistent copy as a new rollback-journal file; the optional `check` is called every 4 MB and may raise to stop, the copy is then made inside one read transaction; `FileExistsError` for an existing target; nothing left after a failure), and `remove_db(path)` (deletes a closed database file with its `-journal`/`-wal`/`-shm`; errors are ignored).
  - It copies with `conn.backup` into `<db>.bak-<YYYYMMDD-HHMMSS>.tmp` next to the database, sets `journal_mode=DELETE` on the copy (a rollback-journal file opens read-only without `-wal`/`-shm` files), then renames it to `<db>.bak-<YYYYMMDD-HHMMSS>`.
  - The stamp is local time; a name already taken gets `-<n>`.
  - Afterwards it deletes all but the `KEEP_BACKUPS` newest backups of that database, ordered by name (stamp, then suffix), so a clock change can prune one out of chronological order; other files and deletion errors are ignored.
  - The rename uses `platform.current().atomic_replace` (retried on Windows while antivirus or the indexer holds the file).
  - A failed copy removes the `.tmp` and its `-journal`/`-wal`/`-shm`, prunes nothing and propagates. Leftovers of a backup that was killed before its rename (`<db>.bak-<stamp>[-n].tmp[-wal|-shm|-journal]`, each a full-size copy) are deleted at the start of the next `create_backup`.
  - Called so far only by `open_db` before migrations (§4.1). Missing: `list_backups`, `restore_backup`, and the calls from import and merge (§4.5).

### 4.7 Errors `[implemented]`

All errors derive from `DbError` and are defined in `ard.core.errors` (§9.1), with the generic constructor `(detail, **params)`:
- `NotAnArdDatabase`;
- `SchemaTooNew` (params `found`, `supported`);
- `EmbeddingMismatch` (params `local`, `other`);
- `CorruptDatabase`;
- `DbLocked` (param `path`);
- `StalePlan`;
- `DbDiskFull`, `DbBusy`, `DbReadOnly` (no params);
- `InvalidTransition` (params `recording_id`, `status`: the current status, or `"missing"`).

`open_db` raises `NotAnArdDatabase`, `CorruptDatabase` and `SchemaTooNew` (§4.1); `DbDiskFull`, `DbBusy`, `DbReadOnly` and, outside `open_db`, `CorruptDatabase` come from `db_errors()` (§4.1, §6.4); `DbLocked` comes from the lock (§4.2), `EmbeddingMismatch` from `commit_index` and `check_embedding` (§4.4), `StalePlan` from merge (§4.5), `InvalidTransition` from the repository writes (§4.4).

The UI maps each error type to a Polish message through `ard.ui.strings`.

## 5. Models and modes (`ard.core.models`) `[in progress]`

Implemented: device detection (§5.1), the model registry without `install_pack` (§5.2) and the embedding model (`OnnxEmbedder`, §5.4). Still design: `install_pack` (§5.2), `ModeManager` (§5.3), the reranker, `RetrievalModels` and `RetrievalLoader` (§5.4), and the Qt adapter (§5.5).

`ard.core.models` is pure Python and does not import Qt. The GUI uses it through a thin Qt adapter in `ard.ui` (§5.5). The CLI and the tests use it directly.

### 5.1 Device detection (`device.py`) `[implemented]`

```python
MIN_DRIVER: dict[str, tuple[int, int]] = {"linux": (525, 60), "windows": (528, 33)}   # HLD §8.1
Fallback = Literal["requested_cpu", "no_gpu", "old_driver", "cuda_libs"]

@dataclass(frozen=True)
class GpuInfo:
    name: str
    driver_version: str                   # as NVML reports it, e.g. "595.99" or "525.60.13"
    total_mb: int
    free_mb: int

@dataclass(frozen=True)
class DeviceReport:
    requested: Device                     # from the configuration
    chosen: Literal["cuda", "cpu"]
    fallback: Fallback | None             # why "cpu" was chosen; None when chosen == "cuda"
    reason: str                           # English, for the log and Diagnostics, e.g. "driver 510.47 < 525.60"
    min_driver: str                       # "525.60" / "528.33", for the CPU-mode message
    gpu: GpuInfo | None
    cuda_libs: CudaLibsReport | None      # None when the CUDA libraries were not loaded

class GpuProbe(Protocol):                 # never raises
    def gpu_info(self) -> GpuInfo | None: ...
    def free_mb(self) -> int | None: ...

class NvmlProbe: ...                      # pynvml, GPU index 0; None on any failure

class Clock(Protocol):
    def monotonic(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...

class SystemClock: ...                    # time.monotonic / time.sleep

def parse_driver_version(text: str) -> tuple[int, int] | None: ...
def detect_device(requested: Device, *, probe: GpuProbe | None = None) -> DeviceReport: ...
def free_vram_mb(*, probe: GpuProbe | None = None) -> int | None: ...
def wait_for_vram(target_free_mb: int, timeout_s: float = 5.0, poll_s: float = 0.2, *,
                  probe: GpuProbe | None = None, clock: Clock | None = None) -> bool: ...
```

- **The probe** defaults to `NvmlProbe()`: `nvmlInit`, GPU index 0, then `nvmlShutdown` (its errors ignored) once `nvmlInit` has succeeded; memory in MiB (bytes `// 2**20`). Any exception (pynvml not importable, an `NVMLError` for no driver or no GPU, a ctypes failure) gives `None`. `detect_device`, `free_vram_mb` and `wait_for_vram` also treat a probe that raises as `None`, so none of them raises because of the probe. GPU index 0 is NVML (PCI bus) order, which can differ from CUDA's default order on machines with several NVIDIA GPUs; the target laptops have one. pynvml is imported inside the probe; nothing touches the network (offline invariant).
- **`detect_device` decides in this order**; the first rule that matches sets `fallback` and `reason`:
  1. `requested == "cpu"` → `requested_cpu`. The GPU is still probed, for Diagnostics.
  2. The probe returns no GPU → `no_gpu`.
  3. `parse_driver_version` fails or gives less than `MIN_DRIVER[platform.current().name]` → `old_driver`, with a reason like `"driver 510.47 < 525.60"` (an unreadable version: `"driver '<text>' unreadable, need >= 525.60"`).
  4. `platform.current().prepare_cuda_libs()` reports a missing package or an error → `cuda_libs`, with the missing packages or the error text in the reason.
  5. Otherwise `chosen = "cuda"`, `fallback = None`.

  The CUDA libraries are loaded only in step 4, so CPU mode never loads them. `requested == "cuda"` behaves like `auto`: an unavailable GPU falls back to `cpu` the same way, and the status bar shows the CPU-mode message (HLD §8.1). The GUI picks the Polish message by `fallback`; `min_driver` fills in the version for `old_driver`.
- **`parse_driver_version`** strips surrounding whitespace and takes the first two dot-separated parts as non-negative ASCII integers (`"525.60.13"` → `(525, 60)`); anything else gives `None`.
- **`wait_for_vram`** polls `free_mb()` every `poll_s` until it is at least `target_free_mb` (returns `True`) or `timeout_s` passes (returns `False`). It checks once more at the deadline, and it never sleeps past it; the bound does not include the time the probe calls themselves take (`nvmlInit` can be slow), so the caller runs it off the GUI thread. A zero or negative `timeout_s` checks once. `poll_s` must be positive and finite and `timeout_s` finite, else `ValueError`. `None` (no GPU, NVML failure) counts as not freed, so "could not measure" never looks like "freed": callers skip the check when there is no GPU (§5.3).
- Whether the models really initialize on the GPU is confirmed only when they are first loaded (§5.3). An initialization error there also leads to `cpu`.

### 5.2 Model registry (`registry.py`) `[in progress]`

Implemented: the manifest, `ModelRegistry` with `check` and `model`. Still design: `install_pack` (M7, first-run wizard) and the check of `pack_version` against `SUPPORTED_PACK` (§11.1; `ard/compat.py` does not exist yet).

The model pack is described by `manifest.json` at the root of the models directory:

```json
{
  "format": 1,
  "pack_version": "2026.11.1",
  "models": [
    {
      "role": "asr",
      "id": "whisper-large-v3",
      "kind": "ct2",
      "precision": "float16",
      "vram_mb": 4600,
      "source": {"repo": "Systran/faster-whisper-large-v3", "revision": "<commit sha>"},
      "path": "whisper-large-v3",
      "files": [{"path": "model.bin", "size": 3087284237, "sha256": "…"}]
    },
    {
      "role": "embedding",
      "id": "mmlw-retrieval-roberta-large",
      "kind": "onnx",
      "precision": "float16",
      "vram_mb": 2110,
      "dim": 1024,
      "source": {"repo": "…", "revision": "<commit sha>"},
      "path": "embedding",
      "files": [{"path": "model.onnx", "size": 0, "sha256": "…"}]
    }
  ]
}
```

- **Roles** (`ModelRole`, `ROLES`):
  - `asr`: large-v3, fp16;
  - `asr_light`: large-v3-turbo. It is used both on the GPU (fp16, ADR-0004) and on the CPU (int8);
  - `embedding`;
  - `reranker`.
- **`vram_mb`** is the measured peak VRAM of the model at the default batch size, used for the pre-check in §5.3. Values measured on the RTX 3060: `asr` large-v3 fp16 batch 2 ~4600 (M0); `embedding` fp16 ~2110 (M2 S8: the worst case, `EMBED_BATCH` 16 texts of 512 tokens, CUDA context included; +1452 MiB with 180-word passages; `tests/gpu/test_onnx_embedder_gpu.py`); `reranker` fp16 ~1200 (M0).
- **`dim`** is the vector dimension; required for `embedding`, optional elsewhere. With `id` and `source.revision` it is what `commit_index` and `check_embedding` compare with the database (`IndexInfo`, §4.4); the chunking parameters come from the app settings (`ChunkingConfig`, §2.2), not the pack, and are stored per recording.

```python
ModelRole = Literal["asr", "asr_light", "embedding", "reranker"]
ROLES: tuple[ModelRole, ...]
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = 1
MAX_MANIFEST_BYTES = 1 << 20

@dataclass(frozen=True)
class ModelFile:
    path: str            # relative to the model directory, "/" separators
    size: int
    sha256: str          # 64 lowercase hex digits

@dataclass(frozen=True)
class ModelEntry:
    role: ModelRole
    id: str
    kind: ModelKind      # Literal["ct2", "onnx"]
    precision: str
    vram_mb: int
    source_repo: str
    source_revision: str
    dim: int | None
    path: Path           # absolute: models_dir / manifest "path"
    files: tuple[ModelFile, ...]

ProblemKind = Literal["manifest_missing", "manifest_invalid", "role_missing",
                      "file_missing", "size_mismatch", "hash_mismatch"]

@dataclass(frozen=True)
class PackProblem:
    kind: ProblemKind
    role: ModelRole | None   # None for the manifest problems
    detail: str              # English, for the log and Diagnostics; file paths relative

@dataclass(frozen=True)
class RegistryReport:
    pack_version: str | None   # None when the manifest is missing or invalid
    full: bool
    cancelled: bool
    problems: tuple[PackProblem, ...]
    @property
    def ok(self) -> bool: ...                     # no problems
    @property
    def manifest_ok(self) -> bool: ...            # no manifest_missing / manifest_invalid
    def usable(self, role: ModelRole) -> bool: ...  # manifest ok and no problem of that role

def parse_manifest(data: bytes, models_dir: Path) -> tuple[str, dict[ModelRole, ModelEntry]]: ...  # PackInvalid

class ModelRegistry:
    def __init__(self, models_dir: Path) -> None: ...
    def check(self, *, full: bool = False, progress: Callable[[float], None] | None = None,
              cancel: threading.Event | None = None) -> RegistryReport: ...
    @property
    def last_report(self) -> RegistryReport | None: ...
    def model(self, role: ModelRole) -> ModelEntry: ...   # PackInvalid / ModelMissing(role=...)
    @property
    def pack_version(self) -> str: ...                    # PackInvalid

def install_pack(zip_path: Path, models_dir: Path, progress: Callable[[float], None],
                 cancel: threading.Event) -> RegistryReport: ...   # [design], M7
```

- **Per-role results** (the user's choice): a broken model makes only its own role unusable. `check` never raises for the pack's content; whether the app can start with a role missing (e.g. indexing without `asr_light`) is decided by `ModeManager` (§5.3, M6).
- **`parse_manifest`** treats the manifest as untrusted input and raises `PackInvalid` (detail in English) when:
  - it is larger than `MAX_MANIFEST_BYTES`, not UTF-8 JSON (too deep nesting included), or not an object;
  - `format` is not exactly the integer `MANIFEST_FORMAT` (`1.0` and `true` rejected; a newer pack needs a newer app); `pack_version` is not a non-empty string;
  - `models` is not a list, or an entry is not an object, has an unknown or repeated `role`, a `kind` other than `ct2`/`onnx`, an empty `id`, `precision`, `source.repo` or `source.revision`, a `vram_mb` or `dim` that is not a positive integer (`bool` rejected), or an `embedding` entry without `dim` (a `null` `dim` counts as absent);
  - a model `path` or a file `path` is not a safe relative path: empty, absolute, a drive or UNC prefix, a `\`, an empty, `.` or `..` part, or a `:` (so it cannot leave the models directory or name an NTFS stream); a part that breaks the Windows name rules of §3.3 (`<>"|?*`, control characters, a reserved device name, a trailing dot or space; the rules are imported from `ard.core.paths`); a lone surrogate; two model paths that are equal or one inside the other, or a model listing a file twice, compared caselessly (the same key as the case collisions of §3.3), so a pack behaves the same on Linux and Windows;
  - `files` is empty, a `size` is not a non-negative integer, or a `sha256` is not 64 lowercase hex digits.

  Unknown keys are ignored. A role absent from `models` is not an error of the manifest; `check` reports it as `role_missing`.
- **`check(full=False)`** runs at every start and is fast: it reads and parses the manifest, then for each file of each model checks that it is a regular file inside the models directory (its real path, so a symlink cannot point outside) and that its size matches. **`check(full=True)`** also computes SHA-256, in 1 MiB blocks; it runs after unpacking and from „Pomoc → Diagnostyka”, off the GUI thread. Problems:
  - a missing manifest (also a missing models directory) gives `manifest_missing`, an unreadable one (also anything but a regular file in its place, so a FIFO cannot block the check) or an invalid one `manifest_invalid` (the `PackInvalid` detail); the report then holds only that one problem and no model is checked;
  - each role of `ROLES` that the manifest lacks gives `role_missing`;
  - per file, the first failing check gives `file_missing` (also: not a regular file, outside the models directory, unreadable, a path the OS rejects), `size_mismatch` or `hash_mismatch`. The containment test compares `normcase`d real paths; a file on another drive counts as outside.
- **`progress`** gets the fraction of bytes checked (by manifest sizes; `1.0` when the pack has no bytes) in `[0, 1]`, non-decreasing, ending with `1.0` when the models were checked to the end; a manifest problem returns without calling `progress`. **`cancel`** is checked before each file and each block: a cancelled check returns at once with `cancelled=True` and the problems found so far, and does **not** replace `last_report`.
- **State:** `check` stores a complete report and the parsed entries as one tuple (one attribute assignment), so `model` called from the GUI thread while a background check runs sees either the old or the new result. Checks are serialized by a lock: a second `check` waits for the running one, and `model` without a report waits for a running check and uses its result instead of starting a quick check that could overwrite a full check's `hash_mismatch`.
- **`model(role)`** runs `check()` (quick) first when there is no `last_report`. A manifest problem raises `PackInvalid` with its detail; a role that is not `usable` raises `ModelMissing(role=role)` with the role's problems as detail; otherwise it returns the entry. **`pack_version`** works the same way and raises `PackInvalid`.
- Nothing here touches the network (offline invariant); files are opened read-only; model files only inside the models directory (the manifest itself is read with the size cap and no containment check).
- **`install_pack`** `[design]` (M7) unpacks into a temporary sibling directory, runs the full check, then swaps the directories (`platform.atomic_replace` on the directory, with the old one removed afterwards). A failed or cancelled install leaves the previous pack intact.
- A pack whose `embedding` model (id, revision, dimension) differs from the database's `meta` is installed, but the app reports that the database needs re-embedding (HLD §6.6, §8; `check_embedding`, §4.4).

### 5.3 `ModeManager` (`mode_manager.py`) `[design]`

The single owner of models and of the worker process (HLD §2.1, §2.2).

**States:**

| State | Models in memory | Meaning |
|---|---|---|
| `IDLE` | none | No usable model pack, or before `start()` |
| `LOADING_RETRIEVAL` | being loaded | At startup or after indexing |
| `RETRIEVAL` | embedding + reranker (GUI process) | Search available (default) |
| `SWITCHING_TO_INGEST` | being released | Retrieval models released, VRAM pre-check |
| `INGESTING` | worker process only | Stage A or B running |
| `SWITCHING_TO_RETRIEVAL` | none | Worker ended, VRAM check before reloading |

**Transitions:**

| From | Event | To |
|---|---|---|
| `IDLE` | `start()` with a valid pack | `LOADING_RETRIEVAL` |
| `LOADING_RETRIEVAL` | models loaded | `RETRIEVAL` |
| `LOADING_RETRIEVAL` | GPU initialization fails | stays, retries on CPU and reports it; on a CPU failure → `IDLE` + error |
| `RETRIEVAL` | `start_ingestion(job)` passes the pre-flight | `SWITCHING_TO_INGEST` |
| `SWITCHING_TO_INGEST` | retrieval models released and the VRAM pre-check passed (or the user chose an option, see below) | `INGESTING` |
| `SWITCHING_TO_INGEST` | `interrupt("now")` or "Cancel" in the VRAM prompt | `LOADING_RETRIEVAL` |
| `INGESTING` | the last stage finished, `interrupt` completed, or a fatal error | `SWITCHING_TO_RETRIEVAL` |
| `SWITCHING_TO_RETRIEVAL` | the worker has exited and VRAM is back to the baseline (or the timeout passed, with a warning) | `LOADING_RETRIEVAL` |

**Interface:**

```python
class ModeManager:
    def __init__(self, registry: ModelRegistry, loader: RetrievalLoader, launcher: WorkerLauncher,
                 device: DeviceReport, clock: Clock = SystemClock()) -> None: ...
    @property
    def state(self) -> Mode: ...
    def add_listener(self, listener: Callable[[ModeEvent], None]) -> None: ...
    def start(self) -> None: ...
    def retrieval_models(self) -> RetrievalModels: ...          # WrongMode outside RETRIEVAL
    def start_ingestion(self, job: IngestJob) -> None: ...      # PreflightFailed with the reasons
    def interrupt(self, how: Literal["now", "after_current"]) -> None: ...
    def answer(self, prompt_id: str, choice: str) -> None: ...  # reply to a PromptRequired event
    def shutdown(self, timeout_s: float = 10.0) -> None: ...    # app close: interrupt("now") + release everything
```

- **Threading:**
  - Public methods are called from one thread (the GUI thread).
  - Loading, releasing and waiting run on a single internal worker thread, so the GUI never blocks. A method called in a state that does not allow it raises `WrongMode`.
  - Events (`StateChanged`, `Progress`, `PromptRequired`, `Error`, plus everything forwarded from the worker's IPC messages, §6.1) are delivered to the listeners **from the internal thread**. The Qt adapter re-emits them as queued signals.
- **Dependency injection** (`RetrievalLoader`, `WorkerLauncher`, `Clock`, and the `GpuProbe` from `device.py` (§5.1)) keeps the state machine testable with `FakeModelLoader` and without a GPU (LLD §10). `WorkerLauncher` creates one `StageRunner` (§6.1) per stage; its `run` blocks the internal thread, and `interrupt` is called from the GUI thread.
- **Pre-flight of `start_ingestion`:** it is refused (`PreflightFailed`) when:
  - the state is not `RETRIEVAL`;
  - the job contains no recording;
  - any selected recording has a `blocking` name issue (§3.3, ADR-0002);
  - the database is not writable.
- **VRAM pre-check (ADR-0004):** after the retrieval models are released and `wait_for_vram` confirms the baseline, `free_vram_mb()` is compared with `vram_mb` of the `asr` model plus a 500 MB margin. If it is lower, a `PromptRequired(kind="low_vram")` is emitted, with these choices:
  - `retry`: check again, e.g. after the user closed other programs;
  - `light_model`: `asr_light` on the GPU;
  - `cpu`: `asr_light` int8 on the CPU;
  - `cancel`: return to search.

  The state stays `SWITCHING_TO_INGEST` until `answer()` is called.
- **GPU failure during a stage (ADR-0004):** the worker reports `GpuFailure` in `StageFinished.error` (§6.1) after its own batch reduction has run out, or when a model cannot be initialized on the GPU (§6.1). The manager emits `PromptRequired(kind="gpu_failure")` with the choices `cpu` (continue the remaining queue on the CPU) and `stop`.
- **Model used per recording:** stage A stores the exact model and device in `recordings.asr_model`, e.g. `large-v3/cuda/float16` or `large-v3-turbo/cpu/int8` (`WhisperEngine.name`, §6.2 "ASR"), so quality differences can be traced and reprocessed later.
- **Interruption:**
  - **`interrupt("now")`:**
    calls `StageRunner.interrupt("now")`, which does the escalation of §6.1 (`cancel`, `terminate()` after 5 s, `kill()` after another 2 s). When `run` returns, the manager moves to `SWITCHING_TO_RETRIEVAL` (HLD §2.2).
  - **`interrupt("after_current")`:**
    - in stage A: calls `StageRunner.interrupt("after_current")`; the worker finishes the current recording and ends the stage; **stage B still runs** for the recordings transcribed in this run, so they become searchable;
    - in stage B: the remaining recordings of stage B are processed.

    In both cases „Przerwij teraz” stays available.
- **VRAM release check between modes:**
  - The baseline `free_vram_mb()` is recorded at startup, before any model is loaded. With no baseline (`None`: CPU mode or no NVML) the release check is skipped.
  - After the retrieval models are released, or after the worker exits, `wait_for_vram(baseline − 200 MB)` must succeed within 5 s. The margin covers the CUDA context that stays in the GUI process after its ONNX sessions are dropped (~130 MB in M0, constant over repeated cycles).
  - When it does not, the transition continues with a warning in the log and the Diagnostics report. This is only possible for the retrieval models: the worker process exit always frees its memory.

### 5.4 Retrieval models (`onnx.py`) `[in progress]`

Implemented (M2 S8): the embedding model (`OnnxEmbedder`), used by stage B and later by search. Still design: the reranker, `RetrievalModels` and `RetrievalLoader` (M3).

```python
MAX_LENGTH = 512                  # model input limit in tokens, special tokens included
QUERY_PREFIX = "zapytanie: "      # mmlw query prefix; passages get none (HLD §7)
EMBED_BATCH = 16                  # default passage batch size on the GPU
EMBED_BATCH_CPU = 1               # on the CPU: ~1 s per passage, and cancel is checked between batches

class Embedder(Protocol):         # OnnxEmbedder, or FakeEmbedder in tests (§10.3)
    name: str                     # entry id, e.g. "mmlw-retrieval-roberta-large"
    dim: int
    device: Literal["cuda", "cpu"]
    batch_size: int               # current size; lowered for good after an out-of-memory
    def count_tokens(self, text: str) -> int: ...       # special tokens included (chunking, §6.3)
    def embed_query(self, text: str) -> np.ndarray: ...  # (dim,) float32, L2-normalized
    def embed_passages(self, texts: Sequence[str], *, batch_size: int | None = None,  # None: current size
                       cancel: CancelFlag | None = None,
                       on_batch_reduced: Callable[[int], None] | None = None) -> np.ndarray: ...
                                                         # (len(texts), dim) float32, L2-normalized
    def close(self) -> None: ...

class OnnxEmbedder:
    def __init__(self, model_dir: Path, *, name: str, dim: int, device: Literal["cuda", "cpu"]) -> None: ...
    @classmethod
    def from_entry(cls, entry: ModelEntry, device: Literal["cuda", "cpu"]) -> OnnxEmbedder: ...
    batch_size: int               # current batch size after any halving

def is_out_of_memory(exc: BaseException) -> bool: ...   # ONNX Runtime CUDA allocation failure
def token_counter(model_dir: Path) -> Callable[[str], int]: ...   # count_tokens without loading the model
```

- **Files:** `model_dir` holds `model.onnx` (fp16, `keep_io_types`: int64 `input_ids` and `attention_mask` in, float32 hidden states out) and `tokenizer.json` (`tokenizers` package, no `transformers`). A missing file is `ModelMissing(detail, role="embedding")`. The same fp16 file runs on the CPU EP (M2 S8, idle dev machine: cosine ≥ 0.99999 to fp32 and about the same speed, ~2.5 passages/s of ~200 tokens for both; a query takes ~50 ms), so the pack has one file per model.
- **Session:** ONNX Runtime with `CUDAExecutionProvider` (`arena_extend_strategy="kSameAsRequested"`, so the arena does not grab spare VRAM) or `CPUExecutionProvider`. When `device="cuda"` and the session does not list the CUDA EP (ORT falls back silently), it is `ModelInitFailed`; any other session or tokenizer error is `ModelInitFailed` too. After loading, one warm-up text is embedded and the output dimension is checked against `dim` (`ModelInitFailed` otherwise).
- **Encoding:** the tokenizer adds the special tokens; there is no truncation: a text over `MAX_LENGTH` tokens is a `ValueError` (chunking never produces one, §6.3). Pooling is the first token (CLS, as the model's pooling config), then L2 normalization (a zero vector stays zero). `embed_query` embeds `QUERY_PREFIX + text`.
- **Batches:** passages are sorted by token count (less padding), embedded in batches of `batch_size` and returned in the input order. The cancel flag is checked before every batch (`IngestCancelled`). On a CUDA out-of-memory error the batch size is halved and the batch retried (ADR-0004, like ASR, §6.2); `on_batch_reduced` is called and the smaller size is kept for later calls. At batch size 1 on the GPU, or any other ONNX Runtime error on the GPU, it is `GpuFailure` (a whole-stage error, §6.4); on the CPU an allocation error is `OutOfMemory` (temporary, not retried: a smaller batch than 1 is not possible) and any other ONNX Runtime error `EmbeddingFailed`, so one recording never blocks the queue (§6.4). `MemoryError` is `OutOfMemory`.
- **`is_out_of_memory`** matches any `Exception` except `MemoryError` (ORT raises its own classes, not `RuntimeError`) whose message contains `"out of memory"`, `"failed to allocate memory"`, `"cudaerrormemoryallocation"`, `"bfcarena"` (case-insensitive).
- Halving starts from the batch size in use (8 → 4 → 2), not from the row count of the failed batch. `self.batch_size` starts at `EMBED_BATCH` on the GPU and `EMBED_BATCH_CPU` on the CPU (a CPU batch of 16 takes 6–18 s depending on the load, over the 5 s stop limit of HLD §2.2; one passage takes ~0.4–1.2 s, and larger CPU batches are hardly faster); it is used when `batch_size` is `None`. An explicit `batch_size` is capped only by a size reached by halving.
- `close()` drops the session; the VRAM check is done by `ModeManager` (§5.3).
- `embed_passages` with `batch_size < 1` is a `ValueError`; after `close()` it (and `embed_query`) raises `RuntimeError`. `count_tokens` does not use the session.
- **Non-finite output** (NaN or Inf, e.g. an fp16 overflow) is `EmbeddingFailed` on either device: one recording fails (§6.4) instead of storing vectors that break KNN silently. In the warm-up it is `ModelInitFailed`.
- **Pad token:** `<pad>` must have id 1, otherwise `ModelInitFailed`: the exported RoBERTa position ids depend on it, and a wrong id would change only padded rows. The batch arrays are built outside the mapped call, so a bug there is not reported as `GpuFailure`.
- **`token_counter`** loads only `tokenizer.json`, with the same settings and pad check as `OnnxEmbedder`, so its counts equal `count_tokens`. A missing file is `ModelMissing` (`role="embedding"`), any other error `ModelInitFailed`. The quality report of the CLI (§6.6) uses it, since that process never loads a model.
- The process that constructs `OnnxEmbedder` on CUDA must call `platform.current().prepare_cuda_libs()` first; the spawned stage B worker does not inherit it from the GUI process (§6.1, M2 S10).
- **Test seam:** `_run(feed)` is one `session.run` on one batch followed by CLS pooling and normalization; `tests/unit/test_onnx_embedder.py` wraps it to inject ONNX Runtime errors. Keep its name and contract.
- `cancel` is any object with `is_set() -> bool` (a private structural protocol in `onnx.py`; `ard.core` cannot import `CancelFlag` from `ard.ingest`, §6.2).

Design (M3):

```python
@dataclass(frozen=True)
class RetrievalModels:
    embedder: Embedder
    reranker: Reranker        # score(query, passages) -> np.ndarray
    device: Literal["cuda", "cpu"]
```

- `Embedder` is used by stage B in the worker and by search in the GUI process, constructed from the same registry entry, so documents and queries go through identical code (HLD §8.2).
- `RetrievalLoader.unload()` drops all session references and calls `gc.collect()`. The VRAM check is done by `ModeManager`.

### 5.5 Qt adapter (`ard.ui.mode_bridge`) `[design]`

- `ModeBridge(QObject)` wraps `ModeManager`. It registers a listener and re-emits each `ModeEvent` as a Qt signal (`stateChanged`, `progress`, `promptRequired`, `error`, …) with `Qt.QueuedConnection` semantics, so slots always run in the GUI thread.
- Widgets never call `ModeManager` directly; they go through the bridge.
- The mapping of states to enabled and disabled widgets lives in a plain class (`ui/state_map.py`), unit-tested without Qt (LLD §10).

## 6. Ingestion (`ard.ingest`) `[in progress]`

Implemented: the source folder scan (`scan.py`, §6.2 "Scan", M2 S4) and audio extraction, whole or in parts (`audio.py`, §6.2 "Audio", M2 S5, S8a). ASR (`asr.py`, M2 S6) is implemented and checked with the real model on a synthetic lecture. Chunking (`chunking.py`, §6.3, M2 S7) is implemented. The stages A and B (`pipeline.py`, §6.5) and their messages (`messages.py`, §6.1) are implemented (M2 S9). The worker process and its supervisor (`worker.py`, `supervisor.py`, §6.1) are implemented (M2 S10). The job builder, the quality report and the commands (`job.py`, `quality.py`, `ard.cli`, §6.6) are implemented (M2 S11). Missing: glossary.

### 6.1 Worker process and IPC (`worker.py`, `supervisor.py`, `messages.py`) `[implemented]`

- `ard.ingest.worker` is the code inside the spawned process, `ard.ingest.supervisor` the parent's side: it starts the process, receives its messages, interrupts it and restarts it after a crash. `ModeManager` (§5.3) and the CLI both use `StageRunner`.
- The job is a picklable frozen dataclass; the worker never receives a `ModelRegistry` (it holds a lock and does not pickle), only `models_dir`, and builds what it needs itself. `IngestJob` is in `ard.ingest.pipeline`:

```python
@dataclass(frozen=True)
class IngestJob:
    db_path: Path
    root: Path
    models_dir: Path
    device: Device                       # §2.2
    recording_ids: tuple[int, ...]       # in processing order
    fingerprints: tuple[str, ...]        # per recording, as seen by the scan; passed to every stage write (§4.4)
    asr: AsrConfig
    chunking: ChunkingConfig
    app_version: str                     # stored per recording (ADR-0025)
    require_gpu: bool = False            # GpuFailure instead of the CPU (ADR-0035)

# ard.ingest.worker
@dataclass(frozen=True)
class WorkerEvents:
    cancel: multiprocessing.synchronize.Event
    stop_after_current: multiprocessing.synchronize.Event

EXIT_CRASHED = 1      # an unexpected exception (§9.4)
EXIT_ORPHANED = 3     # the parent process is gone

@dataclass(frozen=True)
class EmbeddingSetup:
    embedder: Embedder
    index: IndexInfo
    stem: Callable[[str], str]

class ModelLoader:                       # picklable; tests pass their own with fake models
    def transcription(self, job: IngestJob) -> AsrEngine: ...
    def embedding(self, job: IngestJob) -> EmbeddingSetup: ...

def enter(entry: WorkerEntry, stage: Stage, events: WorkerEvents, jobs: Connection, messages: Connection,
          loader: ModelLoader) -> None: ...              # the process target: receives the job, calls entry
def run_stage(stage: Stage, job: IngestJob, events: WorkerEvents, messages: Connection,
              loader: ModelLoader) -> None: ...

# ard.ingest.supervisor
CANCEL_TIMEOUT_S = 5.0
TERMINATE_TIMEOUT_S = 2.0
MAX_CRASHED_IN_ROW = 3
WorkerEntry = Callable[[Stage, IngestJob, WorkerEvents, Connection, ModelLoader], None]

class StageRunner:                       # one run of one stage
    def __init__(self, stage: Stage, job: IngestJob, *, on_message: Emit,
                 loader: ModelLoader | None = None, entry: WorkerEntry = run_stage,
                 cancel_timeout_s: float = CANCEL_TIMEOUT_S,
                 terminate_timeout_s: float = TERMINATE_TIMEOUT_S) -> None: ...
    def run(self) -> StageFinished: ...  # blocks until the process has exited
    def interrupt(self, how: Literal["now", "after_current"]) -> None: ...   # any thread, or a signal handler
```

- `WorkerEvents` are created fresh by `StageRunner` for every worker (from the spawn context) and never reused or touched by the parent after `terminate()`/`kill()` (a killed process may die holding the event's internal lock). The worker only polls them with `is_set()`, never `wait()`. The runner sets each one once, in a background thread: a worker that died by itself inside `is_set()` holds the event's lock forever.
- Stages A (ASR) and B (embedding) are separate processes, started one after another (HLD §2.1).
- **Channel:** a one-way `Pipe` of the spawn context, not a `Queue`: the parent closes its copy of the sending end after the start, so a process killed in the middle of a message gives `EOFError` or `OSError`; `Queue.get` would block forever. Sending is synchronous and serialized by a lock, so no message is lost at exit.
- Messages: picklable frozen dataclasses in `ard.ingest.messages`; the stages (§6.5) produce all of them (union `StageMessage`) except `Log`, which comes from the worker's logging and is written to the parent's log, not passed to `on_message`:

| Type | Fields |
|---|---|
| `StageStarted` | `stage` (`Stage`: `"transcription"` or `"embedding"`), `total_recordings` (the ones this stage will process) |
| `RecordingStarted` | `recording_id`, `rel_path`, `duration_s: float \| None` (header length in stage A, `None` when unknown or when the file could not be opened; stored length in stage B) |
| `Progress` | `recording_id`, `fraction` (0..1, not decreasing); the receiver computes the time left |
| `RecordingDone` | `recording_id`, `status` (`"transcribed"` or `"done"`) |
| `RecordingFailed` | `recording_id`, `rel_path`, `stage`, `error` (an `ArdError`: code and params for the Polish message; R7a, ADR-0027), `stored` (`True`: the recording now has the status `error`; `False`: it keeps its status, ADR-0033) |
| `Log` | `level: int`, `logger`, `message` (with the traceback, if any) |
| `BatchReduced` | `recording_id`, `old_batch_size`, `new_batch_size` |
| `StageFinished` | `stage`, `outcome` (`"completed"`, `"stopped"` after the current recording, `"cancelled"`, `"failed"`), `done: tuple[int, ...]`, `failed: tuple[RecordingFailed, ...]` (for the list at the end), `error: ArdError \| None` (only with `"failed"`; a `GpuFailure` here lets the manager offer the CPU, §5.3) |

- **The job** is sent through a second one-way pipe by a background thread after the start, not as a process argument: `Process.start()` writes the arguments while the child reads them, so with a large job (64 KB on Linux, about 4 KB on Windows) a child that dies or stalls while starting would block the parent beyond the reach of any time limit.
- **`enter` and `run_stage`**, in order:
  1. ignores `SIGINT` (Ctrl+C in a terminal reaches both processes; the parent decides; until this point the process is protected by `children_without_ctrl_c`, §3.4, used around its start) and sets `HF_HUB_OFFLINE=1`;
  2. starts a daemon thread that waits for the parent's sentinel and calls `os._exit(EXIT_ORPHANED)` when the parent is gone (the GUI crashed or was killed and released the lock, §4.2), then receives the job, redirects `stderr` and forwards logging (§9.3). The thread works also during a long native call, and an open transaction is simply discarded, so an orphaned worker never writes alongside a new instance. A message that cannot be sent because the parent is gone ends the process the same way;
  3. opens the database, loads the models with `loader` and runs the stage (§6.5) with a `send` to the channel as `emit`; the embedder and the database are closed at the end. `cancel` is checked before and after the loading;
  4. an `ArdError` before the stage begins (missing model, unusable database; a missing database file is `NotAnArdDatabase`, and no new one is created) is sent as `StageStarted(stage, 0)` and `StageFinished("failed")`, a cancellation there as `"cancelled"`; exit code 0;
  5. any other exception is logged at `CRITICAL` with its traceback; exit code `EXIT_CRASHED`. The channel is closed in every case before the process exits, which starts the time limit for the exit in the parent.
- **`ModelLoader`:** `detect_device(job.device)` (it also loads the CUDA libraries of this process, §3.4; a fallback to the CPU is logged as a warning, or is a `GpuFailure` with `job.require_gpu`, ADR-0035), then the model of the registry (§5.2): the role from `asr_role(device, model)`: on the GPU that of `job.asr.model` (`asr` or `asr_light`) in `float16`, on the CPU always `asr_light` in `int8` (ADR-0004); the embedding model with `OnnxEmbedder.from_entry`, its `IndexInfo` from the manifest, and `index_text` with a `Lemmatizer` as `stem`. `ModelInitFailed` on the GPU becomes `GpuFailure`, so the caller can offer the CPU (§5.3).
- **`StageRunner.run`** delivers exactly one `StageStarted` first and one `StageFinished` last, whatever happens to the processes. After a restart `RecordingStarted` may come again for the same recording.
- **Interruption** (HLD §2.2): `interrupt("now")` makes the runner set `cancel`; when the process has not exited after `cancel_timeout_s`, `terminate()`, and after another `terminate_timeout_s`, `kill()`. The same limits apply to a process that does not exit after its `StageFinished` or after closing the channel. A process that does not end within 5 s after `kill()` (stuck in a driver) is abandoned. Without a `StageFinished` from the worker the runner reports `"cancelled"` with the recordings finished so far (one committed just before a `kill()` may be missing there; the database is right). `interrupt` only records the request (no lock), and the events are set by the thread in `run`. `interrupt("after_current")` sets `stop_after_current`. An exception from `on_message`, of any class, kills the process and propagates.
- **Crash of the process** (it exits without `StageFinished` and without being interrupted; §9.4):
  - before this process sent its `StageStarted` (it could not start, or died while loading the models; also after a restart): no recording is at fault, so the stage ends as `"failed"` with `WorkerCrashed` (`exit_code`; `None` when the process could not be started), without a retry; as `"stopped"` when a stop was requested (Ctrl+C can end a process that does not ignore it yet);
  - later: the recording it was working on is the first one of the job still waiting for this stage in the database and not reported as failed (a native crash can happen before `RecordingStarted`). A recording that was started and whose end is already stored is reported now (`RecordingDone`, or `RecordingFailed` from the stored reason with `errors.from_code`), and the crash is not counted against the next one. The process is started again with the recordings still waiting;
  - the second crash on the same recording ends it as `RecordingFailed`: `WorkerCrashed`, stored as `error`; or `OutOfMemory`, not stored (ADR-0033), when the process was killed by `SIGKILL` that the runner did not send (on Linux: normally the system out of memory; on Windows such a kill cannot be told from a crash). The stage goes on with the others. A recording reset meanwhile is reported with `InvalidTransition`, not stored. When the database cannot be used after a crash, the stage ends as `"failed"` with that `ArdError`, or with `WorkerCrashed` for any other error;
  - `MAX_CRASHED_IN_ROW` recordings failed like this without a finished one between them end the stage as `"failed"` with `WorkerCrashed`: the fault is probably not in the recordings, so they are put back with `reset_failed` (ADR-0033) and have `stored=False` in `StageFinished.failed`;
  - a requested stop after the current recording is honoured when that recording failed or turned out to be finished (`"stopped"`).
- **CUDA out-of-memory in the worker (ADR-0004):** the current part of the recording (the whole recording when it fits the memory, §6.2) is retried with half the batch size, down to 1 (the smaller size stays for its following parts), with a `BatchReduced` message each time. Any other CUDA error, or an out-of-memory error at batch size 1, ends the stage with `GpuFailure` in `StageFinished.error`; the recording returns to its previous status.

### 6.2 Scan, audio, ASR, chunking, glossary

- `scan.py`: see **Scan** below (implemented, M2 S4).
- **Audio** (`audio.py`, implemented, M2 S5 and S8a; HLD §6.7, ADR-0030, ADR-0032):

```python
SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 4            # float32 mono: ~230 MB per hour
MEMORY_RESERVE = 768 * 1024 * 1024            # kept free for the rest of the process
ASR_WORK_PER_SECOND = 160_000                 # faster-whisper's extra RAM, bytes per second of audio (~550 MiB per hour)
DRIFT_TOLERANCE_S = 1.0                       # audio vs video duration (HLD §6.7)
MAX_FIRST_ALLOCATION_S = 3 * 3600             # first buffer cap: a damaged header must not reject a recording

@dataclass(frozen=True)
class Audio:
    samples: npt.NDArray[np.float32]          # 1-D, 16 kHz mono, in [-1, 1]
    media: MediaInfo                          # §4.4: duration from samples, container, codecs, seek_warning

@dataclass(frozen=True)
class AudioPart:
    samples: npt.NDArray[np.float32]          # a view, valid only until the next part is requested
    start_s: float                            # position in the recording
    last: bool

@dataclass(frozen=True)
class PartLimits:
    max_part_s: float = 7200.0                # longest part of a split recording (ADR-0032)
    min_part_s: float = 600.0                 # less memory than this needs: InsufficientMemory
    window_s: float = 60.0                    # the cut is searched this far before and after its target

class CancelFlag(Protocol):                   # threading.Event or multiprocessing.Event
    def is_set(self) -> bool: ...

class AudioReader:                            # context manager; decodes the file once, part by part
    def __init__(self, path: Path, *, cancel: CancelFlag | None = None,
                 available_memory: Callable[[], int | None] | None = None,
                 limits: PartLimits | None = None) -> None: ...   # None: PartLimits()
    def parts(self) -> Iterator[AudioPart]: ...   # once (then RuntimeError); one part when it fits
    @property
    def header_s(self) -> float | None: ...   # from the header, else estimated from the bit rate; None when unknown
    @property
    def media(self) -> MediaInfo: ...         # RuntimeError before the last part was produced
    def close(self) -> None: ...              # closes the file and releases the buffer

def load_audio(path: Path, *, cancel: CancelFlag | None = None,
               available_memory: Callable[[], int | None] | None = None) -> Audio: ...
def avi_has_index(path: Path) -> bool: ...    # top-level RIFF scan for idx1 / OpenDML indx
```

  - **Memory needed (ADR-0030, ADR-0032)** for `t` seconds: `t × (BYTES_PER_SECOND + ASR_WORK_PER_SECOND) + MEMORY_RESERVE`. The ASR share was measured in M2 S8a (large-v3 on CUDA, peak RSS over the audio itself): +568 MiB for 1 h, +1036 MiB for 2 h, +1599 MiB for 3 h, so a fixed reserve is wrong for long audio. A part of 1 h needs ~1.5 GiB of available RAM, of 2 h ~2.2 GiB, the shortest (10 min) ~0.9 GiB; a whole recording is checked with a 5 % margin on its length. `available_memory` defaults to `platform.current().available_memory()` (§3.4); `None` means unknown and everything fits. Stage A gets a loaded ASR engine before it reads any audio (§6.5), so the model's memory is already counted.
  - **Whole or in parts (ADR-0032):** decided when `parts()` starts, before decoding and before the first `cancel` check. `H` = the header duration (the container duration; else the audio stream duration; else the file size × 8 / bit rate; else 600 s). If the memory for `1.05 × H` is available, the recording is one part: the first buffer is `min(1.05 × H, MAX_FIRST_ALLOCATION_S)` and grows as below. Otherwise the longest part `L` = `min(longest t that fits, max_part_s)`; `L < min_part_s` raises `InsufficientMemory(needed_mb, available_mb)` for `min(1.05 × H, min_part_s)` (MiB as ints, needed rounded up, available down; `ingest.insufficient_memory`, one recording fails, §6.4). The recording is planned as `n = ceil(H / (L − 2 × window_s))` equal parts with cut targets at `k × H / n` (equal parts avoid a tiny last one), and one fixed buffer of `H / n + 2 × window_s` is reused for all of them. A header that overstates the length therefore never rejects a recording: the file just ends in an earlier part.
  - **Cut:** when the buffer is filled to `window_s` after the target, the cut is the middle of the quietest 0.5 s (lowest energy, 20 ms steps; the nearest to the target on a tie) within `window_s` on both sides of the target. There is always a quietest place, so no fallback is needed for a recording without silence. (A range shorter than 0.5 s, possible only with tiny custom limits, is cut at the target.) The samples after the cut move to the front of the buffer in blocks, without a second copy. The parts joined together are exactly the samples of the whole recording, and `start_s` is the cut's sample position / `SAMPLE_RATE`. `PartLimits` rejects (`ValueError`) anything but `0 < 4 × window_s ≤ min_part_s ≤ max_part_s`, so the next target always lies after the previous cut.
  - **Growth** (one-part mode, a header that understates the length): the buffer grows by the larger of 25 % and 1 s after a new memory check (the buffer being replaced counts as available); when that does not fit, exactly `1.05 × H` is tried if it lies in between (a recording over the 3 h first buffer that the plan accepted whole). When it cannot grow, the recording continues in parts: with at least `min_part_s` decoded, the buffer keeps its size and the decoded audio is cut into parts of at most `P = min(decoded length, max_part_s)`: the first target is `P − window_s`, the next ones follow every `P − 2 × window_s`; with less, it is `InsufficientMemory`. A `MemoryError` while growing is handled like a failed check; on the first buffer it is `InsufficientMemory`. When the file holds more audio than the header claims while already in parts, further cuts follow at the same distance.
  - **`load_audio`** is for callers that need the whole recording at once (tests, tools): `AudioReader` with its own copy-free buffer handed over; it checks the memory for `min(1.05 × H, MAX_FIRST_ALLOCATION_S)` (so a header claiming too much does not reject a short file) and raises `InsufficientMemory` when that does not fit or when the buffer cannot grow.
  - **Decoding:** the first audio stream is decoded packet by packet and resampled with `av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)` (flushed at the end) into the buffer. For `load_audio` the buffer is shrunk in place at the end (`ndarray.resize`, no second copy). On any exception the buffer is released before propagating, so a kept traceback holds no audio. `container.demux()` reads all streams and `cancel` is checked before every packet read (audio or not) and raises `IngestCancelled` (`ingest.cancelled`); nothing is kept. **Continuous timeline:** an audio stream that starts after the container (`stream.start_time` − `container.start_time`, 0–60 s, e.g. an AVI audio delay) is preceded by that much silence; a packet that fails to decode (`av.error.InvalidDataError`) is replaced by silence of its duration and counted; a mid-stream change of the decoded format, layout or rate (PyAV raises `ValueError` from the resampler) flushes the resampler and starts a new one; more than 1 % of the packets (and at least 50) failing raises `AudioDecodeFailed`. No audio stream, nothing decoded, or an open error (`av.error.FFmpegError`), raises `AudioDecodeFailed`; a demux error after some audio was decoded keeps what was decoded (a truncated recording, logged). A `MemoryError` (also PyAV's `av.error.MemoryError`, which is an `FFmpegError`) always propagates, so a lack of memory never looks like the end of a recording. `OSError`, including PyAV's `FileNotFoundError`, propagates (§6.4).
  - **Timing:** `duration_s = decoded samples / SAMPLE_RATE` (never the header, HLD §6.7).
  - **`MediaInfo`:** `container` = `container.format.name` (e.g. `avi`, `mov,mp4,m4a,3gp,3g2,mj2`), `video_codec`/`audio_codec` = `codec_context.name` of the first streams (the decoder name, e.g. `mp3float`, `ac3`) (`None` without video), `seek_warning` = an AVI (`format.name == "avi"`) without an index (`avi_has_index` false) **or** a video stream whose duration (frames / average rate, else the stream duration) differs from `duration_s` by more than `DRIFT_TOLERANCE_S`.
  - **`avi_has_index`** reads only the top-level RIFF chunk headers (no decoding, M0 S3): `idx1` in the first RIFF, an OpenDML `indx` in the `hdrl` list (first 4 MiB; a corrupt size never reads more) or a following `RIFF AVIX`; a non-RIFF or unreadable file gives `True` (no warning without evidence). The source file is opened read-only and never modified (HLD §6.7).
  - Stage A closes the `AudioReader` (which releases its buffer) before it opens the next recording, so one recording's audio is in memory at a time (ADR-0034). The call order in stage A and the reserve are confirmed by the peak-memory measurement of the M2 end-to-end test (S13).
  - Samples are clipped to [-1, 1] in place and NaN (possible in float PCM) becomes silence. A set `seek_warning` is logged as a warning with its reason (missing index or drift).
- **ASR** (`asr.py`, implemented except the real-model check, M2 S6; HLD §6.3, ADR-0004, ADR-0013):

```python
LANGUAGE = "pl"
BEAM_SIZE = 5
VAD_PARAMETERS = {"min_silence_duration_ms": 500}
NO_SPEECH_PROB = 0.6                    # rule 2, with LOW_LOGPROB
LOW_LOGPROB = -1.0
SILENCE_PHRASE_NO_SPEECH = 0.3          # rule 4
LOOP_MIN_REPEATS = 4                    # rule 5: an n-gram repeated this many times in a row
LOOP_MAX_NGRAM = 6
SEGMENT_REPEAT_LIMIT = 2                # rule 6: the third identical consecutive segment is dropped
CREDIT_TAIL_WORDS = 6                   # rule 3: words allowed after a credit phrase or label
ALWAYS_DROP: tuple[str, ...]            # folded phrases, rule 3
SILENCE_ONLY: tuple[str, ...]           # folded phrases, rule 4
CREDIT_LABELS: tuple[str, ...]          # rule 3, only before a colon

class CancelFlag(Protocol):             # same protocol as in scan.py and audio.py
    def is_set(self) -> bool: ...

@dataclass(frozen=True)
class RawSegment:                       # one segment as the engine yields it, before filtering
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...]             # §4.4 Word: text (with its leading space), start_s, end_s, prob
    avg_logprob: float
    no_speech_prob: float

class AsrEngine(Protocol):              # WhisperEngine, FakeASR (§10.3)
    name: str                           # stored as recordings.asr_model, e.g. "large-v3/cuda/float16"
    device: Literal["cuda", "cpu"]      # chooses GpuFailure or AsrFailed
    def segments(self, samples: npt.NDArray[np.float32], *, batch_size: int,
                 hotwords: str | None, initial_prompt: str | None) -> Iterator[RawSegment]: ...

class WhisperEngine:                    # faster-whisper BatchedInferencePipeline; HLD §6.3 parameters
    def __init__(self, model_dir: Path, *, device: Literal["cuda", "cpu"],
                 compute_type: str, label: str,
                 beam_size: int = BEAM_SIZE) -> None: ...      # label: "large-v3" or "large-v3-turbo"; beam_size from AsrConfig

@dataclass(frozen=True)
class FilterReport:
    dropped: dict[str, int]             # reason -> segments dropped (reasons with drops only)
    collapsed: int                      # segments whose repetition loop was shortened
    dropped_segments: tuple[RawSegment, ...]   # kept in memory for evaluation (S12/S13, M3), never stored
    collapsed_segments: tuple[RawSegment, ...] # originals of shortened segments, likewise (measurable)

@dataclass(frozen=True)
class Transcript:
    segments: tuple[SegmentIn, ...]     # ready for commit_transcription (§4.4)
    report: FilterReport
    batch_size: int                     # the batch size that succeeded
    asr_model: str                      # engine.name

def transcribe(engine: AsrEngine, samples: npt.NDArray[np.float32], *, batch_size: int,
               hotwords: str | None = None, initial_prompt: str | None = None,
               cancel: CancelFlag | None = None,
               on_batch_reduced: Callable[[int], None] | None = None) -> Transcript: ...
def transcribe_parts(engine: AsrEngine, parts: Iterable[AudioPart], *, batch_size: int, …) -> Transcript: ...
                                        # the same keyword arguments as transcribe, and
                                        # on_progress: Callable[[float], None] | None = None
def filter_segments(raw: Sequence[RawSegment]) -> tuple[list[SegmentIn], FilterReport]: ...
def is_out_of_memory(exc: BaseException) -> bool: ...
```

  - **`transcribe`** iterates `engine.segments(...)` and checks `cancel` before every segment (`IngestCancelled`, nothing kept). A CUDA out-of-memory error (`is_out_of_memory`: a `RuntimeError` whose message contains, case-insensitive, `out of memory`, `ALLOC_FAILED` (cuBLAS/cuDNN) or `cudaErrorMemoryAllocation`) restarts the current part from its start with `batch_size // 2` (each step reported through `on_batch_reduced`), down to 1; out-of-memory at 1 or any other `RuntimeError` from the engine raises `GpuFailure` when `engine.device` is `cuda`; on the `cpu` out-of-memory at 1 raises `OutOfMemory` and any other `RuntimeError` `AsrFailed`. An allocation error of host RAM on either device (message with `failed to allocate memory`, `bad allocation` or `bad_alloc`: MKL in CTranslate2, the C++ runtimes, ONNX Runtime in the VAD) raises `OutOfMemory` at once. A host `MemoryError` raises `OutOfMemory` at once (a smaller batch does not help: the features of the whole part are computed anyway). Any other exception from the engine (`ValueError`, `IndexError`, an ONNX Runtime error from the VAD, a library bug) raises `AsrFailed`, so one bad recording never stops the stage. `IngestCancelled` passes through. The errors are raised outside the `except` blocks and without the part in any frame, so a kept exception holds no audio or features. A batch size below 1 is a `ValueError`. The worker remembers the old size for `BatchReduced` (§6.1); `on_batch_reduced` gets the new one. The engine's generator is closed when `transcribe` stops early. The segments go through `filter_segments`; zero kept segments is a valid (silent) recording.
  - **`transcribe_parts`** (ADR-0032) is what stage A calls: it takes the parts of an `AudioReader`, transcribes them in order, adds `part.start_s` to the segment and word times, and runs `filter_segments` once over the segments of all parts, so the filter's rules on repeated segments work across a cut and the result is one transcript, which stage A writes with a single `commit_transcription` after the last part (S9). An out-of-memory error restarts only the current part; the smaller batch size stays for the following parts and is the one returned. The engine is called with the same `hotwords` and `initial_prompt` for every part. `on_progress` gets the end of every engine segment in the recording's time, in seconds (after an out-of-memory restart the values start again from the part's beginning; non-finite ends are skipped). Exceptions of the callbacks pass through unchanged. Errors raised while getting the next part (`IngestCancelled`, `InsufficientMemory`, `AudioDecodeFailed`, `OSError`) pass through unchanged. It keeps no reference to a part's samples after that part. A segment with an invalid time (non-finite or negative) stays invalid after the shift, so the filter still drops it. `transcribe` is `transcribe_parts` with one part starting at 0.
  - **Sanitizing** (so `commit_transcription`'s checks never reject ASR output, §6.4): text is NFC-normalized and stripped; non-finite or negative segment times drop the segment (reason `invalid`); a segment starting before the previous **kept** one is clamped to that start, and `end_s < start_s` to `start_s`; a word with a non-finite time is dropped, other word times are clamped into the segment (and `end ≥ start`), word probabilities clamped to [0, 1] (NaN → 0); a segment without words gets `words=None`. Non-finite `no_speech_prob`/`avg_logprob` count as 0.
  - **Hallucination filter** (HLD §6.3; dropped automatically, user decision 2026-12-09, with every drop counted by reason so the rate and the false drops can be measured):
    1. `invalid`: see Sanitizing.
    2. `no_speech`: `no_speech_prob > 0.6` and `avg_logprob < -1.0` (Whisper's own silence rule).
    3. `phrase`: the folded text (casefold, `ł` → `l`, diacritics removed, every non-word character a space, spaces collapsed) equals or starts, at a word boundary, with a phrase, and at most `CREDIT_TAIL_WORDS` words follow it (a long segment that opens with such words is real speech) never said in a lecture: subtitle and video credits (`napisy wykonane przez`, `napisy stworzone przez spolecznosc amara org`, `subskrybuj`, `zostaw lapke`, …; the list is the constant `ALWAYS_DROP`), or the text before a colon folds to a credit label (`CREDIT_LABELS`: `tlumaczenie`, `napisy`; "Tłumaczenie: …") and at most `CREDIT_TAIL_WORDS` words follow the colon, so a sentence that merely starts with such a word is kept.
    4. `phrase_in_silence`: the folded text equals a phrase that can be said for real (`dziekuje za uwage`, `dziekuje`, `do zobaczenia`, `dzien dobry`, `tlumaczenie` as a whole segment (a sentence may start with it), …; `SILENCE_ONLY`) and `no_speech_prob > 0.3`.
    5. **Repetition loops** are shortened, not dropped: a run of the same 1–6-word n-gram (compared folded) repeated 4 or more times in a row keeps its first occurrence (counted in `collapsed`, the original kept in `collapsed_segments` so S13/M3 can check it against the reference; the longest run wins); with words, the kept words rebuild the text, so the text and the word list stay aligned; without words, whitespace tokens are used.
    6. `repeated_segment`: the third and later consecutive segments with the same folded text (after collapsing). Only segments that reach this step count: segments dropped by rules 1–4 or as `empty` do not break a run.
    7. `empty`: nothing left after the steps above.

    A segment is counted under the first rule that drops it; in the code steps 5–7 run as collapse, `empty`, then `repeated_segment`.
  - **Cancellation latency:** the first checkpoint comes only after faster-whisper's eager work (Silero VAD over the whole part, the features of every chunk, the first batch); every later one after a batch. For a recording in parts this repeats at the start of every part. On the CPU path this can exceed the 5 s grace, and the GUI then kills the worker, which is safe (nothing written). S13 measures this latency on the CPU path; a smaller CPU batch size is the remedy if needed.
  - **Prompt budget:** faster-whisper caps hotwords and the initial prompt at 223 tokens each, which together can exceed the 448-token decoder; the glossary builder (M4, HLD §11) keeps the two within one budget of about 200 tokens.
  - **Measurement** of the filter (the user's condition): the end-to-end test (S13) and the evaluation (M3) count the drops per reason and check every dropped segment against the reference transcript of the synthetic set (a drop overlapping reference speech is a false drop); `tools/media_check.py` (S14) reports the counts per reason on a client sample, without text. The thresholds above are the starting point and change only after such a measurement.
  - **`WhisperEngine`** first checks that `model_dir` holds `model.bin`, `config.json`, `tokenizer.json` and `preprocessor_config.json` (`ModelMissing(role)` otherwise: faster-whisper would otherwise treat a missing directory as a model name to download, fetch a default tokenizer, or fall back to 80 mel bins), then loads the Silero VAD model (faster-whisper would load it only with the first recording, and a missing file would then fail every recording), then builds `WhisperModel(str(model_dir), device=…, compute_type=…, local_files_only=True)` and `BatchedInferencePipeline`; a load error of either model is `ModelInitFailed`. `close()` unloads the model. Before each `segments()` call it resets `last_speech_timestamp` (stale after an interrupted attempt), and it passes `without_timestamps=False` so segments are sentence-level instead of whole 30 s VAD chunks (`no_speech_prob` and `avg_logprob` stay per 30 s window), and a copy of `VAD_PARAMETERS`. It calls `transcribe` with the HLD §6.3 parameters (`language`, `task="transcribe"`, `vad_filter=True`, `VAD_PARAMETERS`, `word_timestamps=True`, `beam_size`, `condition_on_previous_text=False`, `hotwords`, `initial_prompt`) on the in-memory samples. Model directories come from the registry (`asr` → `large-v3` fp16 on CUDA, `asr_light` → `large-v3-turbo`, int8 on CPU, §5.2). It is a thin wrapper, covered by one `gpu`/`models` test on generated speech, not by fast tests.
- `chunking.py`: `make_chunks(segments, params, *, count_tokens, stem, context) -> list[ChunkIn]` and `chunk_report` (§6.3, HLD §6.4).
- `glossary.py`: `build_glossary(session_dir) -> Glossary`: the session script (the first PDF/DOCX/TXT with `skrypt` in its name, by relative path) plus `glossary.txt` at the top of the session folder (HLD §11, ADR-0022).
  - PDF text via `pypdfium2` (ADR-0006); DOCX library chosen in M4; TXT read as UTF-8.
  - `Glossary` holds `terms: list[Term]` ordered by priority. Each `Term` has:
    - `display: str`, the form used in prompts;
    - `stem_key: str`;
    - `forms: frozenset[str]`, the surface forms (ADR-0007);
    - `score: float`;
    - `source: Literal["glossary", "pdf"]`.
  - `glossary.txt` format (user-facing guide: `docs/GLOSSARY.md`):
    - UTF-8, with or without a BOM (Windows Notepad);
    - one entry per line; a `#` starts a comment; empty lines are ignored;
    - an entry is a term of one or more words, written exactly as it should appear in the transcript;
    - the first form on a line is the display form; further forms of the same term may follow after ` | ` (e.g. `administrator danych | administratora danych | administratorem danych`).
  - Priority:
    - all `glossary.txt` entries come first, in file order;
    - then the PDF terms by score;
    - prompts take terms in this order until the token budget is used.
  - Invalid lines (longer than 100 characters, or containing a control character) are skipped with an `info` issue shown in the glossary preview.
- **Script guidance** (`script.py`, `[in progress]`: passages and alignment are implemented (S16); the second pass (S17) and the measured thresholds (S18) are still to come; HLD §11, ADR-0038): a second ASR pass guided by the part of the session script that the lecturer is talking about.

```python
PASSAGE_WORDS = 150                # target length of a passage
MAX_BYTES = 200_000_000            # untrusted script (R16): a larger file is not read
MAX_PAGES = 500                    # untrusted PDF (R16): pages read at most
MAX_CHARS = 2_000_000              # untrusted script: characters kept at most
MAX_TERMS = 30                     # terms kept per passage
SHORT_LINE_WORDS = 5               # a line this short without a sentence end: digits ignored
RARE_ZIPF = 3.5                    # wordfreq zipf_frequency("pl") below this: a rare word
WINDOW_S = 30.0                    # pass-1 transcript compared in windows of about this length
OCR_WEIGHT = 2.0                   # slide text weighs this much more than speech (ADR-0039)
MIN_MATCH = 0.1                    # the score of a window in a no-passage state; tuned in S18
STEP_COST = 0.02                   # moving one or two passages forward
JUMP_COST = 0.15                   # moving further forward
BACK_COST = 0.3                    # moving back
NONE_COST = 0.05                   # entering or leaving "no passage"

@dataclass(frozen=True)
class Passage:
    index: int                     # order in the script, from 0
    page: int                      # page of its first sentence, from 1 (TXT: 1)
    text: str                      # as in the script, whitespace collapsed to single spaces
    terms: tuple[str, ...]         # rare words, names and acronyms of the passage, rarest first

@dataclass(frozen=True)
class SessionScript:
    rel_path: RelPath
    sha256: str                    # of the file bytes
    passages: tuple[Passage, ...]
    warnings: tuple[str, ...]      # English log lines: no text (a scan), pages or text capped

def clean_pages(pages: Sequence[str]) -> list[str]: ...
def split_passages(pages: Sequence[str]) -> list[tuple[int, str]]: ...
def passage_terms(text: str) -> tuple[str, ...]: ...
def read_script(path: Path, rel_path: RelPath) -> SessionScript: ...
def align(windows: Sequence[str], script: SessionScript, lemmatizer: Lemmatizer,
          *, ocr: Sequence[str] | None = None, after: int | None = None,
          cancel: CancelFlag | None = None) -> list[int | None]: ...
```

  - **`clean_pages`** first drops control characters from every line; a line ending in a PDF soft hyphen (`\x02`, which pdfium reports for a hyphen at a line break, or U+00AD) ends in `-` instead. It then removes the lines that repeat on at least half of the pages of a document with three or more pages (running headers and footers); lines are compared with whitespace collapsed; in a line of at most `SHORT_LINE_WORDS` words that does not end a sentence every digit run is also replaced, so "Strona 2 z 3" and "Strona 3 z 3" are one line, while a body sentence that differs only in a number is not. It then joins a line ending in a letter and a hyphen to the next line without a space: the hyphen is dropped when the next line starts with a lower-case letter ("prze-\nsyłanie" → "przesyłanie") and kept otherwise ("Doliwo-\nDobrowolski" → "Doliwo-Dobrowolski"). Other line breaks inside a paragraph become spaces; an empty line stays a paragraph break. It returns one text per input page; paragraphs are separated by an empty line.
  - **`split_passages`** takes cleaned pages and returns `(page, text)` per passage, in order. Text is cut only at sentence ends: `.`, `?`, `!` or `…` followed by white space and a word whose first character after any opening quote or bracket is an upper-case letter or a digit; the end of a paragraph also ends a sentence. Text is never cut inside a sentence. The end of a page counts as a paragraph break. A passage closes at the first paragraph break after reaching 60 % of `PASSAGE_WORDS`, or at the first sentence end after reaching `PASSAGE_WORDS`; the last one may be shorter. A sentence longer than `PASSAGE_WORDS` is a passage of its own. No text gives no passages.
  - **`passage_terms`**: words of the text that are rare in Polish (`wordfreq.zipf_frequency(word, "pl") < RARE_ZIPF`, on the lower-cased word), capitalized words not at a sentence start (the previous token does not end with a sentence terminator), words with two or more capital letters (acronyms, double-barrelled names), and words with digits; at least three characters, punctuation stripped, no word with U+FFFD or a control character (a misread encoding must not reach `hotwords`), inflected forms kept as written, duplicates (case-sensitive) dropped; ordered by zipf frequency ascending, then by first occurrence; at most `MAX_TERMS`.
  - **`read_script`**: `.pdf` via `pypdfium2` (ADR-0006), page by page, at most `MAX_PAGES`; `.txt` as UTF-8 (with or without a BOM), or as Windows-1250 with a warning when it is not valid UTF-8 (old Windows editors save Polish text that way), one page; the suffix is compared case-insensitively and any other is a `ValueError` (DOCX in M4). Both go through `clean_pages`, `split_passages` and `passage_terms`. A file larger than `MAX_BYTES` is not read: no passages and a warning (the hash is still computed, by streaming). PDF pages stop being read once `MAX_CHARS` is reached; text beyond `MAX_CHARS` is cut and the cut is a warning. A script whose pages hold no text (a scan) gives no passages and a warning. `sha256` is of the file bytes. An unreadable file raises `OSError` or `pypdfium2.PdfiumError`; the caller logs it and the session gets one pass.
  - **`align`** gets the pass-1 text of consecutive windows and returns, per window, the index of a passage or `None`; an empty script gives all `None` and no windows give an empty list (both after the argument checks); `ocr` of another length and `after` outside the script are a `ValueError`; an empty or blank `ocr` entry means no slide text in that window; `cancel` is checked before every window and raises `IngestCancelled` (R12). Every text becomes a bag of lemma features (`Lemmatizer.analyse`, §7, ADR-0028: per word its lemmas, or its surface form when it has none; words shorter than three characters dropped). Passage vectors and window vectors are TF-IDF with IDF over the passages (feature columns in sorted order, so the result does not depend on the hash seed of the process) (`log((1 + N) / (1 + df)) + 1`; features found in no passage are ignored), L2-normalized; the score of a window for a passage is the cosine of the speech vector, or with `ocr` text in that window `(speech + OCR_WEIGHT × slide) / (1 + OCR_WEIGHT)`. The path maximizes the total score minus transition costs by dynamic programming (Viterbi) over the states "passage i" and "no passage after passage i" (plus "no passage yet"): a window in a passage state scores its cosine, a window in a no-passage state scores `MIN_MATCH`; staying costs nothing, moving one or two passages forward `STEP_COST`, further forward `JUMP_COST`, back `BACK_COST`, entering or leaving no passage `NONE_COST` (leaving it costs as a move from the passage before it, plus `NONE_COST`). `after`, the last passage of the previous recording of the session in the same run, is the state "passage `after`" before the first window; without it the first window may start anywhere at no cost. Each cosine is rounded to 12 decimals before mixing, so equal texts tie exactly; ties go to the lower passage index, then to "no passage". The search takes O(passages) per window: a move costs only by its kind, so the best source of each kind (stay, one or two forward, further forward, back) is a running maximum; the result equals the plain dense Viterbi, which a test checks. 2000 passages × 180 windows: about 0.05 s. Most of the time of `align` goes to lemmatizing the passages (about 4 s for 300 passages), so S17 prepares the passage vectors once per session instead of once per recording. Pure function, no model. Passage terms are single words, unlike the session glossary terms of HLD §11; whether `glossary.py` reuses `read_script` is decided in S17. `build/ard.spec` collects the `wordfreq` data; S17 adds a self-test check that the Polish word list is present.
  - **Stretches:** consecutive windows with the same passage form a stretch, cut at pass-1 segment ends (VAD pauses), so no word is cut.
  - **Pass 2** (`transcribe_parts`, per part while its audio is in memory): every stretch is transcribed again from its audio slice with `hotwords` = the `glossary.txt` terms, then the terms of its passage and of the neighbouring ones, and `initial_prompt` = a sentence of the passage, together within the prompt budget of about 200 tokens. Segments of pass 1 whose middle lies in the stretch are replaced by those of pass 2; the hallucination filter runs once over the result. Which of `hotwords` and `initial_prompt` are used, and the final `MIN_MATCH`, are fixed by the S18 measurement.
  - **Post-correction** (HLD §11, ADR-0007) compares low-probability words with the terms of the aligned passage only.
  - **Stored:** the segments of the result. `glossary_hash` is the SHA-256 of the script, `glossary.txt` and the guidance version; nothing of pass 1 is kept. A recording without a session script gets one pass and `glossary_hash = None`.
  - **Failures:** a script that cannot be read is logged and the session gets one pass; the recordings do not fail. Cancellation is checked as in pass 1 (every segment).
- Data structures: the ingest code uses the repository types of §4.4 directly (`Word`, `SegmentIn`, `ChunkIn`, `FileInfo`, `MediaInfo`); there are no parallel `Segment`/`Chunk` classes.
- **Scan** (`scan.py`, `[implemented]` M2 S4; HLD §6.2, ADR-0025, ADR-0029):

```python
@dataclass(frozen=True)
class ScanReport:
    problems: list[FolderProblem]                      # §3.2; non-empty -> nothing else is scanned
    new: list[tuple[RelPath, FileInfo]]                # files not in the database
    unchanged: list[int]                               # recording ids, nothing to write
    refreshed: list[tuple[int, FileInfo]]              # same content, new size/mtime or old-format fingerprint
    changed: list[tuple[int, FileInfo]]                # different content: flagged only (ADR-0029)
    moved: list[tuple[int, RelPath, FileInfo]]         # same content under a new path
    missing: list[int]                                 # in the database, not on disk (kept, HLD §6.2)
    twins: list[tuple[Path, ...]]                      # NFC/NFD spellings of one rel: skipped
    unreadable: list[tuple[Path, str]]                 # stat/read OSError: skipped, with the message
    name_issues: list[NameIssue]                       # §3.3, of every file found (blocking applies at start, ADR-0002)

MTIME_TOLERANCE_S = 2.0
FP_PREFIX = "fp2:"
# ScanCancelled: defined in ard.core.errors (§9.1), re-exported here
class CancelFlag(Protocol):                            # threading.Event or multiprocessing.Event
    def is_set(self) -> bool: ...

def fingerprint(path: Path, size: int, *, cancel: CancelFlag | None = None) -> str: ...
def scan(root: RootFolder, conn, *, cancel: CancelFlag | None = None,
         progress: Callable[[int, int], None] | None = None) -> ScanReport: ...   # reads only
def apply_scan(conn, report: ScanReport) -> int: ...  # writes new / refreshed / moved; returns rows written
def session_of_path(root: RootFolder, path: Path) -> str | None: ...   # NFC session of any path below the root, also one without a RelPath
```

  - **`scan`** reads the database and the disk and writes nothing. It starts with `root.invalidate()` (§3.2 listing cache). It returns `problems` alone when `root.problems()` is not empty. Otherwise it lists `root.recordings(d)` for every `root.session_dirs()` entry, maps each file with `root.to_rel` (a name that cannot become a rel, e.g. with a backslash or a control character, or that is not valid UTF-8, goes to `unreadable` and the scan goes on) and `stat`s it once (`file_size = st_size`, `file_mtime = st_mtime`).
  - **Twins:** files whose rels are equal (different on-disk spellings, NFC/NFD, possible on Linux) all go to `twins` and are skipped, until one is renamed; their rel is not reported `missing` either.
  - **Per file with a rel in the database:** size equal and `abs(mtime − stored) <= MTIME_TOLERANCE_S` (2 s: FAT/exFAT drives store times in 2 s steps) and a stored `fp2:` fingerprint → `unchanged` (nothing read). A copy to another computer usually changes the mtime: such a file is read once (16 MiB), found `refreshed` (same content, no flag, no reprocessing) and stores the local mtime, so the next scans there read nothing. Otherwise the fingerprint is computed: equal to the stored one → `refreshed` (also an old-format stored fingerprint, which cannot be compared, with equal size and mtime within the tolerance: `refreshed` with the new one, ADR-0025); different → `changed` for a recording with derived data (status `transcribed`, `done`, `error`), `refreshed` for a `pending` one (nothing to lose). An old-format stored fingerprint whose size or mtime also differ cannot be compared and is treated as a different one (`changed` with derived data, `refreshed` when `pending`); no released version wrote old-format fingerprints, so this only concerns development databases. For the same reason an old-format recording cannot be matched as a move (it is reported `missing`, the file `new`). A file renamed over another (A → B, new A) gives A `changed` and B `new`; nothing is guessed.
  - **Moves:** database recordings whose rel was not found form the candidates; a new file (fingerprint computed) whose fingerprint and size equal exactly one candidate's is `moved` (the candidate leaves `missing`). Two or more equal candidates, or two new files for one candidate, are not guessed: those files stay `new` and the candidates `missing`.
  - **`fingerprint`** follows the bullet below; it checks `cancel` before every sample (once for a file under 16 MiB) and raises `ScanCancelled` (an `IngestError`, `ingest.scan_cancelled`). `scan` also checks `cancel` per file and propagates it, without a partial report; `progress(done, total)` is called after every file, `total` = the files found minus twins (unreadable files included). A file `OSError` (permission, vanished) puts it in `unreadable` and goes on; its rel is not `missing`. Folders that could not be listed (`root.unlisted()`) go to `unreadable` too, and database recordings under them are neither `missing` nor move candidates (a temporary SMB or permission failure must not move a recording to a copy elsewhere); a folder that cannot be listed hides only the recordings below it. Paths in `twins` and `unreadable` are on-disk paths as `RootFolder.recordings` returns them.
  - `name_issues` = `validate_rel` of every rel found (twins and unreadable files included) plus `find_case_collisions` over them, sorted by `rel`.
  - **`apply_scan`** writes `new` (`add_recording`), `moved` (`move_recording`, then `refresh_file_info`) and `refreshed` (`refresh_file_info`), each as its own repository transaction (a scan is idempotent: an interrupted apply is completed by the next scan). Entries the database already holds with the reported values are skipped (a new rel that exists, a recording already at the path or with the file info), so a stale or repeated report writes nothing twice. A stale entry is also re-checked against the current row: `refreshed` is written only when the stored fingerprint still equals the reported one, the recording is still `pending`, or it is the old-format case; `moved` only when the fingerprint is unchanged and the target rel is free. (Scan and apply run in search mode, never during indexing, HLD §2.1.) It returns the number of recordings written (a move with new file info counts once). `changed`, `missing`, `twins` and `unreadable` are not written; the caller shows them. Reprocessing a `changed` recording is `reset_to_pending(conn, id, info)` after the user confirms (ADR-0029); `plan_job` (§6.6) leaves recordings found `changed` out until then.
- The scan's repository write is `refresh_file_info` (§4.4).
- **Fingerprint (ADR-0025):** `sha256(size as 8-byte little-endian + 16 samples of 1 MiB at offsets round(i·(size−1 MiB)/15), i = 0..15)`, hex, prefixed `fp2:`; a file under 16 MiB is hashed whole after the size. Computed only for new files, for files whose size differs or whose mtime differs by more than `MTIME_TOLERANCE_S` from the database, and for recordings whose stored fingerprint lacks the `fp2:` prefix (old format, ADR-0025).

### 6.3 Chunking (`chunking.py`) `[implemented]`

Pure functions over segments (HLD §6.4, ADR-0026, ADR-0031); no database, models or Qt. The embedding tokenizer and the lemmatizer are passed in, so tests use a word counter and a trivial stem.

```python
ALGORITHM = 1                                # raised by hand whenever the chunking behaviour changes (ADR-0031)
MAX_TOKENS = MAX_LENGTH                      # from ard.core.models.onnx (§5.4): 512, context and special tokens included
CONTEXT_MAX_TOKENS = 64                      # the context prefix never takes more of the budget

def make_context(session: str, file_name: str, count_tokens: Callable[[str], int]) -> str: ...

def params_json(params: ChunkingConfig) -> str: ...   # stored in recordings.chunking_params
def make_chunks(
    segments: Sequence[SegmentRow],          # one recording, any order (sorted by idx inside)
    params: ChunkingConfig,
    *,
    count_tokens: Callable[[str], int],      # tokens the model sees for a text, special tokens included (§5.4)
    stem: Callable[[str], str],              # index_text(·, lemmatizer) (§7.1)
    context: str,                            # "<session> / <file>: " or "" (params.context_prefix)
) -> list[ChunkIn]: ...

@dataclass(frozen=True)
class Stats:
    min: float
    median: float
    p90: float
    max: float

@dataclass(frozen=True)
class ChunkReport:
    chunks: int
    seconds: Stats | None                    # None when there are no chunks
    words: Stats | None
    max_tokens: int                          # of context + text
    short_chunks: int                        # under half of target_s and of target_words
    uncovered: tuple[int, ...]               # segment idx values in no chunk (must be empty)
    clean_boundaries: float                  # share of chunk ends at a sentence end, a pause or the recording end
    overlap_s: Stats | None                  # actual overlap per boundary (seconds)
    violations: int                          # chunks over max_s, max_words or MAX_TOKENS (must be 0)

def chunk_report(chunks: Sequence[ChunkIn], segments: Sequence[SegmentRow], params: ChunkingConfig, *,
                 count_tokens: Callable[[str], int], context: str) -> ChunkReport: ...
@dataclass(frozen=True)
class ChunkMeasures:                         # raw values of one recording
    seconds: tuple[float, ...]
    words: tuple[int, ...]
    max_tokens: int
    short: int
    uncovered: tuple[int, ...]
    clean: int                               # chunks with a clean end
    overlaps: tuple[float, ...]
    violations: int

def measure_chunks(chunks, segments, params, *, count_tokens, context) -> ChunkMeasures: ...   # raw values
def summarize(parts: Iterable[ChunkMeasures]) -> ChunkReport: ...    # one report over several recordings
def context_of(rel: RelPath, params: ChunkingConfig, count_tokens) -> str: ...   # make_context, or ""
```

- **`make_context`** builds `"<session> / <file_name>: "` (HLD §6.4). While `count_tokens` of it is over `CONTEXT_MAX_TOKENS` (special tokens included), the longer name (the session on a tie) loses one character and gets a trailing `…`, and the context is counted again. When both names are down to one character (plus `…`), shortening stops and the context is returned even if still over the limit. Long names therefore cannot crowd out the text. `context_of` gives it for a recording, or `""` when `params.context_prefix` is off; stage B (§6.5) and the quality report (§6.6) both use it.
- **`params_json`** is the canonical form compared by `chunking_summary` (§4.4, §6.4 below): `json.dumps({**dataclasses.asdict(params), "algorithm": ALGORITHM}, sort_keys=True, separators=(",", ":"))`; numbers are converted to the field's type first (an `int` 45 for `target_s` is written `45.0`, `-0.0` as `0.0`; a non-integral value in an `int` field is a `ValueError`) and floats are `repr`-exact, so equal parameters always give the same text.
- **Units.** Segments with empty text (after `strip`) are skipped. A segment whose own text breaks a hard limit (`end_s − start_s > max_s`, more than `max_words` words, or `count_tokens(context + text) > MAX_TOKENS`) is split into pieces at word boundaries, greedily, each piece within the limits: with word timestamps the pieces take the words' times, without them the words get times interpolated linearly over the segment. A piece keeps its segment's `idx`. Words are `text.split()` for a whole segment; a split piece counts its words (the segment's non-empty word timestamps, or `text.split()` without them). A unit's times are its first word's start and last word's end when it has word timestamps, else the segment's; durations, gaps and the hard limits all use these times. Unit starts are made non-decreasing (each start is at least the previous unit's start, each end at least its start; the same for the words of split pieces): upstream only segment starts are ordered, and a late first word followed by an earlier-starting segment would otherwise give a chunk starting before the previous one, which `commit_index` rejects. A single word that breaks a limit on its own (e.g. a word timestamp longer than `max_s`) stays one piece and is counted in the report's `violations`.
- **Greedy pass.** Units are added to the current chunk in order. Before adding one, the chunk is closed if adding it would break a hard limit: duration (`end − start` of the chunk) over `max_s`, more than `max_words` words, or `count_tokens(context + text) > MAX_TOKENS`. After adding one, the chunk is closed if it has reached `target_s` or `target_words` and the unit ends a sentence (`[.?!…]` followed by zero or more of `"”»)]`, at the end of the stripped text) or the gap to the next unit is at least `pause_s`.
- **Overlap.** The next chunk starts with the trailing whole units of the closed chunk whose span (`closed.end_s − unit.start_s`) is at most `overlap_s`, never all of them (a chunk always advances by at least one new unit). When the overlap plus the next unit would break a hard limit, overlap units are dropped from the front until it fits.
- **Short last chunk (ADR-0031).** With at least two chunks, when the new units of the last chunk (those after its overlap) last under `target_s / 2` and hold under `target_words / 2` words: (1) if the previous chunk plus those units stays within the hard limits, they are appended to it; (2) else the units of the previous chunk and the new units are split into two chunks at a unit boundary after the previous chunk's own overlap. The second chunk starts with the usual overlap, trimmed from the front like in the greedy pass when it breaks a limit. Only splits where both chunks are within the hard limits count, and the split chosen minimizes the difference of the two chunks' full durations (the earliest one on a tie); (3) else the last chunk stays.
- `start_s`/`end_s` come from the first word of the first unit and the last word of the last unit when words exist, else from the units. `seg_from`/`seg_to` are segment `idx` values; `text` joins unit texts (stripped) with single spaces; `text_stem` is `stem(text)`. With no non-empty segments the result is `[]`.
- **`chunk_report`** recomputes everything from the chunks and segments: `summarize` of one `measure_chunks`. `index_quality` (§6.6) summarizes many recordings for `ard ingest` and `ard rechunk`; overlaps never span two recordings, and `uncovered` then holds the indexes of all of them. Percentiles (median included) use the nearest-rank method. Actual overlap per boundary is `max(0, prev.end_s − next.start_s)`; `overlap_s` is `None` with fewer than two chunks. A boundary is clean when the chunk ends at the end of its last segment (not inside a split one) and that segment ends a sentence, is followed by a gap of at least `pause_s`, or is the last spoken segment. With no chunks, `clean_boundaries` is 0.0 and `max_tokens` 0. Tests assert `uncovered == ()` and `violations == 0` on generated transcripts (Hypothesis) and on a pinned example; the check on the synthetic lecture follows with the end-to-end test (S13).

### 6.4 Errors in the worker `[in progress]`

Implemented in the stages (§6.5, M2 S9) and in the worker and its supervisor (§6.1, M2 S10). The mixed-parameters warning of the CLI is in `ard.cli` (§6.6, M2 S11); the GUI dialog comes in M5.

| Kind | Errors | Effect |
|---|---|---|
| The recording itself | `AudioDecodeFailed`, `AsrFailed`, `EmbeddingFailed` (non-finite vectors, §5.4). A `ValueError` from chunking or from a stage write (data the repository rejects) maps to `AsrFailed` in stage A and `EmbeddingFailed` in stage B (there also one from `embed_passages`) | `mark_error`, `RecordingFailed(stored=True)`; the stage continues |
| Temporary (ADR-0033) | `SourceFileUnavailable` (any `OSError` on the source file: missing, unreadable, ambiguous name), `FileChanged` (the fingerprint differs from the job's, or size or mtime changed while it was read, also when that made the decoding or ASR fail), `InsufficientMemory`, `OutOfMemory` (also any `MemoryError` of a step) | `RecordingFailed(stored=False)`, the status is kept; the stage continues |
| Recording reset meanwhile | `InvalidTransition` from a stage write, from `mark_error`, or because the stored fingerprint differs from the job's before the recording starts | `RecordingFailed(stored=False)`; the stage continues |
| Cancelled | `IngestCancelled`, `ScanCancelled` (from `fingerprint`) | the current recording keeps its status (nothing written); outcome `"cancelled"` |
| Whole stage | `SourceFolderUnavailable` (checked after a `SourceFileUnavailable`: the root is not a folder, cannot be listed or is empty, e.g. a disconnected drive), `DbDiskFull`, `DbBusy`, `DbReadOnly`, `CorruptDatabase`, `DbLocked`, `EmbeddingMismatch`, `ModelInitFailed` (also an embedding dimension other than `VEC_DIM`), `GpuFailure` (after the batch halving ran out, ADR-0004, or when a model cannot be initialized on the GPU, §6.1), every other `ArdError` | the current recording keeps its status (nothing written); outcome `"failed"` with the error |
| Bug | any other exception | propagates from the stage; the worker logs the traceback (§9.4) and exits. Nothing partial is written |
| Process crash (§6.1) | the process exits without `StageFinished`: a native crash, a bug (row above) or a kill by the system | restarted; the second crash on one recording: `RecordingFailed` with `WorkerCrashed` (`mark_error`, `stored=True`), or with `OutOfMemory` (`stored=False`) after a `SIGKILL` by the system. A crash before the stage began, or `MAX_CRASHED_IN_ROW` recordings in a row: outcome `"failed"` with `WorkerCrashed` |

- **`sqlite3` errors** are mapped by the context manager `db_errors()` (`core/db/connection.py`), which the stages put around every database call: by the primary result code, `SQLITE_FULL` → `DbDiskFull`, `SQLITE_BUSY`/`SQLITE_LOCKED` → `DbBusy`, `SQLITE_READONLY` → `DbReadOnly`, `SQLITE_CORRUPT`/`SQLITE_NOTADB` → `CorruptDatabase`. `sqlite-vec` hides the result code when it cannot allocate its vector storage (blocks of ~4 MB, the usual way a disk fills in stage B), so its message `Could not insert a new vector chunk` also maps to `DbDiskFull`. Other errors pass unchanged. `transaction` and the repository keep raising `sqlite3` errors, so other callers choose for themselves.
- **Stored reason (ADR-0033):** `mark_error(conn, id, failure, fingerprint=…)` stores a `Failure` (`core/db/failures.py`: `stage`, `code`, `params`, `detail`) as a JSON object in `error_msg`. `detail` is cut to `ERROR_MSG_MAX` characters before encoding, so the JSON is always complete; params that are not JSON scalars are stored as text, and a character that UTF-8 cannot encode (a lone surrogate) as its `\\udcXX` escape. Stages replace the absolute source path in `detail` with the `rel_path`, and the source folder with `<root>` (also in their `repr` form, with doubled backslashes), and any other absolute path (drive, UNC, POSIX; e.g. of the installation) with `<path>`, so no local path enters a database that moves between computers. `load_failure(text)` never raises: anything that is not such an object becomes `Failure(stage=None, code=None, params={}, detail=text)`. `ui.strings.failure_message(failure)` gives the Polish text.
- **`mark_error` on a recording with chunks** (`done`): in the same transaction it deletes the chunks, their FTS rows and vectors, and clears `processed_at`, `origin_host`, `origin_db_id`, `index_app_version` and `chunking_params`; the segments stay. A recording in `error` therefore never keeps vectors that block a model change or take KNN slots.
- **Reprocessing a failed recording** (ADR-0033): `reset_failed(conn, id) -> Status` moves `error` to `transcribed` when the transcription was finished (`asr_model` is stored; also with zero segments), otherwise to `pending`, and clears `error_msg`. A recording whose file changed is reset with `reset_to_pending(info)` instead (§6.2).
- **Mixed chunking parameters (ADR-0026):** before stage B and when the database is opened, `chunking_summary(conn)` counts `done` recordings per parameter set; recordings that differ from the current `ChunkingConfig` are reported (CLI: a warning; GUI: the dialog „Przelicz” / „Pozostaw”). „Przelicz” resets them to `transcribed` (`reset_to_transcribed`, §4.4) and runs stage B. Search is not blocked.

### 6.5 Stages (`pipeline.py`) `[implemented]`

The two stages are plain functions over an open connection and ready models: they know nothing about processes, queues or model loading, which belong to the worker (§6.1). Tests run them with `FakeASR` and `FakeEmbedder`.

```python
Emit = Callable[[StageMessage], None]         # messages of §6.1

def run_transcription(conn: sqlite3.Connection, job: IngestJob, engine: AsrEngine, *, emit: Emit,
                      cancel: CancelFlag, stop_after_current: CancelFlag,
                      available_memory: Callable[[], int | None] | None = None,
                      limits: PartLimits | None = None) -> StageFinished: ...
def run_embedding(conn: sqlite3.Connection, job: IngestJob, embedder: Embedder, *,
                  index: IndexInfo, stem: Callable[[str], str], emit: Emit,
                  cancel: CancelFlag, stop_after_current: CancelFlag) -> StageFinished: ...
```

- **`IngestJob`** rejects (`ValueError`) an empty `app_version` and a number of fingerprints other than of recordings.
- **Queue:** the recordings of the job, in its order, whose stored status is the stage's input (`pending` for A, `transcribed` for B). The others are skipped, so running the same job again resumes it and reprocesses nothing; stage B takes the same job after stage A. A recording whose stored fingerprint differs from the job's is reported as `InvalidTransition`.
- **Messages:** `StageStarted`; per recording `RecordingStarted`, `Progress` and `BatchReduced` as they occur, then `RecordingDone` or `RecordingFailed` (neither when cancelled); `StageFinished` last, which is also the return value. Emitted errors carry no traceback, cause or context (they would keep audio and frames alive). `RecordingStarted` comes before every other message of a recording, also when its file cannot be opened. With a whole-stage error the current recording gets no `RecordingFailed`. An exception of `emit` propagates and is never taken for a failure of a recording.
- **Checkpoints:** `cancel` is checked before every recording, inside every step (fingerprint block, packet, ASR segment, embedding batch), after chunking (about a second for a long recording) and last before the write transaction, which is not interrupted cooperatively (milliseconds to about a second; a kill rolls it back). `stop_after_current` is checked before every recording except the first.
- **Stage A, one recording:**
  1. `RootFolder.locate(rel)`; `stat`; `fingerprint` must equal the job's, otherwise `FileChanged`, after `refresh_file_info` with the current file: nothing was made from the old content, so the next run takes the new one (the scan alone does not notice a change that keeps the size and mtime);
  2. `AudioReader` → `transcribe_parts` (in parts when needed, §6.2), without hotwords until the script guidance exists (M2 S17, ADR-0038; `glossary_hash=None`);
  3. the reader is closed; `stat` again, also after `AudioDecodeFailed` and `AsrFailed`: size or mtime changed → `FileChanged`;
  4. `commit_transcription` once.

  Progress is the furthest segment end divided by `AudioReader.header_s`, at most 1; with an unknown header length there are no `Progress` messages. The batch size starts at `job.asr.batch_size`; a size reduced by out-of-memory stays for the rest of the stage.
- **Stage B:** `check_embedding(conn, index)` once before the first recording (`EmbeddingMismatch` ends the stage). One recording:
  1. `list_segments`, `context_of(rel_path, job.chunking, count_tokens)` (§6.3), `make_chunks` with the embedder's `count_tokens`;
  2. `embed_passages([context + chunk.text …])`: exactly the text whose tokens chunking counted;
  3. `commit_index` with `params_json(job.chunking)`.

  There are no `Progress` messages in stage B (a recording takes seconds). A recording without speech becomes `done` with no chunks. Stage B does not read the source file, so it also works while the drive is disconnected.
- Reading and writing the database goes through `db_errors()` (§6.4).

### 6.6 Command line (`ard.ingest.job`, `ard.ingest.quality`, `ard.cli`) `[implemented]`

The development commands `ard ingest`, `ard rechunk` and `ard status` (M2 S11). Output and messages are in English (only the GUI is Polish). They use `StageRunner` (§6.1) directly, without `ModeManager` (§5.3) and without a lock for the use of models (ADR-0036): the CLI process never loads a model, so only the models of one stage are in memory. The GUI will build its job with `plan_job` too. `ard.cli` has three modules: `args.py` (argument definitions only, so `ard` starts without loading media or model libraries), `commands.py` and `console.py` (output).

```python
# ard.ingest.job
@dataclass(frozen=True)
class JobPlan:
    report: ScanReport
    selected: tuple[RecordingRow, ...]       # to process: pending or transcribed, by rel_path
    failed: tuple[RecordingRow, ...]         # status error, left out
    changed: tuple[RecordingRow, ...]        # another file content (ADR-0029), left out
    missing: tuple[RecordingRow, ...]        # pending and not on disk, left out
    skipped_files: tuple[Path, ...]          # twins and unreadable files or folders of the selected sessions

def plan_job(conn, root: RootFolder, *, sessions: Sequence[str] = (), retry_failed: bool = False,
             reprocess_changed: bool = False, cancel: CancelFlag | None = None,
             progress: Callable[[int, int], None] | None = None) -> JobPlan: ...
def problem_text(problem: FolderProblem) -> str: ...     # English reason

# ard.ingest.quality
@dataclass(frozen=True)
class IndexQuality:
    recordings: int                          # the given ones that are done
    total: ChunkReport                       # over all their chunks
    defects: tuple[tuple[RelPath, ChunkReport], ...]   # recordings with uncovered segments or violations

def index_quality(conn, recording_ids: Iterable[int], params: ChunkingConfig, *,
                  count_tokens: Callable[[str], int]) -> IndexQuality: ...

# ard.cli.args (light: imported by every start of the app)
def add_commands(sub) -> None: ...           # the argparse subparsers ingest, rechunk, status

# ard.cli.commands
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_INTERRUPTED = 0, 1, 2, 130

@dataclass(frozen=True)
class Backend:                               # what the tests replace
    loader: ModelLoader | None = None
    detect: Callable[[Device], DeviceReport] = detect_device
    index_info: Callable[[ModelRegistry], IndexInfo] = ...        # of the installed embedding model
    count_tokens: Callable[[ModelRegistry], Callable[[str], int]] = ...
    check_asr: Callable[[ModelRegistry, DeviceName, AsrModel], None] = ...
    runner: Callable[..., StageRunner] = StageRunner

def run(args: argparse.Namespace, backend: Backend | None = None) -> int: ...

class Interrupts:                            # the SIGINT handler
    def __init__(self, *, graceful: bool) -> None: ...        # graceful: ard ingest
    def is_set(self) -> bool: ...            # stop now; the cancel flag of the scan
    def check(self) -> None: ...             # IngestCancelled when set
    def begin(self, stage: Stage, runner: StageRunner) -> None: ...

# ard.cli.console
class StageView: ...                         # on_message of a StageRunner: prints the progress
```

- **Commands:**

| Command | Arguments |
|---|---|
| `ard ingest [ROOT]` | `ROOT` (default: `root_folder` of the configuration), `--db`, `--models`, `--device auto\|cuda\|cpu`, `--session NAME` (repeatable), `--retry-failed`, `--reprocess-changed` |
| `ard rechunk --out FILE` | `--db`, `--models`, `--device`, and one option per key of `[chunking]`: `--target-s`, `--target-words`, `--max-s`, `--max-words`, `--overlap-s`, `--pause-s`, `--context-prefix` / `--no-context-prefix` |
| `ard status [--failed]` | `--db` |

  Defaults come from `config.toml`; an option counts for this run only and the configuration is never written. The options of `rechunk` replace single keys and pass the same validation (§2.4); an invalid value or combination is refused, not corrected.
- **Exit codes:** 0 everything worked (also "nothing to do"); 1 some recordings or files failed, a stage ended with an error, or the quality report or the output of `rechunk` could not be made; 2 wrong arguments, or the command could not start (nothing was processed); recordings left out because they failed before, changed or are missing do not change the code; 130 stopped by the user. An unexpected exception is logged at `CRITICAL` and propagates (traceback, exit code 1).
- **`plan_job`:**
  1. `scan`. Folder problems (§3.2), a `--session` that is neither on disk nor in the database (compared as NFC), or a blocking name issue of a recording in the selected sessions (ADR-0002) raise `PreflightFailed(reasons=[…])` **before anything is written**. Without `sessions` all are selected. Path-length warnings are only reported;
  2. `apply_scan` (of the whole folder: it only records files);
  3. `reprocess_changed`: `reset_to_pending(id, info)` for the selected changed recordings; `retry_failed`: `reset_failed` for the selected ones in `error`. A changed recording is never retried without `reprocess_changed`, and one whose file is missing or cannot be read is not put back to `pending`. The lists of `JobPlan` hold only recordings and files of the selected sessions, and a recording that was reset is no longer in `failed` or `changed`;
  4. one read of the recordings of the selected sessions, from which ids and fingerprints of the job come. A `transcribed` recording whose file is missing stays in the job: stage B does not need the file. Recordings of unreadable files or twins that are `pending` are left out (their files are in `skipped_files`).
- **`ard ingest`**, in order:
  1. the configuration (its issues are printed as warnings), the source folder check (`RootFolder.problems`), so a wrong folder never creates a database;
  2. the device: `detect(device)`; when the CPU was not requested and the GPU cannot be used, the command is refused with the reason and the hint `--device cpu` (ADR-0035). The job carries the device that was found; on the GPU stage A runs with `require_gpu=True`. Stage B may use the CPU when the GPU was lost meanwhile: the embedding model is the same there (ADR-0035);
  3. the model pack: the embedding model and the ASR role for this device (§6.1) must be usable now, not after hours of transcription;
  4. `lock_db(create=True)`, held to the end (the workers rely on it), then `open_db(create=True)`; `check_embedding` against the installed model, for the same reason;
  5. `plan_job`; a summary of the scan and of everything left out, with the option that includes it; a warning when recordings are indexed with other chunking parameters (`chunking_summary`, §6.4). The connection is closed while the workers run;
  6. stage A when the job has a `pending` recording, then stage B when it has a `transcribed` one. Stage B also runs after a stage A that was stopped after the current recording or that failed, except when it was cancelled or failed with a `DbError`. When the database cannot be read between the stages, stage B is started anyway and reports the error;
  7. the quality report of the recordings indexed in this run, the failures of both stages (path, stage, reason) again, and the error that ended a stage. After a `GpuFailure` the hint `--device cpu` is printed.
- **Low VRAM:** before stage A on the GPU, a warning when `free_vram_mb()` is below the model's `vram_mb` + 500 MB (the CLI does not ask, unlike ADR-0004 for the GUI; a model that does not fit ends as `GpuFailure`).
- **`IngestJob.require_gpu`** (default `False`): a worker that cannot use the GPU ends the stage with `GpuFailure` and the reason instead of switching to the CPU (ADR-0035).
- **Ctrl+C in `ard ingest`:** during the scan it stops at once (130; recordings already written by the scan stay). In stage A the first one finishes the current recording, after which stage B indexes everything transcribed; in stage B the first one changes nothing (the rest takes minutes, §5.3). The second one interrupts now, in either stage, and no further stage starts. A terminal sends Ctrl+C to every process of the group, so the workers are started without it (§6.1). The handler only sets plain attributes, calls `StageRunner.interrupt` and writes its message with `os.write(2, …)`, because `print` is not reentrant. The exit code is 130 when a stage was cut short, or when the second Ctrl+C came before the next stage; otherwise the normal one. The previous handler is restored at the end.
- **`ard rechunk`** never changes its source:
  1. `--out` must not exist; `lock_db(out, create=True)` keeps a second run from the same target. The source is opened read-only (no lock needed: the copy is one consistent snapshot) and copied with the SQLite backup API (`backups.copy_db`, shared with `create_backup`) to `<out>.<pid>.tmp`;
  2. in the copy every `done` recording is reset with `reset_to_transcribed`, then stage B runs for all `transcribed` ones with the new parameters. Since all chunks are made again, another embedding model is accepted too. Recordings in `pending` and `error` are left as they are. A database without any transcript is refused;
  3. the CPU may replace a missing GPU with a warning: the embedding model is the same (ADR-0035);
  4. only a completed stage B gives the output: the copy gets `journal_mode=DELETE` (one file, nothing left in a `-wal`) and is moved to `--out` with `atomic_replace`; an error there gives exit code 1. After a failed or interrupted stage the copy is deleted and `--out` does not appear (Ctrl+C stops at once, since nothing is kept, also while the database is copied and during the quality report). Single failed recordings do not prevent the output; they are stored as `error` in it and give exit code 1. Everything named `<out>.<pid>.tmp*` is removed, including the backup that `open_db` makes before it migrates a copy of an older schema. Leftovers of a killed run are deleted by the next run with the same `--out`, under its lock;
  5. the quality report is printed before the output is moved into place.
- **`ard status`** opens the database read-only, without the lock, so it also works during indexing. A database with an older schema is refused, since it cannot be migrated read-only. It prints the number of recordings per status and per set of chunking parameters; with `--failed`, every recording in `error` with its path, stage, code and description (`load_failure`). The exit code is 0 also when there are failures.
- **Progress:** one line when a recording starts (`[3/17] path (length)`) and one when it ends, with the time taken; a failure is printed at once. On a terminal, a line rewritten in place also shows the percentage and the time left; when the output is redirected it is left out. Characters the output encoding does not have, and control characters in file names, are printed escaped, so no file name can end the command or control the terminal. When the output cannot be written (a closed pipe, a full disk), that stream is dropped with a warning in the log and the work goes on.
- **`index_quality`** runs `measure_chunks` (§6.3) per recording on the stored chunks and segments (`repo.list_chunks`) and `summarize` over all of them. `count_tokens` comes from `onnx.token_counter(model_dir)`, which loads only the tokenizer.

## 7. Retrieval (`ard.retrieval`) `[in progress]`

Implemented: text analysis (§7.1, in `ard.core.text`). Missing: the search pipeline (§7.2, M3).

### 7.1 Text analysis (`ard.core.text`) `[implemented]`

Builds `chunks.text_stem` at ingestion and the lexical terms of a query (HLD §7, ADR-0028). Pure functions over a `Lemmatizer`; no database or Qt.

```python
# ard.core.text.normalize
def normalize(text: str) -> str: ...            # NFC, every whitespace run -> one space, stripped

# ard.core.text.lemma
class Lemmatizer:                               # wraps morfeusz2.Morfeusz(generate=False, expand_tags=False)
    def __init__(self) -> None: ...             # ~0.04 s; one per process or thread (not thread-safe)
    @property
    def dictionary_id(self) -> str: ...         # e.g. "pl.sgjp.sgjp-2026.11.16" (selftest, diagnostics)
    def analyse(self, text: str) -> list[tuple[str, ...]]: ...   # per word: its terms

def index_text(text: str, lemmatizer: Lemmatizer) -> str: ...      # chunks.text_stem
def query_terms(query: str, lemmatizer: Lemmatizer) -> list[tuple[str, ...]]: ...  # per query word
```

- **`normalize`**: Unicode NFC, then `\s+` → one space, stripped. Applied to every text before analysis.
- **Words** (`analyse` expects normalized text; `index_text` and `query_terms` normalize first): Morfeusz analyses the text into segments, edges of a DAG between nodes. Segments tagged `interp` (punctuation) are dropped. A word is the span between two nodes that no remaining edge crosses, so the alternative segmentations of one form (e.g. an agglutinated past-tense verb) stay in one word. Its surface form is the orth of an edge spanning the whole word, else the orths along the path of shortest edges; a word whose surface has no letter or digit is dropped (`"§"`). Words keep their text order.
- **Terms of a word** (`analyse`): the lower-cased surface form first, then every distinct lower-cased lemma of the word's interpretations with the homonym suffix removed (`"mieć:Vb"` → `"mieć"`), without duplicates and without lemmas that have no letter or digit; lemmas of agglutinate segments (tag `aglt…`, the personal ending of a past-tense verb) are skipped. Abbreviations keep their surface and add the full lemma (`"art."` → `("art", "artykuł")`). Unknown words (`ign`) give only the surface form. Acronyms and numbers stay as written (lower-cased).
- **`index_text`**: the terms of every word with `ł` replaced by `l` (duplicates in a word dropped), joined with single spaces (`"umowie umowa …"`). FTS5 (`unicode61 remove_diacritics 2`, §4.3) then tokenizes and folds the other diacritics (`ł` is not a combining mark, so FTS5 would not fold it), so a query without Polish characters matches the same surface forms (`"zrodla"` → „źródła”).
- **`query_terms`**: the same analysis and `ł` folding for a query, one tuple per word; building the FTS5 `MATCH` expression from it (each word's terms as quoted strings joined by `OR`, words joined by `AND`, quotes doubled; phrases) belongs to the BM25 branch (M3).
- Lower-casing uses `str.lower()`; FTS5 folds case again.
- `morfeusz2` is a native module (C++ library with the SGJP dictionary); PyInstaller collects it (`hiddenimports` in `build/ard.spec`: `morfeusz2`, `_morfeusz2`, `ard.core.text.lemma`; the native library through binary dependency analysis), and `ard selftest` checks it (`lemmatizer`: `analyse("umowie")` contains `umowa`; the detail is the dictionary id), so the installer builds verify it on Linux and Windows.

### 7.2 Search pipeline (`search.py`, `fusion.py`, `rerank.py`, `locate.py`) `[design]`

```python
def search(query: str, top_n: int, sessions: set[int] | None) -> list[SearchResult]: ...
```

Steps, in order: `query_terms` (§7.1) → `bm25_candidates` and `dense_candidates` in parallel (50 each) → `rrf(k=60)` → `rerank` → `dedupe_overlapping` → `locate_segment` (3 s pre-roll).

- TODO: the `SearchResult` structure, quoted phrase handling (FTS5 syntax), highlighting, time budgets; progress reporting and cancellation of a running query (CPU reranking takes ~15–25 s; a new query cancels the running one, ADR-0014).

## 8. GUI (`ard.ui`) `[in progress]`

Implemented: the placeholder `MainWindow` and `run_gui` (§8.2, M1a). Missing: everything else (M5).

### 8.1 Single instance (ADR-0003)

- At startup, before any model is loaded, the app tries to connect to a `QLocalServer` named `ard-<hash of the user name>`.
  - If the server answers, the app sends its command-line arguments (e.g. an `ard://open?...` link) as one UTF-8 JSON message and exits with code 0.
  - Otherwise it starts the server itself.
- The running instance raises and activates its window, and handles a received `ard://` link like a click on a result.
- A stale server name, left by a crashed process, is removed with `QLocalServer.removeServer` before listening.
- CLI subcommands (§6.6; `ard search` from M3) are development tools. They do not start the server; those that write a database take its lock (§4.2), while `ard status` and the source of `ard rechunk` are only read.

### 8.2 Main window and tabs

- `MainWindow`: shared bar (source folder, database, GPU and mode status), tabs, menus „Plik” (*File*) and „Pomoc → Diagnostyka” (*Help → Diagnostics*).
- `SearchTab`, `IngestTab`, `PlayerWidget` (QMediaPlayer + synchronized transcript).
- `strings.py`: all GUI texts, in Polish; error messages by `ArdError.code` (§9.2).
- TODO: mapping `ModeManager` states to widget states, handling of the `ard://` scheme.
- Until M5 (M1a, implemented): `ard` / `ard gui` calls `run_gui(version: str) -> int` in `ui/main_window.py`, which shows a placeholder `MainWindow(version)` (title `strings.APP_TITLE`, „Audio Retrieval Desktop”; centred, word-wrapped text `strings.PLACEHOLDER`: „Wersja {version}.” and „Aplikacja jest w budowie.” separated by an empty line; window 640×360) and runs the Qt event loop, so an installed build shows something. No tests (widget layout, ADR-0012).

## 9. Error handling and logging (`ard.core.errors`, `ard.core.logs`, `ard.core.diagnostics`) `[in progress]`

Implemented: §9.1 and the message lookup of §9.2 (M1); for the worker process (M2 S10) logging (§9.3) and unexpected errors (§9.4); `setup_logging` with `ard.log`, called by the CLI (§9.3, M2 S11). Missing: logging and unexpected errors in the GUI process (§9.3, §9.4) and the diagnostic report (§9.5).

### 9.1 Exception hierarchy (`errors.py`) `[implemented]`

Every **expected** failure, i.e. one the user can understand or act on, is an `ArdError`. Anything else is a bug and is handled by §9.4.

```python
class ArdError(Exception):
    code: ClassVar[str]                  # stable key, e.g. "db.schema_too_new"; maps to a Polish message
    detail: str                          # English, for logs
    params: dict[str, Any]               # message placeholders
    def __init__(self, detail: str = "", **params: Any) -> None: ...
    def __str__(self) -> str: ...        # the detail, or the code when the detail is empty

def from_code(code: str | None, detail: str, params: Mapping[str, Any]) -> ArdError | None: ...   # None: unknown code
```

All classes are defined in `ard.core.errors`; modules that raise them re-export the ones named in their own interface (e.g. `ard.core.paths`, §3.1). `ArdError` objects survive pickling (checked by a test), because they cross the worker boundary (§6.1); a subclass must therefore keep the generic constructor.

| Base | Subclasses (`code`) | Defined in |
|---|---|---|
| `ConfigError` | `ConfigSaveFailed` (`config.save_failed`; `path`) | §2.4 |
| `PathError` | `InvalidRelPath` (`path.invalid`), `PathOutsideRoot` (`path.outside_root`) | §3.1 |
| `PlatformError` | `CudaLibsUnavailable` (`platform.cuda_libs`; defined, not raised yet: `prepare_cuda_libs` reports instead of raising and `detect_device` falls back; reserved for a CUDA session that fails after detection, §5.3) | §3.4 |
| `DbError` | `DbDiskFull` (`db.disk_full`), `DbBusy` (`db.busy`), `DbReadOnly` (`db.read_only`), `NotAnArdDatabase` (`db.not_ard`), `SchemaTooNew` (`db.schema_too_new`; `found`, `supported`), `EmbeddingMismatch` (`db.embedding_mismatch`; `local`, `other`), `CorruptDatabase` (`db.corrupt`), `DbLocked` (`db.locked`; `path`), `StalePlan` (`db.stale_plan`), `InvalidTransition` (`db.invalid_transition`; `recording_id`, `status`) | §4.7 |
| `ModelError` | `ModelMissing` (`model.missing`; `role`), `PackInvalid` (`model.pack_invalid`), `ModelInitFailed` (`model.init_failed`) | §5.2, §5.3, §5.4 |
| `ModeError` | `WrongMode` (`mode.wrong`), `PreflightFailed` (`mode.preflight_failed`; `reasons`: list of str) | §5.3 |
| `IngestError` | `InsufficientMemory` (`ingest.insufficient_memory`; `needed_mb`, `available_mb`), `IngestCancelled` (`ingest.cancelled`), `AudioDecodeFailed` (`ingest.audio_decode`), `OutOfMemory` (`ingest.out_of_memory`), `AsrFailed` (`ingest.asr`), `EmbeddingFailed` (`ingest.embedding`), `GpuFailure` (`ingest.gpu_failure`), `WorkerCrashed` (`ingest.worker_crashed`; `exit_code`), `FileChanged` (`ingest.file_changed`), `SourceFileUnavailable` (`ingest.source_file`), `SourceFolderUnavailable` (`ingest.source_folder`), `ScanCancelled` (`ingest.scan_cancelled`) | §6 |

Codes match `^[a-z]+\.[a-z_]+$` and are unique. Names after the code are the message params.

- `InvalidRelPath` and `PathOutsideRoot` also derive from `ValueError`, so callers of §3.1 can catch them as ordinary invalid-argument errors.
- Inside the worker process, `IngestError`s for one recording end as `RecordingFailed`, with `mark_error` unless the failure is temporary (§6.4), and the stage continues with the next recording. An `InvalidTransition` from a stage write (also from that `mark_error`) means the recording was reset, replaced or deleted meanwhile: it ends as `RecordingFailed` only, and the stage continues. Which errors end the whole stage is in §6.4.
- Every `code` must have a message in `ard.ui.strings`. `tests/unit/test_errors.py` checks that every leaf `ArdError` subclass has a well-formed, unique `code` with a matching string whose placeholders are only that error's params.

### 9.2 User-facing messages `[in progress]`

Implemented: `ERROR_GENERIC`, `ERROR_MESSAGES`, `error_message` and `failure_message` (a stored `Failure`, §6.4) (`src/ard/ui/strings.py`). Missing: the GUI presentation („Szczegóły”, „Kopiuj”, status bar or dialog), M5.

```python
# ard.ui.strings
ERROR_GENERIC: str                     # for an unknown code
ERROR_MESSAGES: dict[str, str]         # code -> Polish template with str.format placeholders
def error_message(err: ArdError) -> str: ...
def failure_message(failure: Failure) -> str: ...   # the same template rules; generic without a known code
```

- `error_message` formats the template with `err.params`; list and tuple values are joined with `"; "`. It never raises: a missing placeholder value gives the unformatted template, an unknown code gives `ERROR_GENERIC`.

- The GUI shows the Polish message for `code`, formatted with `params`. The English `detail` and the traceback go into a collapsed „Szczegóły” (*Details*) section with a „Kopiuj” (*Copy*) button.
- Errors that do not stop work (e.g. an issue loaded from `config.toml`, a VRAM warning) go to the status bar or to a non-modal notification. Errors that need a decision use a dialog. The `PromptRequired` events of `ModeManager` (§5.3) are always dialogs.

### 9.3 Logging (`logs.py`) `[in progress]`

Implemented: the worker's side (M2 S10), `setup_logging` and `ard.log` (M2 S11; called by the CLI). Missing: the call in the GUI process and the level switch (M5).

```python
def setup_logging(*, level: int | None = None) -> bool: ...          # GUI process and CLI; False: no log file

WORKER_LOGS_KEPT = 5
def configured_level() -> int: ...                                   # ARD_LOG=debug -> DEBUG, else INFO
def worker_log_path(pid: int) -> Path: ...                           # logs_dir() / "worker-<pid>.log"
def start_worker_logging(send: Callable[[int, str, str], None]) -> None: ...   # inside the worker
def capture_stderr(path: Path) -> bool: ...                          # inside the worker; False: not possible
def tidy_worker_logs(pid: int) -> None: ...                          # in the parent, after the worker exited
```

- **One log file** per installation: `appdirs.logs_dir() / "ard.log"`, UTF-8, a `RotatingFileHandler` (5 MiB, `LOG_FILES = 5` with the current one). Line format: `2026-11-28T14:03:11.123Z LEVEL process logger: message`.
- **`setup_logging`** replaces the handler it installed earlier, so it can be called again. It never ends the app: without a writable folder it returns `False` and nothing is logged to a file; when the file cannot be rotated (on Windows another process of the app has it open), logging goes on in the same file. The current file is first moved aside to `ard.log.rotating`, so failed rotations push out no older file; a file left aside by a killed process is taken over by the next rotation. A file that another process has rotated already is only opened again. Errors of the file cost log records, nothing is printed. It adds no console output.
- **Level:** `INFO` by default. `DEBUG` is enabled by `ARD_LOG=debug`, or by the „Pomoc → Diagnostyka” switch until the next restart. Third-party loggers (`onnxruntime`, `faster_whisper`, `PIL`, …) are capped at `WARNING`, except in `DEBUG` mode.
- **Worker process:**
  - Python log records are forwarded through the worker's channel (the `Log` message, §6.1) and written by the parent process under the same logger name with `processName` `ard-worker`, so only one process writes `ard.log`.
  - The worker's `stderr` is redirected at the OS level (file descriptor 2) to `logs/worker-<pid>.log`, to capture output from native libraries (CUDA, CTranslate2) when they crash. `faulthandler` writes there too. After the process has exited, the parent deletes its log when it is empty and keeps the 5 newest. Neither a missing folder nor a locked file stops indexing.
- **Content: no restrictions** (the user's decision). Logs may contain paths, query texts and transcript fragments, which helps debugging quality problems. The Diagnostics report says so next to its "Copy" button, so the client knows the report contains their data.
- What is logged at `INFO`:
  - application start (version, OS, device report);
  - mode transitions;
  - start and end of every indexing stage and recording, with durations;
  - imports, exports and migrations;
  - every `ArdError`.

  At `DEBUG` additionally: queries with timings per retrieval step, ASR batch sizes, VRAM readings.

### 9.4 Unexpected errors `[in progress]`

Implemented: the worker process (M2 S10). Missing: the GUI process and the `ModeManager` thread (M5/M6).

- **GUI process:**
  - `sys.excepthook` and `threading.excepthook` are replaced, and Qt messages are routed to logging via `qInstallMessageHandler`.
  - An unhandled exception:
    1. is logged with its traceback and written to `logs/crash-<YYYYMMDD-HHMMSS>.log`, together with the diagnostic report;
    2. if indexing is running, triggers `ModeManager.interrupt("now")`, so the app returns to search mode;
    3. shows the dialog „Wystąpił nieoczekiwany błąd” (*An unexpected error occurred*) with „Kopiuj raport” (*Copy report*).
  - **The application keeps running.**
- **`ModeManager` internal thread:** an unhandled exception becomes an `Error` event, and the manager moves to the safest reachable state: release everything, then `LOADING_RETRIEVAL`, or `IDLE` if that fails.
- **Worker process:** an unhandled exception is sent as a `Log` message at `CRITICAL` with the traceback, and the process exits with code 1. `StageRunner` (§6.1) treats a non-zero exit code (or death by a signal) like an interruption: the current recording keeps its previous status (HLD §2.2) and the process is started again. If the same recording makes the worker die twice in one run, it is marked `error` (`ingest.worker_crashed`), or keeps its status when the system killed the process for lack of memory, so one bad file cannot block the whole queue. A crash while the models are first loaded, or of three recordings in a row, ends the stage instead (§6.1).

### 9.5 Diagnostic report (`diagnostics.py`) `[design]`

```python
def build_report(*, device: DeviceReport, registry: ModelRegistry, db_path: Path | None,
                 log_tail_lines: int = 200) -> str: ...      # Markdown text
```

The report, shown in „Pomoc → Diagnostyka” and attached to crash files, contains:
- app version and build;
- OS and Python version;
- device report: GPU, driver, free VRAM, loaded CUDA libraries, ONNX Runtime providers;
- model pack version and the result of the last `check()`;
- database: path, `schema_version`, `embedding_model`, number of recordings per status, file size;
- source folder: path and the result of `check_sample`;
- configuration issues;
- the last 200 lines of `ard.log`.

The „Pełna weryfikacja modeli” (*Full model verification*) button runs `registry.check(full=True)` in the background and appends the result.

## 10. Tests `[in progress]`

Exists: the directory layout, the pytest configuration (§10.1), the `ard_home` fixture, the platform-marker hook, unit tests from M1 (`tests/unit/test_errors.py`, `test_appdirs.py`, `test_paths_rel.py` and `test_paths_names.py` (both with Hypothesis property tests), `test_paths_root.py`, `test_paths_structure.py`, `test_platform.py`, `test_config_validate.py` (with a Hypothesis property test that `validate` never raises), `test_config_load.py` (with a Hypothesis property test that `load_config` never raises on arbitrary file content), `test_config_save.py` (with a Hypothesis property test that `save_config` then `load_config` round-trips valid configs), `test_config_store.py`, `test_db_open.py`, `test_db_schema.py`, `test_db_migrations.py` (the migration runner, with fake steps injected with monkeypatch on a schema-1 database built from the stored fixture), `test_db_migration_v0002.py` (steps after v0002 held back by setting `CURRENT_SCHEMA_VERSION` to 2; migration v0002 on the stored schema-1 fixture: columns, unchanged old rows, FTS and vectors still searchable, legacy `chunking_params`, `meta.chunking_version` removed, an interrupted step leaving schema 1 intact, the `open_db` backup, a chain test over every stored fixture), `test_db_migration_v0003.py` (migration v0003 on the stored schema-2 fixture: FTS recreated with `remove_diacritics 2`, external content kept, the rebuilt index passes the integrity check, data and `text_stem` unchanged, queries without diacritics find fixture chunks, an interrupted step leaving schema 2 intact, the `open_db` backup), `test_text_normalize.py`, `test_text_lemma.py` (real `morfeusz2`, synthetic words), `test_chunking.py` (`params_json`, every closing rule, hard limits with a word-based token counter, overlap, splitting of long segments, the short last chunk of ADR-0031, a pinned example, `make_context`, a Hypothesis property that chunks stay within the hard limits and cover every spoken segment, `chunk_report`), `test_onnx_embedder.py` (`OnnxEmbedder` on real ONNX Runtime CPU EP and `tokenizers` with the tiny fixture model, §10.2: pinned fixture hashes, missing/corrupt files, dimension check, `count_tokens`, a numpy reference of the CLS vector independent of batch size, order and padding, `MAX_LENGTH` limit with the query prefix counted, cancellation before every batch, out-of-memory halving with ONNX Runtime exception classes, `GpuFailure` and CPU error propagation, `is_out_of_memory`, `close`, the CPU batch size, non-finite output, the pad token check, the silent CUDA fallback, a non-ASCII path), `test_fakes_embedder.py` (`FakeEmbedder` keeps the `Embedder` contract), `test_pipeline_transcription.py` and `test_pipeline_embedding.py` (stages A and B on a real database and small WAV files with `FakeASR` and `FakeEmbedder`, through `Lab` in `tests/stages.py`, which checks the message order of every run: cancellation at every checkpoint, resuming, every error class of §6.4, recordings in parts, pickling), `test_db_failures.py` (the stored reason, `load_failure` never raises), `test_worker.py` (`run_stage` in the pytest process with a recording connection, exit code 1 in a real process, `ModelLoader` with fake detection, registry and engines), `test_ingest_job.py` (`plan_job`: every category, sessions, refusals before anything is written), `test_ingest_quality.py` (`index_quality`, `list_chunks`), `test_ingest_script_text.py` and `test_ingest_script_align.py` (`clean_pages`, `split_passages` and `passage_terms` with concrete cases, `split_passages` also with Hypothesis properties (every word kept in order, no cut inside a sentence, page of the first word, length bounds); `read_script` on TXT files and on small PDFs made with pypdfium2 in `tests/pdfdata.py`, ASCII only because its standard font has no Polish letters; `align` with real `morfeusz2` on invented passages: order, off-topic windows, jumps back and forward, smoothing, `after`, slide text deciding ambiguous speech, inflected forms, ties, cancellation, and Hypothesis properties: one valid entry per window, determinism, blank slide text equal to none, the fast path search equal to a plain dense Viterbi; `read_script` also with Windows-1250 text, `MAX_BYTES`, soft hyphens and control characters), `test_logs_setup.py` (`setup_logging`: format, levels, rotation that fails), `test_cli_ingest.py`, `test_cli_rechunk.py`, `test_cli_status.py` and `test_cli_main.py` (the commands from real argument lists with the fake runner of `tests/clilab.py`: exit codes, database state, Ctrl+C, output escaping), `test_logs_worker.py` (level, forwarding, third-party loggers, `stderr` capture, old worker logs), `test_db_errors_map.py` (`db_errors()` on real SQLite failures), `test_config_chunking.py` (`[chunking]` ranges, the cross-key rule, saving and `ConfigStore.update`), `test_scan.py` (small synthetic files and sparse 16–17 MiB files in `tmp_path`; the fingerprint against an independent reference; every scan category; NFC/NFD twins on Linux only, unreadable files and unlisted folders only as non-root outside Windows, case collisions only on case-sensitive file systems; names with a backslash, a newline or invalid UTF-8; a stale report applied after indexing; a reused `RootFolder`), `test_audio.py` (real PyAV on generated media from `tests/media.py`, fast suite: formats, downmix and resampling, missing index, drift, memory check and buffer growth through injected `available_memory` and `FakePlatform.memory`, a header claiming hours, `MemoryError` mapping, cancellation, bad and truncated files, a non-ASCII file name, `PermissionError` propagating, source unchanged and no files written), `test_audio_parts.py` (`AudioReader` with small `PartLimits`: one part or several, the joined parts equal to the whole recording (with a Hypothesis property), cuts in silent gaps and without silence, equal parts, wrong headers in both directions, growth refused, `media`, cancellation, the file released on close), `test_asr.py` (`FakeASR`: `transcribe_parts` with shifted times, the filter across a cut, out-of-memory in a later part, errors of the parts iterator unchanged, no finished part kept in memory; every filter rule and its boundaries, sanitizing with a Hypothesis property that the output always passes the repository checks, cancellation per segment, batch halving on out-of-memory (CTranslate2, cuBLAS, cuDNN messages), the engine generator closed after cancel and every attempt, `GpuFailure`/`AsrFailed`/`OutOfMemory` for every error kind, long segments opening with a credit phrase kept), `test_db_transaction.py`, `test_db_backups.py`, `test_db_lock.py` (real OS locks via `platform.current()`; symlink cases skip where symlinks are unavailable), `test_db_repo_reads.py`, `test_db_repo_writes.py`, `test_db_repo_index.py`, `test_db_repo_versions.py` and `test_db_repo_file_info.py` (`refresh_file_info` in every status, derived data kept; a real database; the schema-2 columns written by the stage writes and cleared by the resets, `chunking_summary`; KNN through `chunks_vec`; stage B rows inserted by raw SQL through `tests/dbdata.py`; every transition, nothing written on `InvalidTransition`, `ValueError` or a failure injected by a trigger), `test_models_device.py` (`FakeGpuProbe`, `FakeClock` and `FakePlatform.cuda_report`; the `NvmlProbe` tests replace the pynvml functions, so no real NVML call is made), `test_models_registry.py` (synthetic packs in `tmp_path` with small files and their SHA-256; symlink cases skip where symlinks are unavailable), `test_selftest.py` (fake checks; the `lemmatizer` check runs real `morfeusz2`; one `slow` test runs the real self-test)), `tests/integration/test_db_portable.py` with `tests/portable_db.py` (a database built through the public repository API with NFD-written Polish paths; a same-OS round trip always runs, the cross-OS build and open only with `ARD_PORTABLE_DB_OUT` / `ARD_PORTABLE_DB` set, §10.6), the first integration test `tests/integration/test_supervisor.py` (`StageRunner` with real spawned processes and the fakes of `tests/workers.py`: both stages, interruption and escalation, every crash rule of §6.1, a process dying inside a message, a worker whose parent is killed), `tests/integration/test_cli.py` (the commands with real workers; real `SIGINT` on Linux), `tests/integration/test_db_lock_processes.py` (a spawned child holds `lock_db`; the parent gets `DbLocked` with the database path, and can lock again after the child closes the lock or is killed, retrying for up to 5 s because Windows releases a killed holder late), the `fake_platform` fixture, `FakePlatform`, `FakeGpuProbe` and `FakeClock` (§10.2, §10.3), the `tests/dbdata.py` helpers and the stored schema fixtures `tests/fixtures/db/schema_v1.sql`, `schema_v2.sql`, `schema_v3.sql` (§10.2), `tests/integration/test_script_dataset.py` (`read_script` and `align` on a session script of the published test set, with `ARD_TEST_DATASET`), `tests/integration/test_text_fts.py` (lemmatized `text_stem` with the schema-3 tokenizer on a fresh database: inflected forms, queries without diacritics, `ł` folding, bound `MATCH` expressions), the CI workflow (§10.6) and the release workflows (§10.7). Missing: the other fixtures (§10.2, including `db` and `fake_clock`), the other fakes (§10.3) and the media manifest (§10.5).

Tests cover the meaningful parts of the project (ADR-0012): pure logic, the DB layer, the cross-cutting invariants, GUI state mapping, security-relevant input handling and bug fixes. Those parts follow **TDD**: test first, then implementation. Scaffolding, thin library wrappers, widget layout, spikes, packaging and `tools/` have no tests. The process is described by the skill `.claude/skills/tdd/SKILL.md`.

- **Layout:**
  - `tests/unit/` (pure logic, and single-module tests on real files in `tmp_path`, e.g. the DB layer, and the pipeline stages with fakes);
  - `tests/integration/` (multi-module DB flows, cross-process locking, worker process + IPC, export/import, CLI);
  - `tests/gpu/` (real models; e.g. `test_whisper_engine.py`: `WhisperEngine` on `ARD_TEST_WHISPER_DIR` and the speech file `ARD_TEST_SPEECH`, structure only, skipped when unset; `test_onnx_embedder_gpu.py`: `OnnxEmbedder` on CUDA with `ARD_TEST_EMBEDDING_DIR`: output shape and normalization, CUDA vs CPU cosine ≥ 0.9999, a query ranks its synthetic topic passage first, padding does not change a short passage; load time, throughput and peak VRAM printed (`-s`), never asserted). The GPU tests first call `platform.current().prepare_cuda_libs()`, as `detect_device` does in the app, and skips when the libraries cannot be loaded.
  - `tests/platform/` (platform tests that need the real OS; the pure logic and the native lock tests of `ard.core.platform` are in `tests/unit/test_platform.py`);
  - `tests/fixtures/` (small assets; larger media generated with PyAV).
- **pytest markers:**
  - `slow`: e.g. the interruption "chaos" test;
  - `models`: requires the model pack;
  - `gpu`: requires CUDA;
  - `media`: requires real recordings (`ARD_TEST_MEDIA`);
  - `windows_only` / `linux_only`.

  The default run excludes `slow`, `models`, `gpu` and `media`.
- **Fakes** (`tests/fakes.py`):
  - `FakeASR`;
  - `FakeEmbedder`: deterministic vectors from tokens;
  - `FakeReranker`: token overlap;
  - `FakeModelLoader`: records load/unload and verifies mode exclusivity.
- **Rules:** real SQLite in `tmp_path` (no mocking of the database or file system), no network (`pytest-socket --disable-socket`), determinism (seeds, no `sleep` for synchronization; cross-process tests may poll with a short interval up to a fixed deadline).
- **Invariant tests:**
  - mode exclusivity (HLD §2.1);
  - interruption at every checkpoint + the "chaos" test (HLD §2.2);
  - database consistency;
  - path portability (HLD §4.2);
  - the merge table (HLD §6.6);
  - AVI handling (HLD §6.7).
- Quality (Recall@10, MRR, WER) is measured by `tools/eval`, not by the fast suite.

### 10.1 Test dependencies and configuration `[implemented]`

These are development-only dependencies, never bundled in the installer:
- `pytest`;
- `pytest-socket`;
- `pytest-timeout`;
- `pytest-qt`;
- `pytest-cov`;
- `hypothesis`.

`pyproject.toml`:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--disable-socket --allow-unix-socket -m 'not slow and not models and not gpu and not media' --strict-markers"
timeout = 60
markers = [
  "slow: long-running (chaos interruption, multi-recording pipeline)",
  "models: needs the real model pack (ARD_MODELS_DIR)",
  "gpu: needs CUDA",
  "media: needs real recordings (ARD_TEST_MEDIA)",
  "windows_only", "linux_only",
]
```

- `--allow-unix-socket` is needed for `multiprocessing` and `QLocalServer` on Linux. On Windows, `QLocalServer` uses named pipes, which `pytest-socket` does not block.
- An autouse fixture sets `ARD_HOME` to a fresh `tmp_path` (§2.1), so no test ever touches the real configuration, models or database.
- `tests/conftest.py` skips `windows_only` tests outside Windows and `linux_only` tests outside Linux (`pytest_collection_modifyitems`).
- `hypothesis` runs with the profile `ci` (`derandomize=True`, no deadline) when `HYPOTHESIS_PROFILE=ci`, which the CI workflow sets, so property tests are deterministic.
- Coverage (`[tool.coverage]` in `pyproject.toml`): `relative_files = true`, `source = ["ard"]`, and `[tool.coverage.paths]` maps the Linux and Windows paths to `src/ard`, so the two runners' data can be combined.

### 10.2 Shared fixtures (`tests/conftest.py`, `tests/dbdata.py`, `tests/media.py`, `tests/stages.py`, `tests/clilab.py`, `tests/rootfs.py`, `tests/pdfdata.py`) `[in progress]`

Exists: `ard_home`, `fake_platform`, `worker_process_state` (M2 S10), `tests/dbdata.py` (including `build_schema_db`, which replaces the planned `schema_fixture`), `tests/portable_db.py` (§10), `tests/media.py` (M2 S5), `tests/stages.py` (M2 S9) and `tests/clilab.py` (M2 S11), `tests/pdfdata.py` (M2 S16). Missing: `db`, `make_root` (`tests/rootfs.py`), `fake_clock`.

| Fixture / helper | Provides |
|---|---|
| `ard_home` (autouse) | Isolated `ARD_HOME` in `tmp_path` |
| `db` | A freshly created database (`open_db(create=True)`) with `meta` filled for `FakeEmbedder` (dimension 1024) |
| `make_root(tmp_path, layout)` | Builds a source folder from a dict, e.g. `{"Session_1": ["a.avi", "sub/b.mp4"], "loose.avi": None}`. Files are created by `media.py`, so they are valid media unless marked `"broken"` |
| `tests/media.py` | PyAV generators into `tmp_path`: `write_media(path, seconds, *, acodec, vcodec, fmt, rate, freqs, vbr, video_seconds, signal)`, `tone_avi(path, seconds, *, vcodec, acodec, vbr, rate, freqs, video_seconds)`, `avi_pcm`, `mp4_aac`, `audio_only(path, seconds, codec, *, rate, freqs)` (container from the suffix), `gap_wav` (16-bit PCM with quieter gaps `(start_s, end_s, gain)`), `live_mkv` (no length in the header), `video_only`, `random_bytes`; the signals `tone_signal`, `gap_signal`; byte edits `strip_index`, `truncate`, `set_avi_header_length`; oracles `audio_packet_count`, `header_duration_s`, `sha256`, `has_encoder`, `is_open` (this process holds the file open) |
| `tests/stages.py` | `Lab(base)`: a source folder with small WAV files and a real database; builds the `IngestJob`, runs `run_transcription` / `run_embedding` with the fakes and keeps the messages. `check_protocol` checks the message order of every run (§6.1, §6.5); `assert_clean` checks that an error keeps no frames. `check_protocol(supervised=True)` is for `StageRunner`: errors are compared by value and a recording may start again after a restart |
| `tests/clilab.py` | `CliLab`: a source folder, a database, a fake model pack and captured output; runs a command from its argument list with `FakeRunner`, which runs the real stages in the pytest process, and presses Ctrl+C (`press`). `cli_lab` restores the SIGINT handler and the logging |
| `tests/pdfdata.py` | `make_pdf(path, pages)`: a small PDF written with pypdfium2, one page per item, one Helvetica text object per line; a page with no lines has no text layer (like a scan); non-ASCII lines are a `ValueError` (the standard font has no Polish letters). `pdf_page_texts(path)`: the text layer per page, for test preconditions. Nothing is committed |
| `worker_process_state` | Restores what `run_stage` and the worker logging change in the pytest process (SIGINT handler, file descriptor 2, root logger, `HF_HUB_OFFLINE`) |
| `fake_platform` | A `FakePlatform` (§10.3) set as `platform._instance`, so `platform.current()` returns it; the previous instance is restored afterwards. Used by the config tests (`atomic_replace`) and the DB lock tests (`lock_file`), later by `ModeManager` and import tests |
| `dbdata` (`tests/dbdata.py`) | Raw-SQL helpers for database tests: `insert_chunks` (chunks, FTS rows and 1024-dim vectors without the repository), `unit_vectors`, `write_index_meta`, `meta_rows`, `fill_versions` (the schema-2 columns by raw SQL), `insert_segments`, `force_status`, `fill_stage_results`, counts, `check_fts_integrity` (`INSERT INTO chunks_fts(chunks_fts, rank) VALUES('integrity-check', 1)`: the form that compares an external-content index with `chunks`) and a `snapshot` of every table except `meta`. Stored schema fixtures: `FIXTURES_DB` (`tests/fixtures/db/`), `fixture_versions()` and `build_schema_db(path, version=1, *, data=True)` (a database file from the stored fixture on a plain connection with sqlite-vec loaded, not migrated; `data=False` keeps only the DDL and the `meta` rows). The repository tests use a local `conn` fixture until `db` exists |
| `fake_clock` | A `FakeClock` (§10.3) for timeouts in `ModeManager` (no real waiting) |
| `build_schema_db(path, version, *, data)` (`tests/dbdata.py`) | Loads `tests/fixtures/db/schema_v<N>.sql` into a new database file without migrating it (the `db-migration` skill). A helper, not a pytest fixture |

The tiny embedding model `tests/fixtures/models/tiny_embedder/` (`model.onnx` 2.4 KB, `tokenizer.json` 3 KB; committed, SHA-256 pinned in `test_onnx_embedder.py`) is written by `tests/fixtures/models/make_tiny_embedder.py` (`uv run --group spike python -I …`, byte-for-byte reproducible): a 56-word `WordLevel` tokenizer (`WhitespaceSplit`, `<s> $A </s>`) and a graph whose every position holds the mask-weighted mean of a fixed 56×8 table, so the fast suite runs real ONNX Runtime (CPU EP) and `tokenizers` and padding errors change the result.

Generated media are created in `tmp_path` (or a session-scoped cache directory) and **never committed** (`.gitignore` allows only explicit tiny assets in `tests/fixtures/`).

### 10.3 Fakes (`tests/fakes.py`) `[in progress]`

Exists: `FakePlatform` (with `ReplaceCall`), `FakeGpuProbe`, `FakeClock`, `FakeASR` (M2 S6), `FakeEmbedder` (M2 S8), the helpers `CountingFlag` (a cancel flag set after n checks), `StateFlag` (set while a condition holds) and `MemorySequence` (scripted `available_memory`). Missing: `FakeReranker`, `FakeModelLoader`. The fakes of the worker process are in `tests/workers.py`.

| Fake | Contract |
|---|---|
| `FakeASR` | Implements `AsrEngine` (§6.2 "ASR"). Yields scripted `RawSegment`s for any samples. Fields: `script`, `name` (default `fake-asr/cuda/float16`), `device`; `oom_at_batch_size` + `oom_after` (a CUDA out-of-memory `RuntimeError`, message `CUDA_OOM_MESSAGE`, at or above that batch size after that many segments, ADR-0004); `error` + `error_after`; `calls` (`AsrCall(batch_size, hotwords, initial_prompt, samples_len)`) and `yielded`; `closed` counts generators whose `finally` ran (closed or finished); `scripts` gives one script per engine call (retries included), `oom_from_call` and `error_from_call` start the failure at a later call; `on_call(index, samples)` runs at the start of every call |
| `FakeEmbedder` | Implements `Embedder` (§5.4): `name` `"fake-embedder"`, `dim` 1024, `device` `"cpu"`; `count_tokens` = words + 2; `embed_query` / `embed_passages` return L2-normalized vectors: the sum of BLAKE2b-hashed one-hot vectors of the casefolded `\w+` tokens, so texts sharing words are similar (an empty text gives a zero vector; `embed_query` adds no prefix). Honours `batch_size` and the cancel flag (checked before every batch), rejects texts over `FAKE_MAX_LENGTH` (512, mirrors `MAX_LENGTH`) tokens with `ValueError`, `batch_size=None` means its `batch_size` (16), records `calls` (`EmbedCall`) and `batches`, and raises after `close()` (`closed`). `oom_at_batch_size` halves the batch size like the real embedder (`GpuFailure` at 1), `nan_for` gives a NaN vector for texts containing it, `on_call(index, texts)` runs at the start of every `embed_passages` call. Fully deterministic |
| `FakeReranker` | Scores by the share of query terms present in the passage |
| `FakeModelLoader` | Implements `RetrievalLoader` and the worker's model loading. It records every load and unload with a timestamp and mode, and exposes `loaded_now()` and `max_concurrent()`. Tests assert that it never holds an ingestion model and a retrieval model at the same time, and never Whisper and the embedding model together |
| `FakeGpuProbe` | Implements `GpuProbe` (§5.1). `gpu_info()` returns the configured `info`; `free_mb()` steps through `free_values` (the last one repeats; an empty list gives `None`). Counts `gpu_info_calls` and `free_calls`; with a `clock`, records the virtual time of each `free_mb()` call in `free_call_times`. Also drives `free_vram_mb()` / `wait_for_vram()` for the low-VRAM prompt and the VRAM-not-released warning |
| `FakeClock` | Implements `Clock` (§5.1): `monotonic()` returns the virtual `now`; `sleep(s)` adds `s` to `now` and appends it to `sleeps`. No real waiting |
| `FakePlatform` | Implements `Platform` (§3.4). `atomic_replace` records a `ReplaceCall(src, dst, src_bytes)` (the content of `src` at call time) in `replace_calls`, then raises `fail_with` if set, or else really replaces `dst` with `src`. `prepare_cuda_libs` increments `cuda_calls` and returns `cuda_report` (default: an empty successful report), `system_dirs` returns `()`; `lock_file` appends the path to `lock_calls`, then raises `lock_fail_with` if set, or else opens (creating) the file and returns a `FileLock` on it without taking an OS lock. `available_memory()` increments `memory_calls` and returns `memory` (bytes, default `None` = unknown). Defined in `tests/fakes.py`, imported as `from fakes import …` (`tests/` has no `__init__.py`, so pytest puts it on `sys.path`) |
| `tests/workers.py` | Spawn-picklable helpers for `StageRunner` (§6.1): `FakeLoader` (the `ModelLoader` with `FakeASR` / `FakeEmbedder`, with a plan of crashes and waits per attempt, counted in a file of the test folder), and worker entry points, e.g. `stubborn`, which ignores `cancel` (the `terminate()` / `kill()` path); `EndlessLoader` (a transcription that only `cancel` ends) and `command_line` / `group_command_line` (process target: `ard <arguments>` with fake models, the second one as its own process group) and `SlowStart` (holds a worker that is still starting) for `tests/integration/test_cli.py` |

### 10.4 Interruption and timing `[in progress]`

Implemented: the worker process (`tests/integration/test_supervisor.py`, `tests/unit/test_worker.py`). Missing: `ModeManager` (M6) and the chaos test (M2 S13).

- **Cooperative interruption** (fakes, fast suite): for each checkpoint (switching, audio extraction, ASR, embedding, DB write), a test sets `cancel` in the pytest process (`test_pipeline_transcription.py`, `test_pipeline_embedding.py`), and one interruption during ASR uses a real worker (`test_supervisor.py`). Asserted:
  - the real worker exits on its own, far below the (raised) `terminate()` limit;
  - the interrupted recording keeps its status;
  - finished recordings are intact;
  - no file is left in the temporary folder or next to the source (audio is decoded into memory, ADR-0030);
  - `ModeManager` ends in `RETRIEVAL` (M6).
- **Hard interruption** (fast suite): `StageRunner` must end a worker that hangs while loading the model (`terminate()`, every OS) and `workers.stubborn`, which ignores `SIGTERM` (`kill()`, Linux only); the tests use shortened limits and the real clock.
- **Chaos test** (`slow`): 50 runs of a real worker process (with fakes inside) killed at random moments (seed fixed, printed on failure). After each run it asserts `PRAGMA integrity_check == "ok"`, no partially visible recording, matching chunk/FTS/vector counts per `done` recording, and no orphaned temp files after the next start.
- Timing assertions use **upper bounds only**, never exact durations, so slow CI runners do not cause false failures.

### 10.5 Real media and models `[design]`

- **`ARD_TEST_MEDIA`** points to a directory **outside the repository** with real recordings (client samples, Polish speech). Client files never enter git.
  - The repository contains only `tests/media_manifest.toml`: a neutral ID per file (`sample_01`, …), its SHA-256 and what it covers (codec, VBR, missing index, duration). It contains **no real file names** (HLD §8.6, ADR-0011).
  - The mapping from IDs to real file names is `media_map.toml` inside `ARD_TEST_MEDIA`, never in the repository.
  - `media` tests assert structural properties only (duration, timestamps, seeking, statuses), never transcript text, and their messages print IDs, not file names.
  - Tests marked `media` are skipped with a clear reason when the variable is not set, and fail when a listed file is missing or has a different checksum.
- **`ARD_MODELS_DIR`** points to an installed model pack for the `models` and `gpu` tests, which are skipped with a reason when it is not set.
- These tests run on the dev machine: before a milestone is closed (`milestone` skill) and before a release. They never run in CI.

- **`ARD_TEST_WHISPER_DIR`** (a faster-whisper model directory) and **`ARD_TEST_SPEECH`** (a synthetic or open-licensed speech file) are used by `tests/gpu/test_whisper_engine.py` (`gpu`, `models`) until the model pack exists (M7, then `ARD_MODELS_DIR`); skipped with a reason when unset, failed when the path is missing. Only structure is asserted.
- **`ARD_TEST_EMBEDDING_DIR`** (a directory with the embedding model's `model.onnx` and `tokenizer.json`) is used by `tests/gpu/test_onnx_embedder_gpu.py` (`gpu`, `models`, timeout 900 s) until the model pack exists (M7, then `ARD_MODELS_DIR`); skipped with a reason when unset, failed when the files are missing.

### 10.6 CI (GitHub Actions) `[implemented]`

`.github/workflows/ci.yml`, on every push and pull request. `permissions: contents: read`; third-party actions pinned to commit SHAs (`security` skill); `uv` pinned to the dev version; checkout without persisted credentials; a newer run cancels the older one on the same ref.

| Job | Runner | Steps |
|---|---|---|
| `test` | matrix `ubuntu-latest`, `windows-latest`; Python 3.12 (from `.python-version`) | Linux only: Qt system libraries (`libegl1`, `libgl1`, `libxkbcommon0`, `libxkbcommon-x11-0`, `libfontconfig1`, `libdbus-1-3`), needed by `pytest-qt` at startup; `uv sync --frozen`, `ruff check`, `ruff format --check`, `mypy`, `lint-imports` (import directions, §1), `pytest --cov=ard` (fast suite; `COVERAGE_FILE=.coverage.<os>`), `QT_QPA_PLATFORM=offscreen`, upload of the coverage file as an artifact (7 days); on Linux `ARD_PORTABLE_DB_OUT=<runner temp>/portable.db` makes `test_build_portable_db_for_other_os` build a database, uploaded as the `portable-db` artifact (7 days) |
| `portable-db` | `windows-latest`, after `test` | Downloads `portable-db` and runs `test_portable_db_from_other_os` with `ARD_PORTABLE_DB` pointing at it: a database built on Linux opens on Windows (schema, `sqlite-vec`, `meta` and the embedding check, NFC `rel_path` lookup, segments, FTS, KNN; HLD §4.2, §6.6). With the variable set, a missing file fails instead of skipping |
| `coverage` | `ubuntu-latest`, after `test` | `coverage combine` of both runners, full report, then `coverage report --fail-under=85 --include=<logic modules>`; **fails below 85 %** for the logic modules only (ADR-0012): `ard.core.config`, `ard.core.paths`, `ard.core.db`, `ard.core.text`, `ard.core.models.registry` (untrusted manifest), `ard.core.models.device`, `ard.core.models.mode_manager`, `ard.ingest.chunking`, `ard.ingest.glossary`, `ard.ingest.pipeline` and `ard.retrieval`. Everything else is reported but excluded from the threshold |

- Before `pytest`, the `test` job restores the synthetic lecture set (§13.4) from the cache (`.dataset`, key = hash of `tests/dataset.toml`, shared by both systems) or downloads it with `python -m tools.dataset fetch`, and sets `ARD_TEST_DATASET`.
- CI never downloads models and never needs a GPU. It only uses fakes, generated media and the synthetic lecture set.
- The uv cache is enabled. Timeouts: 30 min for `test`, 15 min for `coverage` and `portable-db`.
- `uv sync --frozen` also installs the CUDA wheels (no GPU is used); they are kept in the uv cache.

### 10.7 Release workflows (ADR-0009, ADR-0020) `[implemented]`

All files exist. `release-preview.yml` ran its `preview` job on a test PR into `main` (next version computed, missing „Co nowego” reported). Its `installers` job and `release.yml` run for the first time with the first real release (`docs/milestones/M1a.md`).


| Workflow | Trigger | Steps |
|---|---|---|
| `build-installers.yml` | `workflow_call` (inputs `version`, `ref`); `push` to any branch except `main` (tags never trigger it; the release builds from its tag) that changes `build/**`, `src/ard/__main__.py`, `src/ard/selftest.py`, `pyproject.toml`, `uv.lock` or the workflow itself (version `<current>.dev0+g<sha7>`) | A `version` job computes the version; then two jobs, `appimage` and `windows`, each: checkout of `ref`; the version is written with `uv version --frozen <version>`; `uv sync --frozen --no-default-groups --group build`; PyInstaller with `build/ard.spec`; the package (§11.2; Inno Setup 6 preinstalled on the runner); **smoke test**: `ard selftest` on the built package (§11.3); **size guard**: fail when the file is over 2 GiB (the GitHub Release asset limit); upload as an artifact (`appimage`, `windows-installer`; 14 days, no compression). `appimage` runs `build/linux/container_build.sh` in an `ubuntu:22.04` job container (oldest supported, HLD §8, ADR-0024), which runs the AppImage with `--appimage-extract-and-run` (no FUSE in the container). `windows` runs on `windows-latest`: silent per-user install, `ard-cli.exe --version`, (`/VERYSILENT /SUPPRESSMSGBOXES /CURRENTUSER`), `ard-cli.exe selftest` from the install folder, silent uninstall, then checks that a marker file placed in `%LOCALAPPDATA%\AudioRetrieval` before the install still exists |
| `release-preview.yml` | PR with base `main` | 1. `preview`: the PR head is checked out (full history and tags) as a local branch named `main` (python-semantic-release only versions `main`), then `uv run --only-group release semantic-release --noop version --print` gives the next version (empty or equal to the current one = no release). PSR's exit status is checked, so a PSR failure fails the job instead of looking like "no release".<br>2. If a release is due, fail when `src/ard/ui/whats_new/<version>.md` is missing.<br>3. `installers`: `build-installers.yml` with the version `<next>.dev0+pr<N>.g<sha7>` (PEP 440 local version; `<current>` when no release is due) |
| `release.yml` | push to `main` | 1. `release`: checkout of `main` with `RELEASE_TOKEN`, full history; `semantic-release version` (committer `github-actions[bot]`): bump, `docs/CHANGELOG.md`, commit `chore: release vX.Y.Z`, tag, push; and the GitHub Release with the changelog section (PSR's default VCS release, `GH_TOKEN` = `RELEASE_TOKEN`); no new commit = no release. `semantic-release publish` is not used (nothing to upload: `build_command` is empty). Outputs `released`, `tag`, `version`.<br>2. `installers` (if released): `build-installers.yml` with `ref` = the tag and `version` = `X.Y.Z`.<br>3. `attach`: downloads both artifacts and runs `gh release upload` (`GITHUB_TOKEN`, `contents: write`).<br>4. `sync-dev` (if released; depends only on `release`, so a failed installer build still brings the release commit to `dev`; retry `attach` with "Re-run failed jobs"): `git merge --ff-only main` into `dev`, falling back to a merge commit `chore: release vX.Y.Z merged into dev`; on a conflict the job fails. Pushed with `RELEASE_TOKEN` |

- If no release is due (only non-releasing commit types), `release` stops after step 1 and nothing is built.
- python-semantic-release comes from the `release` dependency group (§11.0), never bundled.
- Permissions: `contents: read` by default; `contents: write` only for the `attach` job (`release` and `sync-dev` push with `RELEASE_TOKEN`); third-party actions pinned to commit SHAs; downloaded build tools (`appimagetool` and the AppImage `type2-runtime`) pinned by version and SHA-256.
- **Repository settings:**
  - the **default branch is `dev`**: clones, new branches and new PRs target `dev` by default; only the release PR targets `main` explicitly (`--base main`);
  - `main` is protected (PR required; required checks `test (ubuntu-latest)`, `test (windows-latest)`, `preview`, `installers / appimage` and `installers / windows`; no direct pushes except the release token);
  - only "merge commit" is allowed for PRs into `main`;
  - `dev` requires `test (ubuntu-latest)` and `test (windows-latest)`.
- `.github/PULL_REQUEST_TEMPLATE/release.md` contains the release checklist from the `release` skill (§3 and §6 there); the release PR is opened with `--body-file` pointing at it. Other PRs get no template.

python-semantic-release configuration in `pyproject.toml`:

```toml
[tool.semantic_release]
version_toml = ["pyproject.toml:project.version"]
commit_message = "chore: release v{version}"
tag_format = "v{version}"
major_on_zero = false
allow_zero_version = true
build_command = ""                      # installers are built by separate jobs

[tool.semantic_release.branches.main]
match = "main"

[tool.semantic_release.changelog]
mode = "update"
insertion_flag = "<!-- version list -->"
exclude_commit_patterns = ['''^(docs|test|refactor|build|ci|chore|style)(\(.*\))?: ''']

[tool.semantic_release.changelog.default_templates]
changelog_file = "docs/CHANGELOG.md"

[tool.semantic_release.commit_parser_options]
parse_squash_commits = false
```

## 11. Build and packaging `[in progress]`

Exists: the project, dependencies and tool configuration (§11.0), the version lookup and the installer update settings (§11.1), packaging (§11.2) and the self-test (§11.3). Missing: `ard/compat.py` and „Co nowego” (§11.1), the model pack (§11.2).

### 11.0 Project and dependencies `[implemented]`

- `pyproject.toml` (hatchling, `src/` layout), Python `>=3.12,<3.13` (`.python-version`), lock file `uv.lock`. Entry point `ard = "ard.__main__:main"`.
- `ard.__main__.main(argv: list[str] | None = None) -> int` calls `multiprocessing.freeze_support()`, forces the `spawn` start method and sets `HF_HUB_OFFLINE=1` before dispatching the command: `gui` (default, §8.2), `selftest` (§11.3); `ingest`, `rechunk` and `status` run the commands of §6.6; `search`, `export` and `import` print `ard <command>: not implemented yet` to stderr and return 2. `--version` is described in §11.3. A unit test checks the order (freeze support, `spawn`, offline mode before dispatch).
- The CUDA 12 runtime comes from the `nvidia-*-cu12` wheels (`cuda-runtime`, `cublas`, `cudnn` 9, `cufft`, `curand`). `onnxruntime-gpu` is pinned to `>=1.26,<1.27`, the last PyPI build for CUDA 12 (1.27+ require CUDA 13; ADR-0016). The libraries must be loaded before a CUDA session is created: `platform.current().prepare_cuda_libs()` (§3.4). `detect_device` (§5.1) calls it when the GPU and driver qualify; the worker and the CLI call it this way, the GUI startup does not yet.
- `faster-whisper` depends on the CPU-only `onnxruntime`, which installs the same import package as `onnxruntime-gpu` and would overwrite it. It is removed with a uv override (`override-dependencies = ["onnxruntime; sys_platform == 'never'"]`); `onnxruntime-gpu` provides both the CUDA and the CPU execution providers.
- `[tool.uv] required-environments` lists Linux x86_64 and Windows AMD64, so the lock file only contains versions with wheels for both platforms. `nvidia-cublas-cu12` is held below 12.9.3 (12.9.3.x has no Windows wheel), so both platforms use the same CUDA libraries (HLD §8.2).
- Dependency groups (never bundled): `dev` (tests, `ruff`, `mypy`, `import-linter`; installed by default), `build` (`pyinstaller`, §11.2), `release` (`python-semantic-release`, §10.7), `eval` (§12), `dataset` (`piper-tts`, `scipy`, `fpdf2`; §13), `spike` (CPU `torch` from the PyTorch CPU index, `transformers`, `onnx`, `pyinstaller`; ONNX export uses `torch.onnx.export` directly; used by `spikes/` and the model pack builder).
- Tool configuration in `pyproject.toml`: pytest and coverage (§10.1), `ruff` (Markdown excluded), `mypy --strict` on `ard`, `import-linter` (§1, §12), python-semantic-release (§10.7).

### 11.1 Versions and compatibility (ADR-0008) `[in progress]`

Implemented: the version lookup (`importlib.metadata.version("ard")` in `ard.__main__` and `ard.selftest`) and the Inno Setup settings (`build/windows/ard.iss`). Missing: `ard/compat.py`, `src/ard/ui/whats_new/` and `WhatsNewDialog` (with the first release that has user-facing content).

- The single source of the app version is `version` in `pyproject.toml`, read at runtime with `importlib.metadata.version("ard")`. It is changed only by python-semantic-release on `main` (§10.7, ADR-0009).
- `ard/compat.py` declares:
  - `SUPPORTED_PACK = ">=2026.11,<2027"`, a version range checked by `ModelRegistry` (§5.2); an unsupported pack gives `IDLE` + the wizard;
  - `SCHEMA_VERSION`, the database schema this version writes (§4).
- **What's new:** Polish texts in `src/ard/ui/whats_new/<version>.md` (GUI content, R10), bundled into the package.
  - On start, if `ui.last_seen_version` (§2.2) is older than the running version, `WhatsNewDialog` shows every release text newer than `last_seen_version`, then stores the current version.
  - A first install (no `last_seen_version`) shows nothing.
- **Inno Setup:** a fixed `AppId` (`{65DEB03A-A761-4F3F-A3D2-F609F27719A9}`, never changed), `UsePreviousAppDir=yes`, and `CloseApplications=yes` so a running instance is closed before files are replaced. User data directories are never touched by the installer or the uninstaller.

### 11.2 Packaging `[in progress]`

PyInstaller `onedir` builds on each OS, then one package per OS. Build tools are in the `build` dependency group (`pyinstaller`), never bundled. Exists: `build/ard.spec`, `build/ard_entry.py`, the icons, the AppImage and Inno Setup scripts. Missing: the model pack.

Build from the repository root: `uv run --group build pyinstaller build/ard.spec --noconfirm --workpath build/.work --distpath dist` (output `dist/ard/`).

- **`build/ard.spec`** (shared, per-OS branches; entry script `build/ard_entry.py` calls `ard.__main__.main()`):
  - binaries added explicitly, as found in M0: the `lib/` (Linux) or `bin/` (Windows) folders of the `nvidia-*-cu12` namespace packages (`cuda_runtime`, `nvjitlink`, `cublas`, `cufft`, `curand`, `cuda_nvrtc`, `cudnn`), `collect_dynamic_libs` of `ctranslate2` and `onnxruntime`, `sqlite_vec/vec0.*`;
  - `copy_metadata("ard")`, so `importlib.metadata.version("ard")` works frozen (§11.1); `collect_data_files("faster_whisper")`; `collect_data_files("wordfreq")` (its word lists, for `ingest/script.py`);
  - `excludes`: the dev-only libraries (`torch`, `transformers`, `onnx`, `mlflow`, `ranx`, `jiwer`, `ollama`, `pytest`, `hypothesis`, `mypy`), `tkinter`, `scipy`, `pyarrow`, `numba`, `pandas`, `matplotlib`, `IPython`, and the Qt modules the app does not use (`QtWebEngine*`, `QtWebChannel`, `QtWebSockets`, `Qt3D*`, `QtQuick3D`, `QtPdf*`, `QtCharts`, `QtDataVisualization`, `QtGraphs*`, `QtDesigner`, `QtHelp`, `QtBluetooth`, `QtNfc`, `QtPositioning`, `QtLocation`, `QtSensors`, `QtSerialPort`, `QtRemoteObjects`, `QtScxml`, `QtSql`, `QtTest`, `QtTextToSpeech`, `QtSpatialAudio`, `QtHttpServer`);
  - `hiddenimports`: `ard.selftest`, `ard.ui.main_window` (imported lazily by `__main__`), `sqlite_vec`, `ctranslate2`, `pynvml`, `onnxruntime`, `faster_whisper`, `av`, `morfeusz2`, `_morfeusz2`, `ard.core.text.lemma`, `wordfreq`, `pypdfium2`, `ard.ingest.script` (Morfeusz, wordfreq and pypdfium2 are imported lazily; its native library comes in through binary dependency analysis);
  - Linux: one executable `ard`. Windows: two executables in one folder, `ARD.exe` (windowed, no console; the GUI) and `ard-cli.exe` (console; `selftest` and the CLI), sharing the same libraries; both with `build/icons/ard.ico`.
  - Icons: `build/icons/ard.png` (256×256) and `ard.ico`, an original design drawn with Qt by `build/icons/make_icons.py` (no third-party artwork).
  - Size (Linux, 2026-12-07): `dist/ard/` 3.6 GB, of which the CUDA libraries are 2.7 GB (cuDNN 1.1 GB, cuBLAS 0.8 GB) and ONNX Runtime's CUDA provider 0.4 GB; a `tar` of it compresses to ~1.5 GiB (zstd -19 or xz -6), under the 2 GiB release asset limit.
- **AppImage** (`build/linux/`):
  - `build_appimage.sh <version>` copies `dist/ard/` into `AppDir/usr/lib/ard/`, adds `AppRun` (runs `usr/lib/ard/ard "$@"`), `ard.desktop`, `ard.png` and `.DirIcon`, and runs `appimagetool` with `--no-appstream`, zstd level 19 with 1 MiB squashfs blocks (~1.7 GiB instead of ~1.8 GiB with the defaults; zstd keeps the start fast, xz would slow the loading of the CUDA libraries) and an explicit `--runtime-file` (static type 2 runtime, so no `libfuse2` is needed). Both tools are pinned by version and SHA-256 (`appimagetool` 1.9.1, `type2-runtime` 20251108), downloaded over HTTPS into `build/.work/appimage-tools/` and verified; `appimagetool` runs with `APPIMAGE_EXTRACT_AND_RUN=1` (no FUSE in containers). Output `dist/ARD-<version>-x86_64.AppImage`.
  - `container_build.sh <version>` runs inside `ubuntu:22.04` (glibc 2.35; the minimum is glibc 2.34, ADR-0024): installs `binutils` (PyInstaller's library analysis) and the desktop libraries Qt and QtMultimedia link against (GL, xkbcommon, fontconfig, D-Bus, GLib, PulseAudio), `uv sync --frozen --no-default-groups --group build`, PyInstaller, `build_appimage.sh`, then the self-test with `--appimage-extract-and-run`. CI uses it as a job container (§10.7).
  - `docker_build.sh [version]` runs `container_build.sh` locally in Docker, with the host `uv` binary mounted, a named cache volume and the venv outside the repository (`UV_PROJECT_ENVIRONMENT=/opt/venv`).
  - Desktop integration on first start is M7.
- **Inno Setup** (`build/windows/ard.iss`, `ISCC /DAppVersion=<version>`; the build fails without it): per-user install (`PrivilegesRequired=lowest`, ADR-0023) into `{autopf}\Audio Retrieval Desktop`, which is `%LOCALAPPDATA%\Programs\…` for a per-user install; the fixed `AppId` and the update settings of §11.1 (`UsePreviousAppDir`, `CloseApplications`); `ArchitecturesAllowed=x64compatible`, `MinVersion=10.0`; Polish installer language (`Polish.isl`); Start menu shortcuts to `ARD.exe` and the uninstaller; an optional „Uruchom” checkbox at the end (skipped in silent installs); the uninstaller removes only `{app}`; `Compression=lzma2`, `SolidCompression=yes`; icon `build/icons/ard.ico`. Output `dist\ARD-Setup-<version>.exe`. Not code-signed (ADR-0021).
- **Model pack:** TODO (M7): `tools/build_model_pack.py` (Gemma terms, NOTICE and modification note for the reranker, ADR-0015).

### 11.3 Self-test (`ard.selftest`) `[implemented]`

`ard selftest` checks that a build can run its components. CI runs it on every built package (§10.7); on a user's machine it also helps diagnose a broken install. It is outside the layer contract (like `__main__.py`) and imports Qt and `ard.core` lazily, inside the checks.

```python
@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str                          # English, one line

Check = Callable[[], str]                # returns the detail; raises on failure

def run_checks(checks: Sequence[tuple[str, Check]]) -> list[CheckResult]: ...
def default_checks(work_dir: Path) -> list[tuple[str, Check]]: ...
def main(argv: Sequence[str] | None = None) -> int: ...  # 0 = all passed, 1 = a check failed
```

- `run_checks` runs every check in order; an exception (any `Exception`) marks that check failed with `<type>: <message>` and the next check still runs.
- `main` prints one line per check, `ok   <name>: <detail>` or `FAIL <name>: <detail>`, then `selftest passed` or `selftest failed (<n> of <m>)`, to stdout; it uses a fresh temporary `work_dir` and removes it. `argv` is accepted but ignored (no options yet).
- Default checks, in order:
  - `version`: `importlib.metadata.version("ard")`;
  - `qt`: `QT_QPA_PLATFORM=offscreen` when unset, a `QApplication`, `QtMultimedia` importable, `QMediaPlayer` created;
  - `av`: PyAV importable; detail: the PyAV version and the libavformat version;
  - `database`: `open_db(work_dir / "selftest.db", create=True)` (§4.1), `sqlite_version()` and `vec_version()`;
  - `onnxruntime`: the available execution providers;
  - `ctranslate2`: the CUDA device count;
  - `lemmatizer`: `Lemmatizer().analyse("umowie")` contains `umowa`; the detail is `morfeusz2, dictionary <dictionary_id>`;
  - `device`: `detect_device("auto")` (§5.1); never fails, the detail is `cuda` or `cpu (<fallback>)`, so a machine without a GPU passes. NVML does not honour `CUDA_VISIBLE_DEVICES`, so hiding the GPU that way still reports `cuda`.
- `ard --version` prints `ard <version>` and exits 0 (argparse `version` action, `SystemExit(0)`). Without distribution metadata the version is `0.0.0+unknown` (frozen builds carry it, §11.2).
- `ard selftest` imports `ard.selftest` lazily and returns `selftest.main([])`.

## 12. Evaluation tooling (`tools/eval`) `[design]`

Dev machine only (ADR-0005). The code lives outside `src/ard/`. It may import `ard.*`, but `ard.*` never imports `tools`, MLflow, `ranx`, `jiwer`, `ollama`, `torch` or `transformers`. `lint-imports` enforces this with a forbidden-import contract.

### 12.1 Layout

```
tools/eval/
├── docker-compose.yml     # mlflow (port 5000) + postgres + ollama; Docker named volumes only (no bind mounts into the repository)
├── README.md              # how to start the stack and run evaluations
├── data/                  # git-ignored: client data (HLD §8.6, ADR-0011), backed up separately
│   ├── queries.yaml       # the labelled test set (query texts and time ranges)
│   └── asr_refs/          # manually corrected reference transcripts
├── baseline.json          # last accepted aggregate metrics (committed; no query texts)
├── run.py                 # `python -m tools.eval.run <suite> [--param k=v ...]`
├── annotate.py            # CLI for building queries.yaml with local LLM suggestions
└── suites/                # retrieval.py, asr.py, perf.py, crossplatform.py
```

**Storage stays local and outside git:** MLflow's database, artifacts and the Ollama models live only in Docker named volumes on the dev machine (`docker volume`), never in bind mounts inside the repository; ports are published on `127.0.0.1` only. Run outputs written by `run.py` go to `tools/eval/runs/` and the test set to `tools/eval/data/`, both git-ignored, together with `mlruns/` and `mlartifacts/` as a safety net. Only `baseline.json` (aggregate metrics, no query texts) is committed.

The evaluation dependencies are the `eval` group in `pyproject.toml`: `mlflow`, `ranx`, `jiwer`, `pyyaml`, `ollama` (client). Runs use `uv run --group eval python -m tools.eval.run …`.

### 12.2 Test set format (`queries.yaml`)

The file lives in the git-ignored `tools/eval/data/`, because its queries and ranges are derived from client recordings (HLD §8.6). The example below is invented.

```yaml
version: 1
recordings:                       # which indexed recordings the set refers to, with fingerprints (§4)
  - rel_path: Session_2026-01-15/lecture_02.avi
    fingerprint: "…"
queries:
  - id: q001
    text: "art. 15 RODO"
    type: term                    # term | name | phrase | descriptive
    relevant:                     # one or more labelled ranges; graded relevance optional (default 1)
      - {rel_path: Session_2026-01-15/lecture_02.avi, start_s: 2829.0, end_s: 2870.0, grade: 2}
    source: manual                # manual | llm_suggested_accepted | llm_suggested_edited
```

- **Hit rule (HLD §10):** a returned fragment is relevant when its time range overlaps a labelled range of the same recording by at least 1 s. Several results that hit the same labelled range count once (the first one) for Recall and nDCG.
- The set's **hash** (SHA-256 of the normalized YAML) is logged with every run, so results from different versions of the set are never compared silently.
- If the `recordings` fingerprints do not match the evaluated database, the run stops: the set refers to different files.

### 12.3 Suites and MLflow conventions

| Suite (MLflow experiment) | Parameters (examples) | Metrics |
|---|---|---|
| `retrieval` | `embedding_model`, `reranker`, `use_bm25`, `use_dense`, `use_rerank`, `rrf_k`, `candidates`, `chunk_s`, `overlap_s`, `use_pdf_glossary` | `recall_at_10`, `mrr_at_10`, `ndcg_at_10`, the same per query type, `recall_at_50` (candidate stage) |
| `asr` | `asr_model`, `compute_type`, `batch_size`, `beam_size`, `use_hotwords`, `use_initial_prompt`, `post_correction` | `wer`, `cer`, `term_error_rate`, `realtime_factor` |
| `perf` | `device`, `batch_size` | `query_ms_p50`, `query_ms_p95`, `index_audio_h_per_h`, `vram_peak_mb_stage_a`, `vram_peak_mb_stage_b` |
| `crossplatform` | `platform_a`, `platform_b` | `top10_overlap`, `rank_correlation` (Kendall τ) |

- **Tags on every run:**
  - `git_sha`, plus `git_dirty` when the working tree has uncommitted changes;
  - `pack_version` and `dataset_hash`;
  - `schema_version` and `host`.
- **Artifacts:**
  - per-query rankings as JSON (query, top 10 with `rel_path`, range, score, hit flag);
  - the `ranx` report;
  - for `asr`, the aligned diff of the reference and the hypothesis.
- **Variant comparisons** use `ranx.compare` with a paired t-test (p < 0.05). A variant is declared better only when the difference is significant.
- **Changes to the chunking parameters** need re-chunking and re-embedding of the evaluation database copy (never the user's database). The suite works on a copy in `tools/eval/runs/` (ignored by git).

### 12.4 Baseline (`baseline.json`)

```json
{
  "accepted_at": "2026-12-15",
  "git_sha": "…",
  "dataset_hash": "…",
  "pack_version": "2026.11.1",
  "metrics": {"retrieval.recall_at_10": 0.82, "retrieval.mrr_at_10": 0.61, "asr.wer": 0.091},
  "tolerance": {"retrieval.recall_at_10": 0.01, "asr.wer": 0.005}
}
```

- `python -m tools.eval.run check-baseline` compares the latest runs with the baseline. It fails when a metric is worse than the baseline by more than its tolerance, or when `dataset_hash` differs (then the comparison is meaningless and the baseline must be re-accepted).
- The baseline is updated only with the user's approval (the `milestone` and `release` skills), in its own commit: `test(eval): baseline updated`.

### 12.5 Test-set annotation (`annotate.py`)

- **Input:** an indexed evaluation database and a list of recordings.
- **Loop:**
  1. The tool picks fragments, either at random with a seed or from a list.
  2. It shows the transcript text with timestamps.
  3. It asks the local LLM (Ollama, a Polish-capable model such as Bielik, quantized to fit in the 6 GB of VRAM on its own) for 1–3 candidate queries of different types.
  4. The developer accepts, edits or rejects each one, and can adjust the time range. Accepted entries are appended to `tools/eval/data/queries.yaml` with their `source`.
- **Mix of queries:** at least 30 % of the queries must be written from scratch by the developer (`source: manual`), so the set is not biased towards what an LLM finds easy. `annotate.py stats` reports the mix.
- **Network:** the Ollama client connects only to `localhost`; the tool refuses any other host.
- **GPU:** Ollama and the app's models share the GPU. `run.py` checks that the Ollama container holds no model in VRAM (Ollama API `/api/ps`) before a GPU run, and asks to unload it otherwise.

## 13. Synthetic lecture set (`tools/dataset`) `[implemented]`

Dev machine only (ADR-0019). Builds short Polish lectures with exact reference transcripts, PDF scripts and labelled queries. The code and the lecture texts are in git; the built set is not: it is the asset of the GitHub release `testdata-v<N>`. `ard.*` never imports `tools` (§12). The tool has no tests of its own (ADR-0012). Published: `testdata-v1` (2026-12-14, 15.7 MB) and `testdata-v2` (2026-12-15, 39.4 MB; M2 S15, ADR-0038, ADR-0039): v1 unchanged plus three sessions with a shared session script and filmed slides. Tests and CI use v2.

### 13.1 Content

- **v1: six lectures of about 5 minutes in four sessions:** databases (2), electrical engineering (2), biology (1), medicine (1); a PDF per lecture that repeats it word for word.
- **v2 adds three sessions of three lectures of about 8–10 minutes** (history of technology, medicine, law; rich in names and terms) with **one session script** each (`scripts/*.toml`): a continuous text with chapters, shorter than the lectures. The lectures say more than the script (greetings, digressions, stories it does not hold), read a few of its sentences word for word and return to an earlier chapter once. Every passage of such a lecture names the script chapter it talks about (`chapter`), or none. The texts are invented, so are the people in them, except for names that belong to general knowledge (units, laws). Nothing comes from client sources (ADR-0011).
- **Voices:** Piper `pl_PL-darkman-medium` and `pl_PL-mc_speech-medium`, for the lecturer and for the audience. Only the files retrained in December 2026 from the CC0 base voice `rdh`: the older files of the same names come from the voice `lessac`, whose data is licensed for research only. **Sounds:** synthesized, or CC0 clips listed with their source in `sources.toml`.
- **Disturbances last through the whole recording:** an event every 4–9 s (coughs, knocks, whispers, chairs, laughter), a tempo factor of 0.78–1.28 and a microphone distance of 5 cm–1 m drawn for every sentence, a slow change of loudness inside it, room noise.
- **Formats:** AVI with MP3 of a constant and a variable bit rate and with PCM; one file without an index (v2: two). A damaged file is not part of the set: a test damages a copy.
- **Picture (v1):** a 640×360 slide with the title and the heading of the passage.
- **Picture (v2, ADR-0039; `slides.py`):** a 720×576 camera view of a dim room. The slide of every passage (title, heading and up to four points `term: meaning` for the lecture's terms the passage mentions, or its own `slide` list) is projected and filmed in one of three views, drawn from the lecture's seed apart from the speech: `close` (the screen fills the frame, slight keystone, p = 0.5), `far` (330–470 px wide, filmed from the side, blurred, a lecturer beside it, p = 0.35) or `none` (only the lecturer, p = 0.15; half of the passages outside the script). Projection lowers the contrast; static noise per slide.

### 13.2 Sources and layout

```
tools/dataset/
├── __main__.py      # `python -m tools.dataset build | pack | publish | fetch`
├── lecture.py       # reads lectures/*.toml: passages, `{written|spoken}`, terms, queries
├── LICENSE.txt      # copied into the set
├── sound.py         # generated sounds, room, microphone distance, CC0 clips
├── build.py         # speech, timeline, AVI, PDF, reference files
├── slides.py        # v2 slides and the camera views (ADR-0039)
├── publish.py       # archive, GitHub release, tests/dataset.toml, download
├── sources.toml     # voices and clips: URL, licence, SHA-256
├── scripts/*.toml   # session scripts shared by the lectures of a session (v2)
├── README.md
└── lectures/*.toml
```

- The tool downloads nothing. The voices and clips are fetched by hand from the addresses in `sources.toml` into one folder, and a file with another SHA-256 is refused.
- `build --base DIR` copies an earlier built set unchanged (each file checked against its manifest) and builds only the lectures it does not hold; the queries are merged.
- **`{written|spoken}`** in a sentence separates the spelling of the transcript and the PDF from what is read to the voice (`{230 V|dwieście trzydzieści woltów}`).
- A query names the passage it looks for by the first and the last sentence of the range (a fragment that occurs in exactly one sentence); the times come from the timeline.
- One question of a passage can get an `answer` from the audience, heard from afar; it is part of the reference.
- Every lecture has a seed for the events, tempo and distances. Speech synthesis itself is not reproducible bit for bit, so a rebuilt set is a new version.

### 13.3 The built set

```
root/<session>/*.avi, skrypt_*.pdf      # a source folder as the application expects it
reference/<session>/<lecture>.json      # {"rel_path", "duration_s", "sentences": [{"start_s", "end_s", "text", "spoken", "speaker": "lecturer" | "audience", "chapter"}], "events": […], "terms": […], "slides": [{"start_s", "end_s", "lines", "view"}]}
reference/queries.yaml                  # the format of §12.2 (written as JSON, which is valid YAML)
LICENSE.txt, manifest.json              # licence and sources; SHA-256 of every other file
```

- `source` of the queries is `synthetic`. About ten per lecture, of every type.
- The fake ASR of the end-to-end test (S13) replays `sentences`.
- The PDF holds the text of the lecture in headings and paragraphs, and a glossary of its terms. A session with a session script has only that script (`skrypt_<session>.pdf`): numbered chapters in justified paragraphs, a running header and "Strona N z M" on every page.
- v2 only: `chapter` of a sentence is the heading of the script chapter (`null` outside the script); `terms` are the names and terms of the lecture, for the Term Error Rate; `slides` say what the camera showed and when (`lines` empty for `none`), for the OCR measurement.

### 13.4 Publishing

- **Review first:** the user checks one complete lecture before the others are made, and all of them before the set is published.
- **Licence:** that of the project (PolyForm Noncommercial), as far as rights to machine-generated content exist; the voices and sounds are CC0.
- `pack` checks the manifest and writes `ARD-testdata-v<N>.zip` (byte for byte the same for the same set). `publish --reviewed`, run on the dev machine after the user's consent, creates the release `testdata-v<N>` (not marked as the latest) with the archive and writes `tests/dataset.toml` (version, URL, size, SHA-256). A published version is never replaced: a correction is a new version.
- `fetch` (standard library only) downloads the archive named in `tests/dataset.toml` and unpacks it only when its SHA-256 matches. CI runs it and caches the set by that checksum. Tests find the unpacked set through `ARD_TEST_DATASET`; they are skipped with a reason when it is not set. `tests/integration/test_dataset.py` checks that every lecture is decoded to its full length, that the scan finds them with the expected fingerprints and that the labelled ranges lie inside the recordings.

## 14. `tests/integration/test_script_dataset.py` reads a session script of the set and aligns its passages. Check of recordings by eye (`tools/media_check.py`) `[implemented]`

Dev machine only, for real recordings (HLD §8.6, ADR-0011, ADR-0017). The developer names a few files and gets copies with subtitles to watch, plus a technical report. No tests of its own (ADR-0012).

`uv run python -m tools.media_check FILE … --out NEW_FOLDER --whisper MODEL_FOLDER [--device cuda|cpu] [--batch-size 2]`

- **Same code as indexing:** `AudioReader`, `transcribe_parts`, `WhisperEngine` and the hallucination filter (§6.2), without hotwords until M4. The default is the GPU; without a usable one the tool stops unless `--device cpu` is given.
- **Output per recording:** `sample_NN.mkv`, the first video and audio stream copied without re-encoding plus a subtitle track shown by default; `sample_NN.srt`; an entry in `report.json` (the fields of `MediaInfo`, header length, size, AVI index, segments, drops by reason, shortened segments, speed). When the copy cannot be written, the `.srt` file remains.
- **Subtitles** follow the word times: a new one after a sentence, a pause over 0.8 s, 6 s or about 80 characters. Segments that the filter dropped are shown with the prefix `[odrzucone przez filtr]`, so false drops can be seen.
- **Confidentiality:** the recordings are only read. The folder must be new and outside any git repository. The screen shows only the neutral numbers, figures and error codes; `names.json` maps the numbers to the files, and messages of libraries go to `log.txt`.
- A failed recording does not stop the others (exit code 1); Ctrl+C keeps the finished ones (130).
- Known limit: H.264 with B-frames inside an AVI has no reliable picture times in the source, so the copy shows the same order of times as the source.

---

## Change history

| Date | Change |
|---|---|
| 2026-11-28 | Document skeleton created from HLD |
| 2026-11-28 | §10: TDD test strategy (layout, markers, fakes, invariant tests) |
| 2026-11-28 | Document translated to English; status markers renamed to `[design]` / `[in progress]` / `[implemented]` |
| 2026-11-28 | §1, §2: `ard.core.appdirs` added; configuration designed (data model, file format, loading/validation/saving) |
| 2026-11-28 | §3: relative paths, `RootFolder.locate`, name validation and the platform layer designed |
| 2026-11-28 | §3, §6.2: session layout without reserved folders (ADR-0001), issue severities and blocking rule (ADR-0002) |
| 2026-11-28 | §4: database designed (connections, lock, schema refinements, repositories, status transitions, export/import/merge, errors); §8.1 single instance (ADR-0003) |
| 2026-11-28 | §5: device detection, model registry and manifest, ModeManager state machine (pure Python), retrieval models, Qt adapter; §6.1 GPU failure messages (ADR-0004) |
| 2026-11-28 | §9: exception hierarchy with message codes, user-facing errors, logging (no content restrictions), unexpected-error handling, diagnostic report |
| 2026-11-28 | §10: test dependencies and pytest configuration, shared fixtures, fake contracts, interruption timing, real media outside the repo (`ARD_TEST_MEDIA`), CI on GitHub Actions with an 85 % coverage threshold |
| 2026-11-28 | §12: evaluation tooling (layout, test-set format, suites and MLflow conventions, baseline, annotation with a local LLM) (ADR-0005) |
| 2026-11-28 | §6.2: glossary data model, `glossary.txt` format and priority; pypdfium2 (ADR-0006); surface forms for post-correction (ADR-0007) |
| 2026-11-28 | §2.2 `ui.last_seen_version`; §4.6 backups and restore; §11.1 versions, pack compatibility, „Co nowego”, installer upgrade settings (ADR-0008) |
| 2026-11-28 | §10.7 release workflows and python-semantic-release configuration; §11.1 version source (ADR-0009) |
| 2026-11-28 | §10.7: default branch is `dev` |
| 2026-11-29 | §10.7: changelog moved to `docs/CHANGELOG.md` (`changelog_file` in the PSR configuration) |
| 2026-12-01 | §10.5: media manifest with neutral IDs only, ID-to-file mapping in `ARD_TEST_MEDIA`; §12.1, §12.2, §12.5: evaluation test set moved to the git-ignored `tools/eval/data/` (ADR-0011) |
| 2026-12-01 | §10, §10.6: tests only for meaningful logic and invariants; coverage threshold limited to the logic modules (ADR-0012) |
| 2026-12-01 | §1 `[in progress]`: package skeleton; §10.1 fast suite also excludes `media`; §11.0 project, dependencies and tool configuration |
| 2026-12-01 | §4.1, §4.3: sqlite-vec loading and `IN` filter on the metadata column confirmed in M0; onnxruntime-gpu CUDA 12 pin in §11.0 |
| 2026-12-02 | §2.2 default `batch_size` 2 (ADR-0013); §5.2 measured `vram_mb`; §5.3 VRAM margin explained by the resident CUDA context (M0) |
| 2026-12-02 | M0 closing audit: §2.2–§2.4 batch size wording and examples; §3.4 CUDA preload order; §4.1 Windows check; §7 progress and cancellation TODO (ADR-0014); §10, §11 `[in progress]`; `media` marker; §11.0 moved before §11.1; §11.2 packaging findings; §12 import contract |
| 2026-12-03 | §3.4 Windows CUDA DLL loading by full path (M0 S8) |
| 2026-12-03 | M1 S1: §1 implemented modules; §8.2 `strings.py`; §9.1 codes, params and pickling, §9.2 `error_message`; §3.1 and §4.7 errors defined in `ard.core.errors`; §10, §10.1 marker hook, Hypothesis profile, coverage paths; §10.6 CI implemented, job timeouts |
| 2026-12-03 | M1 S2: §2.1 implemented (`ARD_HOME` rules, temp directory) |
| 2026-12-03 | M1 S3: §3.1 implemented (drive-relative paths, order of checks in `to_rel`); §3 in progress; §1 implemented modules; §2 in progress (S2 follow-up); §9.1 re-export and `ValueError` wording; §10 unit tests; review fixes: `to_abs` segment check, control characters, POSIX backslash, NFC root match |
| 2026-12-03 | M1 S4: §3.3 implemented (stem rule with `COM0`/superscripts/`CONIN$`, UTF-16 segment and path length, `path_too_long` skip, canonical caseless key, folder-level collisions, function contracts); §3 status; §1 implemented modules; §10 unit tests |
| 2026-12-03 | M1 S5: §3.2 implemented (`RootFolder`: session order, symlinks, caseless key, dirs-only/files-only matching, `locate` never raises, re-listing on a miss, `scandir` listings, not thread-safe, `check_sample` index formula); §3.1 `to_abs` rejects empty and dot segments (untrusted imported paths); §3 status; §1 implemented modules; §10 unit tests |
| 2026-12-03 | §6 `glossary.py` design: session script instead of all PDFs (ADR-0022) |
| 2026-12-03 | M1 S6: §3.4 in progress (`current`, `prepare_cuda_libs` report, order and failure handling, `atomic_replace` retry, `lock_file` error mapping, `system_dirs` for ADR-0022, injectable constructors); §1 implemented modules; §10 unit tests and `tests/platform/` note; §11.0 CUDA preload |
| 2026-12-03 | M1 S5a: §3.2 source folder structure rules (ADR-0022): `DEFAULT_EXTENSIONS`, `FolderProblem`, `RootFolder.problems`/`recordings`, sessions need a recording, skipped folders at every level, `lost+found`/`found.NNN`; location checked on the literal path and its realpath, home exempt from OS folders, mount points skipped, real folders before links; §3.3 `outside_session` and `info` removed; §3.4 `/run` dropped from Linux `system_dirs`; §10 unit tests |
| 2026-12-03 | M1 S7: §2.2 implemented (`IngestConfig.extensions` = `DEFAULT_EXTENSIONS`); §2.3 reading; §2.4 `validate` signature with `base_dir` and the validation rules table, `load_config` handling of unreadable files, UTF-8 BOM accepted, pathological TOML set aside, huge integers, rename collisions, `newer_version` key; §2 status; §1 implemented modules; §10 unit tests |
| 2026-12-04 | M1 S8: §2, §2.3, §2.4 implemented (`save_config`: validated, normalized, only non-default keys, atomic write; `ConfigStore` with `read_only` and normalized `update`; `ConfigSaveFailed`; UTF-8 encodability rule in `validate`; tomli-w); §2.3 example without default values; §9.1 `ConfigError`; §1 implemented modules; §10 unit tests, §10.2 `fake_platform`, §10.3 `FakePlatform` |
| 2026-12-04 | M1 S9: §4 in progress; §4.1 implemented (opening order with a read-only pre-check of existing files against hot-WAL checkpoints, read-only URI for drive and UNC paths, `trusted_schema=OFF`, WAL only for writable connections after the checks, `transaction`); §4.3 DDL moved from HLD §5, meta keys, `statements`/`utc_now`/`app_version`, canonical and bounded `schema_version`, `Migration` (`foreign_keys_off`)/`MIGRATIONS`/`migrate` (version re-read per step, steps that end the transaction rejected); §4.6 `create_backup` (`journal_mode=DELETE` copy, local-time stamp, `KEEP_BACKUPS`, `atomic_replace`, orphan cleanup); §4.7 errors raised by `open_db`; §1 implemented modules; §10 unit tests and layout |
| 2026-12-04 | M1 S10: §4.2 implemented (`lock_db(create=)` mirroring `open_db`, `lock_path` on the real path, lock file kept, `DbLocked` re-raised with the database path, per-handle lock, Windows release delay after a kill, lock taken before `open_db`, no lock for read-only opens, network shares best-effort); §6.1 worker exits when its parent is gone; §4 status; §1 implemented modules; §10 unit and first integration tests, polling rule; §10.2 `fake_platform`, §10.3 `FakePlatform.lock_file` |
| 2026-12-07 | M1 S11: §4.4 in progress (module functions instead of repository classes; `ard.core.db.types`; one transaction per write; strict status transitions with `InvalidTransition`, stage writes also checked against the job's `fingerprint`; `rel` arguments checked with `normalize_rel`; `reset_to_pending`, `reset_to_transcribed`, `move_recording` with session and vector `session_id` update, `delete_recording`, empty sessions pruned; explicit FTS deletes; `commit_transcription` with `MediaInfo` and validation; `mark_error` with `ERROR_MSG_MAX`); §4, §4.7, §9.1 `InvalidTransition` (and its handling in the worker); §1 implemented modules; §10 unit tests, §10.2 `dbdata` |
| 2026-12-07 | M1 S12: §4.4 implemented (`commit_index` with the fingerprint guard, validation of vectors and chunks, FTS rows and vectors with the session id; `IndexInfo`, `ChunkIn`, `VEC_DIM`; index `meta` keys written by `commit_index` when the database has no chunks, `EmbeddingMismatch` otherwise and for chunks without index keys; `read_index_info`, `check_embedding`); §4, §4.3 implemented (meta keys; damaged or partial index keys count as unknown), §4.7; §10 unit tests, §10.2 `dbdata` |
| 2026-12-07 | M1 S13: §5 in progress; §5.1 implemented (`detect_device` with ordered rules and a `fallback` code, CUDA libraries loaded only when the GPU and driver qualify, `min_driver` for the CPU-mode message; `GpuProbe` / `NvmlProbe` that never raise; `Clock` / `SystemClock`; `wait_for_vram` that never sleeps past the deadline, counts `None` as not freed and rejects a bad `poll_s` / `timeout_s`; probe exceptions treated as no GPU; `parse_driver_version`); §1, §10, §10.3 (`FakeGpuProbe` replacing `FakeVram`, `FakeClock`, `FakePlatform.cuda_report`) |
| 2026-12-07 | M1 S14: §5.2 in progress (manifest `format` 1 with `dim` for the embedding model; `parse_manifest` validating the untrusted manifest, safe relative paths included; `ModelRegistry.check` with per-role `PackProblem`s, the user's choice, quick and full checks, `progress` and `cancel`, a cancelled check not stored; `model` raising `PackInvalid` or `ModelMissing(role=)`; `install_pack` and the supported-pack range check (§11.1) still design); §1 and §10 list the registry and its tests. |
| 2026-12-07 | M1 S15: §10 and §10.6: the cross-OS database check (`tests/portable_db.py`, `tests/integration/test_db_portable.py`, the `portable-db` CI job on Windows opening a database built on Linux). |
| 2026-12-07 | M1 close audit: status markers on §4.5, §4.7, §5.3–§5.5, §9.1–§9.5, §10.1–§10.5, §10.7, §11.0–§11.2; §4.4 stage-write wording; §9.1 `CudaLibsUnavailable` and `ModelInitFailed` references; §10.2, §10.3 existing vs missing fixtures and fakes; §10.6 coverage threshold also on `ard.core.models.registry` and `device`; §11.0 CUDA preload caller; version 0.3. |
| 2026-12-07 | M1a design: §10.7 rewritten (`build-installers.yml`, `release-preview.yml`, `release.yml`, release PR template), §11.1 Inno Setup `AppId`, §11.2 packaging (`ard.spec`, AppImage, Inno Setup per-user install, ADR-0023), new §11.3 self-test, §8.2 placeholder window, §1 `selftest.py` |
| 2026-12-07 | M1a S1: §11.3 self-test implemented (`ard/selftest.py`, `ard --version`, `ard selftest`); §1, §10, §11 updated |
| 2026-12-07 | M1a S2: §8.2 placeholder `MainWindow` and `run_gui`, `strings.APP_TITLE` / `PLACEHOLDER`; §1 |
| 2026-12-07 | M1a S3: §11.0 `build` group; §11.2 `build/ard.spec`, `build/ard_entry.py`, icons, excludes and hidden imports, measured size |
| 2026-12-07 | M1a S4–S6: §11.2 AppImage scripts (`build_appimage.sh`, `container_build.sh`, `docker_build.sh`, pinned `appimagetool` and runtime) and `ard.iss`; §10.7 `build-installers.yml` |
| 2026-12-07 | M1a: §10.7, §11.2 AppImage built in `ubuntu:22.04` (ADR-0024) |
| 2026-12-07 | M1a S7: §10.7 implemented (`release-preview.yml`, `release.yml`, `.github/PULL_REQUEST_TEMPLATE/release.md`), §11.0 `release` group |
| 2026-12-07 | M1a: §11.2 AppImage compressed with zstd level 19 and 1 MiB blocks; `container_build.sh` installs GLib and PulseAudio for QtMultimedia |
| 2026-12-09 | M1a close: review fixes in §10.7 (`sync-dev` depends only on `release`, PSR failure fails the preview, no `publish`, `contents: write` only for `attach`, `build-installers.yml` push trigger ignores `main` and tags); audit: §8 and §11.1 `[in progress]`, §8.2 placeholder text, §10, §10.7, §11 existing vs missing, §10.7 job and required check names, pinned runtime, §11.0 command dispatch and its test, §11.3 `av` detail; version 0.4 |
| 2026-12-09 | M1a: §11.2 icon generator `build/icons/make_icons.py` |
| 2026-12-09 | M2 S1 design: §2.2 `ChunkingConfig` (ADR-0026); §6.1 `IngestJob`, `WorkerEvents`, `models_dir`; §6.2 scan twins, moves, fingerprint `fp2:` (ADR-0025); new §6.3 chunking algorithm and `ChunkReport`; new §6.4 worker error classes, `sqlite3` error mapping, `mark_error` on `done`, mixed chunking parameters; §9.1 new codes (design) |
| 2026-12-09 | §12.1: MLflow and Ollama storage in Docker named volumes only, ports on 127.0.0.1, git-ignored outputs |
| 2026-12-09 | §6.1 `RecordingFailed` with path, stage and error, `StageFinished.failed` (R7a, ADR-0027) |
| 2026-12-09 | M2 S2: schema 2 (`asr_app_version`, `index_app_version`, `chunking_params`; migration v0002; `meta.chunking_version` dropped), `IndexInfo` without `chunking_version`, `commit_transcription`/`commit_index` take `app_version` and `chunking_params`, `chunking_summary` (§4, §4.3, §4.4, §5.2, §10, §10.2; ADR-0025, ADR-0026) |
| 2026-12-09 | M2 S3: §7.1 text analysis with Morfeusz 2 (`normalize`, `Lemmatizer` with `dictionary_id`, `index_text`, `query_terms`, `ł` folding), §7 in progress, §7.2 split out; §4.3 schema 3 (`chunks_fts` with `remove_diacritics 2`, migration v0003, fixture `schema_v3.sql`); §11.2 `morfeusz2` hidden imports; §11.3 selftest `lemmatizer` check; §1 `text/stem.py` → `lemma.py`; §10 tests `test_text_normalize.py`, `test_text_lemma.py`, `test_db_migration_v0003.py`, `tests/integration/test_text_fts.py` (ADR-0028) |
| 2026-12-09 | M2 S4: §6.2 scan implemented (`ScanReport`, `scan`, `apply_scan` idempotent, `fingerprint`, `CancelFlag`, `MTIME_TOLERANCE_S` 2 s; twins, moves, changed files flagged per ADR-0029), §4.4 `refresh_file_info`, §9.1 `ScanCancelled`, §10 `test_scan.py`, `test_db_repo_file_info.py`; §1 implemented list; §3.2 scan caller passes a fresh `RootFolder`; §4.4 transitions row, `reset_to_pending` after ADR-0029; §6 in progress; review fixes: bad names and unlisted folders reported as unreadable, `RootFolder.unlisted`/`invalidate` (§3.2), `apply_scan` re-checks stale entries |
| 2026-12-09 | M2 S5: §6.2 audio extraction into memory implemented (`load_audio`, `Audio`, `avi_has_index`, memory check and buffer growth, ADR-0030); §3.4 `available_memory`, `LinuxPlatform(meminfo=…)`; §6.4 `IngestCancelled` row; §9.1 `InsufficientMemory`, `IngestCancelled`; §10.4 no temp WAV; review fixes: first-buffer cap, continuous timeline (start offset, silence for bad packets, resampler restart), in-place trim, `MemoryError` mapping, Windows commit limit; §10 `test_audio.py`, §10.2 `tests/media.py`, §10.3 `FakePlatform.memory`; §1, §6 status |
| 2026-12-09 | M2 S6: §6.2 ASR (`transcribe`, `filter_segments` with the seven rules and the counted drops, sanitizing, `is_out_of_memory`, `AsrEngine.device`, `WhisperEngine`); §10 `test_asr.py`, `tests/gpu/test_whisper_engine.py`; §10.3 `FakeASR`; §1 `ingest/asr.py`; §5.3 `asr_model` format `<label>/<device>/<compute_type>`; §10.5 `ARD_TEST_WHISPER_DIR`, `ARD_TEST_SPEECH`; §6.4 cancel checkpoint; `WhisperEngine(beam_size=…)` from `AsrConfig`; review fixes: every other engine exception → `AsrFailed`, host `MemoryError` → `AsrOutOfMemory`, cuBLAS/cuDNN out-of-memory, credit phrases only in short segments, `collapsed_segments`, model directory checked and `local_files_only`, `without_timestamps=False`, `close()` |
| 2026-12-10 | M2 S7: §6.3 chunking implemented (`ALGORITHM`, `params_json`, `make_chunks` with `stem`, unit times, splitting, overlap, the short last chunk of ADR-0031, `ChunkReport`/`Stats`/`chunk_report`); §2.2 `ChunkingConfig` implemented, §2.4 `[chunking]` rules and the cross-key rule; §6.2 module line; §10 `test_chunking.py`, `test_config_chunking.py`; §1 implemented list; §4.4 `chunking_params` from `params_json`; review fixes: non-decreasing unit starts, `overlap_s ≤ target_s / 2` (range 0..60), canonical `-0.0`; §6 status: ASR checked with the real model (S6 GPU run) |
| 2026-12-10 | M2 S8: §5.4 in progress (`OnnxEmbedder`, the `Embedder` protocol, `MAX_LENGTH`/`QUERY_PREFIX`/`EMBED_BATCH`, CUDA EP check and warm-up, no truncation, CLS pooling, sorted batches with cancellation, out-of-memory halving with `is_out_of_memory`, `GpuFailure`; one fp16 file on both EPs; the `_run` test seam); §5 status; §5.2 embedding `vram_mb` measured (~2110 worst case); `EMBED_BATCH_CPU`, `EmbeddingFailed` (§6.4, §9.1), pad token check; §6.3 `MAX_TOKENS = MAX_LENGTH`, `CONTEXT_MAX_TOKENS`, `make_context`; §1 implemented list; §10 `test_onnx_embedder.py`, `test_fakes_embedder.py`, `tests/gpu/test_onnx_embedder_gpu.py`; §10.2 tiny embedding model fixture; §10.3 `FakeEmbedder`; §10.5 `ARD_TEST_EMBEDDING_DIR` |
| 2026-12-14 | §6.2 recordings too long for the memory processed in parts: design note for M2 S8a (ADR-0032) |
| 2026-12-14 | M2 S8a: §6.2 recordings in parts implemented (`AudioReader`, `AudioPart`, `PartLimits`, `ASR_WORK_PER_SECOND`, `MEMORY_RESERVE` 768 MiB, cuts at the quietest place; `transcribe_parts`); §6.1 out-of-memory per part; §6.4 cancellation row; §10 `test_audio_parts.py`, §10.2 `gap_wav`, §10.3 `FakeASR` scripts and helpers (ADR-0032) |
| 2026-12-14 | M2 S9: §6.5 new, stages A and B implemented (`run_transcription`, `run_embedding`, `IngestJob`); §6.1 messages in `messages.py` (`StageFinished.outcome`, `RecordingFailed.stored`, no separate `GpuFailure` message); §6.4 error classes, `db_errors()`, `Failure` as JSON (ADR-0033); §4.4 `mark_error` with `Failure` deletes chunks, `reset_failed`; §6.2 `AudioReader.header_s`, `transcribe_parts(on_progress=…)`; §4.1 `db_errors`, §4.7; §5.4 `Embedder.batch_size`; §9.1 new codes, §9.2 `failure_message`; §1, §10, §10.2, §10.3; review fixes: `AsrOutOfMemory` renamed to `OutOfMemory` and used in both stages, `MemoryError` while decoding never ends a recording early, VAD model loaded with the engine, other absolute paths masked in the stored reason |
| 2026-12-14 | M2 S10: §6.1 worker process implemented (`run_stage`, `ModelLoader`, `StageRunner`, `Log`, `WorkerCrashed`): a one-way pipe instead of a queue, parent watcher, escalation, restart after a crash; §9.1, §9.3 worker logging (`logs.py`), §9.4; §10, §10.2–§10.4 tests (`tests/workers.py`); §3.4 CUDA libraries loaded in `ModelLoader`; §4.2 callers; §5.3 interruption through `StageRunner`; §6.4 the process-crash class |
| 2026-12-14 | M2 S11: §6.6 command line implemented (`plan_job`, `index_quality`, `ard.cli`, exit codes, Ctrl+C, `ard rechunk` into a copy); §6.1 `IngestJob.require_gpu`, `asr_role` (ADR-0035); §6.2 an unlisted session no longer hides missing recordings of others; §6.3 `measure_chunks`, `summarize`, `context_of`; §4.4 `list_chunks`; §4.6 `copy_db`; §5.4 `token_counter`; §9.3 `setup_logging`; §1, §4.2, §6.4, §6.5, §8.1, §9, §10, §10.2, §10.3, §11.0; review fixes: workers started without Ctrl+C (§3.4 `children_without_ctrl_c`, §6.1), lost output tolerated, log rotation with several processes |
| 2026-12-14 | §6.6 no lock for the use of models in the commands (ADR-0036) |
| 2026-12-14 | §13 new: synthetic lecture set designed (content, sources, layout, publishing from the dev machine) (ADR-0019) |
| 2026-12-14 | M2 S12: §13 generator, six lectures, `build`, `pack`, `publish`, `fetch`, `speaker` in the reference files, licence, voices without the `lessac` base; §11.0 `dataset` dependency group |
| 2026-12-14 | M2 S12: set published as `testdata-v1`; §10.6 download with a cache in CI; §13.4 `tests/integration/test_dataset.py` |
| 2026-12-14 | M2 S14: §14 new, `tools/media_check.py` (copies of recordings with subtitles, technical report) |
| 2026-12-15 | §6.2 script guidance designed: passages, alignment in time, second pass, post-correction against the aligned passage (ADR-0038) |
| 2026-12-15 | §13 `testdata-v2` in progress: session scripts, `chapter` and `terms` in the reference, `build --base` (M2 S15, ADR-0038) |
| 2026-12-15 | §6.2 `align` takes the slide text per window as a second signal (ADR-0039) |
| 2026-12-15 | §13 v2 slides with text in three camera views and `slides` in the reference (ADR-0039) |
| 2026-12-15 | §13 `testdata-v2` published and used in CI |
| 2026-12-15 | §1 `ingest/script.py`; §10 and §10.2 its tests and `tests/pdfdata.py`; §6.2 `script.py` implemented for S16: page cleaning, passages, terms, alignment (Viterbi with transition costs, optional slide text) |
