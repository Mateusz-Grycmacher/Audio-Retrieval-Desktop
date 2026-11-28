# Audio Retrieval Desktop — Low Level Design

| | |
|---|---|
| Version | 0.1 (skeleton) |
| Date | 2026-11-28 |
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

## 1. Package structure `[design]`

```
src/ard/
├── __main__.py          # argument parsing: GUI (default) | ingest | search | export | import
├── core/
│   ├── config.py        # Config (dataclass) ↔ config.toml
│   ├── paths.py         # RootFolder, rel_path ↔ abs path, NFC normalization
│   ├── platform/        # __init__.py (implementation selection), linux.py, windows.py
│   ├── db/              # connection.py, schema.py, migrations/, repo.py, transfer.py
│   ├── text/            # normalize.py, stem.py, highlight.py
│   └── models/          # registry.py, mode_manager.py, onnx.py, device.py
├── ingest/              # scan.py, audio.py, asr.py, glossary.py, chunking.py, pipeline.py, worker.py
├── retrieval/           # search.py, fusion.py, rerank.py, locate.py
└── ui/                  # main_window.py, search_tab.py, ingest_tab.py, player.py, dialogs/, strings.py
```

Dependencies between packages (allowed import directions):

```
ui ──► retrieval ──► core
 │                    ▲
 └────► ingest ───────┘
```

`ingest` and `retrieval` do not import each other. `core` imports nothing from the other packages.

## 2. Configuration (`ard.core.config`) `[design]`

- File: `config.toml` in the configuration directory from `platformdirs` (HLD §4.1).
- Keys: `root_folder`, `db_path`, `top_n`, `device` (`auto|cuda|cpu`), `asr.batch_size`, `asr.model`, `retrieval.preroll_s`, `retrieval.candidates` (default 50), `ui.selected_sessions`.
- TODO: full list of keys with types, defaults and validation.

## 3. Paths and platform (`ard.core.paths`, `ard.core.platform`) `[design]`

- `to_rel(abs_path, root) -> str`: the result uses `/` as separator and is NFC-normalized.
- `to_abs(rel_path, root) -> Path`: on Windows, falls back to a case-insensitive match when the file is missing (HLD §4.2).
- `validate_name(name) -> list[Warning]`: detects characters and names forbidden on Windows, and case collisions.
- `Platform` interface: `register_uri_scheme()`, `install_desktop_entry()`, `remove_desktop_entry()`, `prepare_cuda_libs()`, `open_external(path, t)`.
- TODO: implementation details for Linux and Windows.

## 4. Database (`ard.core.db`) `[design]`

- DDL schema: HLD §5 (to be moved here together with the migrations once implemented).
- Connections:
  - `PRAGMA journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout`;
  - loading the `sqlite-vec` extension;
  - swappable vector backend (`sqlite-vec` | numpy), chosen in M0.
- Repositories: `SessionRepo`, `RecordingRepo`, `SegmentRepo`, `ChunkRepo`, `MetaRepo`.
- Stage transactions:
  - `commit_transcription(recording_id, segments)` sets the status to `transcribed`;
  - `commit_index(recording_id, chunks, vectors)` sets the status to `done`.
- `transfer.py`: `export_db(dst)`, `import_replace(src)`, `import_merge(src) -> MergeReport` (HLD §6.6).
- TODO: migrations (`schema_version`), step-by-step merge algorithm, ID renumbering.

## 5. Models and modes (`ard.core.models`) `[design]`

### 5.1 `ModeManager`

States: `RETRIEVAL`, `SWITCHING_TO_INGEST`, `INGESTING`, `SWITCHING_TO_RETRIEVAL`, `IDLE` (no models, e.g. before a model pack is chosen).

```python
class ModeManager(QObject):
    state_changed = Signal(Mode)

    def retrieval_models(self) -> RetrievalModels: ...   # AssertionError outside RETRIEVAL
    def start_ingestion(self, job: IngestJob) -> None: ...
    def interrupt(self, mode: Literal["now", "after_current"]) -> None: ...
```

- TODO: transition diagram with events and error conditions, VRAM verification procedure (thresholds, timeouts).

### 5.2 Model registry

- The model pack's `manifest.json`: name, revision, SHA-256, path and type (ct2 | onnx).
- TODO: manifest format, verification, and loading with CPU fallback.

## 6. Ingestion (`ard.ingest`) `[design]`

### 6.1 Worker process and IPC

- Start: `multiprocessing.get_context("spawn").Process(target=worker.run_stage, args=(stage, job, cancel_event, queue))`.
- Stages A (ASR) and B (embedding) are separate processes, started one after another (HLD §2.1).
- Messages from the worker to the GUI (`queue`):

| Type | Fields |
|---|---|
| `StageStarted` | `stage`, `total_recordings` |
| `RecordingStarted` | `recording_id`, `rel_path`, `duration_s` |
| `Progress` | `recording_id`, `fraction`, `eta_s` |
| `RecordingDone` | `recording_id`, `status` |
| `RecordingFailed` | `recording_id`, `error` |
| `Log` | `level`, `message` |
| `StageFinished` | `stage`, `interrupted: bool` |

- Interruption: `cancel_event` (cooperative), then `terminate()` after 5 s, then `kill()` after another 2 s (HLD §2.2).
- TODO: serialization format, exception handling and process exit codes.

### 6.2 Scan, audio, ASR, chunking, glossary

- `scan.py`: `scan(root) -> list[ScanEntry]` (new / changed / moved / deleted); fingerprint = sha1(size + 3×1 MB).
- `audio.py`: `extract_wav(src, dst, cancel) -> AudioInfo` (time from sample count, AVI checks, HLD §6.7).
- `asr.py`: parameters from HLD §6.3, hallucination filter.
- `chunking.py`: `make_chunks(segments, params) -> list[Chunk]` (HLD §6.4).
- `glossary.py`: `build_glossary(session_dir, global_dir) -> Glossary` (HLD §11).
- TODO: data structures (`Segment`, `Word`, `Chunk`), exact thresholds and algorithms.

## 7. Retrieval (`ard.retrieval`) `[design]`

```python
def search(query: str, top_n: int, sessions: set[int] | None) -> list[SearchResult]: ...
```

Steps, in order: `normalize` → `bm25_candidates` and `dense_candidates` in parallel (50 each) → `rrf(k=60)` → `rerank` → `dedupe_overlapping` → `locate_segment` (3 s pre-roll).

- TODO: the `SearchResult` structure, quoted phrase handling (FTS5 syntax), highlighting, time budgets.

## 8. GUI (`ard.ui`) `[design]`

- `MainWindow`: shared bar (source folder, database, GPU and mode status), tabs, menus „Plik” (*File*) and „Pomoc → Diagnostyka” (*Help → Diagnostics*).
- `SearchTab`, `IngestTab`, `PlayerWidget` (QMediaPlayer + synchronized transcript).
- `strings.py`: all GUI texts, in Polish.
- TODO: mapping `ModeManager` states to widget states, handling of the `ard://` scheme.

## 9. Error handling and logging `[design]`

- TODO: exception hierarchy, user-facing messages, log rotation, diagnostic report.

## 10. Tests `[design]`

The project follows **TDD**: test first, then implementation. The process is described by the skill `.claude/skills/tdd/SKILL.md`.

- **Layout:**
  - `tests/unit/` (pure logic);
  - `tests/integration/` (database, pipeline stages with fakes, worker process + IPC, export/import, CLI);
  - `tests/gpu/` (real models);
  - `tests/platform/` (Linux and Windows implementations);
  - `tests/fixtures/` (small assets; larger media generated with PyAV).
- **pytest markers:**
  - `slow`: e.g. the interruption "chaos" test;
  - `models`: requires the model pack;
  - `gpu`: requires CUDA;
  - `windows_only` / `linux_only`.

  The default run excludes `slow`, `models` and `gpu`.
- **Fakes** (`tests/fakes.py`):
  - `FakeASR`;
  - `FakeEmbedder`: deterministic vectors from tokens;
  - `FakeReranker`: token overlap;
  - `FakeModelLoader`: records load/unload and verifies mode exclusivity.
- **Rules:** real SQLite in `tmp_path` (no mocking of the database or file system), no network (`pytest-socket --disable-socket`), determinism (seeds, no `sleep`).
- **Invariant tests:**
  - mode exclusivity (HLD §2.1);
  - interruption at every checkpoint + the "chaos" test (HLD §2.2);
  - database consistency;
  - path portability (HLD §4.2);
  - the merge table (HLD §6.6);
  - AVI handling (HLD §6.7).
- **CI:** fast suite on Ubuntu and Windows (CPU). `gpu`/`models`/`slow` tests run on the dev machine before a milestone is closed.
- Quality (Recall@10, MRR, WER) is measured by `tools/eval`, not by the fast suite.
- TODO: concrete fixtures (media generator, `root-folder` builder), timing thresholds for interruption tests, quality metric baseline.

## 11. Build and packaging `[design]`

- TODO: `ard.spec` (hidden imports, bundled CUDA libraries, `sqlite-vec`), AppImage, Inno Setup, model pack build.

---

## Change history

| Date | Change |
|---|---|
| 2026-11-28 | Document skeleton created from HLD |
| 2026-11-28 | §10: TDD test strategy (layout, markers, fakes, invariant tests) |
| 2026-11-28 | Document translated to English; status markers renamed to `[design]` / `[in progress]` / `[implemented]` |
