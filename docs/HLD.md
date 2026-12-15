
# Audio Retrieval Desktop — High Level Design

| | |
|---|---|
| Version | 0.43 (draft) |
| Date | 2026-12-15 |
| Platform | One application, **Audio Retrieval Desktop (ARD)**, **installed on Linux x64 and Windows 10/11 x64** (equal target platforms). Development happens on Linux first, then the Windows version is verified and polished (§13). Machines: Linux (dev: indexing + tests) and Windows (client: mainly search). Both machines: Lenovo Legion, RTX 3060 Laptop 6 GB, different NVIDIA driver versions; CPU fallback |

> Language: all documentation is in English. Only the GUI is in Polish (R10). Polish GUI labels are quoted as they appear in the app, with an English gloss where useful.

## 1. Goal

A desktop application for searching information spoken in Polish-language video recordings (lectures and training sessions, 1–1.5 h each, up to ~500 h in total). The user types a word, a phrase, a sentence or a description, and gets back a list of the N (default 10) best-matching recording fragments, each of which can be played immediately from the right moment.

### 1.1 Key requirements

| ID | Requirement |
|---|---|
| R1 | **Ingestion** pipeline: video → audio → Polish transcription with timestamps → chunks → embeddings → vector database |
| R2 | **Retrieval** pipeline: query → hybrid search (BM25 + vector) → **cross-encoder reranking** → top N fragments (session, file, time range, text, link that opens the recording at that moment) |
| R3 | Everything local, **zero network connections** at runtime; models are delivered as an **offline pack** (§8) |
| R4 | Easy installation: **one application, one installer per OS**: `ARD-Setup-<version>.exe` (Windows) and `ARD-<version>-x86_64.AppImage` (Linux), containing both ingestion and retrieval; no Docker, no Python/CUDA installation by the user |
| R4a | **Delivery order: Linux first.** All functionality is built and tested on Linux, then the Windows version is verified and polished. Code is portable from the start (§8.4), so the port does not require a rewrite |
| R5 | Recordings and database on the local disk only; fixed layout `root-folder/<session>/…/<recording>`; every first-level folder with a recording is a session, and the structure is enforced (ADR-0022) |
| R6 | Ingestion and retrieval may run on **different computers**; the `root-folder` path is configured separately on each machine |
| R6a | Ingestion can run on **either computer** (also on both, on different sessions): the app runs on Linux and Windows, and the database is portable between systems |
| R6c | Typical setup: **Linux (dev) does ingestion and tests, Windows (client) does retrieval**. The app must not depend on a specific NVIDIA driver version (§8.1) |
| R6b | **Fast database migration** between computers in both directions: full copy (replace) or merge without losing work done on the other machine (§6.6) |
| R7 | Ingestion is started **manually** |
| R7a | During and after every ingestion stage (transcription, chunking, embedding) the app **lists the recordings that failed** in the run, with the reason in Polish; the list stays available after the run, with reprocessing of the failed recordings (ADR-0027); a temporary failure (missing file, not enough RAM) keeps the recording in the queue for the next run (ADR-0033) |
| R8 | The session script (one PDF/DOCX/TXT file with `skrypt` in its name, inside the session folder), the text of the slides visible in the recording and the optional `glossary.txt` are used to improve transcription quality: the script is aligned in time with each recording (by speech and by slide text) and guides a second transcription pass; both sources can be switched off in the settings (ADR-0022, ADR-0038, ADR-0039) |
| R9 | Search GUI: query field, result list, session filter, configurable N, built-in player, full transcript view |
| R5a | `root-folder` is chosen in the GUI with a **„Wybierz folder źródłowy”** (*Choose source folder*) button (system folder dialog) and remembered in the configuration |
| R11 | **Exclusive modes:** ingestion and retrieval never run at the same time, and memory (VRAM/RAM) only ever holds the models of one mode. Ingestion models are loaded only after clicking **„Uruchom indeksowanie”** (*Start indexing*), after the retrieval models have been released; when ingestion ends, the reverse happens (§2.1). Enforced in the GUI (ADR-0036) |
| R12 | **Ingestion can be interrupted at any moment** (also while loading models, extracting audio, running ASR, embedding or writing), with a guaranteed consistent database and released VRAM; the app returns to search mode within seconds (§2.2) |
| R13 | **Single instance:** only one instance of the application runs per user; starting it again brings the running window to the front and passes it any `ard://` link. The open database is protected by a lock file (ADR-0003) |
| R14 | **Updates:** stable releases are delivered manually as a delivery folder (installer, Polish update note, model pack only when needed). Upgrading keeps configuration, database and models; the database is backed up before migration and can be restored from the app. A Polish „Co nowego” window shows the changes (§8.5, ADR-0008) |
| R15 | **Client data confidentiality:** the client's recordings, transcripts, session materials and everything derived from them (databases, evaluation sets, real file and session names) stay on the machines they were given to and never enter the repository, tests, CI or external services. Tests use synthetic or open-licensed data. Project documents and commits contain no names, personal data, proper nouns or subject matter from client sources (§8.6, ADR-0011) |
| R16 | **Secure development:** no secrets in the repository; SQL is always parameterized and full-text queries are escaped; imported databases, archives, PDF/DOCX documents and media are treated as untrusted input; tooling downloads only verified, pinned artifacts and talks to localhost only (§8.6, ADR-0011) |
| R10 | GUI **in Polish only** (texts in a single resources module, so a translation remains possible later) |

### 1.2 Out of scope (v1)

- Speaker diarization.
- Automatic folder watching (watcher).
- Real-time database synchronization (network, cloud); migration happens through a file (USB drive / network share).
- Exporting search results.
- Searching inside PDF content or slide text (PDFs and slides only support transcription, see §11).
- Answer generation by an LLM (RAG with synthesis); the system returns source fragments.

## 2. Overall architecture

One desktop application (one process, one installer) with two tabs: **„Wyszukiwanie”** (*Search*, retrieval) and **„Indeksowanie”** (*Indexing*, ingestion). Both tabs use the same database, configuration, source folder and model directory. The diagram shows the typical two-machine setup running the same application:

```mermaid
flowchart LR
    subgraph PC_A["Computer A (Linux, dev) — ARD, Indexing tab"]
        V[(root-folder/\nsession/*.avi)] --> I1[Audio extraction\nPyAV]
        P[(Session script\nglossary.txt)] --> G[Term glossary\nbuilder]
        I1 --> I2[ASR\nfaster-whisper large-v3]
        G --> I2
        I2 --> I3[Normalization +\nchunking]
        I3 --> I4[Embedding\nONNX Runtime GPU]
        I4 --> DB1[(index.db\nSQLite + FTS5 + sqlite-vec)]
    end
    DB1 <-- "Export / Import\n(replace or merge)" --> DB2
    subgraph PC_B["Computer B (Windows, client) — ARD, Search tab"]
        Q[Query] --> S1[Query embedding]
        Q --> S2[BM25 / FTS5]
        S1 --> DB2[(index.db)]
        S2 --> DB2
        DB2 --> F[RRF fusion\ntop 50]
        F --> R[Reranker\ncross-encoder]
        R --> UI[Top N list +\nplayer + transcript]
        V2[(root-folder/\nsession/*.avi)] --> UI
    end
```

| Component | Responsibility |
|---|---|
| `ard.core` | Database schema and access, configuration, **mode and model manager** (§2.1), GPU detection, text normalization/lemmatization, relative path handling, database export/import |
| `ard.ingest` | Scan, audio extraction, ASR, script glossary, chunking, embedding, job queue in a worker |
| `ard.retrieval` | Hybrid search, RRF, reranking, moment localization |
| `ard.ui` | Main window: shared bar (source folder, database, GPU status), „Wyszukiwanie” and „Indeksowanie” tabs, player, settings, diagnostics |
| `ard.cli` | Development commands: indexing, re-chunking into a new database, database status |

Machine roles are not built into the application. Every computer runs the same app with full functionality; the "Linux indexes, Windows searches" split only reflects how it is used. The client can index new recordings at any time in the „Indeksowanie” tab. Databases are moved and merged between computers by the migration mechanism (§6.6).

### 2.1 Operating modes: retrieval or ingestion, never both

So that every stage has the full 6 GB of VRAM available (largest possible `batch_size`, no OOM risk, no fallback to CPU), the application is in **exactly one mode** at any time, and memory holds only that mode's models.

| Mode | Loaded models | Available in the GUI |
|---|---|---|
| **Search** (default) | embedding (ONNX) + reranker (ONNX), ~2.7 GB VRAM (fp16, measured in M0 and M2) | Search, player, transcript, browsing and scanning the recording list, glossary editing, database export/import |
| **Indexing** | stage A: Whisper (~4.6 GB at batch size 2, ADR-0013), plus the slide OCR model on the CPU (ADR-0039); stage B: embedding (~1.5 GB typically, ~2.1 GB with a full batch of the longest texts). Never both at once | Progress, logs, **„Przerwij”** (*Stop*); search disabled |

```
            application start
                  │  load retrieval models (in background, ~5–10 s)
                  ▼
        ┌──────────────────┐     [Start indexing]       ┌───────────────────────────┐
        │  SEARCH          │ ─────────────────────────► │ SWITCHING                 │
        │ embedding+rerank │                            │ release embedding+rerank  │
        └──────────────────┘                            │ check free VRAM           │
                 ▲                                      └────────────┬──────────────┘
                 │                                                   ▼
   ┌─────────────┴─────────────┐                        ┌───────────────────────────┐
   │ SWITCHING                 │   finish / Stop /      │ INDEXING                  │
   │ release ingestion models  │◄────── error ──────────│ A: Whisper → ASR of queue │
   │ load embedding+rerank     │                        │    release Whisper        │
   └───────────────────────────┘                        │ B: embedding → chunks     │
                                                        │    release embedding      │
                                                        └───────────────────────────┘
```

- The **mode manager** (`ard.core.models.ModeManager`) is the only place that loads and releases models. Retrieval models live in the GUI process, ingestion models only in a separate **worker process** (§2.2). It implements the state machine `RETRIEVAL → SWITCHING → INGESTION → SWITCHING → RETRIEVAL`. Using a model outside the current mode is a programming error (assertion), never a silent reload.
- **Releasing memory:**
  - retrieval models (GUI process): drop the ONNX Runtime sessions, `gc.collect()`, then verify via `pynvml` that VRAM dropped back to the baseline (tolerance ~200 MB);
  - ingestion models: **terminate the worker process**, which guarantees that the driver frees all GPU memory, regardless of any leaks in libraries. Stages A and B run in separate processes started one after another, which gives a hard separation between Whisper and the embedding model.
- The **embedding model** is used in both modes. In indexing mode it is loaded only in stage B, after Whisper has been released, with a larger batch than for queries.
- **Switching cost:** ~10–20 s in each direction (loading Whisper from an SSD takes ~5–10 s), negligible compared to minutes of ASR.
- **Search is disabled during indexing:** the „Wyszukiwanie” tab shows the message „Trwa indeksowanie: wyszukiwanie będzie dostępne po zakończeniu lub przerwaniu” (*Indexing in progress: search will be available when it finishes or is stopped*), with progress and a **„Przerwij teraz”** (*Stop now*) button.
- **Closing the application during indexing** requires confirmation and acts like „Przerwij teraz” (§2.2).
- The same rule applies to CPU (no-GPU mode): one set of models in RAM at a time.
- Exclusivity also holds across processes: only one application instance runs per user (R13, ADR-0003).
- **Development commands** (`ard ingest`, `ard rechunk`) run the same worker processes without the mode manager and have no lock for the use of models; they are not meant to run next to the GUI or each other. The lock of the database they write applies to them too (ADR-0036).

### 2.2 Interrupting indexing at any moment

Indexing runs in a **separate worker process** (`multiprocessing`, `spawn` start method, identical on Linux and Windows). The GUI process only controls it and receives progress through an IPC channel. This makes interruption possible at any time, including places that cannot be interrupted from Python (loading a model, a long native CTranslate2/ONNX call).

**Two buttons in the GUI:**

| Action | Behaviour | Time until search is back |
|---|---|---|
| **„Przerwij teraz”** (*Stop now*) | Interrupts the current operation immediately; the current recording returns to its previous state, finished ones stay in the database | ≤ ~5 s + loading the retrieval models (~5–10 s) |
| **„Zatrzymaj po bieżącym nagraniu”** (*Stop after current recording*) | Finishes the current recording. In stage A, the recordings already transcribed in this run still go through stage B, so they become searchable; then indexing ends normally | after the current recording and the short stage B |

**How "Stop now" works (two steps):**
1. **Cooperative interruption:** the GUI sets a flag (`multiprocessing.Event`). The worker checks it at every loop point:
   - audio extraction: every PyAV packet (a fraction of a second);
   - ASR: between consecutive segments yielded by the faster-whisper generator, i.e. every batch of 30 s windows (~1–3 s on GPU);
   - embedding: every chunk batch (< 1 s);
   - database write: the flag is checked right before the transaction; the write itself is short (about a second at most) and is finished.

   When it sees the flag, the worker cleans up (releases the audio buffer) and exits on its own; a recording whose write had already begun is kept as finished.
2. **Hard interruption:** if the worker does not exit within **5 s** (e.g. Whisper is still loading or a long native call is running), the GUI terminates it (`Process.terminate()`, then `kill()` after another 2 s). The operating system then frees all of the process's memory, including VRAM.

**Why interruption is always safe for the data:**
- Every database write is a single SQLite transaction in WAL mode, and SQLite guarantees atomicity even when the process is killed: an uncommitted transaction is simply discarded the next time the database is opened. The database never contains half a recording.
- A recording interrupted in stage A stays `pending`; one interrupted in stage B stays `transcribed` (the transcription is not lost, §5).
- Audio is decoded into memory, not into temporary files (ADR-0030), so an interrupted worker leaves no files behind; other temporary files (import copies) carry the process PID in their name, and orphans of processes that no longer exist are deleted when the app or indexing starts.
- After an interruption, the GUI verifies via `pynvml` that VRAM is back to the baseline before loading the retrieval models.

**When the button is active:** from clicking „Uruchom indeksowanie” until search mode is back, i.e. while releasing the retrieval models, loading the ingestion models, extracting, running ASR, embedding and writing. Interrupting during the switching phase cancels the start and restores search mode right away.

## 3. Technology stack

| Area | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Best ecosystem for ML models; packaged into an executable |
| GUI | PySide6 (Qt 6.x, LGPL) | Cross-platform; built-in `QMediaPlayer` with the FFmpeg backend (default in Qt 6.5+ on Linux and Windows, same codec set on both: avi/mp4/mkv, Xvid/H.264/H.265, MP3/AAC) |
| Audio extraction | PyAV (wheel bundles the FFmpeg libraries) | No external `ffmpeg.exe`, no subprocess calls |
| ASR | `faster-whisper` (CTranslate2) + `large-v3` model (float16, batch size 2; ADR-0013) | Best Polish quality among local models; ~4.6 GB VRAM, fits an RTX 3060 Laptop (6 GB); no PyTorch. `int8_float16` (batch 8, ~50 % faster) is evaluated in M4 |
| VAD | Silero VAD (built into faster-whisper) | Skips silence, reduces hallucinations |
| Embeddings | `sdadas/mmlw-retrieval-roberta-large` (1024 dim) as the main candidate; `BAAI/bge-m3` as the alternative | Top of the Polish retrieval benchmark PIRB; final choice based on evaluation (§10) |
| Reranker | `sdadas/polish-reranker-roberta-v3` (Gemma Terms of Use, ADR-0015) as the main model; `BAAI/bge-reranker-v2-m3` (Apache 2.0) as the alternative | A cross-encoder significantly improves top-10 precision |
| Embedding/reranker inference | ONNX Runtime GPU 1.26 (last CUDA 12 build, ADR-0016) (CUDA EP), CPU EP fallback; models exported to ONNX (fp16) at build time | No PyTorch in the package (~2.5 GB less), fast startup |
| Database | SQLite (WAL) + FTS5 + the `sqlite-vec` extension | One file, no server, easy copying; ~50k chunks for 500 h → brute-force KNN in ~0.1 s (measured in M0) |
| Polish lemmatization | Morfeusz 2 (`morfeusz2`, SGJP dictionary, BSD) | Dictionary lemmas for Polish inflection in BM25; binary wheels for Linux and Windows; fast (ADR-0028) |
| PDF | `pypdfium2` (PDFium, Apache-2.0 / BSD) | Fast and accurate text extraction; license compatible with distribution (ADR-0006) |
| Slide OCR | Chosen in M2 by a spike (EasyOCR, RapidOCR, OnnxTR), on the CPU (ADR-0039) | Reads the slides filmed in the recordings; commercial-use licence (ADR-0037), packaged without PyTorch |
| Polish word frequency | `wordfreq` | Telling technical terms apart from common words |
| Fuzzy matching | `rapidfuzz` | Post-correction of terms (optional) |
| Packaging (shared) | PyInstaller (onedir), one `ard.spec` file with per-OS sections | Same build process on both platforms |
| Linux installer | AppImage (`appimagetool`) from the PyInstaller output | One file, works on most distributions without root; desktop integration on first start (§8) |
| Windows installer | Inno Setup, not code-signed (ADR-0021), per-user install (ADR-0023) | Standard installer, Start menu shortcut, uninstaller; no administrator rights needed; SmartScreen warns on install |
| Developer mode | `uv sync` + `uv run ard` (from source) | Day-to-day work on the dev machine |
| CUDA | CUDA 12 runtime from the pip wheels `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`, `nvidia-cudnn-cu12` (cuDNN 9), `nvidia-cufft-cu12`, `nvidia-curand-cu12`, bundled in the package / venv | Independent of any CUDA Toolkit installed on the system; only a driver ≥ the minimum is required (§8.1); CUDA 12 keeps the widest driver range (ADR-0016); shared by CTranslate2 and ONNX Runtime |
| Project management | `uv`, `pyproject.toml`, single package `ard` | |
| Evaluation (dev machine only, ADR-0005) | MLflow in `docker compose` (+ Postgres), `ranx`, `jiwer`, local LLM via Ollama for test-set suggestions | Repeatable experiments with history; standard IR/ASR metrics; client data never leaves the machine. Separate `eval` dependency group, never bundled |

## 4. On-disk data layout

```
<root-folder>/                       # configured separately on each machine; never a drive root
├── Session_2026-01-15/              # folder name = session name
│   ├── lecture_01.avi               # any file with a supported extension is a recording
│   ├── day_2/lecture_02.mp4         # subfolders are searched too
│   ├── skrypt_sesji.pdf             # (optional) the session script: PDF/DOCX/TXT with "skrypt" in its name
│   ├── glossary.txt                 # (optional) manual term glossary for the session
│   └── notes.xlsx                   # any other file is ignored
└── Session_2026-02-03/
    └── ...
```

The structure is enforced (ADR-0022):
- **Session** = a first-level folder of `root-folder`, named after the session, that contains at least one recording. The session is always the first path segment.
- **Recordings** = files with a supported extension (below) anywhere inside the session folder, subfolders included; the file name does not matter.
- **Session script** = one PDF, DOCX or TXT file whose name contains `skrypt` (case-insensitive), anywhere in the session folder. If there are several, the first by relative path is used and the others are reported as a warning. Together with `glossary.txt` at the top of the session folder it is the only material for the term glossary (§11).
- Hidden and system folders (names starting with `.` or `$`, `System Volume Information`, `lost+found`, `found.NNN`) are skipped at every level. Every other file is ignored silently.
- **Errors:** a folder that is the root of a drive or mount point, the user's home folder or an operating-system folder is not accepted as `root-folder`; neither is one without any session. Recordings lying directly in `root-folder` are an error too. For a folder that was accepted earlier, such an error blocks the scan and indexing until it is fixed; search over the existing database still works.
- The database stores **only paths relative** to `root-folder`, with `/` as separator (e.g. `Session_2026-01-15/lecture_01.mp4`). The full path is built at runtime: `config.root_folder / rel_path`.
- **Primary recording format: AVI.** Also supported: `.mp4 .mkv .mov .wmv .webm .m4v` (configurable list) and audio files (`.mp3 .wav .m4a`). AVI handling details in §6.7.

### 4.1 Application file locations

Paths are determined by the `platformdirs` library:

| What | Windows | Linux |
|---|---|---|
| Program | `%LOCALAPPDATA%\Programs\Audio Retrieval Desktop\` (per-user install, no administrator rights; ADR-0023) | `~/Applications/ARD-<version>-x86_64.AppImage` (dev mode: repository + `.venv`) |
| Configuration | `%APPDATA%\AudioRetrieval\config.toml` | `~/.config/AudioRetrieval/` |
| Models | `%LOCALAPPDATA%\AudioRetrieval\models\` | `~/.local/share/AudioRetrieval/models/` |
| Database (default, configurable) | `%LOCALAPPDATA%\AudioRetrieval\index.db` | `~/.local/share/AudioRetrieval/index.db` |
| Logs | `%LOCALAPPDATA%\AudioRetrieval\logs\` | `~/.local/state/AudioRetrieval/logs/` |
| Temporary files (import copies) | `%TEMP%\AudioRetrieval\` | `$TMPDIR/AudioRetrieval/` |

### 4.2 Path portability Linux ↔ Windows

The database is produced on Linux and used on Windows, so `rel_path` must be identical on both systems:
- The separator is always `/`. Conversion to an OS path happens only in `paths.py`.
- Names are normalized to **Unicode NFC** (Polish characters can come in different forms, e.g. from macOS or through Samba).
- Windows is case-insensitive, Linux is not. The scan reports names of files or folders that differ only in case as **collisions** (they block indexing, see below), and on either system a missing file is looked up again with a case-insensitive match.
- Names that are not allowed on Windows (the characters `<>:"\|?*`, reserved names `CON`, `NUL`…, a trailing dot or space) and case collisions **block indexing** when they occur among the recordings selected for processing. The „Indeksowanie” tab lists them with the reason, and the user renames the files; the app never renames them. Problems in recordings that are not selected are listed but do not block the run (ADR-0002).
- `file_mtime` changes when files are copied between file systems, so file identity is decided by the `fingerprint` (§6.2).

The configuration does not need manual editing. `root_folder` and `db_path` are set in the GUI („Wybierz folder źródłowy”, „Wybierz plik bazy” (*Choose database file*)), and the TOML file just stores them. Example `config.toml`:

```toml
root_folder = "D:/Recordings"
db_path     = "D:/Recordings-index/index.db"
top_n       = 10
device      = "auto"        # auto | cuda | cpu
```

## 5. Data model (SQLite)

One SQLite file holds everything. The full DDL, the `meta` keys and the migration rules are in LLD §4.3.

- `meta`: key/value metadata, checked on open and import: the database identity (`db_id`, `host_name`), `schema_version`, the embedding model with revision and dimension, timestamps and the app version that last wrote the database (`app_version`).
- `sessions`: one row per first-level folder (session name).
- `recordings`: one row per recording, by `rel_path` relative to the root folder, with size, mtime and a `fingerprint` (SHA-256 of the size and 16 evenly spread 1 MB samples, the whole file below 16 MB; ADR-0025), the app versions that wrote its transcription and its index (ADR-0025), the chunking parameters of its chunks (ADR-0026), the duration from decoded audio, codecs, `seek_warning`, the `status` (`pending | transcribed | done | error`) and the provenance used when merging (`processed_at`, `origin_host`, `origin_db_id`).
- `segments`: the full transcript per recording, with word timestamps (context view in the GUI).
- `chunks`: the search units, with the segment range, the text and the normalized, lemmatized text (surface forms and lemmas, ADR-0028).
- `chunks_fts` (FTS5 over the lemmatized text, diacritics folded) and `chunks_vec` (`sqlite-vec`, 1024-dim cosine vectors with the session as a filter column).

**Consistency:** indexing has two stages (§2.1, §6.1), and each is written transactionally per recording. Stage A writes the segments and the status `transcribed`. Stage B writes chunks, FTS and vectors plus the status `done` in a single transaction. An interruption leaves no partial data: the interrupted recording returns to its previous state (`pending` or `transcribed`), and the next run resumes from the right stage, so the costly transcription is never repeated. A recording that fails gets the status `error` with the reason, except for temporary failures, which keep the previous status (ADR-0033). Search sees only `done` recordings.

**Compatibility:** when opening a database, the app compares `meta.embedding_model` and `schema_version` with its own configuration. On a mismatch it shows a clear message instead of returning wrong results.

**Estimated size for 500 h:** ~50k chunks × 4 KB (fp32 vector) ≈ 200 MB, plus ~150 MB of text, FTS and segments. In total **< 0.5 GB**.

## 6. Ingestion pipeline („Indeksowanie” tab)

### 6.1 Flow

```
[Scan root-folder] → recording list with status (new / changed / transcribed / done / error)
        │  the user selects recordings or whole sessions → [Start indexing]
        ▼
mode switch: release the retrieval models (§2.1)

STAGE A: transcription (only Whisper loaded), for every `pending` recording:
  1. Prepare the session's term glossary and script passages (by hash)    §11
  2. Audio extraction → 16 kHz mono float32 in memory (PyAV), AVI checks,  ~10-60 s  §6.7
     memory check (ADR-0030);
     in parts if too long (ADR-0032)
     one recording at a time (ADR-0034)
  3. ASR faster-whisper (BatchedInferencePipeline, VAD, word_timestamps)    ~5-10 min / 1.5 h
     with slide OCR: read sampled video frames on the CPU (ADR-0039)
     with a script and/or slides: build prompts per stretch (script passage
     aligned by speech and slide text; slide terms without a script),
     then a second pass with them (ADR-0038, ADR-0039)                       x2
  4. Post-processing: hallucination filter, (optional) term correction      §6.3
  5. Write segments, status `transcribed`, release the audio buffer
→ release Whisper

STAGE B: embedding (only the embedding model loaded), for every `transcribed` recording:
  6. Chunking                                                                §6.4
  7. Normalization + lemmatization → text_stem (surface forms and lemmas, ADR-0028)
  8. Chunk embedding (large batch, fp16, GPU)                                ~5-10 s
  9. Transactional write of chunks, FTS, vectors; status `done`
→ release the embedding model

mode switch: load the retrieval models, re-enable search
```

**Estimated time for a 1.5 h recording on an RTX 3060 Laptop:** about 6–12 min. 500 h means about 35–65 h of machine time, which can be spread over many runs.

### 6.2 Change detection

- **New:** `rel_path` not in the database.
- **Changed:** different `file_size`/`file_mtime` and a different `fingerprint`. The recording is **flagged** as changed on disk; its transcription and chunks stay searchable and it is not reprocessed until the user confirms it („Przetwórz ponownie”; ADR-0029). When only the mtime changes (e.g. after copying), the fingerprint avoids any flag. The fingerprint is computed only when size or mtime differ, or for a new file (ADR-0025).
- **Deleted from disk:** marked in the GUI; removed from the database at the user's request.
- **Renamed / moved** files with the same fingerprint within the root are detected as a path change, without re-transcription.

### 6.3 ASR parameters

```python
model = WhisperModel("large-v3", device="cuda", compute_type="float16")
pipeline = BatchedInferencePipeline(model)
segments, info = pipeline.transcribe(
    wav_path,
    language="pl",
    task="transcribe",
    batch_size=2,                       # fits 6 GB in fp16; 4 does not (ADR-0013)
    vad_filter=True,
    vad_parameters={"min_silence_duration_ms": 500},
    word_timestamps=True,
    beam_size=5,
    condition_on_previous_text=False,   # reduces loops/hallucinations in long recordings
    hotwords=stretch_hotwords,          # second pass: terms of the aligned script passage (§11)
    initial_prompt=stretch_prompt,
)
```

- **CPU fallback:** `large-v3-turbo` with `compute_type="int8"`, chosen automatically when CUDA is not available at all (no GPU, driver too old, §8.1). The command `ard ingest` uses it only on request (ADR-0035).
- **Not enough free VRAM or a GPU error (ADR-0004):**
  - Before stage A, if free VRAM is below the model's requirement, the user chooses: retry (after closing other programs), the lighter model `large-v3-turbo` on the GPU, the CPU, or cancel.
  - During a stage, CUDA out-of-memory automatically halves the batch size and retries the current recording, down to 1.
  - Any other GPU error, or out-of-memory at batch size 1, stops the stage and asks whether to continue on the CPU.
  - The model and device used are stored per recording.
- **Hallucination filter:** drops segments with `no_speech_prob > 0.6` and a low `avg_logprob`, repeated n-grams, and known Whisper hallucination phrases for Polish (e.g. „Napisy wykonane przez…", „Dziękuję za uwagę." in silence).
- **Model order in VRAM:** per §2.1, first ASR of all selected recordings (Whisper only), then embedding of all of them (embedding model only). Each model is loaded once per indexing run, and the whole GPU memory is available to the current stage, which makes `batch_size=2` possible in float16 with beam 5; batch 4 and above run out of memory on 6 GB (measured in M0, ADR-0013).

### 6.4 Chunking

For lectures (one speaker, continuous narration):

- The base unit is the **Whisper segment** (usually a sentence or part of one).
- Segments are joined into a chunk until it reaches **~45 s or ~180 words** (hard limit 60 s / 300 words; the embedding model's limit is 512 tokens).
- A chunk boundary preferably falls at the end of a sentence (`.?!`) or in a pause > 1.5 s (from VAD).
- **Overlap:** the last ~10 s (whole segments) of the previous chunk are repeated at the start of the next one, so information at the boundary is not lost.
- `start_s` = start of the first word, `end_s` = end of the last word (from word timestamps).
- The embedded text (not the displayed text) gets a context prefix `"<session name> / <file name>: "`, which helps with queries about a lecture's topic.
- A **short last chunk** (under half the target length) is appended to the previous chunk when the hard limits allow; otherwise the two are combined and split into two chunks of about equal length (ADR-0031).

The parameters are settings in the advanced settings (ADR-0026), and every indexed recording stores the parameters of its chunks together with the chunking algorithm version (ADR-0031). A change applies to newly indexed recordings; the app warns that the database is mixed and offers to re-chunk and re-embed the others, which needs **no** re-transcription because the segments stay in the database. Search keeps working on mixed chunks; only a different embedding model, revision or dimension blocks it.

### 6.5 GUI: the „Indeksowanie” tab

- The source folder and the database are chosen in the shared window bar (§7.4). After the folder changes, the recording list in this tab refreshes automatically (scan only, no processing).
- Tree: sessions with their recordings, with columns: status, duration, processing date, number of chunks.
- Selecting recordings and sessions for processing happens in search mode and loads no models.
- Buttons:
  - **„Skanuj”** (*Scan*);
  - **„Uruchom indeksowanie”** (*Start indexing*): selected / all new; switches the mode, §2.1;
  - **„Przerwij teraz”** (*Stop now*) and **„Zatrzymaj po bieżącym nagraniu”** (*Stop after current recording*): active for the whole indexing run, §2.2;
  - **„Przetwórz ponownie”** (*Reprocess*), also for recordings flagged as changed on disk (ADR-0029).
- Before starting, a confirmation dialog shows the number of recordings, the estimated time, and a note that search will be unavailable until indexing ends.
- Progress bar: stage (switching / A: transcription / B: embedding), current recording, whole queue, estimated time left; log panel; VRAM indicator.
- **Failed recordings** (R7a, ADR-0027): a list that fills during the run (path relative to the source folder, stage, reason in Polish) and stays after it, with „Przetwórz ponownie” for the failed recordings, which resumes at the stage that failed (a finished transcription is kept). Temporary failures (file missing or changed, not enough RAM) are listed only during the run; those recordings stay in the queue. An unavailable source folder stops the run (ADR-0033).
- Preview of the term glossary generated from the session script, editable and savable to `glossary.txt`.
- List of structure problems: Windows-incompatible names and case collisions (they block indexing of the selected recordings, §4.2), source folder errors (§4, ADR-0022) and extra session scripts.
- **„Eksportuj bazę…”** (*Export database…*) / **„Importuj bazę…”** (*Import database…*) (§6.6); also in the „Plik” (*File*) menu. Import is unavailable during indexing.
- Settings: device (auto/cuda/cpu), ASR model, batch size.

### 6.6 Database migration between computers

Ingestion can run on both computers, so migration supports both directions and two modes. Databases do not depend on paths (only `rel_path`), so the file works on any machine with the same subfolder layout.

**Export:**
- A consistent snapshot via the SQLite Online Backup API (safe while the database is open, also during indexing; it then contains only committed recordings), with a WAL checkpoint and `VACUUM INTO`.
- The file `ard-<host>-<date>.ardb` (SQLite with the `.ardb` extension) is written to the chosen drive or network share. Optionally only selected sessions are exported.
- The size is < 0.5 GB for 500 h, so the export takes seconds, and copying over USB 3 or LAN up to a few dozen seconds.

**Import, „Zastąp” (*Replace*) mode:**
- The current database is archived first (`index.db.bak-<date>`, the last 3 copies are kept), then swapped atomically (write to a temporary file and `os.replace`).
- For use when indexing happens on one machine only.

**Import, „Scal” (*Merge*) mode (default):**
- The merge unit is the **recording** (a `recording` with its segments, chunks, FTS and vectors). Recordings are independent of each other, so merging is simple and deterministic.
- Matching by `rel_path`, and when the path differs, by `fingerprint` (detects moved files).

| Situation | Action |
|---|---|
| Recording only in the imported database | Added |
| Recording only in the local database | Kept |
| In both, same `fingerprint` | Newer `processed_at` wins (e.g. reprocessed with a better glossary); equal ones are skipped |
| In both, different `fingerprint` (file changed) | The version matching the file on the local disk wins; if the file is missing, the newer `processed_at` |
| Different statuses in the two databases | The more advanced version wins: `done` > `transcribed` > `pending` / `error` |

- Before merging, `embedding_model`, `embedding_dim` and `schema_version` are checked for compatibility. An older schema is migrated automatically. With a different embedding model, the import is blocked with a message that offers to re-embed the imported database (segments are in the database, so no re-transcription).
- The whole merge runs in one transaction (`ATTACH DATABASE` and `INSERT … SELECT`). IDs are renumbered and the FTS and vec indexes updated. A backup is made before merging, as in „Zastąp” mode.
- Before committing, a summary is shown, e.g. „+12 nagrań, 3 zaktualizowane, 0 konfliktów” (*+12 recordings, 3 updated, 0 conflicts*).
- For 500 h, merging takes under a minute.

**Typical flow in this project (Linux dev and Windows client):** indexing and quality tests on Linux, then „Eksportuj”, moving the `.ardb` file (USB / LAN), and on Windows „Importuj → Scal” (or „Zastąp” if the client does not index on their own). The file format is identical on both systems, because SQLite is platform-independent.

**Recommended workflow with two indexing machines:** each machine processes different sessions, and from time to time they exchange databases in both directions („Eksportuj” on A, „Importuj → Scal” on B, and vice versa). Processing the same recording twice does not corrupt data, it only wastes GPU time. The „Indeksowanie” tab shows a "processed on" column (`origin_host`).

### 6.7 AVI file handling

AVI is an old container with a few known problems that affect timestamp and seeking accuracy:

| Problem | Effect | Solution |
|---|---|---|
| Typical AVI codecs: MPEG-4 ASP (Xvid/DivX), MJPEG, H.264; audio MP3 (often VBR), PCM, AC-3 | No support in the player | PyAV and the FFmpeg backend of Qt Multimedia support all of them; M0 tested generated files of each kind, and the client's real files are checked once a sample is available, at the latest in M9 (ADR-0017) |
| **VBR MP3 in AVI**: inaccurate audio timestamps | Transcript timestamps drift relative to the video (growing over the recording) | Time computed from the **number of decoded samples** (not from packet headers); resampling with `av.AudioResampler` to 16 kHz while preserving continuity; control check: audio duration vs video duration (tolerance ±1 s), with a warning in the log and the recording status when exceeded |
| **Missing / damaged index** (`idx1`, e.g. interrupted recording) | Slow or inaccurate seeking in the player, wrong file duration | Ingestion detects the missing index and flags the recording "seeking may be inaccurate"; duration is computed from decoding, not from the header. The client's files are **never modified** (no remux) |
| Files > 2 GB (OpenDML / AVI 2.0) | Older parsers truncate the file | FFmpeg supports OpenDML; covered by tests |
| Seeking to a keyframe (sparse keyframes in Xvid, even every 10 s) | Playback starts a few seconds away from the target | Qt (FFmpeg) decodes from the keyframe up to the requested position; additionally the 3 s pre-roll (§7.3) masks the inaccuracy |

The `recordings` table also stores `container`, `video_codec`, `audio_codec` and `seek_warning` (flag), which helps diagnose problematic files.

## 7. Retrieval pipeline („Wyszukiwanie” tab)

### 7.1 Query flow

```
query (word / phrase / sentence / description)
   │
   ├─► normalization + lemmas ───► FTS5 MATCH (BM25) ────────── top 50 ─┐
   │                                                                    ├─► RRF (k=60) ─► top 50 candidates
   └─► "zapytanie: " + q ─► embedding ─► sqlite-vec KNN (cosine) ─ top 50┘
                                                                            │
                  session filter (WHERE recording.session_id IN …) ◄────────┤ (applied in both branches)
                                                                            ▼
                                         cross-encoder reranker (q, chunk.text) ─► sort ─► top N
                                                                            ▼
                                     moment localization within the chunk (§7.3) ─► results to GUI
```

(`"zapytanie: "` is the query prefix that the mmlw embedding model expects.)

- **Why hybrid:** single-word queries, proper names, abbreviations and symbols (e.g. „RODO", „Kubernetes", „art. 15") are handled poorly by embeddings alone; BM25 catches them. Descriptive queries („jak prowadzący tłumaczył różnicę między…", *how the lecturer explained the difference between…*) are better served by vectors. RRF combines both rankings without weight tuning.
- **Inflection:** BM25 works on `text_stem`, which holds every word's surface form and its Morfeusz 2 lemmas (ADR-0028), so „umowy", „umową" and „umowie" (inflected forms of *agreement*) match each other. The query goes through the same analysis. Diacritics are folded on both sides, so a query typed without Polish characters still matches the same surface forms. A phrase in quotes forces an exact match (`NEAR`/phrase query in FTS5).
- **Deduplication:** adjacent chunks of the same recording that overlap in time (overlap) are merged; the one with the higher score stays. This keeps a single passage from filling the top 10.
- **Latency (GPU):** embedding ~10 ms, KNN ~0.1 s, FTS ~5 ms, reranking 50 pairs ~0.6 s, so **~1 s**. **On CPU** the same 50 candidates are reranked, which takes **~15–25 s** per query; the GUI shows the progress of the query (ADR-0014).

### 7.2 Result format

| Field | Example |
|---|---|
| Rank / score | 1 · 0.93 |
| Session | `Session_2026-01-15` |
| File | `lecture_02.mp4` |
| Range | `00:47:12 – 00:47:58` |
| Fragment | chunk text with the matched words **highlighted** (by lemmas and surface forms) |
| Link | `ard://open?path=Session_2026-01-15/lecture_02.mp4&t=2829` (internal, handled by the app) |

Clicking a result opens the recording in the built-in player at position `t`. Result context menu:
- „Otwórz w zewnętrznym odtwarzaczu" (*Open in external player*): VLC with `--start-time` if installed, otherwise the default player from the start of the recording;
- „Kopiuj odnośnik" (*Copy link*): path, timestamp and text;
- „Pokaż w folderze" (*Show in folder*).

### 7.3 Timestamp precision

A chunk is ~45 s long, and playback should start as close as possible to the relevant statement:
1. Within the winning chunk, the **segment** with the most hits on the query terms is chosen. Without lexical hits, the segment with the highest embedding similarity is chosen (segment embeddings of the chunk are computed on the fly; it is only a few sentences, so the cost is negligible).
2. Playback starts **3 s before** that segment (pre-roll, configurable).

### 7.4 GUI: main window and the „Wyszukiwanie” tab

The mockup shows the GUI as the user sees it (in Polish):

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Folder źródłowy: D:\Nagrania            [Wybierz folder źródłowy]   [⚙]   │
│ Baza: index.db (215 nagrań)                          GPU: RTX 3060 ✓       │
├─[ Wyszukiwanie ]──[ Indeksowanie ]─────────────────────────────────────────┤
│ [ Wpisz szukaną frazę…                                   ] [Szukaj]  N:[10]│
│ Sesje: [☑ Wszystkie ▾]                                                     │
├───────────────────────────────┬────────────────────────────────────────────┤
│ WYNIKI                        │  ┌──────────────────────────────────────┐  │
│ 1. Sesja_2026-01-15           │  │                                      │  │
│    wyklad_02.mp4 47:12–47:58  │  │           ODTWARZACZ WIDEO           │  │
│    „…zgodnie z art. 15 RODO   │  │                                      │  │
│    administrator musi…"       │  └──────────────────────────────────────┘  │
│ 2. Sesja_2026-02-03           │  ◄◄  ▶  ►►  ━━━━━━━●━━━━━━  47:15 / 1:28:04│
│    wyklad_01.mp4 12:03–12:41  ├────────────────────────────────────────────┤
│    „…"                        │ TRANSKRYPCJA (wyklad_02.mp4)               │
│ 3. …                          │ 46:58  …poprzedni segment…                 │
│                               │▶47:12  zgodnie z art. 15 RODO administrator│
│                               │ 47:20  …                                   │
└───────────────────────────────┴────────────────────────────────────────────┘
```

- **Source folder:**
  - The „Wybierz folder źródłowy” button opens the system folder dialog, and the path is remembered. A folder that breaks the structure rules (a drive root, the home folder, a system folder, no session, recordings outside a session; §4, ADR-0022) is refused with a message naming the reason.
  - On first start (or when the folder no longer exists), the app asks for it and for the database file / import.
  - After a choice, it checks whether the database's files exist under the new path and shows e.g. „Znaleziono 212 z 215 nagrań” (*Found 212 of 215 recordings*).
- **Session filter:** multi-select list with a search box, remembered between runs.
- **N** from 1 to 50, default 10.
- **Context view:** the full transcript of the recording (from the `segments` table) scrolls in sync with the player, and the current segment is highlighted. Clicking a segment seeks the video. The fragment from the result is additionally marked.
- Shortcuts: `Enter` (search), `↑/↓` (results), `Space` (play/pause), `←/→` (±5 s).
- **Status indicators:**
  - mode (Search / Switching / Indexing);
  - model loading at startup, missing database, model mismatch;
  - video file missing under `root-folder` (e.g. a wrong root, which matters with two machines);
  - CPU mode.
- **In indexing mode** the query field and the result list are disabled and replaced by a message with progress and the „Przerwij teraz” button. The player and the transcript of the last results stay available, because they need no models.

## 8. Installation and distribution

| | Audio Retrieval Desktop |
|---|---|
| Contents | Python runtime, PySide6, PyAV, CTranslate2, ONNX Runtime GPU, CUDA 12 / cuDNN 9 libraries |
| Models (offline pack) | Whisper large-v3 (CT2 fp16, ~3.1 GB), Whisper large-v3-turbo (CPU fallback, ~1.6 GB), embedding ONNX (~0.85 GB), reranker ONNX (~0.85 GB; Gemma terms and NOTICE included, ADR-0015) |
| Installer size (without models) | ~1.4 GB (Windows `.exe`), ~1.8 GB (Linux `.AppImage`); ~3.6 GB once installed (M1a) |

Both platforms are built from the same code and the same `ard.spec`. Only the last packaging step differs:

| | Linux | Windows |
|---|---|---|
| Artifact | `ARD-<version>-x86_64.AppImage` | `ARD-Setup-<version>.exe` |
| Tool | PyInstaller + `appimagetool` | PyInstaller + Inno Setup |
| Installation | Copy the file to `~/Applications/`, `chmod +x`, run; no root | Installer wizard (Next → Next) |
| System integration | On first start the app offers „Dodaj do menu aplikacji” (*Add to application menu*): `~/.local/share/applications/ard.desktop`, icon, `ard://` registration via `xdg-mime` | Start menu shortcut, entry in "Apps & features", `ard://` registration in the registry |
| Uninstall | „Usuń integrację” (*Remove integration*) in the app menu, then delete the AppImage | Standard uninstaller |
| Model pack | Chosen in the first-run wizard (detected automatically next to the AppImage) | Detected by the installer next to `Setup.exe` or chosen in the wizard |
| System requirements | glibc ≥ 2.34 (Ubuntu 22.04+, Debian 12+, Fedora 35+; ADR-0024); no `libfuse2` needed (static AppImage runtime), `--appimage-extract-and-run` as the fallback where FUSE is unavailable | Windows 10 22H2 / 11, x64 |

- The AppImage is built on the oldest supported system (an Ubuntu 22.04 container, ADR-0024), so it runs on newer distributions.
- A `.deb` package / Flatpak is a possible extension (§14), but not required in v1.
- **Models as an offline pack:**
  - One pack `ARD-models-<version>.zip` (~6.5 GB, all models), with a `manifest.json`: model name, source revision, SHA-256 of every file, pack version.
  - The installer automatically detects a pack lying next to `Setup.exe` (e.g. on a USB drive) and unpacks it. It can also be chosen manually in the first-run wizard („Wskaż paczkę modeli”, *Choose model pack*).
  - After unpacking, the files are verified (SHA-256). Damage produces a clear message, not an error at runtime.
  - Packs are built on the dev machine by `tools/build_model_pack.py`, which downloads the models (the only code that downloads models; besides it, only the packaging scripts fetch pinned, SHA-256-verified build tools, and `src/ard` never accesses the network), exports them to ONNX/CT2, quantizes and packs them. The pack is **identical for Linux and Windows** (ONNX/CT2 models are platform-independent).
  - At runtime the app sets `HF_HUB_OFFLINE=1` and loads models only from local paths, so **no network connection is ever made**.
  - Updating a model means a new pack with a new version. Changing the embedding model requires re-embedding the database (§12), which the app announces when the pack is imported.
- **Requirements:** Linux x64 (glibc ≥ 2.34, ADR-0024) or Windows 10/11 x64; an NVIDIA driver meeting the minimum from §8.1. Without a GPU the app runs on CPU (slower). **RAM:** minimum 8 GB, recommended 16 GB; indexing holds each recording's audio in memory, ~230 MB per hour of recording and transcription needs about 580 MB more per hour (measured in M2), so a 1.5 h recording needs ~2 GB of free memory; a recording that does not fit the free memory is transcribed in parts of at most 2 hours, cut in silence (ADR-0032), and fails with a message naming the memory needed only when not even a short part fits (ADR-0030). Free space: ~12 GB (app ~3.6 GB + models ~6.5 GB + temporary space) plus the database. Nothing else should have to be installed; on Windows this is confirmed on a clean system in M8 (the M0 smoke package ran in a VM that already had Git, uv and Python).

### 8.1 NVIDIA driver compatibility

The drivers on the two laptops differ, the client's driver version is not known, and we have no control over the client's machine. Therefore (ADR-0016):
- **The CUDA runtime ships with the app** (CUDA 12.x, cuDNN 9 from pip wheels) instead of being taken from the system. Only the driver is required from the system. Thanks to *CUDA minor version compatibility*, any driver of the 12 line supports a 12.x runtime.
- **Minimum driver:** ≥ 525.60 (Linux) / ≥ 528.33 (Windows). The app ships CUDA 12, which supports every driver from that minimum upwards, without a pin to a particular machine. ONNX Runtime stays on its last CUDA 12 build (1.26); moving to CUDA 13 would raise the minimum driver to ≥ 580 and needs a new decision.
- **Diagnostics at startup** (`pynvml`): driver version, GPU model, free VRAM. If the driver is too old, there is no GPU, or CUDA initialization fails, the app **switches to CPU automatically** with a visible message („Tryb CPU: zaktualizuj sterownik NVIDIA do ≥ …”, *CPU mode: update the NVIDIA driver to ≥ …*) instead of crashing. The command `ard ingest` is an exception: it stops with the reason, and transcribes on the CPU only on request (`--device cpu`), because a long unattended run would otherwise store weaker transcripts unnoticed (ADR-0035).
- Search on the client also works on CPU, with the same results but ~15–25 s per query because of the reranker (ADR-0014), so a driver problem on the client's side does not block use; the CPU-mode message recommends updating the driver.
- In the „Pomoc → Diagnostyka” (*Help → Diagnostics*) menu, an environment report (OS, driver, CUDA, ONNX Runtime providers, model versions) can be copied and sent to the developer.

### 8.2 Model consistency across systems

Document embeddings are computed on Linux and query embeddings on Windows, so both sides must use **the same model file**:
- An identical ONNX file (same revision and SHA-256, stored in `meta.embedding_model_revision`) and the same ONNX Runtime version on both platforms (`uv.lock` lockfile).
- The same fp16 ONNX file is used on the GPU and on the CPU, so the pack holds one file per model. For the embedding model this is measured (M2: cosine ≥ 0.9999 between GPU and CPU, and the CPU is as fast with fp16 as with fp32); for the reranker, which M0 ran on the CPU only in fp32 and int8, it is checked in M3.
- Small numerical differences between the GPU and the CPU do not change the ranking in practice (M0, fp16 GPU against fp32 CPU: embedding cosine ≥ 0.99999, reranker scores within 0.003 with the same order). A regression test in `tools/eval` compares the top-10 results between Linux and Windows on the same query set.

### 8.3 Build and tests

- **On Linux (main development platform):** development, unit and integration tests on GPU, quality evaluation (§10), producing the database, building and testing the AppImage on a clean system (VM / container with the oldest supported distribution).
- **Windows virtual machine on the dev machine** (KVM/QEMU + virt-manager, Windows 11 x64):
  - **testing the installers** built by GitHub Actions (ADR-0009): the PR test builds before a release, and the final builds after it;
  - **functional tests on a clean system** using VM snapshots (return to a "fresh Windows" state before each installation): installer, model wizard, choosing the source folder, importing a database from Linux, search, player, uninstall;
  - testing the **CPU fallback path**. With no GPU attached, the VM is exactly the "client without a working driver" scenario;
  - the recordings folder shared from the host (virtiofs / Samba share) as `root-folder`, which additionally tests path portability (§4.2).
- **GPU test on Windows (ADR-0018):** run from M0 onwards in a Windows VM on the dev machine with the RTX 3060 passed through (the integrated GPU then drives the host display; working since M0: the frozen package ran ONNX Runtime and Whisper on CUDA in the VM). The client's physical laptop remains the final confirmation before release (M9), with a short checklist: diagnostics, query time, playback.
- **Models:** only those whose own licence and the licences of the models they were derived from allow commercial use (ADR-0037).
- All dependencies allow redistribution: Whisper MIT, mmlw Apache 2.0, bge MIT / Apache 2.0, Qt LGPL, FFmpeg in PyAV LGPL. `polish-reranker-roberta-v3` is under the **Gemma Terms of Use** (a model distilled from Gemma): the model pack ships the terms, a NOTICE file and a note that the files were converted, and the client licence includes the Gemma use restrictions (ADR-0015).

### 8.4 Code portability rules (so that the Windows port is a verification, not a rewrite)

- Paths only through `pathlib` and `platformdirs`; no hard-coded `/home/...`, `C:\...` or separators in strings. Database paths go through `ard.core.paths` (§4.2).
- No shell or system tool calls (`ffmpeg`, `xdg-open`, `nvidia-smi`): everything through Python libraries (PyAV, `pynvml`, `QDesktopServices`). OS-dependent code (desktop integration, `ard://` registration, loading CUDA DLLs) lives in one module, `ard.core.platform`, with `linux.py` / `windows.py` implementations.
- Text files always with `encoding="utf-8"`; file names normalized to NFC.
- File locking: Windows does not allow deleting or replacing an open file. The „Zastąp” import closes all database connections before `os.replace`, and temporary files are closed before deletion.
- Concurrency via `QThread` / `concurrent.futures` with `spawn`-safe code (Windows has no `fork`). The entry point is guarded with `if __name__ == "__main__"` + `multiprocessing.freeze_support()` for PyInstaller.
- Tests (`pytest`) run in CI on `ubuntu` **and** `windows` from the start (CPU, fake models, generated media and the synthetic lecture set of ADR-0019), so incompatibilities show up continuously, not only at the port stage.

### 8.5 Updates and versions (ADR-0008)

- **Versioning (ADR-0009):** SemVer, derived from Conventional Commits by **python-semantic-release**. Work happens on `dev`, which is the repository's default branch and is kept **releasable at all times**: unfinished work stays on milestone branches, and hotfixes are ordinary changes on `dev` followed by a release (ADR-0010); a release is a merge commit of a PR `dev` → `main`, made after the release checklist in the PR is complete. On `main`, CI bumps the version in `pyproject.toml`, updates `docs/CHANGELOG.md`, tags `vX.Y.Z`, creates the GitHub Release with the installers built by CI, and syncs `main` back into `dev`. Every PR to `main` also builds test installers for the VM and client-laptop checks. The version is shown in „Pomoc → O programie” (*Help → About*) and in the diagnostic report. Only **stable** releases are delivered to the client.
- **Delivery folder** `ARD-<version>/`, handed over manually (USB drive, cloud link, network share):
  - `ARD-Setup-<version>.exe` (Windows) and/or `ARD-<version>-x86_64.AppImage` (Linux);
  - `AKTUALIZACJA.txt`: a short Polish note with what changed (the same text as the „Co nowego” window), the update steps, and whether a new model pack is needed;
  - `ARD-models-<pack version>.zip`, only when the release requires a newer pack.
- **Upgrade:**
  - **Windows:** the installer installs over the previous version (fixed Inno Setup `AppId`, per-user install without administrator rights, ADR-0023) and replaces only the program files. Configuration, database and models in `%APPDATA%` / `%LOCALAPPDATA%` are kept.
  - **Linux:** the new AppImage replaces the old file. On the next start, desktop integration updates the path in `ard.desktop`.
  - The model pack is versioned independently. Each app version declares the pack versions it supports; with an unsupported pack it starts in `IDLE` and asks for the new one.
- **Database on the first start:** a backup (`<db>.bak-<date>`), then the forward migration. An older app version refuses a newer database (§12).
- **Rollback:** install the previous installer, then „Plik → Przywróć kopię bazy…” (*File → Restore database backup…*) and choose the backup taken before the migration. Work done after the upgrade is lost.
- **What's new:** on the first start of a new version, a „Co nowego” window lists the user-facing changes in Polish. It is also available under „Pomoc”.

### 8.6 Security and confidentiality (R15, R16, ADR-0011)

The detailed rules and the pre-commit checklist are in the `security` skill (`.claude/skills/security/SKILL.md`).

- **Client data stays local.** Recordings, transcripts, session materials, databases built from them and anything derived from them live only on the dev machine and the client's machine: in `ARD_TEST_MEDIA` (outside the repository), git-ignored directories or local service volumes. They never reach git, CI, issues, PRs, release assets or external services. An exported `.ardb` contains transcripts and is moved only over channels the client agreed to.
- **Tests and examples are synthetic or open.** Unit and integration tests use generated media, text written from scratch on invented topics, and fake models; real Polish speech, where needed, comes from open-licensed sources with the licence recorded. `media` tests on real recordings assert structural properties only and refer to files by neutral IDs.
- **Nothing identifying in the repository.** No names of people or organizations, personal data, proper nouns or subject matter from client sources in code, tests, documents (ADR, CHANGELOG, HLD, LLD, WORKFLOW, README) or commit and PR text. Examples in documents are invented.
- **No secrets in the repository.** Secrets come from environment variables, a git-ignored `.env` or GitHub secrets; a leaked secret is revoked first.
- **Secure code:**
  - SQL values are always bound as parameters; identifiers come from allow-lists in code; FTS5 query expressions are built and escaped in code;
  - imported databases are untrusted: validated, integrity-checked, opened with `trusted_schema` off and merged from a temporary copy (§6.6);
  - stored relative paths must resolve inside the source folder; archives are checked for path traversal and against checksums;
  - no deserialization of untrusted data with `pickle`/`eval`/unsafe YAML; media are decoded in the worker process.
- **Secure communication:** the app makes no network connections (R3); `tools/build_model_pack.py` uses HTTPS with pinned revisions and SHA-256 checks; evaluation services bind to `127.0.0.1`; CI workflows use minimal permissions and actions pinned to a commit SHA.

## 9. Repository structure

```
Audio-Retrieval-Desktop/
├── pyproject.toml                 # uv, single package, entry point `ard`
├── src/ard/
│   ├── __main__.py                # app start: GUI or a command
│   ├── cli/                       # development commands: ard ingest, ard rechunk, ard status
│   ├── core/
│   │   ├── config.py              # TOML, platformdirs
│   │   ├── db/                    # schema, migrations, repositories, backup, export/import/merge
│   │   ├── text/                  # normalization, lemmatization, highlight
│   │   ├── models/                # ModeManager (modes, loading/releasing), ONNX sessions, device detection
│   │   ├── platform/              # linux.py / windows.py: desktop integration, ard://, CUDA DLLs
│   │   └── paths.py               # rel_path ↔ abs path relative to root
│   ├── ingest/
│   │   ├── scan.py
│   │   ├── audio.py               # PyAV, AVI checks
│   │   ├── asr.py                 # faster-whisper
│   │   ├── glossary.py            # session script → terms (§11)
│   │   ├── chunking.py
│   │   ├── job.py                 # selection of the recordings to index
│   │   ├── quality.py             # chunk-quality report
│   │   ├── pipeline.py            # stages A/B, transactions, interruption points
│   │   ├── worker.py              # code of the worker process (spawn)
│   │   └── supervisor.py          # its start, progress IPC, interruption, restart after a crash
│   ├── retrieval/
│   │   └── search.py              # hybrid, RRF, rerank, localization
│   └── ui/
│       ├── main_window.py         # shared bar, tabs, menu
│       ├── search_tab.py
│       ├── ingest_tab.py
│       └── player.py              # QMediaPlayer
├── spikes/                        # technical spikes (dev machine only)
├── tools/
│   ├── build_model_pack.py        # model download, export, quantization, packing
│   ├── dataset/                   # generator of the synthetic lecture set (ADR-0019); the data is a release asset, not in git
│   └── eval/                      # evaluation runner, test-set tools, baseline.json, docker-compose.yml (§10); the test set itself is git-ignored (ADR-0011)
├── build/
│   ├── ard.spec                   # PyInstaller (shared, per-OS sections)
│   ├── icons/                     # ard.png, ard.ico (drawn by make_icons.py)
│   ├── linux/                     # AppImage: AppRun, ard.desktop, build scripts
│   └── windows/                   # Inno Setup: ard.iss
└── tests/
```

## 10. Quality and evaluation

Decisions about models and parameters (embedding, reranker, chunk size, overlap, hybrid weighting) are validated on **our own test set**:

- **Data set:** 3–5 transcribed lectures and ~50–100 queries of different types (single terms, proper names, phrases, descriptive questions), each with the correct time ranges labelled. The set is built from client recordings, so it is client data: it is kept on the dev machine outside git and backed up separately (R15, ADR-0011).
- **Synthetic set (ADR-0019):** short lectures in specialist fields written from scratch, read by a Polish text-to-speech model with room noise, with matching session scripts (PDF) and labelled queries. It is published as a release asset (not in git) and used by CI and for quick checks; its metrics are not representative of real lectures, so decisions rely on the client set above, which is evaluated only on the dev machine.
- **Retrieval metrics:** Recall@10, MRR@10, nDCG@10. A result counts as a hit when its range overlaps the labelled fragment.
- **ASR metrics:** WER on 2–3 manually corrected 10-minute fragments, plus a separate *Term Error Rate* for glossary terms (measures the effect of the session script, §11). The script guidance (ADR-0038) is also measured by the words it repairs and the words it breaks, on a synthetic set whose sessions share one script (`testdata-v2`).
- **Baseline comparisons:** BM25 vs dense vs hybrid vs hybrid + reranker; mmlw vs bge-m3; with and without the session script.
- **Localization error:** for hits, how far the playback start is from the start of the labelled statement, in seconds (median and 90th percentile); it guides the chunk size and the pre-roll (§7.3).
- **Performance:** query latency (p50/p95) on GPU and CPU, indexing throughput (audio hours per hour), peak VRAM per stage.
- **Cross-platform consistency:** top-10 results for the same queries on Linux and Windows (§8.2).
- The `tools/eval` script runs on every parameter change (quality regression).

**Tooling (dev machine only, ADR-0005):**
- **MLflow** runs in `docker compose` (MLflow server + Postgres + artifact volume, `http://localhost:5000`). Every evaluation run logs its parameters, metrics, model versions, the test-set hash and the per-query rankings as artifacts.
- **Metrics:** `ranx` (retrieval metrics, significance tests between variants) and `jiwer` (WER/CER).
- **Accepted baseline:** `tools/eval/baseline.json` in the repository, with aggregate metrics only (no query texts or per-query results, ADR-0011). MLflow keeps the full history; the repository keeps the last accepted result, which milestones and releases are checked against.
- **Building the test set:** queries and labelled time ranges are written by the developer. A **local** LLM (Ollama in the same compose stack) suggests candidate queries for selected fragments, which are accepted, edited or rejected in a CLI tool. Client recordings and transcripts never leave the machine.
- All evaluation tooling is a separate `eval` dependency group. The application never imports it, and it is not part of the installer. `tools/eval` may only talk to services on localhost; the application itself makes no network connections (R3).

## 11. Using the session script to improve transcription

**Sources:** the session script (one PDF, DOCX or TXT file with `skrypt` in its name, anywhere inside the session folder, §4), plus a manual `glossary.txt` file at the top of the session folder (one term per line, always included with the highest priority). Other PDFs are not used, and there are no global materials shared by all sessions (ADR-0022). The DOCX text extraction library is chosen in M4.

**Term extraction (once per session, cached by file hash):**
1. Text from the script: PDF via `pypdfium2` (ADR-0006), with headers/footers that repeat across pages removed; DOCX and TXT as plain text.
2. Candidates: words and 2–3-grams, including proper names (capital letter mid-sentence), acronyms (`[A-ZĄĆĘŁŃÓŚŹŻ]{2,}`), terms with digits/symbols (e.g. „ISO 27001", „art. 15").
3. Scoring: frequency in the script × rarity in general Polish (`wordfreq`; the rarer, the more important). Common words are dropped.
4. Every term keeps all its **surface forms** (inflected variants) found in the materials, grouped by stem (ADR-0007).
5. Result: a list of terms sorted by score, for preview and editing in the „Indeksowanie” tab. How to write `glossary.txt` is described in `docs/GLOSSARY.md`.

**Use in ASR (ADR-0038):** a session script usually covers about ten recordings, while Whisper takes only ~200 tokens of `hotwords` and prompt. The terms are therefore chosen per stretch of a recording, from the part of the script that the lecturer is talking about.
- **Without a script:** one pass; `glossary.txt` terms as `hotwords` for the whole recording.
- **With a script, pass 1:** as without a script.
- **Alignment:** the script is split into passages of a few paragraphs. The pass-1 transcript, in windows of about half a minute, is compared with them by lemmas (§7, ADR-0028), weighting rare words. A path through the passages is chosen that mostly moves forward through the session (the recordings follow each other), allows jumps back and stretches that match no passage (a digression, questions from the room, a break).
- **Pass 2:** every aligned stretch is transcribed again; `hotwords` take the `glossary.txt` terms and the rarest terms of its passage and the neighbouring ones, and `initial_prompt` a sentence of the passage in the lecture's style. Its result replaces pass 1 for that stretch; stretches without a passage, or with a weak match, keep pass 1.
- Stage A takes about twice as long for a session with a script (user decision).

**Slide text (ADR-0039):** during pass 1, frames sampled every few seconds are read by an OCR model on the CPU (frames that barely change are skipped), giving the slide text per stretch.
- **With a script:** the slide text is a second alignment signal, weighted above the speech; Whisper still gets the text of the aligned script passage, never the slide text.
- **Without a script:** the names and terms read from the slides of a stretch (rare words, capitalized words, acronyms; OCR noise dropped) become its `hotwords` in pass 2, which then covers only the stretches with a readable slide.
- **Settings:** `ingest.script_guidance` and `ingest.slide_ocr` in `config.toml`, both on by default; with both off, stage A makes one pass as before. They are part of `glossary_hash`.

**Post-correction (optional, enabled by default in conservative mode):**
- Transcript words with a low `probability` (from word timestamps) are fuzzy-matched (`rapidfuzz`, normalized distance that accounts for Polish characters) against the glossary terms; with a script, only against the terms of the aligned passage (ADR-0038).
- A replacement happens only with high similarity (≥ 0.9) and low ASR confidence (< 0.5). The replacement must be a **surface form** of the term with the same stem as the transcript word, never just the base form, so inflection is preserved; without a suitable form the word stays unchanged (ADR-0007). The original word stays in `words_json`, so the correction can be reviewed and undone.

**Side effect for retrieval:** correctly spelled technical terms strongly improve BM25 for single-word queries.

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Slides unreadable (far, skewed, blurred) or misread by OCR | No help, or wrong passage / wrong prompt terms | OCR is only a second signal next to the speech; weak matches keep pass 1; without a script only words that look like terms are used; measured on near and far slides of `testdata-v2` and checked by eye on client recordings |
| Whisper hallucinations in silence / loops in long recordings | Junk chunks, false hits | VAD, `condition_on_previous_text=False`, no_speech/logprob/repetition filter, list of known hallucinations |
| Polish inflection in BM25 | Lower recall for lexical queries | Morfeusz 2 lemmas plus surface forms (ADR-0028); hybrid with dense; evaluation |
| Packaging CUDA/cuDNN with PyInstaller | GPU startup failure | Bundled libraries from the pip `nvidia-*` wheels (`.so` in the AppImage, `.dll` on Windows), test on a clean system (VM + physical laptop), automatic CPU fallback with a message |
| The Windows port pushes problems to the end of the project | Delayed delivery to the client | Portability rules from the start (§8.4), Windows CI from M1, an early smoke test of the Windows package in M0 (done in a VM with developer tools: starts, CPU fallback, AVI playback; a system without developer tools is still untested), and Windows CUDA in a VM with the GPU passed through (ADR-0018: ONNX Runtime and Whisper on CUDA in the frozen package) |
| AppImage: missing FUSE / glibc differences | The app does not start on Linux | Static AppImage runtime (no `libfuse2`), build on the oldest supported distribution (ADR-0024), `--appimage-extract-and-run` fallback, note in the documentation |
| Different / older NVIDIA drivers (on the client side, outside our control) | No GPU acceleration or a startup error | Bundled CUDA 12 runtime for the widest driver range (ADR-0016), `pynvml` diagnostics, CPU fallback with the same results (§8.1, ADR-0014) |
| Linux ↔ Windows path differences (case, Unicode, forbidden characters) | Results that cannot be played on the client | NFC normalization, name validation during the scan, case-insensitive matching (§4.2) |
| GPU passthrough to the Windows VM not working on the laptop | The Windows CUDA path stays untested until the client's machine | Works since M0 (ADR-0018); if it stops working, a new decision; diagnostics and CPU fallback limit the impact; GPU checklist on the client's laptop before release (§8.3) |
| 6 GB VRAM, partly used by other programs | OOM during batched ASR | Exclusive modes (§2.1): VRAM always holds the models of one stage only; fp16 batch size 2 measured to fit (ADR-0013); VRAM pre-check with a user prompt; batch size halved on OOM (§6.3, ADR-0004) |
| A library does not release VRAM after a model is deleted | Less memory for the next stage, OOM | Ingestion models in a separate process whose termination guarantees VRAM release (§2.2); for retrieval models, verification via `pynvml` and a repeated-switching test in M6. M0 showed that after unloading the ONNX sessions ~130 MB stay allocated (the CUDA context of the process) without growing over repeated cycles, so the check allows that margin |
| Interruption during a non-interruptible native call (model loading, a long batch) | Delayed or impossible interruption | Two-step interruption: flag + `terminate()`/`kill()` after 5 s; atomic SQLite transactions; temporary file cleanup (§2.2). Test in M6: interruption at every stage and at random moments ("chaos" test) with a database consistency check |
| Database mismatch after copying (different model / schema) | Wrong results | `meta` validation on open and import, schema migrations |
| One machine's work overwritten by the other's database | Loss of indexing results | Default „Scal” mode at recording level, automatic backup before every import, summary before committing |
| Different app versions on the two computers | Incompatible schema | `schema_version` and forward migrations; importing a database with a newer schema is blocked with a request to update |
| A different `root-folder` on the client's machine | Results that cannot be played | Relative paths; validation at startup (checking that a sample of files exists) and a message asking to set the root folder; structure rules refuse a drive root or a folder without sessions (ADR-0022) |
| Codec not supported by QMediaPlayer | No playback | Qt 6.5+ FFmpeg backend; "open externally" fallback |
| AVI specifics (VBR MP3, missing index, sparse keyframes) | Timestamp drift, inaccurate seeking | Time from sample count, audio/video duration check, `seek_warning` flag, pre-roll; tested on generated AVI files of each kind in M0, the client's real files once a sample is available (§6.7, ADR-0017) |
| Client data or identifying information committed to the repository or exposed in CI | Breach of the client's confidentiality; cannot be fully undone once pushed | Client data kept outside git (R15, §8.6); synthetic/open test data; `.gitignore` for media, databases and eval data; pre-commit checklist of the `security` skill; history rewrite and secret rotation if it happens |
| A crafted imported database, PDF/DOCX, archive or query | Code execution, path traversal, SQL/FTS5 injection or a crash | Parameterized SQL and escaped FTS5 queries, `trusted_schema` off and validation on import, path containment checks, no unsafe deserialization, parsing in the worker process (R16, §8.6) |
| Updating the embedding model | Reindex required | Segments stay in the database, re-embedding without re-transcription (minutes instead of hours) |

## 13. Delivery plan (milestones)

| # | Scope | Outcome |
|---|---|---|
| **Phase 1: Linux** | | |
| M0 | Technical spike on Linux: PyAV + faster-whisper GPU + ONNX embedding + sqlite-vec + QMediaPlayer; tests on **generated AVI files** of the typical kinds (codecs, timestamp sync, seeking; the client's real files are deferred, ADR-0017); measuring VRAM and speed to fix the default parameters (ADR-0013); choosing the CUDA runtime (ADR-0016). Plus a short smoke test of the PyInstaller package in the Windows VM (start, CPU fallback, AVI playback, and **CUDA on the RTX 3060**, ADR-0018) to rule out blockers early | Confirmation that the stack works on the RTX 3060 and that there are no blockers for Windows |
| M1 | `ard.core`: DB schema, configuration, paths, models, `platform` layer; CI `pytest` on Linux + Windows (CPU) | Library with tests on both systems |
| M1a | Release pipeline (ADR-0020): `release` workflow (ADR-0009), `build/ard.spec`, AppImage on Ubuntu and Inno Setup installer on Windows built in GitHub Actions, test installers for pull requests into `main` | Every release carries both installers |
| M2 | Ingestion CLI (`ard ingest`): scan → audio → ASR → chunking → embedding → DB; synthetic lecture set for CI (ADR-0019); transcription guided by the session script aligned in time (ADR-0038) and by the slide text (OCR, ADR-0039) | Indexed test set |
| M3 | Retrieval CLI (`ard search`) + evaluation (§10), choice of models and parameters | Quality report, frozen parameters |
| M4 | DOCX scripts (library chosen); Term Error Rate on the client's material; comparing Whisper `int8_float16` (batch 8) with float16 (ADR-0013); the PDF script guidance itself moved to M2 (ADR-0038) | Decision on the default settings |
| M5 | Main window (shared bar, tabs) + „Wyszukiwanie” tab (results, filter, player, transcript) | Working search in the GUI |
| M6 | „Indeksowanie” tab (tree, queue, progress, glossary editing), mode manager (retrieval ↔ ingestion switching, VRAM release verification) + database export/import (replace/merge) | Complete application, A↔B migration test |
| M7 | Offline model pack, first-run wizard, desktop integration of the AppImage (pipeline from M1a), test on a clean Linux | **Version 1.0-linux** (complete, used on the dev machine) |
| **Phase 2: Windows** | | |
| M8 | Windows build completed (pipeline from M1a, ADR-0020), Windows-specific fixes (paths, file locks, CUDA DLLs, codecs), Inno Setup installer, tests on a clean Windows (VM snapshots) | `.exe` installer passing the tests in the VM (CPU mode and CUDA, ADR-0018) |
| M9 | Tests on the client's laptop: GPU/driver, importing the database from Linux, comparing Linux vs Windows results (§8.2), performance, AVI playback; checks on the client's real recordings if not done earlier (ADR-0017) | **Version 1.0** on both systems |

## 14. Possible extensions (v2+)

- Indexing PDF content as an additional result source (slide/page ↔ moment in the recording).
- Automatic database synchronization through a shared network folder (periodic export/merge).
- A local LLM (e.g. via llama.cpp) for query expansion or a short synthesized answer with citations.
- Diarization (audience questions vs the lecturer).
- Exporting results to CSV/Markdown.
- Additional Linux package formats: `.deb`, Flatpak.
