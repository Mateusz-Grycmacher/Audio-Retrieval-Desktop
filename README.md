# Audio Retrieval Desktop

**Local semantic search over the content of Polish-language video recordings.**

![Status](https://img.shields.io/badge/status-M0_in_progress-orange) ![Python](https://img.shields.io/badge/Python_3.12-3776AB?logo=python&logoColor=white) ![Whisper](https://img.shields.io/badge/Whisper_large--v3-412991) ![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white) ![SQLite](https://img.shields.io/badge/SQLite_FTS5_+_sqlite--vec-003B57?logo=sqlite&logoColor=white) ![Qt](https://img.shields.io/badge/PySide6-41CD52?logo=qt&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA_12-76B900?logo=nvidia&logoColor=white) ![License](https://img.shields.io/badge/license-PolyForm_Noncommercial-lightgrey)

Audio Retrieval Desktop (ARD) is a desktop application for **Linux** and **Windows**. It turns an archive of lecture and training recordings into a searchable knowledge base. Type a word, a phrase, a question or a short description of what you are looking for. The app returns the best-matching fragments of your recordings and plays each one from the exact moment the information is spoken.

All models run **locally**. Recordings, transcripts and the database never leave the machine. The app makes no internet connections and uses no external APIs.

> **Project status:** M0 (technical spike) is in progress; the application itself is not implemented yet. The architecture is described in [`docs/HLD.md`](docs/HLD.md). The installation and usage instructions below describe the target behaviour of the application.
>
> The user interface is in **Polish**. UI labels are quoted below in Polish, with an English translation.

## Engineering highlights

- **Hybrid retrieval for Polish:** BM25 with Polish lemmatization (Morfeusz 2) plus dense embeddings (`mmlw-retrieval-roberta-large` / `bge-m3`), fused with Reciprocal Rank Fusion and reranked by a cross-encoder.
- **Offline, GPU-aware pipeline:** Whisper large-v3 via faster-whisper (CTranslate2, fp16) and ONNX Runtime with a CUDA/CPU fallback. Indexing and search models are never in VRAM at the same time, so the full pipeline fits a 6 GB laptop GPU.
- **Domain-aware transcription:** technical terms extracted from lecture PDFs are fed to the ASR as hints and measured with a dedicated *Term Error Rate*.
- **Evaluation-driven model choice:** Recall@10, MRR@10 and nDCG@10 on a labelled test set, WER for ASR, significance tests with `ranx`, experiments tracked in MLflow, and an accepted baseline checked on every parameter change.
- **Single-file, crash-safe storage:** SQLite (WAL) with FTS5 and `sqlite-vec`. Indexing can be interrupted and resumed at any moment.
- **Production engineering:** TDD, CI on Ubuntu and Windows, architecture decision records, Conventional Commits with automated semantic releases, and AppImage / Inno Setup installers.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Organizing recordings](#organizing-recordings)
- [Usage](#usage)
- [Development](#development)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [License](#license)

## Features

- **Search by meaning and by keywords.** Hybrid search (BM25 + embeddings) with reranking. It finds single terms and proper names as well as fragments that answer descriptive questions, and it handles Polish inflection.
- **Playback from the right moment.** Each result shows the session, the file, the time range and the fragment text. One click starts the built-in player just before the relevant statement.
- **Full transcript next to the video.** It scrolls in sync with the player, and clicking a sentence seeks the video.
- **High-quality Polish transcription** with Whisper large-v3, GPU-accelerated (NVIDIA CUDA).
- **PDF materials improve transcription.** Technical terms extracted from lecture materials are passed to the speech recognizer as hints.
- **Session filtering** and a configurable number of results.
- **Move the database between machines.** Export and import, including a merge mode, so you can for example index on one computer and search on another.
- **Safe indexing.**
  - It can be interrupted at any moment without risking database corruption.
  - It resumes where it stopped.
  - It uses the full GPU, because indexing and search models are never loaded at the same time.
- **Fully offline.** Models are delivered as an offline pack.

## How it works

```mermaid
flowchart LR
    subgraph IDX["Indexing"]
        A["Recording<br/>AVI · MP4 · MKV"] --> B["Audio extraction<br/>16 kHz"]
        B --> C["Transcription<br/>Whisper large-v3"]
        P["Session PDFs"] -. "term hints" .-> C
        C --> D["~45 s fragments"]
        D --> E["Fragment embeddings"]
    end
    E --> DB[("SQLite<br/>FTS5 + vectors")]
    subgraph SRCH["Search"]
        Q["Query"] --> F["BM25<br/>full text"]
        Q --> G["Query embedding"]
        F --> H["RRF fusion"]
        G --> H
        H --> I["Cross-encoder<br/>reranking"]
        I --> J["Top N fragments<br/>+ player"]
    end
    DB --> F
    DB --> G
```

| Area | Technology |
|---|---|
| User interface | PySide6 (Qt 6) with a built-in media player |
| Speech recognition | faster-whisper (Whisper large-v3) |
| Embeddings and reranking | Polish retrieval models on ONNX Runtime |
| Database | SQLite with FTS5 and vector search, in a single file |
| Packaging | AppImage (Linux), Inno Setup installer (Windows) |

Details and the rationale behind each choice are in [`docs/HLD.md`](docs/HLD.md).

## Requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Linux x64 (glibc ≥ 2.31, e.g. Ubuntu 20.04+) or Windows 10 22H2 / 11 x64 | |
| GPU | none (CPU mode, slower) | NVIDIA with ≥ 6 GB VRAM, e.g. RTX 3060 |
| NVIDIA driver | ≥ 525.60 (Linux) / ≥ 528.33 (Windows) | latest stable |
| Disk space | ~12 GB (app, models and temporary space) plus the database (< 0.5 GB per 500 h of recordings) | SSD |

You do not need to install Python, CUDA, Docker or anything else. Everything ships with the installer.

Indicative timings on an RTX 3060 Laptop GPU (estimates and M0 measurements, see [`docs/HLD.md`](docs/HLD.md)):
- indexing a 1.5 h recording: about 6–12 min;
- search: about 1 s on GPU, 15–25 s on CPU.

## Installation

You need two files: the **application installer** and the **model pack** `ARD-models-<version>.zip`.

### Windows

1. Put `ARD-Setup-<version>.exe` and `ARD-models-<version>.zip` in the same folder, for example on a USB drive.
2. Run the installer and follow the wizard. The model pack is detected and unpacked automatically.
3. Start **Audio Retrieval Desktop** from the Start menu.

### Linux

1. Copy `ARD-<version>-x86_64.AppImage` to `~/Applications/`, and put `ARD-models-<version>.zip` next to it.
2. Make it executable and run it:
   ```bash
   chmod +x ~/Applications/ARD-<version>-x86_64.AppImage
   ~/Applications/ARD-<version>-x86_64.AppImage
   ```
3. On first start, a wizard unpacks the model pack and offers to add the app to your application menu.

If your system lacks `libfuse2`, run the AppImage with `--appimage-extract-and-run`.

### No GPU or an old driver

The app detects this automatically, switches to CPU mode and shows a notice in the status bar. Environment details are available under **„Pomoc → Diagnostyka”** (*Help → Diagnostics*).

## Organizing recordings

All recordings live in one **source folder** (not a whole drive). Every folder inside it that holds recordings is one **session**, named after the session:

```
Recordings/                        ← source folder („Wybierz folder źródłowy”)
├── Session_2026-01-15/
│   ├── lecture_01.avi
│   ├── day_2/lecture_02.avi       ← subfolders are searched too
│   ├── skrypt_sesji.pdf           ← (optional) session script: PDF, DOCX or TXT with "skrypt" in its name
│   └── glossary.txt               ← (optional) terms, one per line (see docs/GLOSSARY.md)
└── Session_2026-02-03/
    └── ...
```

- Supported formats: **AVI** (primary), MP4, MKV, MOV, WMV, WebM and M4V, plus MP3, WAV and M4A audio files.
- Any file with one of these extensions inside a session folder is a recording. Other files are ignored.
- The app refuses a source folder that is a whole drive, your home folder or a system folder, one without any session, or one with recordings lying directly in it, outside a session folder.
- File names must also be valid on Windows (no `: ? * < > | "`, no names such as `CON`, no trailing dot). Otherwise indexing of the affected recordings is blocked until they are renamed.
- The app **never modifies** your recordings.
- The database stores paths relative to the source folder. The same folder layout can therefore live in a different location on each machine.

## Usage

### First start

Click **„Wybierz folder źródłowy”** (*Choose source folder*) and select the folder with your recordings. Then create a new database, or import an existing one via **„Plik → Importuj bazę…”** (*File → Import database…*).

### Indexing: the „Indeksowanie” tab

1. Select recordings or whole sessions. New and changed files are marked automatically.
2. Click **„Uruchom indeksowanie”** (*Start indexing*). Search is disabled while indexing runs, so that the whole GPU is available for transcription.
3. You can stop at any moment:
   - **„Przerwij teraz”** (*Stop now*) stops immediately;
   - **„Zatrzymaj po bieżącym nagraniu”** (*Stop after the current recording*) finishes the current file first.

   Finished recordings stay in the database, and the next run resumes where the previous one stopped.

### Searching: the „Wyszukiwanie” tab

1. Type a query, for example `RODO`, `art. 15`, or `jak prowadzący wyjaśniał różnicę między administratorem a podmiotem przetwarzającym` (*how the lecturer explained the difference between a data controller and a data processor*).
2. Optionally restrict the results to selected sessions, and set how many results to show (default 10).
3. Click a result to play the recording from the relevant moment, with the full transcript alongside.

A phrase in quotes (`"ochrona danych osobowych"`) is matched exactly.

### Moving the database between machines

- **„Plik → Eksportuj bazę…”** (*File → Export database…*) creates a `.ardb` file that you can carry over, for example on a USB drive.
- **„Plik → Importuj bazę…”** (*File → Import database…*) on the other machine, in one of two modes:
  - **„Scal”** (*Merge*, the default) combines both databases without losing work done on either machine;
  - **„Zastąp”** (*Replace*) swaps the whole database.

  In both modes a backup is created automatically.

## Development

The project is developed Linux-first and then verified on Windows.

### Environment

Required: Python 3.12, [uv](https://docs.astral.sh/uv/), and optionally an NVIDIA GPU.

```bash
uv sync                                   # install dependencies
uv run ard                                # run the app from source
uv run ard ingest …                       # index from the command line
uv run ard rechunk --out new.db …         # index the stored transcripts again into a new database
uv run ard status --failed                # what the database holds, and what failed
```

### Tests

The project follows **test-driven development**: tests first, then the implementation.

```bash
uv run pytest                             # fast suite (no GPU, no real models)
uv run pytest tests/unit/test_x.py::test_y -x
uv run pytest -m "gpu or models or media or slow"  # heavy tests, on a machine with a GPU
```

Tests run without network access and are deterministic. CI runs the fast suite on Ubuntu and Windows.

### Conventions

- **Commits:** [Conventional Commits](https://www.conventionalcommits.org/) in a single line, with versioning according to [SemVer](https://semver.org/). Examples:
  ```
  fix: memory leak fixed
  feat(retrieval): RRF fusion of BM25 and dense candidates added
  ```
- **Documentation:**
  - every code change updates [`docs/LLD.md`](docs/LLD.md);
  - every architectural decision is recorded in [`docs/ADR.md`](docs/ADR.md) and reflected in [`docs/HLD.md`](docs/HLD.md).
- **Portability:** code is written so that it runs unchanged on Linux and Windows (rules in [`docs/HLD.md`](docs/HLD.md) §8.4).
- **UI language:** all user-facing text is Polish and lives in a single resources module.

### Repository layout

```
src/ard/          application code: core (database, models, platform), ingest, retrieval, ui, cli
tests/            tests: unit, integration, gpu, platform
spikes/           technical spikes (dev machine only)
tools/            model pack builder, quality evaluation (planned)
build/            PyInstaller, AppImage, Inno Setup (planned)
docs/             design documentation
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/HLD.md`](docs/HLD.md) | Requirements, architecture, technology decisions, risks, roadmap |
| [`docs/LLD.md`](docs/LLD.md) | Detailed implementation design: modules, interfaces, data formats |
| [`docs/ADR.md`](docs/ADR.md) | Architecture decision records |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | How to write `glossary.txt` for a session |
| [`docs/WORKFLOW.md`](docs/WORKFLOW.md) | Branches, commits, pull requests and releases |
| [`docs/CHANGELOG.md`](docs/CHANGELOG.md) | Release history (generated by python-semantic-release) |


## Roadmap

**Phase 1: Linux**
- [ ] **M0** Technical spike: Whisper on GPU, ONNX embeddings, sqlite-vec and Qt playback on generated recordings
- [ ] **M1** Core library: database schema, configuration, platform layer, CI on Linux and Windows
- [ ] **M2** Ingestion CLI: scan → audio → ASR → chunking → embeddings
- [ ] **M3** Retrieval CLI and evaluation: choice of models and parameters, quality report
- [ ] **M4** PDF glossary and ASR hotwords, measured with Term Error Rate
- [ ] **M5** GUI: search tab with results, filters, player and transcript
- [ ] **M6** GUI: indexing tab, mode switching, database export and import
- [ ] **M7** Offline model pack, AppImage: **v1.0-linux**

**Phase 2: Windows**
- [ ] **M8** Windows build in CI and Inno Setup installer
- [ ] **M9** Tests on target hardware and Linux ↔ Windows consistency: **v1.0**

Full plan in [`docs/HLD.md`](docs/HLD.md) §13.

## License

Copyright © 2026 Mateusz Grycmacher.

This project is licensed under the **[PolyForm Noncommercial License 1.0.0](LICENSE.md)**. You may use, modify and distribute the software **for noncommercial purposes only**. Any commercial use requires a separate written agreement with the copyright holder.

The application uses third-party libraries and models that are distributed under their own licenses; the models are not part of this repository. The reranker `polish-reranker-roberta-v3` is provided under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), including their use restrictions.
