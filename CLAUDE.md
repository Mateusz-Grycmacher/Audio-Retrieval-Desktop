# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

In implementation: the core library (M1) and the ingestion CLI (M2, in progress) exist in `src/ard/`; retrieval (M3) and the GUI (M5) are still skeletons. `spikes/m0/` holds the technical spike. **`docs/HLD.md` is the source of truth** for requirements and architecture. Read the relevant section before implementing anything, and update `docs/HLD.md` when a design decision changes. Section numbers below (§) refer to it. Milestones M0–M9 are defined in HLD §13.

## Design documents

- `docs/HLD.md`: requirements and high-level decisions (what and why).
- `docs/LLD.md`: detailed design that mirrors the actual code (modules, classes, interfaces, IPC messages, DB access, algorithms).

**Every code change must update `docs/LLD.md` in the same change.** Code that would contradict `docs/HLD.md` needs the user's approval first. The detailed rules for maintaining both documents are in `.claude/rules/design-docs.md`: what belongs where, stable IDs, status markers, change history, conflicts, and the end-of-task checklist.

## Designing: questions first

Before writing any design (an LLD/HLD section, an interface, a data format), use the `architecture-design` skill: ask the user about the important decisions first, and only then write. Minor decisions are listed and taken with sensible defaults.

## Development style: TDD

Tests cover the **meaningful parts** of the project (ADR-0012): pure logic, the DB layer, the cross-cutting invariants, GUI state mapping, security-relevant input handling and every bug fix. Those parts are developed strictly **test-first**: write failing tests, then the minimal implementation, then refactor, then update the docs. Scaffolding, configuration, thin library wrappers, widget layout, spikes, packaging and `tools/` need no tests. Use the `tdd` skill (`.claude/skills/tdd/SKILL.md`) for every code change. It defines what to test, the cycle, the hard rules (never edit a test just to get green; tests are deterministic and offline), the pytest markers (`slow`, `models`, `gpu`) and the fakes for models.

Project subagents in `.claude/agents/` are used inside that cycle:
- `test-writer` writes the failing tests (RED) from LLD/HLD, without implementing;
- `invariant-reviewer` is a read-only review of a change against the cross-cutting invariants: exclusive modes, interruptibility, DB atomicity, offline, Windows portability;
- `docs-sync` is a read-only check that `docs/LLD.md` matches the code and that the change does not contradict `docs/HLD.md`.

## Security and confidentiality

Follow the `security` skill (`.claude/skills/security/SKILL.md`) for all work (HLD §8.6, R15, R16, ADR-0011). In short:
- Client recordings, transcripts, materials and anything derived from them never enter git, tests, docs, CI or external services. Tests use synthetic or open-licensed data.
- No names, proper nouns, personal data or lecture topics from client sources anywhere in the repository, including ADR, CHANGELOG, HLD, LLD, WORKFLOW and commit messages.
- No keys or tokens in the repository.
- SQL values are always bound as parameters, and FTS5 queries are escaped.

## Commits

Use the project skill `conventional-commit` (not the generic `commit`). Work on `dev` (the repository's default branch). Each milestone has **one branch** `milestone/m<n>-<name>` from `dev`; its slices are commits on it, and it is merged into `dev` with one PR when the milestone is closed. Fixes outside milestones use short `fix/<name>` branches. `dev` is always releasable: only finished work is merged into it, and a hotfix is an ordinary `fix:` change on `dev` followed by a release (ADR-0010); never commit to `main`, bump `version`, edit released `docs/CHANGELOG.md` sections or create version tags (`v*`) by hand: releases are cut by python-semantic-release when `dev` is merged into `main` (ADR-0009, the `release` skill). Test-data tags (`testdata-v<N>`) are created only by `python -m tools.dataset publish`, after the user's consent (ADR-0019, LLD §13.4). The full branch, PR and release procedure is in `docs/WORKFLOW.md`. A commit message is a single line, `type(scope): subject`, in Conventional Commits format for SemVer, with no body and no author or Co-Authored-By trailers. Code, its tests and its `docs/LLD.md` update go in one commit.

**Language:** all documentation, code, identifiers, comments, logs and commit messages are in English. **Only the GUI is Polish** (R10): all user-facing text is kept in a single resources module (`ard.ui.strings`). The user communicates in Polish.

## What the system is

Audio Retrieval Desktop (ARD) is one desktop app with one installer per OS, for semantic (hybrid) search over Polish-language lecture recordings (mostly `.avi`, 1–1.5 h each, up to ~500 h). It is not RAG: it returns source fragments, with no LLM generation. Everything runs locally, and the app makes zero network calls at runtime. Models ship as an offline pack (`ARD-models-<ver>.zip`), and `HF_HUB_OFFLINE=1` is set at runtime.

Platforms: Linux x64 (AppImage) and Windows 10/11 x64 (Inno Setup). **Development is Linux-first.** Windows is verified and polished afterwards (§8.3), using a Windows VM and the client's laptop. The Windows GPU path is tested from M0 in a VM with the GPU passed through (ADR-0018); the client's laptop is the final check. Both target machines have an RTX 3060 Laptop (6 GB VRAM) with different NVIDIA drivers, and the app must fall back to CPU gracefully (§8.1); only `ard ingest` stops without a usable GPU unless `--device cpu` is given (ADR-0035).

## Planned tooling (§3, §9)

- Python 3.12, `uv`, single package `src/ard/`, entry point `ard`.
- `uv sync`: install dev environment.
- `uv run ard`: launch the GUI from source.
- `uv run ard ingest …`, `uv run ard rechunk --out FILE …`, `uv run ard status [--failed]`: development CLI for indexing (LLD §6.6). `uv run ard search …` comes in M3.
- `uv run pytest`: fast suite (excludes `gpu`/`models`/`media`/`slow`). `uv run pytest tests/unit/test_x.py::test_name -x` runs a single test, and `uv run pytest -m "gpu or models or media or slow"` runs the heavy tests on the dev machine. CI runs the fast suite on Ubuntu and Windows.
- `tools/build_model_pack.py`: the only code allowed to download models from the internet. It downloads, exports and quantizes the models to ONNX/CT2 and packs them. Besides it, only the packaging scripts in `build/` fetch pinned, SHA-256-verified build tools; `src/ard` never accesses the network.
- `tools/eval/` (dev machine only, ADR-0005): MLflow in `docker compose` (`tools/eval/docker-compose.yml`), `ranx`/`jiwer` metrics, `queries.yaml` test set, `baseline.json`. Run with `uv run --group eval python -m tools.eval.run <suite>`. It may talk to localhost services only, and `src/ard` never imports it.
- `tools/eval/`: retrieval/ASR evaluation (Recall@10, MRR, nDCG, WER, Term Error Rate, §10). Rerun it after changing models or chunking parameters.
- Packaging: one `build/ard.spec` for PyInstaller, then `build/linux/` (AppImage) or `build/windows/ard.iss` (Inno Setup).

## Architecture big picture

Stack: PySide6 GUI (QMediaPlayer, FFmpeg backend); PyAV for audio extraction; faster-whisper `large-v3` (CTranslate2) for ASR; ONNX Runtime GPU for the embedding and reranker models; one SQLite file with FTS5 and `sqlite-vec`.

Modules:
- `ard.core`: DB, config, paths, `ModeManager`, and the `platform/` layer.
- `ard.ingest`
- `ard.retrieval`
- `ard.ui`
- `ard.cli`: development commands, on the level of `ard.ui`

Invariants that span multiple modules:

- **Exclusive modes (§2.1, R11).** Retrieval and ingestion never run at the same time, and only one mode's models are ever in memory. `ModeManager` is the only place that loads or unloads models in the GUI; the development commands run the stages without it and are not run next to the GUI (ADR-0036). The flow is:
  1. In RETRIEVAL mode (the default), the embedding model and the reranker are loaded in the GUI process.
  2. "Uruchom indeksowanie" unloads them and verifies that VRAM was freed via `pynvml`.
  3. Ingestion runs in a separate **spawned worker process**. Stage A loads only Whisper. Stage B runs in a separate process and loads only the embedding model.
  4. After ingestion, the retrieval models are reloaded.

  While ingestion runs, search is disabled in the GUI.
- **Interruptible at any moment (§2.2, R12).** The flow is:
  1. A cooperative `multiprocessing.Event` is checked at every loop point: per PyAV packet, per faster-whisper segment, per embedding batch.
  2. If the worker has not exited within 5 s, the GUI escalates to `terminate()`/`kill()`.

  Correctness relies on these points:
  - Each DB write is one SQLite transaction.
  - Status transitions are `pending → transcribed → done`, so interrupted work resumes from the right stage.
  - Audio is decoded into memory, not into temp files (ADR-0030); other temp files are named by PID and orphans are cleaned up.

  Never write partial recordings.
- **Portable DB across Linux ↔ Windows (§4.2, §6.6).** The DB stores only `rel_path`, relative to the user-chosen root folder ("Wybierz folder źródłowy"): `/` separators, NFC-normalized. Session = first-level subfolder. The DB moves between machines via export/import. Import modes are "Zastąp" (replace, with backup) or "Scal" (merge per recording, by `rel_path`/`fingerprint`; the more advanced status wins, then the newer `processed_at`). Opening or importing a DB validates `meta` (`schema_version`, `embedding_model` + revision + dim).
- **Retrieval pipeline (§7).** Two branches run in parallel, both with the session filter applied:
  - BM25 over a lemmatized text column (Morfeusz 2 surface forms + lemmas, diacritics folded; ADR-0028), top 50;
  - dense KNN with the `"zapytanie: "` query prefix for mmlw, top 50.

  The results are fused with RRF (k=60). A cross-encoder reranker then reranks the fused candidates, and overlapping adjacent chunks are de-duplicated before returning top N (default 10). Playback seeks to the best-matching segment inside the chunk, minus a 3 s pre-roll.
- **Ingestion details.**
  - Chunks are about 45 s / 180 words with about 10 s overlap, and boundaries snap to segments and sentences (§6.4). Segments are stored separately, so re-chunking or re-embedding never requires re-transcription.
  - AVI timing is computed from decoded sample count, not container headers. User video files are never modified (§6.7).
  - The session script (a PDF/DOCX/TXT with `skrypt` in its name) and `glossary.txt` inside the session folder provide Whisper `hotwords` and `initial_prompt` (§11). A session is a first-level folder with at least one recording; recordings are found by extension, subfolders included; the source folder structure is enforced and other files are ignored (ADR-0022).
  - Windows-incompatible names among the selected recordings block indexing (ADR-0002).
- **Portability rules (§8.4).**
  - Use only `pathlib`/`platformdirs`.
  - No shelling out to system tools (`ffmpeg`, `nvidia-smi`, `xdg-open`); use the library equivalents.
  - All OS-specific code lives in `ard.core.platform` (`linux.py`/`windows.py`).
  - Code must be spawn-safe (no reliance on `fork`) and call `freeze_support()` for PyInstaller.
  - Close DB connections before `os.replace` (Windows file locks).
  - Use explicit `encoding="utf-8"`.
