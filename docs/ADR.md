# Audio Retrieval Desktop — Architecture Decision Records (ADR)

The log of architecture and product decisions. `HLD.md` describes the **current** design; this file records the **history**: what was decided, why, which options were rejected, and what was replaced.

Rules:
- New entries are appended at the end of the file, numbered consecutively (`ADR-0001`, `ADR-0002`…).
- Accepted entries are never edited. The only exception is the status change to `Superseded by ADR-XXXX`.
- Statuses: `Proposed`, `Accepted`, `Superseded by ADR-XXXX`, `Rejected`.
- Procedure: the `decision` skill (`.claude/skills/decision/SKILL.md`).

## Index

| ADR | Title | Status | Date |
|---|---|---|---|
| [ADR-0001](#adr-0001-every-folder-in-the-source-folder-is-a-session-no-global-materials) | Every folder in the source folder is a session; no global materials | Accepted | 2026-11-28 |
| [ADR-0002](#adr-0002-windows-incompatible-names-block-indexing-of-the-selected-recordings) | Windows-incompatible names block indexing of the selected recordings | Accepted | 2026-11-28 |
| [ADR-0003](#adr-0003-single-application-instance-per-user) | Single application instance per user | Accepted | 2026-11-28 |
| [ADR-0004](#adr-0004-gpu-memory-shortage-and-gpu-errors-ask-the-user) | GPU memory shortage and GPU errors: ask the user | Accepted | 2026-11-28 |
| [ADR-0005](#adr-0005-evaluation-tooling-mlflow-in-docker-ranx-jiwer-and-a-locally-assisted-test-set) | Evaluation tooling: MLflow in Docker, ranx, jiwer and a locally assisted test set | Accepted | 2026-11-28 |
| [ADR-0006](#adr-0006-pypdfium2-instead-of-pymupdf-for-pdf-text-extraction) | pypdfium2 instead of PyMuPDF for PDF text extraction | Accepted | 2026-11-28 |
| [ADR-0007](#adr-0007-term-post-correction-uses-surface-forms-seen-in-the-materials) | Term post-correction uses surface forms seen in the materials | Accepted | 2026-11-28 |

---

## ADR-0001: Every folder in the source folder is a session; no global materials

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §4, §11; requirements R5, R8

### Context
HLD reserved a `_materialy/` folder in the source folder for PDFs and a glossary shared by all sessions. The client's archive is organized differently: the user chooses the source folder, and every folder inside it is a session named after the session or its date. Everything inside a session folder belongs to that session.

### Decision
Every first-level folder of the source folder is a session; no folder name is reserved. Materials (PDFs, `glossary.txt`) are taken only from inside the session folder. Files lying directly in the source folder are not indexed, and the „Indeksowanie” tab tells the user that recordings must be inside a session folder. Hidden and operating-system folders (names starting with `.` or `$`, `System Volume Information`) are not sessions.

### Alternatives considered
- Keep `_materialy/` as a reserved folder for shared materials: rejected, it breaks the rule that every folder is a session.
- Shared materials chosen in the settings, outside the source folder: rejected, it adds configuration that the current workflow does not need.
- Treat files in the source folder root as a virtual session "(bez sesji)": rejected, it hides a misplaced file instead of telling the user.

### Consequences
- Simpler layout rules and no reserved names.
- Terms that occur in many sessions have to be present in each session's materials or `glossary.txt`.
- The `ard.ingest.glossary` input is a single session folder.

## ADR-0002: Windows-incompatible names block indexing of the selected recordings

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §4.2, §6.5; requirements R6, R6a, R6c

### Context
The database is usually built on Linux and used on Windows. Names that are valid on Linux but not on Windows (forbidden characters, reserved names such as `CON`, a trailing dot or space, names differing only in case) would produce search results that cannot be played on the client's machine. HLD said the scan rejects such files with a warning.

### Decision
If any recording **selected for indexing** has a Windows-incompatible name or a case collision, indexing does not start. The „Indeksowanie” tab lists the problems with the reason, and the user has to rename the files. Problems in recordings that are not selected do not block the run, but they are always listed. An overly long path (> 259 characters) is only a warning. The app never renames files itself.

### Alternatives considered
- Skip such recordings and index the rest: rejected by the user. A silently incomplete index is worse than an explicit stop.
- Index them with a warning: rejected, the results would fail to play on Windows.
- Block on any problem anywhere in the source folder: rejected, one bad file in an unrelated session would stop all work.

### Consequences
- The database is guaranteed to be playable on both systems.
- The user must fix names before indexing the affected recordings.

## ADR-0003: Single application instance per user

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §2, §2.1; requirements R11, R13 (new)

### Context
Exclusive modes (R11) assume that one process controls the GPU. Two running instances could load models into the 6 GB of VRAM at the same time, or index into the same database concurrently.

### Decision
Only one instance of the application runs per user. Starting it again brings the existing window to the front and passes it any `ard://` link from the command line, then the second process exits. Additionally, the open database is protected by an OS-level lock file, so it cannot be opened for writing by another process.

### Alternatives considered
- Several instances, at most one per database: rejected, VRAM would still be shared without coordination.

### Consequences
- Mode exclusivity holds across the whole machine, not only within one process.
- `ard://` links opened from outside the app are routed to the running instance.

## ADR-0004: GPU memory shortage and GPU errors: ask the user

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §6.3, §12; requirements R11, R12

### Context
HLD said the CPU fallback is chosen automatically when VRAM runs out. On the target laptops, other programs (browser, games) can occupy part of the 6 GB, and the CPU is many times slower than the GPU. A silent switch would make an indexing run take hours instead of minutes without the user knowing why.

### Decision
- **Before stage A:** if free VRAM is below the `asr` model's requirement plus a margin, the app asks the user, with four choices:
  - retry, e.g. after closing other programs;
  - continue with the lighter model (large-v3-turbo) on the GPU;
  - continue on the CPU;
  - cancel.
- **During a stage, on CUDA out-of-memory:** the current recording is retried automatically with half the batch size, down to 1.
- **On any other GPU error, or out-of-memory at batch size 1:** the stage stops and the user chooses between continuing on the CPU and stopping.
- The exact model and device used are stored per recording.

### Alternatives considered
- Switch to the lighter model or the CPU automatically: rejected, the quality and speed trade-off belongs to the user.
- Refuse to start without enough VRAM: rejected, too rigid when the user accepts a slower or lighter run.
- Switch to the CPU automatically after a GPU error: rejected, for the same reason.

### Consequences
- An indexing run may wait for the user's answer in the switching phase. „Przerwij teraz” stays available there.
- The model pack's manifest carries measured VRAM requirements (`vram_mb`).
- Recordings transcribed with the lighter model can be found and reprocessed later.

## ADR-0005: Evaluation tooling: MLflow in Docker, ranx, jiwer and a locally assisted test set

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §3, §9, §10; requirement R3 (scope clarified)

### Context
Model and parameter choices (HLD §3, §10) need repeatable, comparable experiments, a history of results, and a labelled test set. Evaluation runs only on the Linux dev machine, so it is not bound by the installer constraints: Docker and network services on localhost are acceptable there. The test set is built from the client's recordings, so their content must not leave the machine.

### Decision
- **Experiment tracking:** MLflow, run with `docker compose` (MLflow server + Postgres + an artifact volume) at `http://localhost:5000`.
- **Metrics:** `ranx` for retrieval metrics and significance tests; `jiwer` for WER/CER.
- **Accepted baseline:** `tools/eval/baseline.json`, committed to the repository.
- **Test set:** written manually, with suggestions from a **local** LLM (served by Ollama in the same compose stack) that the developer accepts or edits. No external API ever receives client data.
- **Isolation:**
  - all evaluation tooling is a separate dependency group (`eval`), never imported by the application nor bundled in the installer;
  - `tools/eval` may talk to services on localhost only.

### Alternatives considered
- Langfuse: built for tracing LLM applications; there is no LLM in the system, and its Docker stack is heavier.
- MLflow without Docker (SQLite file): simpler, but the user chose a persistent, always-on server.
- A fully manual test set: highest quality but slowest. Kept as the fallback: every LLM suggestion is reviewed by a human anyway.
- External LLM APIs for query generation: rejected, client data would leave the machine.

### Consequences
- The rule "no network outside `tools/build_model_pack.py`" becomes "no network in the application; `tools/build_model_pack.py` may download models; `tools/eval` may use localhost services only".
- The local LLM and the app's models share the 6 GB GPU. Annotation sessions and evaluation runs are not executed at the same time.

## ADR-0006: pypdfium2 instead of PyMuPDF for PDF text extraction

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §3, §11; requirement R8

### Context
HLD chose PyMuPDF for extracting text from PDF materials. PyMuPDF is licensed under AGPL-3.0, unless a commercial license is bought from Artifex. The application is distributed to a client under the PolyForm Noncommercial license, which is incompatible with AGPL distribution terms.

### Decision
PDF text is extracted with `pypdfium2`, Python bindings for Google's PDFium engine (Apache-2.0 / BSD-3-Clause), with prebuilt wheels for Linux and Windows.

### Alternatives considered
- `pypdf` (BSD): pure Python and easy to package, but slower and weaker on complex layouts.
- `pdfminer.six` (MIT): good layout analysis, but slow on large documents.
- Buying a PyMuPDF commercial license: an unnecessary cost for this use.

### Consequences
- No copyleft obligations from PDF extraction.
- PDFium's license text must be included in the third-party notices of the installer.
- Extraction quality on the client's PDFs is checked in M4, together with the glossary.

## ADR-0007: Term post-correction uses surface forms seen in the materials

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §11

### Context
Post-correction replaced low-confidence transcript words with glossary terms. Polish is highly inflected: the glossary may contain „administrator danych” while the lecturer says „administratora danych”. Replacing a word with the dictionary form would break the grammar of the transcript.

### Decision
The glossary keeps, for every term, all **surface forms** (inflected variants) found in the session's PDFs and in `glossary.txt`, grouped by stem. A low-confidence transcript word may only be replaced by a surface form of a matching term that has the **same stem** and is closest to it; it is never replaced by the base form alone. When no suitable surface form exists, the word is left unchanged.

### Alternatives considered
- Replace with the base form: rejected, it produces ungrammatical text.
- Generate inflections with a morphological generator (Morfeusz 2): more complete, but a heavy dependency; it can be reconsidered if M4 shows that the forms found in the materials are not enough.

### Consequences
- The correction is more conservative: it only produces forms that really occur in the materials.
- Users can add frequent inflected forms to `glossary.txt` themselves (`docs/GLOSSARY.md`).
