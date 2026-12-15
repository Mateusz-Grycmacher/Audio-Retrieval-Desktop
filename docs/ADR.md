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
| [ADR-0001](#adr-0001-every-folder-in-the-source-folder-is-a-session-no-global-materials) | Every folder in the source folder is a session; no global materials | Superseded by ADR-0022 | 2026-11-28 |
| [ADR-0002](#adr-0002-windows-incompatible-names-block-indexing-of-the-selected-recordings) | Windows-incompatible names block indexing of the selected recordings | Accepted | 2026-11-28 |
| [ADR-0003](#adr-0003-single-application-instance-per-user) | Single application instance per user | Accepted | 2026-11-28 |
| [ADR-0004](#adr-0004-gpu-memory-shortage-and-gpu-errors-ask-the-user) | GPU memory shortage and GPU errors: ask the user | Accepted | 2026-11-28 |
| [ADR-0005](#adr-0005-evaluation-tooling-mlflow-in-docker-ranx-jiwer-and-a-locally-assisted-test-set) | Evaluation tooling: MLflow in Docker, ranx, jiwer and a locally assisted test set | Accepted | 2026-11-28 |
| [ADR-0006](#adr-0006-pypdfium2-instead-of-pymupdf-for-pdf-text-extraction) | pypdfium2 instead of PyMuPDF for PDF text extraction | Accepted | 2026-11-28 |
| [ADR-0007](#adr-0007-term-post-correction-uses-surface-forms-seen-in-the-materials) | Term post-correction uses surface forms seen in the materials | Accepted | 2026-11-28 |
| [ADR-0008](#adr-0008-offline-update-delivery-backup-restore-and-a-polish-whats-new-window) | Offline update delivery, backup restore and a Polish "What's new" window | Accepted | 2026-11-28 |
| [ADR-0009](#adr-0009-releases-cut-by-python-semantic-release-on-merge-of-dev-into-main) | Releases cut by python-semantic-release on merge of dev into main | Accepted | 2026-11-28 |
| [ADR-0010](#adr-0010-dev-is-always-releasable-hotfixes-go-through-dev) | `dev` is always releasable; hotfixes go through `dev` | Accepted | 2026-11-28 |
| [ADR-0011](#adr-0011-client-data-confidentiality-and-secure-development) | Client data confidentiality and secure development | Accepted | 2026-12-01 |
| [ADR-0012](#adr-0012-tests-cover-meaningful-logic-and-invariants-not-every-change) | Tests cover meaningful logic and invariants, not every change | Accepted | 2026-12-01 |
| [ADR-0013](#adr-0013-whisper-large-v3-default-fp16-with-batch-size-2-on-6-gb) | Whisper large-v3 default: fp16 with batch size 2 on 6 GB | Accepted | 2026-12-02 |
| [ADR-0014](#adr-0014-cpu-mode-reranks-the-same-50-candidates-as-the-gpu) | CPU mode reranks the same 50 candidates as the GPU | Accepted | 2026-12-02 |
| [ADR-0015](#adr-0015-polish-reranker-roberta-v3-is-shipped-under-the-gemma-terms) | polish-reranker-roberta-v3 is shipped under the Gemma terms | Accepted | 2026-12-02 |
| [ADR-0016](#adr-0016-cuda-12-runtime-for-the-widest-driver-range-without-a-per-machine-pin) | CUDA 12 runtime for the widest driver range, without a per-machine pin | Accepted | 2026-12-02 |
| [ADR-0017](#adr-0017-checks-on-the-clients-real-recordings-deferred-from-m0) | Checks on the client's real recordings deferred from M0 | Accepted | 2026-12-02 |
| [ADR-0018](#adr-0018-windows-gpu-tests-run-from-m0) | Windows GPU tests run from M0 | Accepted | 2026-12-02 |
| [ADR-0019](#adr-0019-synthetic-polish-lecture-set-for-ci-client-data-tested-only-locally) | Synthetic Polish lecture set for CI; client data tested only locally | Accepted | 2026-12-03 |
| [ADR-0020](#adr-0020-release-pipeline-built-between-m1-and-m2) | Release pipeline built between M1 and M2 | Accepted | 2026-12-03 |
| [ADR-0021](#adr-0021-installers-are-not-code-signed) | Installers are not code-signed | Accepted | 2026-12-03 |
| [ADR-0022](#adr-0022-enforced-source-folder-structure-recordings-by-extension-one-session-script) | Enforced source folder structure; recordings by extension, one session script | Accepted | 2026-12-03 |
| [ADR-0023](#adr-0023-windows-installer-installs-per-user) | Windows installer installs per user | Accepted | 2026-12-07 |
| [ADR-0024](#adr-0024-linux-minimum-raised-to-glibc-234) | Linux minimum raised to glibc 2.34 | Accepted | 2026-12-07 |
| [ADR-0025](#adr-0025-larger-sha-256-file-fingerprint-and-app-version-per-recording) | Larger SHA-256 file fingerprint and app version per recording | Accepted | 2026-12-09 |
| [ADR-0026](#adr-0026-chunking-parameters-configurable-and-stored-per-recording) | Chunking parameters configurable and stored per recording | Accepted | 2026-12-09 |
| [ADR-0027](#adr-0027-failed-recordings-listed-during-and-after-every-stage) | Failed recordings listed during and after every stage | Accepted | 2026-12-09 |
| [ADR-0028](#adr-0028-morfeusz-2-lemmas-instead-of-pystempel-diacritic-insensitive-full-text-search) | Morfeusz 2 lemmas instead of pystempel; diacritic-insensitive full-text search | Accepted | 2026-12-09 |
| [ADR-0029](#adr-0029-changed-files-are-flagged-not-reprocessed-automatically) | Changed files are flagged, not reprocessed automatically | Accepted | 2026-12-09 |
| [ADR-0030](#adr-0030-audio-decoded-into-memory-instead-of-a-temporary-wav-with-a-memory-check) | Audio decoded into memory instead of a temporary WAV, with a memory check | Accepted | 2026-12-09 |
| [ADR-0031](#adr-0031-chunking-algorithm-version-stored-with-the-parameters-short-last-chunk-merged-or-rebalanced) | Chunking algorithm version stored with the parameters; short last chunk merged or rebalanced | Accepted | 2026-12-10 |
| [ADR-0032](#adr-0032-recordings-too-long-for-the-memory-are-transcribed-in-parts) | Recordings too long for the memory are transcribed in parts | Accepted | 2026-12-14 |
| [ADR-0033](#adr-0033-temporary-failures-keep-the-status-reprocessing-resumes-at-the-failed-stage-structured-error-reason) | Temporary failures keep the status; reprocessing resumes at the failed stage; structured error reason | Accepted | 2026-12-14 |
| [ADR-0034](#adr-0034-no-background-decoding-of-the-next-recording) | No background decoding of the next recording | Accepted | 2026-12-14 |
| [ADR-0035](#adr-0035-ard-ingest-stops-without-a-gpu-unless-the-cpu-is-requested) | `ard ingest` stops without a GPU unless the CPU is requested | Accepted | 2026-12-14 |
| [ADR-0036](#adr-0036-exclusive-modes-are-enforced-in-the-gui-only) | Exclusive modes are enforced in the GUI only | Accepted | 2026-12-14 |
| [ADR-0037](#adr-0037-only-models-licensed-for-commercial-use) | Only models licensed for commercial use | Accepted | 2026-12-14 |
| [ADR-0038](#adr-0038-transcription-guided-by-the-session-script-aligned-in-time) | Transcription guided by the session script aligned in time | Accepted | 2026-12-15 |
| [ADR-0039](#adr-0039-slide-ocr-as-an-extra-alignment-signal) | Slide OCR as an extra alignment signal | Accepted | 2026-12-15 |

---

## ADR-0001: Every folder in the source folder is a session; no global materials

Status: Superseded by ADR-0022 · Date: 2026-11-28 · Supersedes: —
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

## ADR-0008: Offline update delivery, backup restore and a Polish "What's new" window

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §8, §8.5 (new); requirements R3, R4, R14 (new)

### Context
The application makes no network connections (R3), so it cannot check for or download updates. The database is migrated forward only, so after an upgrade an older version cannot open it. The client needs to know what changed in plain language, and to be able to go back if a release has a problem.

### Decision
- **Delivery:** the developer hands each **stable** release to the client manually (USB drive, cloud link or network share) as a delivery folder. The folder contains:
  - the installer for the target OS;
  - a short Polish update note;
  - the model pack, only when the new version requires a newer pack.

  There are no test or pre-release builds for the client.
- **Upgrade:** installing over the previous version replaces only the program. Configuration, database and models are kept. On the first start, the database is backed up and then migrated.
- **Rollback:** „Plik → Przywróć kopię bazy…” (*File → Restore database backup…*) restores any kept backup. The documented rollback procedure is: install the previous installer, then restore the backup taken before the migration. Work done after the upgrade is lost.
- **What's new:** after the first start of a new version, a „Co nowego” (*What's new*) window shows the user-facing changes in Polish. They are also available under „Pomoc” (*Help*). The text is GUI content, written for every release.

### Alternatives considered
- Private GitHub Releases downloaded by the client: an extra account or access to manage, with no benefit over a direct hand-off.
- Update checks in the application: rejected, it breaks R3.
- Reversible (down) migrations: much more work and testing, for a rare situation.
- Only `CHANGELOG.md`: technical and in English, not suitable for the client.
- Release candidates for the client: rejected, testing before a release is the developer's job (VM + the client's laptop checklist).

### Consequences
- Every release needs a Polish "What's new" text and an update note (the `release` skill).
- The app declares which model pack versions it supports and asks for a newer pack when needed.
- Backups taken before migrations must be kept until the user deletes them or newer backups replace them (the 3 newest are kept).

## ADR-0009: Releases cut by python-semantic-release on merge of dev into main

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §8.3, §8.5, §13 (M8); the `release` skill

### Context
The version must follow SemVer from Conventional Commits, and releases need checks that CI cannot run: GPU tests, evaluation against the baseline, VM and client-laptop tests, and the Polish „Co nowego” text. A fully automatic release on every push would publish before these checks. Building the installers by hand in a VM for every release is slow and not reproducible.

### Decision
- **Branches:** work happens on `dev`. `main` receives changes only through a pull request `dev` → `main`, merged with a **merge commit**, so every Conventional Commit is kept. Merging the PR is the release decision, taken after the release checklist in the PR is complete.
- **Release workflow on `main`:** on every push to `main`, python-semantic-release:
  - computes the version;
  - updates `version` in `pyproject.toml` and `CHANGELOG.md`;
  - commits `chore: release vX.Y.Z`, tags it and creates the GitHub Release.

  The workflow then builds the AppImage and the Windows installer, attaches them to the release, and syncs `main` back into `dev`.
- **PR workflow:** every PR `dev` → `main` builds test installers, so the VM and client-laptop checks can run before the merge. It also checks that „Co nowego” exists for the previewed version.
- **Version scheme:** before 1.0.0, breaking changes bump the minor version.

### Alternatives considered
- release-please (a release PR maintained by a bot): an extra PR per release, and the bot owns `CHANGELOG.md` formatting.
- python-semantic-release triggered manually: nothing enforces the checklist before the click.
- Local releases through the skill only: no reproducible builds, and Windows has to be built in the VM by hand.
- Squash merges: they would collapse the commits that the version calculation relies on.
- A version taken from the git tag with no release commit: `CHANGELOG.md` in the repository would not be updated.

### Consequences
- `main` is protected: PR only, required CI, merge commits only, no direct pushes. The release workflow pushes with a dedicated token (`RELEASE_TOKEN`, a GitHub App or a fine-grained token with a bypass rule).
- The Windows VM is used for **testing** installers, not for building them.
- `dev` receives the release commit automatically. A sync conflict, which is rare and only in `pyproject.toml` or `CHANGELOG.md`, fails the workflow visibly and is resolved by hand.

## ADR-0010: `dev` is always releasable; hotfixes go through `dev`

Status: Accepted · Date: 2026-11-28 · Supersedes: —
Affects: HLD §8.5; ADR-0009; the `milestone` and `release` skills

### Context
With releases cut from `dev` (ADR-0009), an urgent fix for the client would also release any unfinished work that sits on `dev`. A separate hotfix path from `main` would need a second release flow and more branch bookkeeping.

### Decision
`dev` is kept **releasable at all times**. Only finished work is merged into it, meaning:
- CI is green;
- the TDD cycle and the reviews are done;
- the docs are updated;
- nothing half-done is visible to the user.

Unfinished work stays on `milestone/…` branches until it is finished.

A **hotfix** is an ordinary change on `dev` (directly or through a short `fix/…` branch and a PR into `dev`), followed by a normal release PR `dev` → `main`. It produces a patch version.

### Alternatives considered
- `hotfix/…` branches from `main` with a PR straight into `main`: a second release path to maintain, and the fix reaches `dev` only through the sync.

### Consequences
- Each milestone has one branch, and it is merged into `dev` with one PR when the milestone is closed (the `milestone` skill). The milestone branch takes in `dev` regularly to avoid drift.
- A hotfix release still goes through the full release checklist. Its scope is small, so the checks are quick.

## ADR-0011: Client data confidentiality and secure development

Status: Accepted · Date: 2026-12-01 · Supersedes: —
Affects: HLD §1.1 (R15, R16), §8.6, §9, §10, §12; ADR-0005; LLD §10.5, §12; the `security` skill

### Context
The project works on the client's recordings and session materials, and the evaluation set is built from them. Until now the design allowed some data derived from client sources into the repository: the evaluation queries with their time ranges, corrected reference transcripts (with the client's consent) and a media manifest listing real file names. The repository, its CI and its documents are shared with tools and services outside the dev machine, so anything committed there can no longer be controlled. The app also parses untrusted files (media, PDFs, imported databases, model packs) and builds SQL from user queries.

### Decision
- **Client data never leaves the dev machine.** Recordings, transcripts, session materials, databases built from them, and anything derived from them (evaluation queries and time ranges, reference transcripts, real file and session names) are kept outside git: in `ARD_TEST_MEDIA`, in git-ignored directories or in local service volumes. They never reach git, CI, issues, PRs, release assets or external services.
- **Tests use synthetic or open-licensed data.** Real recordings are used only by `media` tests on the dev machine, which assert structural properties and refer to files by neutral IDs.
- **No identifying information in the repository.** No names of people or organizations, personal data, proper nouns or subject matter taken from client sources, in any file or commit, including ADR, CHANGELOG, HLD, LLD and WORKFLOW. Decisions are described in generic terms.
- **No secrets in the repository.** Secrets come from environment variables, a git-ignored `.env` or GitHub secrets.
- **Secure code and communication.** SQL values are always bound as parameters and FTS5 queries are built and escaped in code; imported databases, archives, PDFs and media are treated as untrusted input; tooling downloads only over verified HTTPS with pinned revisions and checksums, and local tooling binds to localhost only.

The detailed rules are in the `security` skill (`.claude/skills/security/SKILL.md`).

### Alternatives considered
- Committing the evaluation set with the client's consent: consent does not limit who can read the repository later, and the queries reveal the content of the recordings.
- Committing only anonymized or paraphrased client data: anonymization of free text is unreliable, and paraphrases still reveal the content.

### Consequences
- The evaluation set (`queries.yaml`, reference transcripts) moves to the git-ignored `tools/eval/data/`. The repository keeps only aggregate metrics (`baseline.json`); results are reproducible only on the dev machine, so the evaluation set needs its own backup.
- The media manifest in the repository holds only neutral IDs, checksums and what each file covers; the mapping to real file names lives next to the media.
- Every commit and PR is checked against the `security` skill checklist.
- Data already in the git history is not rewritten by this decision; a history rewrite needs a separate approval.

## ADR-0012: Tests cover meaningful logic and invariants, not every change

Status: Accepted · Date: 2026-12-01 · Supersedes: —
Affects: LLD §10, §10.6; `CLAUDE.md`; the `tdd` skill; the `test-writer` agent; `docs/WORKFLOW.md`

### Context
The project was set up as strictly test-first for every code change. In practice a large part of the code is scaffolding, configuration, thin wrappers over libraries (PyAV, faster-whisper, ONNX Runtime), widget layout, exploratory spike scripts and build tooling. Tests for these mostly restate the implementation or mock the library, cost time and give little protection, while the real risks of the project sit in its logic and its cross-cutting invariants.

### Decision
Tests are written for the meaningful parts of the project: pure logic, the database layer, the cross-cutting invariants (exclusive modes, interruptibility, DB atomicity, path portability, AVI handling, offline), GUI state mapping, security-relevant input handling (SQL, FTS5, paths, imports) and every bug fix. For those parts the cycle stays test-first (red → green → refactor → docs). Scaffolding, configuration, thin library wrappers, widget layout, spike scripts, packaging and `tools/` code do not need tests.

### Alternatives considered
- Strict test-first for every change: too costly for glue and scaffolding, with little benefit.
- Tests written after the code where convenient: loses the design pressure of test-first on exactly the parts where it matters.

### Consequences
- The `tdd` skill gains a "what to test" section; `CLAUDE.md`, the `test-writer` agent and `docs/WORKFLOW.md` follow it.
- The CI coverage threshold applies only to the logic modules, not to whole packages (LLD §10.6).
- The invariant tests listed in LLD §10 remain mandatory; `invariant-reviewer` still reports missing ones.

## ADR-0013: Whisper large-v3 default: fp16 with batch size 2 on 6 GB

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §2.1, §3, §6.3, §12; LLD §5.2; milestone M4

### Context
HLD §6.3 planned `large-v3` in float16 with `batch_size=8` and expected 12–16 to fit once the GPU holds only Whisper. M0 measured on the RTX 3060 Laptop (6 GB, ~0.8 GB already used by the desktop) with the HLD parameters (beam 5, word timestamps, VAD): float16 runs out of memory at batch 4 and above; batch 2 fits (peak ~4.6 GB) at 16× real time. `int8_float16` (8-bit weights, fp16 compute) fits batch 8 (~5.0 GB) at 24.5× real time, but its effect on Polish lecture transcripts is not measured.

### Decision
The default ASR configuration is `large-v3` in float16 with `batch_size=2`. `int8_float16` with `batch_size=8` is evaluated in M4 (WER and Term Error Rate against float16) and becomes the default only if the quality holds. The OOM handling of ADR-0004 (halving the batch size) is unchanged.

### Alternatives considered
- `int8_float16` with batch 8 now: about 50 % faster, but adopting it before the quality is measured would trade transcript quality for speed blindly.
- float16 with batch 2 and no int8 evaluation: leaves a likely speed-up unexplored.

### Consequences
- Indexing 500 h takes about 31 h of GPU time instead of the ~20 h possible with int8.
- `vram_mb` of the ASR model in the pack manifest is ~4600 (LLD §5.2).
- M4 gains the int8 comparison.

## ADR-0014: CPU mode reranks the same 50 candidates as the GPU

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §7.1, §8.1, §12

### Context
HLD §8.1 expected search on the CPU (no working NVIDIA driver) to take ~1–2 s per query. M0 measured the reranker (`polish-reranker-roberta-v3`) on the CPU at ~15–25 s for 50 candidates (fp32) and ~7 s for 20 candidates with int8 weights; on the GPU 50 candidates take ~0.6 s. Embedding a query on the CPU takes ~40 ms, so the reranker dominates.

### Decision
In CPU mode search reranks the same 50 fused candidates as on the GPU, so results are identical on both devices. The GUI shows a visible progress state while reranking runs on the CPU, so a query of 15–25 s does not look like a hang.

### Alternatives considered
- No reranking on the CPU by default (opt-in): sub-second answers, but different and less precise results than on the GPU.
- Reranking fewer candidates (10–20) with an int8 model on the CPU: a few seconds per query, but results that differ from the GPU path.

### Consequences
- A client without a working driver gets the same result quality, at ~15–25 s per query.
- Search on the CPU must stay responsive and interruptible in the GUI (a new query cancels the running one).
- The CPU path is the main reason to keep the client's NVIDIA driver working; the diagnostics message (§8.1) says so.

## ADR-0015: polish-reranker-roberta-v3 is shipped under the Gemma terms

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §3, §8, §8.3

### Context
HLD §8.3 listed `polish-reranker-roberta-v3` as Apache 2.0. Its model card states the Gemma licence: the model was distilled from a Gemma-2-based reranker, and the Gemma Terms of Use count distilled models as "Model Derivatives". The terms allow use, modification and redistribution, but require the redistributor to pass on the use restrictions (Prohibited Use Policy) as an enforceable provision, provide a copy of the terms, ship a NOTICE file and mark modified files. The alternative `BAAI/bge-reranker-v2-m3` is Apache 2.0 but larger and slower, which matters for CPU reranking (ADR-0014).

### Decision
`sdadas/polish-reranker-roberta-v3` stays the main reranker and is distributed under the Gemma Terms of Use. The model pack contains a copy of the Gemma terms, a NOTICE file with the required sentence ("Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms") and a note that the files were modified (converted to ONNX and fp16). The licence under which the client receives the application includes the Gemma use restrictions.

### Alternatives considered
- `BAAI/bge-reranker-v2-m3` (Apache 2.0): no extra obligations, but larger, slower on the CPU and likely weaker on Polish.
- Deciding in M3 by evaluation: postpones a licence question that does not depend on the evaluation.

### Consequences
- `tools/build_model_pack.py` adds the Gemma terms, NOTICE and modification note to the pack (M7).
- The client licence text gains the Gemma use restrictions (M7, before the first delivery).
- Google may update the Prohibited Use Policy; the copy shipped with each pack version is the one in force for it.

## ADR-0016: CUDA 12 runtime for the widest driver range, without a per-machine pin

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §3, §8.1, §12, §13 (M0)

### Context
HLD §8.1 planned to record the NVIDIA driver versions of both laptops and pin the CUDA runtime to the oldest. The client's driver version cannot be obtained, and the app should work on as many drivers as possible. M0 found that CTranslate2 4.x uses CUDA 12, and that `onnxruntime-gpu` on PyPI is built for CUDA 12 up to 1.26 and for CUDA 13 from 1.27 (CUDA 13 needs driver ≥ 580).

### Decision
The app ships the CUDA 12 runtime and cuDNN 9 from the `nvidia-*-cu12` wheels, which work with any driver from 525.60 (Linux) / 528.33 (Windows) upwards, including current ones. ONNX Runtime GPU stays on the last CUDA 12 build (1.26.x) until CTranslate2 and ONNX Runtime both support a newer runtime and the minimum driver is reconsidered. No machine-specific pin is made; older drivers get the automatic CPU fallback.

### Alternatives considered
- CUDA 13 with the newest ONNX Runtime: excludes every driver below 580.
- Pinning to the client's driver: the version is not available.

### Consequences
- ONNX Runtime upgrades are blocked at 1.26 until a decision moves to CUDA 13.
- The "record the driver versions" step is removed from M0.
- The CUDA path on the client's machine is verified only by the GPU checklist on the client's laptop (M9); the CPU fallback covers failures.

## ADR-0017: Checks on the client's real recordings deferred from M0

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §6.7, §12, §13 (M0, M9)

### Context
M0 planned to test AVI decoding, timing and seeking on a sample of the client's real files. No real data is used at this stage. M0 covered the same checks on generated AVI files (MPEG-4 + MP3 VBR/CBR, MJPEG + PCM, H.264 + AC-3, a file without `idx1`) and open Polish speech.

### Decision
M0 is closed on synthetic and open-licensed data. The checks on real recordings (codecs, duration from decoded samples vs the header, seeking in the player, especially files without an index) move to the time a client sample is available on the dev machine, at the latest M9. They run as `media` tests (`ARD_TEST_MEDIA`) and report neutral IDs only (ADR-0011).

### Alternatives considered
- Keeping M0 open until a sample is available: blocks M1 without a technical reason.

### Consequences
- Codec or timing problems specific to the client's files may show up late; the generated files cover the known AVI variants.
- M9 gains the real-recording checks.

## ADR-0018: Windows GPU tests run from M0

Status: Accepted · Date: 2026-12-02 · Supersedes: —
Affects: HLD §8.3, §12, §13 (M0, M8, M9)

### Context
The Windows CUDA path was to be tested only on the client's laptop (M9; also named as the only check in the consequences of ADR-0016). M0 tested the Windows package in a VM without a GPU, so loading the CUDA libraries on Windows has never been run. Finding a problem there at the end of the project would be late and on someone else's machine.

### Decision
The Windows CUDA path is tested from M0 onwards, on a Windows VM on the dev machine with the RTX 3060 passed through. M0 is not closed until this test has been run. The checklist on the client's laptop (M9) stays as the final confirmation.

### Alternatives considered
- Client's laptop only (the previous plan): too late.
- Windows installed on an external SSD and booted natively: not chosen; possible if the passthrough fails.

### Consequences
- The feasibility is not proven: on 2026-12-02 the RTX 3060 was the only GPU visible to the host and drove its display. Its IOMMU group holds only the GPU and its audio function.
- Passthrough needs the integrated GPU enabled in the firmware; the host cannot use the NVIDIA GPU while the VM holds it.
- M0 is reopened. If passthrough proves impossible, a new decision is needed.

## ADR-0019: Synthetic Polish lecture set for CI; client data tested only locally

Status: Accepted · Date: 2026-12-03 · Supersedes: —
Affects: HLD §8.3, §9, §10, §13 (M2); R15

### Context
CI tests only generated tones and silence. Real Polish speech with matching transcripts and PDF materials would let CI exercise decoding, chunking, the PDF glossary and retrieval with fake models. Freely licensed Polish lectures with human transcripts and PDFs are rare, the repository is public, and client recordings must never leave the dev machine (ADR-0011).

### Decision
A synthetic test set is built from scratch: short lectures in several specialist fields (e.g. medicine, electrical engineering, biology), with specialist terms and proper names, written by Claude; speech from a Polish text-to-speech model with added room noise; matching PDF materials; and queries with labelled time ranges. A generator in `tools/dataset/` builds it on the dev machine. The data is not committed to git: it is published as a versioned GitHub Release asset with SHA-256 checksums, and CI downloads it, verifies it and caches it. CI uses it for tests that need no GPU. Tests on client recordings run only on the dev machine.

### Alternatives considered
- Openly licensed recordings: few Polish lectures with human transcripts and PDFs exist, and every asset would need a licence check.
- Committing the data: makes the public repository large.
- Generating the set in CI: needs the text-to-speech model in CI and depends on its version.

### Consequences
- Synthetic speech is cleaner and more regular than real lectures: WER and retrieval metrics on it are not representative and do not replace the evaluation on client data (§10).
- The text-to-speech model must allow redistribution of its output; it is chosen in M2.
- The dataset needs a release tag outside the `v*` scheme of python-semantic-release, e.g. `testdata-v<N>`; how it is created is described in `docs/WORKFLOW.md` when the generator exists.
- CI gains a download step: the only network access of the tests, with a pinned checksum.

## ADR-0020: Release pipeline built between M1 and M2

Status: Accepted · Date: 2026-12-03 · Supersedes: —
Affects: HLD §9, §13 (new M1a, M7, M8)

### Context
ADR-0009 builds the installers in the release workflow, but HLD §13 scheduled the AppImage for M7 and the Windows installer for M8. Packaging problems (bundle size with the CUDA libraries, PyInstaller hooks, Inno Setup) would then show up only at the end.

### Decision
A milestone M1a between M1 and M2 builds the release pipeline on the application as it is: the `release` workflow of ADR-0009, `build/ard.spec`, the AppImage on Ubuntu and the Inno Setup installer on Windows, and test installers as CI artifacts for pull requests into `main`. From then on every release carries both installers. The offline model pack, the first-run wizard, desktop integration and the clean-system tests stay in M7 and M8.

### Alternatives considered
- Keep packaging in M7/M8: packaging risks are found late.
- A slice inside M1: mixes the core library with build work in one milestone PR.

### Consequences
- M7 and M8 build on a working pipeline instead of creating it.
- The repository secret `RELEASE_TOKEN` must exist before the first release (created by the user).
- Code signing of the Windows installer is not decided; until it is, SmartScreen warns on install.

## ADR-0021: Installers are not code-signed

Status: Accepted · Date: 2026-12-03 · Supersedes: —
Affects: HLD §3 (Windows installer), §9, §13 (M1a, M8)

### Context
ADR-0020 left code signing of the Windows installer open. Every signing option costs money (a certificate or a signing service), and a signature alone does not remove the SmartScreen warning: the publisher still has to build reputation, which a single-client application may never reach. The application itself does not need a signature to run.

### Decision
The installers and binaries are not code-signed. The Windows installer shows the SmartScreen warning, and the client starts it with „Więcej informacji” → „Uruchom mimo to”; the delivery notes (`AKTUALIZACJA.txt`) describe this step.

### Alternatives considered
- A paid signing service or an OV/EV certificate: recurring cost, and the warning stays until reputation builds up.
- Submitting each installer to Microsoft as a false positive: per version and without a guarantee.

### Consequences
- No signing step and no signing secrets in CI.
- The SmartScreen warning appears on every new version.
- Revisited only if signing becomes free or the client requires it.

## ADR-0022: Enforced source folder structure; recordings by extension, one session script

Status: Accepted · Date: 2026-12-03 · Supersedes: ADR-0001
Affects: HLD §4, §4.2, §6.5, §7.4, §11, §12; requirements R5, R5a, R8

### Context
ADR-0001 made every first-level folder a session and took materials from any PDF in the session folder. Implementing the root folder (M1 S5) showed that a whole drive chosen as the source folder turns system folders (`lost+found`, `found.000`, a recycle bin) into sessions, and that stray PDFs feed unrelated terms to Whisper. The source folder has a known shape: one folder per session, named after the session, holding the video files and one file describing the session.

### Decision
The source folder has a rough structure that the app enforces.
- **Rejected with an error** (the folder is not accepted, or an existing one blocks the scan and indexing until fixed): the root of a drive or mount point, the user's home folder or an operating-system folder; no session folder with at least one recording; recordings lying directly in the source folder.
- **Session** = a first-level folder (named after the session) that contains at least one recording. Hidden and system folders (names starting with `.` or `$`, `System Volume Information`, `lost+found`, `found.NNN`) are never sessions and are skipped at every level.
- **Recordings** = files with a supported video or audio extension (configurable list, §4) anywhere inside the session folder, subfolders included. The file name does not matter.
- **Materials** = one session script: a PDF, DOCX or TXT file whose name contains `skrypt` (case-insensitive), anywhere in the session folder; if there are several, the first by relative path is used and the others are reported as a warning. The optional `glossary.txt` at the top of the session folder stays. Other PDFs are not used.
- Every other file is ignored silently.

### Alternatives considered
- Keep ADR-0001 and only add `lost+found`/`found.NNN` to the skipped folders: rejected, it still accepts a whole drive and every stray PDF.
- Strict mode that fails on any unknown file or subfolder in a session: rejected, the user would have to clean up folders before every scan.
- Recognize recordings by keywords in the file name: rejected, the extension is enough and naming varies.
- Recordings only directly in the session folder: rejected, existing sessions may use subfolders.
- Script only, without `glossary.txt`: rejected, the manual glossary is the user's way to fix terms.

### Consequences
- A drive root can no longer be the source folder; the user must point at the folder that holds the session folders.
- Terms come from one script per session plus `glossary.txt`; a session without a script relies on `glossary.txt` or gets no hotwords.
- DOCX text extraction needs a library; it is chosen with M4 (glossary), with the same untrusted-input rules as PDFs (R16).
- Follow-ups: LLD §3.2 (`RootFolder` validation, skipped folders, session = folder with a recording), §3.3 (`outside_session` becomes a folder error), §6 (scan), §11 (script selection); a new M1 slice for the folder rules; the synthetic set (ADR-0019) names its PDFs as session scripts.

## ADR-0023: Windows installer installs per user

Status: Accepted · Date: 2026-12-07 · Supersedes: —
Affects: HLD §3 (Windows installer), §4.1, §8.5

### Context
HLD §4.1 placed the program in `C:\Program Files\Audio Retrieval Desktop\`. Installing there needs administrator rights, so every install, update and rollback shows a UAC prompt and fails on an account without admin rights. The client updates the app alone from a delivery folder. All user data already lives in the user's `%APPDATA%` / `%LOCALAPPDATA%`.

### Decision
The Inno Setup installer installs for the current user only, into `%LOCALAPPDATA%\Programs\Audio Retrieval Desktop\` (`PrivilegesRequired=lowest`), with Start menu shortcuts and the uninstaller registered for that user. It never asks for administrator rights.

### Alternatives considered
- Per machine in `Program Files`: admin rights and a UAC prompt for every install, update and rollback.
- Letting the installer ask (`PrivilegesRequiredOverridesAllowed=dialog`): one more choice for the client and two install paths to test.

### Consequences
- Install, update and rollback work without administrator rights.
- The app is visible only to the Windows account that installed it; another account needs its own install.
- The program files are writable by the user, so other software running as that user could modify them.

## ADR-0024: Linux minimum raised to glibc 2.34

Status: Accepted · Date: 2026-12-07 · Supersedes: —
Affects: HLD §8 (system requirements, AppImage build), §12 (AppImage risk)

### Context
HLD §8 required glibc ≥ 2.31 (Ubuntu 20.04) and built the AppImage on Ubuntu 20.04. The first CI build in M1a showed that PySide6 publishes Linux wheels only for glibc ≥ 2.34 since 6.10; the app uses 6.12, on which the M0 player checks ran. Ubuntu 20.04 is out of standard support, and the Linux build is mainly used on the dev machine; the client uses Windows.

### Decision
The Linux minimum is glibc 2.34 (Ubuntu 22.04+, Debian 12+, Fedora 35+). The AppImage is built in an `ubuntu:22.04` container. PySide6 stays on the current version.

### Alternatives considered
- PySide6 held at 6.9.3, the last version with `manylinux_2_28` wheels: loses the Qt fixes of 6.10–6.12 (including QtMultimedia, tested in M0 on 6.12) and pins the GUI toolkit indefinitely.

### Consequences
- Ubuntu 20.04 and Debian 11 are no longer supported.
- The minimum follows the newest manylinux tag among the bundled wheels; a future dependency that requires a newer glibc needs a new decision.

## ADR-0025: Larger SHA-256 file fingerprint and app version per recording

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §5 (`recordings`), §6.2, §6.6

### Context
The file fingerprint identifies a recording across moves, copies and merges between computers (§6.2, §6.6). It was SHA-1 of the size and three 1 MB samples. A hash of the whole file is exact but reads every recording completely (hundreds of GB for ~500 h). The database also recorded only which app version created or last migrated it, not which version transcribed or indexed each recording, so recordings affected by a fixed bug could not be found in a database built by several versions.

### Decision
- The fingerprint is SHA-256 of the file size and 16 samples of 1 MB spread evenly over the file, including the first and the last MB; a file under 16 MB is hashed whole. It is computed only for new files and for files whose size or mtime differ from the database, so a scan of unchanged files reads nothing.
- Every recording stores the app version that wrote its transcription (stage A) and the one that wrote its chunks and vectors (stage B).

### Alternatives considered
- SHA-256 of the whole file: exact, but every changed or new file is read completely, and a moved folder of recordings means a full read of all of them.
- Keeping three samples: a change inside a file with the same size is missed more easily.
- The app version only in `meta`: no per-recording information.

### Consequences
- Schema migration (version 2): two nullable columns; stored fingerprints of the old format are recomputed by the next scan when size and mtime still match, without reprocessing.
- 16 MB read per new or changed file.

## ADR-0026: Chunking parameters configurable and stored per recording

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §5 (`meta`, `recordings`), §6.4, §7.4 (settings)

### Context
HLD §6.4 kept one `meta.chunking_version` per database, and LLD kept the chunking parameters as constants, so any change blocked indexing until the whole database was re-chunked. Choosing the chunk length and overlap needs experiments (M3), and the user wants to try parameters in the app. Chunk length, overlap and boundary rules do not break search when they differ between recordings; a different embedding model or vector dimension does.

### Decision
- The chunking parameters (target and maximum length in seconds and words, overlap, boundary pause, context prefix) are settings in the advanced settings of the GUI (stored in `config.toml`), with validated ranges and the evaluated defaults.
- Every indexed recording stores the parameters its chunks were made with. `meta.chunking_version` is dropped.
- A database may hold recordings chunked with different parameters. Search keeps working; the app shows a warning about the inconsistency and offers to re-chunk the differing recordings (stage B only, no re-transcription) or to leave them as they are.
- Only differences that make search incorrect block it: the embedding model, its revision or the vector dimension (unchanged, §5).

### Alternatives considered
- One parameter set per database with a blocking check: every experiment re-chunks everything before indexing can continue.
- Parameters as code constants only: experiments need code changes.

### Consequences
- Schema version 2 adds a per-recording parameters column (with ADR-0025); the migration fills it for indexed recordings and removes `meta.chunking_version`.
- The evaluation (M3) records the parameters of every recording it evaluates; mixed databases are reported as such.
- A user changing the parameters gets results from mixed chunks until re-chunking; the warning makes that visible.

## ADR-0027: Failed recordings listed during and after every stage

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §2 (new R7a), §6.5; LLD §6.1, §6.4

### Context
An indexing run over hundreds of recordings skips a recording that fails (a damaged file, a decoding or ASR error, ADR-0026 error classes in LLD §6.4) and continues. The status `error` was visible only in the recording tree, so failures in a long run were easy to miss.

### Decision
During transcription, chunking and embedding, and at the end of every stage, the app shows the list of recordings that failed in this run, each with its path relative to the source folder and the reason in Polish. The CLI prints each failure when it happens and the full list at the end. The list stays available after the run (from the stored `error` status and message), with „Przetwórz ponownie” for the failed recordings.

### Alternatives considered
- Status `error` in the tree only: failures are easy to overlook in a long run.

### Consequences
- The worker's `RecordingFailed` message carries the path and the error code; the end-of-stage summary lists them.
- The CLI exit code reports that some recordings failed.

## ADR-0028: Morfeusz 2 lemmas instead of pystempel; diacritic-insensitive full-text search

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §3 (stack), §6 (ingestion step 7), §7 (BM25 branch, inflection), §12 (risks)

### Context
A check of `pystempel` before implementing the text module showed inconsistent stems for one lexeme (two inflected forms of the same noun got different stems, so they would not match), adjective stems for nouns, and invented stems for unknown words and acronyms. HLD §12 named the Morfeusz 2 lemmatizer as the fallback. Morfeusz 2 ships binary wheels for Linux (manylinux 2.28) and Windows (abi3, Python ≥ 3.10) with the SGJP dictionary, under the BSD 2-clause licence; on the dev machine it loads in 0.04 s and analyses ~60 000 words/s, and returned the right lemma for every test form, all candidate lemmas for ambiguous ones, and unknown words unchanged. The user also wants queries typed without Polish diacritics to match.

### Decision
- The full-text column is built with Morfeusz 2: every token is indexed as its lower-cased surface form plus all its lower-cased lemmas (deduplicated); the query is analysed the same way. `pystempel` is dropped.
- The FTS5 tokenizer folds diacritics (`remove_diacritics 2`) on both sides, so a query without diacritics matches at least the same surface forms.

### Alternatives considered
- `pystempel` alone: inconsistent stems, as above.
- `pystempel` stems plus surface forms: mitigates but keeps the wrong stems.
- spaCy Polish pipeline: much larger, and its lemmatizer also depends on a dictionary.

### Consequences
- New runtime dependency `morfeusz2` (~26 MB with the dictionary); PyInstaller collects its native library (checked by the self-test of every built package); its BSD notice ships with the third-party licences.
- Schema migration: the FTS table is recreated with the new tokenizer and rebuilt from `text_stem` (seconds; no re-transcription or re-embedding). No released version wrote `text_stem`, so no stored stems need recomputing.
- Ambiguous forms add their alternative lemmas, which may add a few false lexical matches; the reranker and the evaluation (M3) control the effect.

## ADR-0029: Changed files are flagged, not reprocessed automatically

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §6.2, §6.5

### Context
HLD §6.2 treated a recording whose file changed on disk (different size or mtime and a different fingerprint) as one to reprocess. Reprocessing deletes its transcription and index, which cost about an hour of GPU work per recording, and a file can change by accident (re-encoded, replaced by another copy).

### Decision
The scan only flags such a recording as changed on disk and lists it with the other scan findings. Its transcription and chunks stay and remain searchable, and indexing skips it, until the user confirms reprocessing („Przetwórz ponownie”, or `ard ingest --reprocess-changed`). A changed file of a recording that has no derived data yet (`pending`) just gets its new file information.

### Alternatives considered
- Reset to `pending` automatically on the scan: no question, but an accidental change discards hours of work.

### Consequences
- The scan report has a "changed" list; the GUI and the CLI show it and offer reprocessing.
- Until confirmed, the playback position of an old result may not fit the new file; the result shows the recording as changed.

## ADR-0030: Audio decoded into memory instead of a temporary WAV, with a memory check

Status: Accepted · Date: 2026-12-09 · Supersedes: —
Affects: HLD §2.2, §4.1, §6 (stage A), §8.3 (requirements), §8.4

### Context
Stage A extracted each recording's audio to a temporary 16 kHz mono WAV file named by the process ID, deleted after ASR and cleaned up after interruptions. faster-whisper loads the whole audio into memory as float32 anyway (~230 MB per hour of recording), so the file saved no memory and added cleanup, disk-space and Windows file-lock cases.

### Decision
PyAV decodes the audio straight into a float32 16 kHz mono array in memory, which is passed to faster-whisper and released after the recording. Before and while decoding, the worker checks that the buffer fits the available RAM with a reserve; when it does not, the recording fails with a clear Polish message naming the memory needed, and the stage goes on with the next recording. The minimum RAM requirements are stated against the recording length.

### Alternatives considered
- A temporary WAV per recording (the previous design): no memory saving, more failure modes.
- Streaming the audio into ASR in pieces: faster-whisper's batched pipeline needs the whole signal for VAD and batching.

### Consequences
- No temporary audio files: nothing to clean after an interruption; the temporary folder stays for other files (import copies).
- Memory per recording ≈ 230 MB per hour of audio (twice while the next recording is decoded ahead); the worker refuses a recording that would not fit instead of swapping or crashing.
- HLD states the minimum and recommended RAM; peak memory is measured in the M2 end-to-end test.

## ADR-0031: Chunking algorithm version stored with the parameters; short last chunk merged or rebalanced

Status: Accepted · Date: 2026-12-10 · Supersedes: —
Affects: HLD §6.4 (ADR-0026 refined)

### Context
ADR-0026 stores the chunking parameters with every indexed recording, so a database with mixed parameters is detected. A change of the chunking algorithm itself (for example a corrected boundary rule) with the same parameters would stay invisible. Separately, the greedy chunking can leave a very short last chunk (a few seconds after a full one); short chunks give noisy vectors and take result slots.

### Decision
- The stored chunking parameters also carry an `algorithm` number, raised by hand whenever the chunking behaviour changes. Recordings chunked by another algorithm version are reported and handled like recordings with other parameters („Przelicz” / „Pozostaw”).
- A last chunk shorter than half the target length (in seconds and in words) is appended to the previous chunk when the result stays within the hard limits. Otherwise the previous chunk and the tail are combined and split into two chunks of about equal length (with the usual overlap); if no such split fits the hard limits, the short chunk stays.

### Alternatives considered
- Parameters only: algorithm changes go unnoticed and old recordings must be found and re-chunked by hand.
- Leaving the short last chunk as it is: simpler, but every recording may end with a weak chunk.

### Consequences
- No schema change: the number is a key in the stored JSON. The first released algorithm is version 1.
- A code change to chunking must raise the number in the same commit; the chunking tests pin the expected chunks, so an unintended change fails them.

## ADR-0032: Recordings too long for the memory are transcribed in parts

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §6 (stage A), §8.3 (requirements); ADR-0030 refined (a recording that does not fit is split instead of failing)

### Context
ADR-0030 decodes a whole recording into memory (~230 MB per hour) and fails it when it does not fit the available RAM. A long recording on a computer with little free memory could then never be indexed, although only a part of the audio is needed at a time.

### Decision
A recording that fits the available memory is processed whole, as before. One that does not fit is decoded and transcribed in consecutive parts: each part is as long as the available memory allows, at most 2 hours. Parts are cut in silence near the limit, so that words are not split, and the times of every part are shifted to the time of the recording. The transcript is written to the database only when all parts are done, in one transaction. A recording fails with the memory message only when not even a short part fits.

### Alternatives considered
- Failing the recording (ADR-0030): the user has to free memory or use another computer.
- Always fixed 2-hour parts: unnecessary cuts when memory is sufficient, and 2 hours may still not fit.
- Temporary files on disk: rejected in ADR-0030, and faster-whisper loads the audio into memory anyway.

### Consequences
- Interruption does not change: an interrupted recording keeps its previous status and starts again from its first part.
- Segments, chunks and playback see one continuous recording; no schema change.
- The shortest allowed part, the search for silence and the case without silence are designed in LLD §6.2 before the implementation (M2 S8a).

## ADR-0033: Temporary failures keep the status; reprocessing resumes at the failed stage; structured error reason

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §2 (R7a), §5 (consistency), §6.5; ADR-0027 refined; LLD §4.4, §6.4

### Context
Designing the stage pipeline (M2 S9) showed three gaps. Recordings with the status `error` are never retried automatically, so a drive disconnected during a long run would mark hundreds of good recordings as failed. „Przetwórz ponownie” repeated the transcription also when only the indexing after it had failed. The database stored only an English description of the failure, while R7a asks for the reason in Polish after the run as well.

### Decision
- **Temporary failures** (the source file is missing, unreadable or changed during the run, or there is not enough RAM) are listed as failures of the run, but the recording keeps its previous status and the next run tries it again. When the whole source folder is unavailable, the stage stops and no further recording is tried. The status `error` is only for failures of the recording itself (damaged audio, ASR or embedding failure).
- **„Przetwórz ponownie”** of a failed recording resumes at the stage that failed: a finished transcription is kept and only the indexing is repeated. A recording that failed in the transcription, or whose file changed on disk, is processed from the start.
- **The stored reason** is a JSON object in the existing `error_msg` column: stage, error code, parameters and the technical description. The Polish text is made when it is displayed.

### Alternatives considered
- Every failure sets `error`: the whole list is permanent, but the user must reset good recordings by hand.
- Reprocessing always from the start: simpler, but repeats 6–12 minutes of transcription per recording.
- New database columns for the reason: needs a schema migration for little benefit.
- A stored Polish text: old entries keep an old wording, and the app cannot recognise the kind of failure.

### Consequences
- After a restart, a temporary failure is no longer on the list of failed recordings; the recording is shown as not processed.
- No schema change. An older plain-text reason is still shown as the technical description.

## ADR-0034: No background decoding of the next recording

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §6.1, §8.3; ADR-0030 and ADR-0032 (memory per recording)

### Context
HLD §6.1 planned to decode the audio of the next recording in the background while the current one is transcribed. It would save an estimated 10–60 s per recording of 6–12 minutes, but it doubles the memory held for audio, needs an additional thread, and complicates interruption and the memory check.

### Decision
Recordings are processed strictly one after another: the audio of the next recording is decoded only after the current one is finished. This is the permanent design, not a postponed feature.

### Alternatives considered
- Background decoding from the start: more complex code and tests for a small gain.
- Postponing the decision until the decoding time is measured: the user preferred the simpler design.

### Consequences
- Only one recording's audio is in memory at a time.
- Indexing the full archive takes an estimated few hours longer, out of 35–65 hours.

## ADR-0035: `ard ingest` stops without a GPU unless the CPU is requested

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §8.1; ADR-0004 (GPU errors); LLD §6.1, §6.6

### Context
HLD §8.1 says that the app switches to the CPU automatically, with a visible message, when no usable GPU is found. On the CPU, transcription uses the lighter model (`large-v3-turbo` int8) and takes much longer. The command `ard ingest` usually runs unattended for hours, so nobody sees the message, and the database would silently fill with transcripts of lower quality.

### Decision
`ard ingest` does not start when the GPU cannot be used, and ends the transcription with the reason when the GPU fails during the run. It transcribes on the CPU only when the user asks for it (`--device cpu`, or `device = "cpu"` in the configuration). Recordings transcribed before the failure are still indexed. The GUI keeps its behaviour (HLD §8.1, ADR-0004), and `ard rechunk` may switch to the CPU with a warning, because the embedding model is the same there.

### Alternatives considered
- Switching to the CPU at the start with a warning, as in the GUI: an unattended run stores weaker transcripts unnoticed.
- Continuing the rest of the queue on the CPU after a failure: the run always ends, but the database mixes transcripts of different quality.

### Consequences
- Running without a GPU needs an explicit option; the message names it.
- The worker needs a way to refuse the CPU fallback, so that a GPU lost between the check and the start of the worker is reported too.

## ADR-0036: Exclusive modes are enforced in the GUI only

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §2.1; requirement R11

### Context
HLD §2.1 makes the mode manager the only place that loads models and says that the exclusivity of the modes also holds across processes. The development commands (`ard ingest`, `ard rechunk`) run the stages in worker processes without the mode manager. They lock the database they write, but a command that works on another database could load models while the GUI or another command holds its own.

### Decision
The exclusivity of the modes is enforced in the GUI, by the mode manager. The development commands get no additional lock for the use of models: the developer does not run them next to the GUI or next to each other. The lock of a database that is written stays in force for the commands too.

### Alternatives considered
- A lock per user for the use of models, shared by the GUI and the commands: more code for a case that only a developer can cause.

### Consequences
- Running a command next to the GUI may exhaust the GPU memory. Data is not at risk: every write is one transaction under the database lock.
- A single command still holds the models of one stage only, since each stage runs in its own process.

## ADR-0037: Only models licensed for commercial use

Status: Accepted · Date: 2026-12-14 · Supersedes: —
Affects: HLD §8.3

### Context
The client is a company, so the application is used commercially. While the voices of the synthetic lecture set were chosen, one voice turned out to be fine-tuned from a voice published for research only, although its own card named a permissive licence. The licence line of a model card alone is therefore not enough.

### Decision
A model is used, in the application and in the tools that make its test data, only when its licence and the licences of the models it was fine-tuned or distilled from allow commercial use. Whisper, `mmlw-retrieval-roberta-large` and `polish-reranker-roberta-v3` (Gemma terms, ADR-0015) meet this and stay.

### Alternatives considered
- Checking only the licence line of the model card: misses the licence of the base model.

### Consequences
- The licence and the base models are checked before a model is added or updated.
- The speech of the lecture set comes only from voices with a permissive chain (LLD §13.1).

## ADR-0038: Transcription guided by the session script aligned in time

Status: Accepted · Date: 2026-12-15 · Supersedes: —
Affects: HLD §6.1, §6.3, §11, §13 (M2, M4); requirement R8

### Context
A first look at the client's recordings showed that Whisper gets proper names and specialist terms wrong. Each session folder holds about ten recordings and one session script: a continuous text (not slides) that covers the material of all of them. HLD §11 planned one list of terms for the whole session as `hotwords`; Whisper takes only about 200 tokens of them, so for a script that spans ten recordings most terms would never reach it. What the video shows varies between recordings, so the slides cannot be found in the picture reliably.

### Decision
When a session has a script, every recording is transcribed twice. The first pass works as before. The script is then split into passages, and the first-pass transcript is aligned with them in time by comparing their words (mostly forward through the session, with jumps back and stretches that match no passage). The second pass transcribes every stretch again with the terms and text of its passage (and its neighbours) as `hotwords` and prompt, and its result replaces the first pass there; stretches without a passage keep the first pass. The post-correction of ADR-0007 compares only with the terms of the aligned passage. A session without a script gets one pass, as before. The work moves from M4 to M2, before the end-to-end test (S13).

### Alternatives considered
- One term list for the whole session (HLD §11 before): most terms of a long script never reach Whisper.
- Finding the shown slides in the video: the picture varies between recordings, and the script is not a slide deck.
- A second pass only where words are uncertain: shorter, but uncertain words do not cover every wrong name; the user prefers the better result to the shorter time.
- Text correction alone, without listening again: cannot repair words that Whisper got badly wrong.

### Consequences
- Stage A takes about twice as long for sessions with a script.
- A script that does not match the recordings must not do harm: stretches without a good match keep the first pass.
- The effect is measured on a new synthetic set with several lectures per session and one shared script written differently from the lectures (`testdata-v2`, reviewed by the user), counting words repaired and words broken, and on the client's recordings by eye (subtitles before and after, `tools/media_check.py`).
- M4 keeps the DOCX library and the comparison of `int8_float16`; the glossary editing in the GUI stays in M6.

## ADR-0039: Slide OCR as an extra alignment signal

Status: Accepted · Date: 2026-12-15 · Supersedes: —
Affects: HLD §1.2, §2.1, §3, §6.1, §11, §12, §13 (M2); requirement R8

### Context
ADR-0038 aligns the session script with a recording by comparing it with the first-pass transcript, whose errors are exactly the names and terms the script should repair. In the client's recordings a projector is usually visible: filmed by a camera, sometimes close, sometimes from afar or from the side, mostly readable enough for text recognition. The text of a slide is much closer to the script than the speech is, and it names the terms the lecturer is talking about.

### Decision
Stage A reads the text of slides from sampled video frames (OCR) during the first pass, on the CPU, in the same worker process, so the GPU still holds only Whisper. From the first-pass transcript, the slide text and the script it builds a set of prompts per stretch, and the second pass transcribes the recording again with them. With a session script, the slide text is a second signal for the alignment (weighted above the speech), and Whisper is prompted with the text of the aligned script passage, never with the slide text. Without a script, Whisper is prompted with the names and terms read from the slides of the stretch. Two settings in `config.toml`, `ingest.script_guidance` and `ingest.slide_ocr` (both on by default), switch the two sources; with both off, stage A makes one pass. The OCR engine is chosen in a spike (EasyOCR, RapidOCR, OnnxTR; Tesseract only if all of them fail), by quality on Polish slides filmed from afar, CPU time, size, packaging without PyTorch, and a licence that allows commercial use (ADR-0037). The guidance by speech (ADR-0038) is built and measured first; OCR follows as a separate step with its own measurement.

### Alternatives considered
- Alignment by speech alone (ADR-0038): kept, as the fallback where no slide is visible, but weaker where the transcript is wrong.
- OCR instead of the alignment by speech: recordings without a visible slide would get no help from the script.
- Slide text as Whisper's prompt also when a script exists: OCR errors would reach Whisper; the script text is clean.
- OCR on the GPU: it would compete with Whisper for 6 GB of VRAM (§2.1).
- Indexing the slide text for search: out of scope; slides only help the transcription, like the script.

### Consequences
- Stage A also decodes video frames and runs an OCR model on the CPU; its time is measured, and frames that barely change are skipped.
- A new model in the offline pack (M7) and a new dependency, chosen after the spike and the licence check, with the user.
- The synthetic set `testdata-v2` gets slides with text, filmed from near and far and sometimes not visible, with their times in the reference, so that the OCR can be measured.
- The two settings are part of `glossary_hash`: recordings indexed with other settings can be found and reprocessed by the user.
