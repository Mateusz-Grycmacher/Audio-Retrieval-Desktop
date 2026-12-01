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
| [ADR-0008](#adr-0008-offline-update-delivery-backup-restore-and-a-polish-whats-new-window) | Offline update delivery, backup restore and a Polish "What's new" window | Accepted | 2026-11-28 |
| [ADR-0009](#adr-0009-releases-cut-by-python-semantic-release-on-merge-of-dev-into-main) | Releases cut by python-semantic-release on merge of dev into main | Accepted | 2026-11-28 |
| [ADR-0010](#adr-0010-dev-is-always-releasable-hotfixes-go-through-dev) | `dev` is always releasable; hotfixes go through `dev` | Accepted | 2026-11-28 |
| [ADR-0011](#adr-0011-client-data-confidentiality-and-secure-development) | Client data confidentiality and secure development | Accepted | 2026-12-01 |
| [ADR-0012](#adr-0012-tests-cover-meaningful-logic-and-invariants-not-every-change) | Tests cover meaningful logic and invariants, not every change | Accepted | 2026-12-01 |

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

