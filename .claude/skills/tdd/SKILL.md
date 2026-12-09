---
name: tdd
description: Test-driven development workflow for this project (ADR-0012): decides what needs tests, and for those parts runs tests first, then implementation (red → green → refactor → docs). Use for every code change in this repository (new feature, module, bug fix, behaviour change, refactor of tested code), including when the user just says "zaimplementuj", "dodaj", "napraw", "popraw" or names a milestone (M0–M9), to decide whether tests are needed and to follow the cycle when they are. Not needed for changes that touch only docs or config text.
---

# TDD in Audio Retrieval Desktop

Tests cover the **meaningful parts** of the project, not every change (ADR-0012). First decide whether the change needs tests (section below). If it does, it is developed strictly test-first: production code in that area is written only to make a failing test pass. Follow the cycle without skipping or batching steps ("I'll add tests later" is not allowed). If it does not, implement it directly and still do steps 5 (fast suite + invariant review, when invariants are touched) and 6 (docs).

## What to test (and what not)

**Test, test-first:**
- pure logic: chunking, RRF fusion, dedupe, locating the best segment, lemmatization and text normalization, `paths` / name validation, merge rules, glossary scoring, config validation, version and pack compatibility checks;
- the database layer: schema, migrations, stage transactions and status transitions, export/import/merge, backups;
- the cross-cutting invariants (section "Project invariants" below): exclusive modes, interruptibility, DB consistency, portable paths, AVI timing, offline;
- GUI **state mapping** classes (mode → enabled controls), not the widgets;
- security-relevant input handling: SQL parameters, FTS5 query building, paths from the DB, untrusted imports and archives (the `security` skill);
- **every bug fix**: first a test that reproduces the bug.

**Do not write tests for:**
- scaffolding and configuration (`pyproject.toml`, package `__init__` files, tool configs);
- thin wrappers over libraries (PyAV, faster-whisper, ONNX Runtime, pynvml, Qt Multimedia) beyond the contract that the fakes implement; their real behaviour is checked by `gpu`/`models`/`media` tests or by spikes;
- widget layout, styling and Polish texts;
- spike scripts (`spikes/`), packaging (`build/`), `tools/` (model pack builder, evaluation runner);
- CLI argument plumbing that only forwards to tested functions.

When in doubt: logic and invariants get tests, glue does not. If glue starts carrying decisions (branches, thresholds, state), move that part into a testable function and test it.

## The cycle

### 0. Understand the behaviour
- Read the relevant part of `docs/LLD.md` (how) and `docs/HLD.md` (what/why, requirement IDs). If the task would contradict HLD, stop and ask the user (see `.claude/rules/design-docs.md`).
- Express the change as observable behaviour: inputs → outputs / state changes / errors. Not as implementation steps.

### 1. Test list
- Write a short list of scenarios: the happy path, edge cases, error cases and the invariants affected (see "Project invariants" below).
- For a new feature or module, show the list to the user in one compact block before writing tests, then proceed. Do not wait unless something is genuinely unclear. For a small change or bug fix, just proceed.

### 2. RED: write the tests
- **Delegate this step to the `test-writer` agent** for any new feature, module or non-trivial behaviour change. Give it:
  - the behaviour;
  - the target public interface;
  - the scenario list;
  - the LLD/HLD sections.

  It writes tests based on the contract, not on your planned implementation. Review its report and tests before moving on. For a one-line bug fix or a small tweak you may write the test yourself, following the same rules.
- Write the tests for the list (or for the first slice of it, for big features), plus only the minimal stubs needed for the import to work (signature + `raise NotImplementedError`). Then the test fails on an assertion or on `NotImplementedError`, not on `ImportError` or a typo.
- Run them and **confirm they fail for the expected reason**. Show the failing output (short) in your progress update. A test that passes before the implementation exists is wrong: fix the test.
- Bug fix: first write a test that reproduces the bug and fails; only then fix.

### 3. GREEN: implement the minimum
- Write the simplest code that makes the failing tests pass. No speculative features beyond the test list.
- Run the tests until green.

### 4. REFACTOR
- With all tests green, clean up names, duplication and structure in both code and tests. Re-run after each meaningful step.

### 5. Full fast suite + invariant review
- Run the whole fast suite (command below) to check nothing else broke.
- Run the **`invariant-reviewer`** agent on the change. Fix every `blocker` and `warning` before going on, test-first: if a finding reveals missing behaviour, add a failing test for it, then fix. If you deliberately leave a `warning`, tell the user why.

### 6. Docs
- Update `docs/LLD.md` as required by `.claude/rules/design-docs.md`, including the test section (LLD §10) when you add a new test category, fixture, marker or fake.
- Then run the **`docs-sync`** agent and apply the edits it proposes. On `Conflict with HLD`, stop and ask the user.

### 7. Report
- Report the tests added (by scenario), the red → green evidence, the final suite result, the results of `invariant-reviewer` and `docs-sync`, and the doc updates. If any test is marked `skip`/`xfail`, say so and why.

## Hard rules

- **Never change a test just to make the implementation pass.** If a test turns out to be wrong, say so explicitly, explain why, and then fix it. Never weaken assertions, add `skip`/`xfail` or delete tests to get green without telling the user.
- **Tests must be deterministic and offline.**
  - Seed all randomness.
  - No wall-clock sleeps. Use events, polling with a timeout, or injected clocks.
  - No network: this mirrors HLD R3. Use `pytest-socket` (`--disable-socket`) in the default configuration.
- **Real dependencies where cheap, fakes where expensive.**
  - Use a real SQLite file in `tmp_path`, real files on disk, and real PyAV on tiny generated media.
  - Use fakes for Whisper, embedding and reranker models in unit tests (see below). Do not mock SQLite or the filesystem.
- **Test behaviour through public interfaces** (those listed in LLD), not private helpers. If something is hard to test, make the design more testable (inject dependencies) rather than reaching into internals.
- **One logical behaviour per test.** Names say the behaviour, for example `test_merge_keeps_newer_processed_at_for_same_fingerprint`.

## Commands

The project uses `uv` + `pytest`. Once `pyproject.toml` exists, the markers below must be registered there. If they are missing when you start, add them as part of your change.

```bash
uv run pytest                                   # fast suite (default: excludes gpu, models, slow)
uv run pytest tests/unit/test_chunking.py::test_name -x   # single test, stop at first failure
uv run pytest -m gpu                            # needs NVIDIA GPU (dev machine)
uv run pytest -m models                         # needs real model pack installed (ARD_MODELS_DIR)
uv run pytest -m media                          # needs real recordings (ARD_TEST_MEDIA)
uv run pytest -m slow                           # long tests: chaos interruption, full pipeline
uv run pytest -m "gpu or models or media or slow"        # everything heavy, before a milestone is closed
```

Markers:

| Marker | Meaning | Runs in CI |
|---|---|---|
| (none) | Unit and integration tests with fakes and tiny media; < ~1 s each | Ubuntu + Windows |
| `slow` | Long-running (chaos interruption, multi-recording pipeline) | Nightly / manually |
| `models` | Uses the real offline model pack | Dev machine only |
| `gpu` | Requires CUDA | Dev machine only (and client laptop checklist, HLD §8.3) |
| `media` | Uses real recordings from `ARD_TEST_MEDIA` (outside the repo; client files never enter git) | Dev machine only |
| `windows_only` / `linux_only` | Platform-specific behaviour (`ard.core.platform`) | On the matching OS |

## Test layout

```
tests/
├── conftest.py            # shared fixtures: tmp db, root folder builder, fakes, media generator
├── unit/                  # pure logic: chunking, RRF, dedupe, locate, lemmatization, paths, merge rules, glossary scoring
├── integration/           # db + pipeline stages with fakes, worker process + IPC, export/import, CLI
├── gpu/                   # real models on CUDA (marker gpu/models)
├── platform/              # linux.py / windows.py behaviour
└── fixtures/              # tiny committed assets (≤ few hundred KB); bigger media is generated
```

## Project-specific testing patterns

### Fakes for models
Models are injected through the interfaces defined in LLD (`ard.core.models`). Keep the fakes in `tests/fakes.py` and keep them behaviourally honest.

| Fake | Behaviour |
|---|---|
| `FakeASR` | Returns scripted segments and words with timestamps. It can be told to yield slowly, so interruption can be tested between segments |
| `FakeEmbedder` | Deterministic vectors, e.g. a hash of normalized tokens projected to the configured dimension, so similar text gives similar vectors and ranking tests are meaningful |
| `FakeReranker` | Scores by token overlap with the query |
| `FakeModelLoader` | Records every load and unload with its mode, and can report "VRAM in use" |

### Project invariants: each one needs dedicated tests
- **Exclusive modes (HLD §2.1, R11).**
  - Using `FakeModelLoader`, assert that retrieval models are unloaded before any ingestion model is loaded, and that Whisper and the embedding model are never loaded at the same time.
  - Assert that retrieval models come back after ingestion ends by finish, interrupt or error.
  - Assert that `retrieval_models()` raises outside the RETRIEVAL mode.
- **Interruptible at any moment (HLD §2.2, R12).**
  - Parametrize over every checkpoint (switching, audio extraction, ASR, embedding, DB write). Set the cancel event at that point, then assert:
    - the worker exits;
    - DB status is unchanged for the interrupted recording (`pending` / `transcribed`);
    - recordings already finished stay intact;
    - no temp WAV remains.
  - A `slow` chaos test kills the real worker process (`kill()`) at random seeded moments and then checks DB integrity (`PRAGMA integrity_check`) plus the invariants above.
- **DB consistency.** A recording is never partially visible: search returns only `done` recordings, and FTS, vector and chunk counts match per recording.
- **Portable paths (HLD §4.2).** Parametrized tests cover:
  - NFC vs NFD names;
  - case collisions;
  - Windows-forbidden names and characters;
  - `/` separators in `rel_path`;
  - round-trip `to_rel` → `to_abs` on both OSes.
- **Merge rules (HLD §6.6).** One test per row of the merge decision table, plus "import blocked on embedding model mismatch".
- **AVI handling (HLD §6.7).** Generate tiny AVI files in a session fixture with PyAV: MPEG-4 + MP3 VBR, missing index, PCM audio. Assert that the duration comes from decoded samples, that `seek_warning` gets set, and that the source file is unmodified (checksum before and after).
- **Offline.** Model loading in tests must work without network, which `--disable-socket` enforces.

### GUI
- Keep logic out of widgets: state mapping (mode → which controls are enabled) lives in plain classes that are unit tested.
- Use `pytest-qt` only for thin wiring tests, e.g. "Przerwij teraz" calls `ModeManager.interrupt("now")" and search is disabled while ingesting.
- Assert user-facing text through the keys in `ard.ui.strings`, not via literal Polish strings scattered in the tests.

### Quality is not a unit test
Retrieval and ASR quality (Recall@10, MRR, WER, Term Error Rate, HLD §10) is measured by `tools/eval`, not asserted in the fast suite. A `models`+`slow` regression test may assert that metrics do not drop below the last accepted baseline that is stored in the repo.
