---
name: release
description: Prepare a release of Audio Retrieval Desktop. It computes the SemVer version from Conventional Commits since the last tag, generates CHANGELOG.md, runs the pre-release checks (tests, eval, reviews, model pack compatibility), bumps the version, tags, and runs the Linux/Windows build checklists. It also covers dependency updates (CUDA, ONNX Runtime, CTranslate2, PySide6, models). Use when the user says "release", "wydanie", "przygotuj wersję", "otaguj", or asks to update dependencies.
---

# Release

The version lives in **one place**: `version` in `pyproject.toml`. The app reads it via `importlib.metadata`. Tags are `v<MAJOR>.<MINOR>.<PATCH>`. Changes are derived from the single-line Conventional Commit subjects (`conventional-commit` skill).

## 1. Preconditions
- The working tree is clean, and the release is made from `dev` (or from the branch the user names), never directly on `main`.
- The milestone being released is closed (`milestone` skill), or the user accepts a release in the middle of a milestone.

## 2. Compute the version
- Find the last tag with `git describe --tags --abbrev=0`. If there is none, the first release takes the version the user confirms.
- List the subjects with `git log <last-tag>..HEAD --format=%s`.
- The bump is the highest of:
  - `!` → major;
  - `feat` → minor;
  - `fix` / `perf` → patch.

  Other types alone produce no release. Tell the user.
- **Before 1.0.0:** a breaking change bumps the minor version and `feat` bumps the minor as well, while `fix`/`perf` bump the patch.
- The HLD milestones name the targets "1.0-linux" (M7) and "1.0" (M9). How these map to SemVer (e.g. `1.0.0-linux.1` as a pre-release, then `1.0.0`) is **confirmed with the user** at the first such release. Do not guess.
- Show the computed version and the commit list, and wait for the user's confirmation.

## 3. Pre-release checks (all must pass, or be explicitly waived by the user)
1. `uv run pytest` and `uv run pytest -m "gpu or models or media or slow"` on the dev machine. CI is green on Ubuntu and Windows.
2. `tools/eval`: no metric below the accepted baseline.
3. `invariant-reviewer` over `<last-tag>..HEAD`, and a **full** `docs-sync` audit.
4. **Model pack compatibility:** check the `manifest.json` version that this release requires.
   - If the embedding model, revision or dimension changed since the last release, the release **must** be breaking, and the notes must say that the database needs re-embedding.
   - If the DB schema changed, the migrations exist and are tested (`db-migration` skill).
5. No commit since the last tag contains `WIP`, `fixup!` or `squash!`.

## 4. Changelog and version bump
- Prepend a section to `CHANGELOG.md` (English, like the commits):
  ```markdown
  ## [X.Y.Z] — YYYY-MM-DD
  ### ⚠ Breaking changes
  - <subject> (<scope>)
  ### Features
  ### Fixes
  ### Performance
  ```
  Build it only from `feat`, `fix`, `perf` and `!` commits. Leave out `docs`, `test`, `refactor`, `build`, `ci` and `chore` unless they are breaking. Add one line with the required model pack version.
- Set `version` in `pyproject.toml`, then refresh the lockfile only if the version is part of it.
- Commit with `chore: release vX.Y.Z` (single line), then create the tag: `git tag -a vX.Y.Z -m "vX.Y.Z"`.

## 5. Build checklists (HLD §8, §8.3)
**Linux (dev machine):**
- [ ] PyInstaller build and AppImage, built on the oldest supported distribution (VM or container).
- [ ] Clean-system test: start, the first-run wizard with the model pack, desktop integration, `ard://`, search, playback of an AVI, indexing one short recording, Interrupt at each stage.

**Windows (from M8):**
- [ ] Build in the Windows VM, Inno Setup installer.
- [ ] VM snapshot "clean Windows": install, model pack, choose the source folder, import a DB exported from Linux, search (CPU), player, uninstall.
- [ ] Client laptop GPU checklist: diagnostics (driver, CUDA), query time, AVI playback, top-10 results identical to Linux for the eval queries (HLD §8.2).

Record the checklist results in the user report. Artifacts (`ARD-<ver>-x86_64.AppImage`, `ARD-Setup-<ver>.exe`) are never committed.

## 6. Finish
- Report the version, the changelog section, the check results, the artifact paths and any waived items.
- **Do not push** commits or tags, and do not merge to `main`, unless the user asks.

---

## Dependency updates (on their own, outside a release)

The native GPU stack is fragile: CTranslate2 and ONNX Runtime must agree on CUDA 12.x / cuDNN 9, and the client's driver is not under our control (HLD §8.1).

1. **One dependency group per change:** e.g. "ONNX Runtime", "CTranslate2 + faster-whisper", "PySide6", "CUDA/cuDNN wheels".
2. Before upgrading, check:
   - the library's required CUDA/cuDNN version against the pinned CUDA runtime and the minimum driver from HLD §8.1. A newer CUDA minor may raise the driver minimum, which needs the `decision` skill;
   - the same version on Linux and Windows (`uv.lock`, HLD §8.2);
   - license changes.
3. Update with `uv lock --upgrade-package <name>`, then run the fast suite, `-m "gpu or models"` and `tools/eval`. For ONNX Runtime or model changes, compare the top-10 rankings against the previous version.
4. **Model updates** (new revision of the embedding model, reranker or Whisper) mean a new model pack version (`tools/build_model_pack.py`). A changed embedding model is a breaking change and needs the `decision` skill.
5. Commit each group separately: `build(deps): onnxruntime-gpu updated to X.Y.Z`.
