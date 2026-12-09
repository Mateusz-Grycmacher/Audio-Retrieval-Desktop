---
name: release
description: Prepare a release of Audio Retrieval Desktop. Releases are cut automatically by python-semantic-release when `dev` is merged into `main` (ADR-0009). This skill prepares that merge on `dev`: it previews the next version, runs the pre-release checks (tests, eval, reviews, model pack compatibility), writes the Polish „Co nowego” text, opens the `dev` → `main` pull request with the release checklist, tests the CI-built installers, and assembles the delivery folder after the release. It also covers dependency updates (CUDA, ONNX Runtime, CTranslate2, PySide6, models). Use when the user says "release", "wydanie", "przygotuj wersję", "wydajmy", or asks to update dependencies.
---

# Release

**How releases happen (ADR-0009):**
- Development happens on `dev`. A release is a **merge commit** of a pull request `dev` → `main`.
- On every push to `main`, the `release` workflow runs **python-semantic-release** (PSR). PSR:
  1. computes the version from the Conventional Commits since the last tag;
  2. updates `version` in `pyproject.toml` and `docs/CHANGELOG.md`;
  3. commits `chore: release vX.Y.Z` and tags `vX.Y.Z`;
  4. creates the GitHub Release.
- The same workflow then builds the installers, attaches them to the release, and syncs `main` back into `dev`.

So **never** bump the version, edit released `docs/CHANGELOG.md` sections, create tags or commit to `main` by hand. This skill prepares everything on `dev` and opens the PR. Merging the PR is the user's decision.

## 1. Preconditions
- The working tree is clean, and `dev` is up to date with `origin/dev`.
- The milestone being released is closed (`milestone` skill), or the user accepts a release in the middle of a milestone.

## 2. Preview the version
- Run `uv run --only-group release semantic-release --noop version --print` on a temporary local branch named `main` created from `dev` (`git switch -C main dev`, then `git switch dev`); PSR only versions the branch named `main`. If there is no tag yet, PSR starts from `0.1.0`.
- **Before 1.0.0** (`major_on_zero = false`): a breaking change bumps the minor version, `feat` bumps the minor, `fix`/`perf` bump the patch.
- If only `docs`/`test`/`refactor`/`build`/`ci`/`chore` commits are pending, PSR will not release. Tell the user.
- The HLD milestones name the targets "1.0-linux" (M7) and "1.0" (M9). How these map to SemVer is **confirmed with the user** at the first such release (e.g. a manual `workflow_dispatch` run with `--as-prerelease` or `--major`). Do not guess.
- Show the computed version and the commit list (`git log <last-tag>..dev --format=%s`), and wait for the user's confirmation.

## 3. Pre-release checks (all must pass, or be explicitly waived by the user)
1. `uv run pytest` and `uv run pytest -m "gpu or models or media or slow"` on the dev machine. CI is green on Ubuntu and Windows.
2. `tools/eval`: no metric below the accepted baseline.
3. `invariant-reviewer` over `<last-tag>..dev`, and a **full** `docs-sync` audit.
4. **Model pack compatibility:** check the `manifest.json` version that this release requires.
   - If the embedding model, revision or dimension changed since the last release, the release **must** be breaking (`!`), and „Co nowego” must say that the database needs re-embedding.
   - If the DB schema changed, the migrations exist and are tested (`db-migration` skill).
5. No commit since the last tag contains `WIP`, `fixup!` or `squash!`.

## 4. Release content on `dev`
- **„Co nowego” (ADR-0008):** write `src/ard/ui/whats_new/X.Y.Z.md` in **Polish** for the previewed version, for the user. Describe only what the user notices: new features, fixed problems, changed behaviour, and any action needed (a new model pack, re-embedding). No technical details. Show the draft to the user for approval.
- If the release requires a newer model pack, update `SUPPORTED_PACK` in `src/ard/compat.py`.
- Commit, e.g. `docs: Co nowego for X.Y.Z added`, and push `dev`.
- Do **not** touch `version` in `pyproject.toml` or `docs/CHANGELOG.md`: PSR updates them on `main`.

## 5. Pull request `dev` → `main`
- Open it with `gh pr create --base main --head dev --title "release: X.Y.Z" --body-file .github/PULL_REQUEST_TEMPLATE/release.md`, then fill in the checklist with the results of §3 (each item ticked, or waived with the reason).
- CI on the PR (workflow `release-preview.yml`: job `preview`, then `installers / appimage` and `installers / windows`) checks three things: it computes the next version; that `src/ard/ui/whats_new/<version>.md` exists; and that it builds **test installers**. The test installers carry the version `X.Y.Z.dev0+pr<N>.g<sha>` (`ARD-Setup-<that>.exe` / `ARD-<that>-x86_64.AppImage`), are kept as workflow artifacts (`windows-installer`, `appimage`) for 14 days, and are **not for the client**.
- Download the test installers and run the checklists in §6. Report the results on the PR.
- Tell the user the PR is ready. **Never merge it yourself.** The merge (with "Create a merge commit") is the release decision.

## 6. Build checklists on the PR test installers (HLD §8, §8.3)
**Linux:**
- [ ] Clean-system test (VM or container with the oldest supported distribution): start, the first-run wizard with the model pack, desktop integration, `ard://`, search, playback of an AVI, indexing one short recording, Interrupt at each stage.

**Windows (from M8):**
- [ ] VM snapshot "clean Windows": install, model pack, choose the source folder, import a DB exported from Linux, search (CPU), player, uninstall.
- [ ] Client laptop GPU checklist: diagnostics (driver, CUDA), query time, AVI playback, top-10 results identical to Linux for the eval queries (HLD §8.2).

**Upgrade test (from the second release on):**
- [ ] Install the previous release, index a few recordings, then install the PR build over it. Check that the configuration, database and models are kept, that the database was backed up and migrated, and that „Co nowego” is shown once.
- [ ] Rollback: install the previous release again, then „Plik → Przywróć kopię bazy…” with the pre-migration backup. The app opens the database and search works.

## 7. After the merge
- Check that the `release` workflow succeeded: there is a tag `vX.Y.Z`, a GitHub Release with the final installers, the `chore: release vX.Y.Z` commit on `main`, and that commit synced into `dev` (`git pull` on `dev`).
- **Delivery folder (HLD §8.5):** download the final installers from the GitHub Release and assemble `dist/delivery/ARD-<version>/` (never committed), containing:
  - the installer(s);
  - `AKTUALIZACJA.txt` in Polish: the „Co nowego” text, the update steps (close the app, run the installer, start the app), the rollback steps, and whether a new model pack is needed;
  - `ARD-models-<pack version>.zip`, only when `SUPPORTED_PACK` changed in this release.
- Report the version, the release URL, the check results, the delivery folder and any waived items.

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
