# Development workflow: branches, pull requests and releases

This document describes how changes move from a working branch to a release delivered to the client. The decisions behind it are in [`ADR.md`](ADR.md) (ADR-0008, ADR-0009, ADR-0010). The technical details of the CI workflows are in [`LLD.md`](LLD.md) §10.6–§10.7. Claude Code follows the same rules through the `conventional-commit`, `milestone` and `release` skills.

---

## 1. Branches

| Branch | Role | Rules |
|---|---|---|
| `dev` | **Default branch**, **always releasable** (ADR-0010) | Requires green CI (`test (ubuntu-latest)`, `test (windows-latest)`). Receives only finished work. Small, finished changes may be committed directly |
| `milestone/m<n>-<name>` | **One branch per milestone** (e.g. `milestone/m2-ingest-cli`); its slices are commits on this branch; **unfinished work lives here** | Created from `dev` by the `milestone` skill. Merged into `dev` with one PR when the milestone is closed. Updated from `dev` regularly (`git merge dev`) |
| `fix/<name>` | Optional short branch for a hotfix | Created from `dev`, PR into `dev`, then a release (§4.5) |
| `main` | **Released code only.** Every merge into `main` is a release | Protected: changes only through a PR from `dev`, merge commits only, required checks listed in §6, no direct pushes (except the release workflow's token) |

```
milestone/m2-… ──PR (milestone closed)──► dev ──release PR──► main ──(CI)──► tag vX.Y.Z + GitHub Release
fix/…          ──PR──────────────────────┘
                        ▲                    │
                        └──── release commit synced back by CI
```

## 2. Commits

- One line in the [Conventional Commits](https://www.conventionalcommits.org/) format: `type(scope): subject`. The subject is in English, in the form *what + past participle*. No body and no trailers.
  ```
  feat(retrieval): RRF fusion of BM25 and dense candidates added
  fix(audio): AVI duration computed from decoded samples
  docs: README.md updated
  ```
- The type decides the next version:

  | Commit | Version bump |
  |---|---|
  | `feat` | minor |
  | `fix`, `perf` | patch |
  | `!` (breaking) | major (before 1.0.0: minor) |
  | other types | none |
- Code, its tests and the `docs/LLD.md` update go into **one** commit. Unrelated changes go into separate commits.
- **Never by hand:** version bumps, `chore: release …` commits, version tags (`v*`), edits of released `docs/CHANGELOG.md` sections, or commits on `main`.
- **Test-data tags** (`testdata-v<N>`, ADR-0019) carry the synthetic lecture set as a release asset. They are created only by `python -m tools.dataset publish` on the dev machine, after the user has reviewed the set and agreed to the publication (LLD §13.4), never by hand; a published version is not replaced. They do not match the `v{version}` tag format of python-semantic-release, so they do not affect versions.

Full rules: `.claude/skills/conventional-commit/SKILL.md`.

## 3. Pull requests into `dev`

Used for milestone branches (one PR per milestone, opened when the milestone is closed by the `milestone` skill), hotfix branches, and any change you want reviewed separately. There are no per-slice feature branches: slices are commits on the milestone branch. **Merging into `dev` means "ready to be released"** (ADR-0010): no half-done features, green CI, docs updated.

1. Push the branch and open a PR. The base is `dev` by default.
2. **Title:** a Conventional Commit line describing the whole change, e.g. `feat(ingest): stage A worker added`.
3. **Description:** what and why, the HLD/LLD sections or ADRs affected, and how it was tested.
4. **Before requesting the merge:**
   - CI `test` is green on Ubuntu and Windows;
   - the meaningful logic and invariants are covered by tests written test-first (ADR-0012), and `invariant-reviewer` and `docs-sync` were run (`.claude/skills/tdd/SKILL.md`);
   - `docs/LLD.md` is updated, and `docs/HLD.md` + `docs/ADR.md` too if a decision changed.
5. **Merge with a merge commit or a rebase merge. No squash:** every commit message is kept, because the version calculation and the changelog use them.

## 4. Releases (PR `dev` → `main`)

A release is prepared on `dev` with the `release` skill. Merging the release PR is the decision to release.

### 4.1 Preparation on `dev`

1. **Preview the version:** on a temporary local branch named `main` created from `dev` (`git switch -C main dev`; python-semantic-release only versions `main`), run `uv run --only-group release semantic-release --noop version --print`, then `git switch dev`. No output means there are only non-releasing commits, so there is no release.
2. **Checks on the dev machine:**
   - the fast suite and `uv run pytest -m "gpu or models or media or slow"`;
   - `tools/eval` compared with `tools/eval/baseline.json`;
   - `invariant-reviewer` and a full `docs-sync` audit;
   - model pack compatibility;
   - DB migrations tested (`db-migration` skill).
3. **„Co nowego”:** write `src/ard/ui/whats_new/<version>.md` in Polish, for the user. If needed, update `SUPPORTED_PACK` in `src/ard/compat.py`. Commit and push `dev`.

### 4.2 The release PR

1. Open it: `gh pr create --base main --head dev --title "release: X.Y.Z" --body-file .github/PULL_REQUEST_TEMPLATE/release.md`, then fill in the checklist.
2. **CI `release-preview`** on the PR:
   - checks the previewed version;
   - **fails if „Co nowego” for that version is missing**;
   - builds **test installers** with the version `X.Y.Z.dev0+pr<N>.g<sha>`: `ARD-Setup-X.Y.Z.dev0+pr<N>.g<sha>.exe` and `ARD-X.Y.Z.dev0+pr<N>.g<sha>-x86_64.AppImage`, as workflow artifacts (`windows-installer`, `appimage`; 14 days). Both pass `ard selftest` in CI, the Windows one after a silent install. They are not for the client.
3. **Test the test installers:**
   - Linux clean-system test;
   - Windows VM ("clean Windows" snapshot, CPU mode);
   - the client laptop GPU checklist;
   - from the second release on, the upgrade and rollback tests.

   Record the results in the PR checklist.
4. **Merge** with "Create a merge commit".

### 4.3 What CI does after the merge (`release` workflow)

1. python-semantic-release computes the version, updates `version` in `pyproject.toml` and `docs/CHANGELOG.md`, commits `chore: release vX.Y.Z`, tags `vX.Y.Z` and creates the GitHub Release.
2. It builds the final installers from the tag and attaches them to the release.
3. It syncs `main` back into `dev` (fast-forward or a merge commit). Pull `dev` afterwards. A sync conflict fails the job; resolve it by hand.

### 4.4 Delivery to the client

1. Download the final installers from the GitHub Release.
2. Assemble the delivery folder `ARD-<version>/`:
   - the installer(s);
   - `AKTUALIZACJA.txt` (Polish: what's new, update steps, rollback steps, and how to pass the SmartScreen warning of the unsigned installer, ADR-0021);
   - `ARD-models-<pack version>.zip`, only if the release needs a newer model pack.
3. Hand it over manually (USB drive, cloud link, network share).

The client installs over the previous version. Configuration, database and models are kept, and the database is backed up before it is migrated.

**Rollback:** install the previous installer, then „Plik → Przywróć kopię bazy…” (*File → Restore database backup…*) with the pre-migration backup.

### 4.5 Hotfixes

Because `dev` is always releasable, a hotfix uses the normal path:
1. Fix the problem test-first on `dev`, directly or on a short `fix/<name>` branch with a PR into `dev`. Use a `fix:` commit.
2. Run the release procedure (§4.1–§4.4). The result is a patch version, e.g. `1.2.0` → `1.2.1`.

Since the change is small, the checks focus on the fixed area. The full checklist still applies; items that cannot be affected may be waived with a reason in the PR.

## 5. Versions before 1.0

- python-semantic-release starts at `0.1.0`. Before 1.0.0, breaking changes bump the minor version.
- The milestones name the targets "1.0-linux" (M7) and "1.0" (M9). How they map to version numbers is decided at the first such release.

## 6. One-time GitHub setup

- [x] Default branch: `dev`.
- [ ] Branch protection for `main`:
  - require a PR;
  - required checks `test (ubuntu-latest)`, `test (windows-latest)`, `preview`, `installers / appimage` and `installers / windows`;
  - allow merge commits only (disable squash and rebase for `main`);
  - block direct pushes, with a bypass only for the release token.
- [ ] Branch protection for `dev`: required checks `test (ubuntu-latest)` and `test (windows-latest)`.
- [ ] Repository secret `RELEASE_TOKEN`: a GitHub App or a fine-grained token (contents: read and write), allowed to push the release commit and tag to `main` and the sync merge to `dev`.
- [x] Workflows `.github/workflows/ci.yml` (M1), `build-installers.yml`, `release-preview.yml`, `release.yml` and the release PR template `.github/PULL_REQUEST_TEMPLATE/release.md` (M1a).
