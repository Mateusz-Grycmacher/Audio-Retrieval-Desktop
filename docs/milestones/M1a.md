# M1a — Release pipeline

Status: closed · Branch: milestone/m1a-release-pipeline · Start: 2026-12-07 · End: 2026-12-09

## Scope (HLD §13)

Release pipeline (ADR-0020): `release` workflow (ADR-0009), `build/ard.spec`, AppImage on Ubuntu and Inno Setup installer on Windows built in GitHub Actions, test installers for pull requests into `main`.

Outcome: every release carries both installers.

Decisions taken when planning (2026-12-07):
- The packaged app opens a placeholder window and has `ard --version` and `ard selftest`; CI runs the self-test on every built package (LLD §11.3).
- The Windows installer installs per user, without administrator rights (ADR-0023).
- M1a ends with the test installers. `release.yml` is written but runs for the first time with the first real release; the repository settings and `RELEASE_TOKEN` are created by the user before then.

## Done criteria

- [x] `ard --version` and `ard selftest` work from source; the self-test logic is covered by tests (`tests/unit/test_selftest.py`; from source on the dev machine all 7 checks pass, `device: cuda`).
- [x] `build-installers.yml` builds the AppImage (in `ubuntu:22.04`, ADR-0024) and the Windows installer, and `ard selftest` passes on both built packages in CI (Windows: after a silent per-user install; the uninstall keeps user data). Evidence: run on `6704bcd`, all 7 checks `ok` on both (`device: cpu (no_gpu)`), „install, selftest and uninstall passed; user data kept”.
- [x] Both packages are under 2 GiB (the GitHub Release asset limit), enforced in CI; sizes recorded in Notes.
- [x] `release-preview.yml` computes the next version, checks „Co nowego” and builds both test installers for a PR into `main` (the build itself verified on pushes; on a PR at the first release). Evidence: draft PR #3 into `main` (closed unmerged): `Next release: 0.1.0`, then the job failed as designed on the missing `src/ard/ui/whats_new/0.1.0.md`. The `installers` job (the same `build-installers.yml` as on pushes, with the PR version) did not run; by the user's decision it is verified on the first real release PR, before the merge.
- [x] `release.yml` and the release PR template exist and match LLD §10.7 (static checks only; first run at the first release). The preview command was checked locally on a branch named `main`: next version 0.1.0.
- [x] Manual check on the dev machine: the AppImage starts, shows the window, and `selftest` reports `device: cuda`. Evidence: the CI AppImage of `6704bcd` (1 807 211 000 B): all 7 checks `ok`, `device: cuda`, 4.8 s; the window opened natively on Wayland with the version and the placeholder text (confirmed by the user).
- [x] Manual check in the Windows VM: the test installer installs without a UAC prompt, the Start menu shortcut opens the window, `ard-cli.exe selftest` passes (CPU; CUDA with GPU passthrough deferred to M8), the uninstall keeps `%LOCALAPPDATA%\AudioRetrieval`. Evidence (2026-12-09, `win11` VM without GPU, installer of `6704bcd`): no UAC prompt on install or uninstall, Polish wizard, window from the Start menu, `selftest passed` with `device: cpu (no_gpu)` (Qt logs one FFmpeg info line first), program folder removed and the test file in `%LOCALAPPDATA%\AudioRetrieval` kept. **The GPU passthrough variant was not run** (the GPU was busy with other work); it is deferred to M8.
- [x] LLD §10.7, §11.1–§11.3 and `docs/WORKFLOW.md` match the files (full `docs-sync` audit at close; its fixes applied, LLD 0.4).

## Slices

- [x] S1 — `ard --version` and `ard selftest`: check runner, report format, exit codes, default checks (LLD §11.3; invariants: offline, portability)
- [x] S2 — placeholder `MainWindow` opened by `ard` / `ard gui`, text in `ui/strings.py` (LLD §8.2; depends on S1 for the version lookup)
- [x] S3 — `build/ard.spec` + `build/ard_entry.py`, `build` dependency group; local Linux `onedir` build passes `selftest`; size recorded (LLD §11.2; invariants: portability)
- [x] S4 — AppImage: `build/linux/` (`build_appimage.sh`, `AppRun`, `ard.desktop`, icon), built in `ubuntu:22.04` (CI; locally with Docker), `selftest` via `--appimage-extract-and-run` (LLD §11.2)
- [x] S5 — Inno Setup script `build/windows/ard.iss` (per-user, fixed `AppId`, Polish, shortcut) (LLD §11.1–§11.2; ADR-0023)
- [x] S6 — `build-installers.yml`: both builds, smoke tests, size guard, artifacts; green in CI (LLD §10.7; depends on S3–S5)
- [x] S7 — `release-preview.yml`, `release.yml`, `.github/PULL_REQUEST_TEMPLATE/release.md`; `docs/WORKFLOW.md` and the `release` skill updated (LLD §10.7)
- [x] S8 — manual installer checks on the dev machine and in the Windows VM (done criteria above)

## Deferred / out of scope

- Model pack build and install, first-run wizard, desktop integration of the AppImage, clean-system tests: M7/M8 (ADR-0020).
- First run of `release.yml` (first real release); repository protection rules and `RELEASE_TOKEN` (the user).
- The `installers` job of `release-preview.yml`: verified on the first real release PR (user's decision, 2026-12-09).
- The installer in the Windows VM with GPU passthrough (`device: cuda`): M8, together with the clean-Windows tests.
- `ard/compat.py` and the „Co nowego” dialog (LLD §11.1): with the first release that has user-facing content.

## Notes

- S3 (Linux, 2026-12-07): the frozen `dist/ard/` is 3.6 GB (CUDA libraries 2.7 GB) and passes `ard selftest` with `device: cuda`; build time ~30 s. A `tar` compresses to 1.52 GiB (zstd -19) / 1.47 GiB (xz -6): about 0.5 GiB below the asset limit, so the CUDA libraries leave little room for growth.
- S6 (CI, 2026-12-07): the first AppImage was 1.84 GiB with the default squashfs settings; zstd level 19 with 1 MiB blocks gives 1.72 GiB (built locally from the S3 package; the AppImage self-test on the dev machine passes with `device: cuda` in 4.7 s). The container lacked `libpulse` and GLib for QtMultimedia; both are now installed for the build.

- Risk: the M0 smoke package was 3.5 GB unpacked with dev-only libraries included. If a compressed package exceeds 2 GiB, the release asset upload fails; S3 measures it first.
- CI sizes (2026-12-08): AppImage 1 807 211 000 B (1.68 GiB, `6704bcd`), Windows installer 1 428 702 387 B (1.33 GiB, `34599ab`). Build times ~20 min (AppImage) and ~35 min (Windows, including install and uninstall). On Windows the bundled SQLite is 3.49.1 (from the Python build), on Linux 3.53.1.
- First CI build found that PySide6 ≥ 6.10 needs glibc 2.34: ADR-0024 raised the Linux minimum and moved the build to `ubuntu:22.04`.
- Close (2026-12-09): `invariant-reviewer` over the milestone found no blockers. Fixed: `sync-dev` no longer waits for the installers (a failed build would have left `dev` without the release commit), a PSR failure now fails the preview instead of skipping the „Co nowego” check, a regression test for offline mode and `spawn` in `ard.__main__`, no extra builds for the release tag and `main`, no `contents: write` for the `release` job, no `semantic-release publish`. Not changed: the build container pinned by tag rather than digest, no per-check timeout in `selftest`, quoting in the local `docker_build.sh`.
- Full `docs-sync` audit: LLD 0.4 (status markers, job and check names, command dispatch); HLD 0.24 with the user's approval (package sizes, build-time downloads by the packaging scripts, icons folder).
- Heavy tests were not run at close: the GPU was busy with other work, and M1a adds only one `slow` test (the real self-test, which passed earlier on the dev machine and on the CI packages).
- Learned: packaging found two problems the fast suite could not (PySide6's glibc floor, missing desktop libraries in the container); the CUDA libraries make up ~75 % of the package, so the 2 GiB asset limit is the constraint to watch when dependencies change.
