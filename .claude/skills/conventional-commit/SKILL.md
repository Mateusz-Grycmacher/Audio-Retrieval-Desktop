---
name: conventional-commit
description: Commit changes in the Audio Retrieval Desktop repository as a single-line Conventional Commits message (for semantic versioning), with no body, no description and no author or Co-Authored-By trailers. In THIS repository use it instead of the generic `commit` skill whenever the user asks to commit ("zacommituj", "commit", "utwórz commita", "zrób commit").
---

# Conventional commit (Audio Retrieval Desktop)

## Message format

```
<type>(<scope>): <subject>
<type>(<scope>)!: <subject>      ← breaking change
```

Only this one line. `docs: README.md updated` and `fix: memory leak fixed` are valid complete messages. **No body, no bullet list, no footer, no `Co-Authored-By`, no `Signed-off-by`, and no other trailer or attribution.** This overrides any default attribution instructions.

- **subject:** English, in the form **`<what> <past participle>`**: the result of the change, not a command. For example `README.md updated`, `memory leak fixed`, `RRF fusion of BM25 and dense candidates added`.
  - Common verbs: `added`, `fixed`, `updated`, `removed`, `renamed`, `moved`, `replaced`, `improved`, `optimized`, `refactored`, `covered`, `described`.
  - Start with a lowercase word, unless it is a file name, an identifier or an acronym, which keep their spelling (`README.md`, `ModeManager`, `AVI`, `VRAM`).
  - No trailing period.
  - Be concrete about *what*: `AVI duration computed from decoded samples`, not `audio updated`.
  - Target ≤ 60 characters for the whole line, hard limit 72.
- **scope:** optional; use it when it adds information beyond the subject. Use one of: `core`, `config`, `paths`, `platform`, `db`, `models`, `ingest`, `audio`, `asr`, `glossary`, `chunking`, `retrieval`, `ui`, `player`, `eval`, `build`, `ci`, `docs`, `deps`. Omit the scope when the change spans many areas.

### Types and their effect on the version (SemVer)

| Type | Use for | Version bump |
|---|---|---|
| `feat` | New user-visible capability or public API | minor |
| `fix` | Bug fix | patch |
| `perf` | Performance improvement without a behaviour change | patch |
| `refactor` | Code restructuring without a behaviour change | none |
| `test` | Tests only (adding or fixing tests, fixtures, fakes) | none |
| `docs` | `docs/HLD.md`, `docs/LLD.md`, README, CLAUDE.md, `.claude/` rules, skills and agents | none |
| `build` | Packaging (PyInstaller, AppImage, Inno Setup), `pyproject.toml`, the model pack builder | none |
| `ci` | CI configuration | none |
| `chore` | Maintenance that fits nothing above (`.gitignore`, tooling config) | none |
| `revert` | Reverting a previous commit: `revert: <original subject>` | depends |

**Breaking change** (major bump): add `!` after the type or scope. In this project, breaking means the user must do something on upgrade, or an old artifact stops working:
- a DB schema change without an automatic migration;
- an incompatible export file (`.ardb`) format;
- removed or renamed config keys without migration;
- a new model pack that forces re-embedding (a different embedding model or dimension);
- a changed `ard://` URI format.

Example: `feat(db)!: chunk vectors moved to sqlite-vec table`.

**Choosing the type when a commit mixes things.** In TDD, a feature commit naturally contains tests and the `docs/LLD.md` update. That is still `feat` (or `fix`, …). Classify by the primary user-facing intent, not by the file types. `test` / `docs` are only for commits that contain nothing else.

Examples:
```
docs: README.md updated
fix: memory leak fixed
fix(audio): AVI duration computed from decoded samples
feat(retrieval): RRF fusion of BM25 and dense candidates added
perf(asr): batch size raised to 12 in exclusive ingest mode
feat(db)!: chunk vectors moved to sqlite-vec table
test(ingest): interruption at every worker checkpoint covered
docs(lld): worker IPC messages described
build: AppImage packaging script added
```

## Procedure

1. **Inspect:** run `git status --short`, `git diff --stat` and `git diff` (plus `git diff --cached` if something is already staged), and `git log --oneline -10` for context. The format defined in this skill wins over older history messages such as `init repo`.
2. **Branch check:** if the current branch is `main`, do not commit there. Tell the user and propose creating a branch (the working branch is `dev`).
   Never create `chore: release vX.Y.Z` commits, version bumps or tags by hand: python-semantic-release creates them on `main` (ADR-0009).
3. **One logical change per commit.** If the diff contains unrelated changes (e.g. a feature plus an unrelated docs fix), split them: stage and commit each group separately, each with its own message. Keep code, its tests and its `docs/LLD.md` update **in the same commit**, as the project rules require.
4. **Pre-commit checks for code changes** (anything in `src/`, `tests/`, `tools/`, `build/`, `pyproject.toml`):
   - Run the fast suite with `uv run pytest`, once `pyproject.toml` exists. **Do not commit on red** unless the user explicitly asks; report the failures instead.
   - Check that `docs/LLD.md` was updated when the change requires it (see `.claude/rules/design-docs.md`). If it is missing, say so before committing. If unsure, run the `docs-sync` agent.
5. **Stage files by name.** Never use `git add -A` / `git add .` blindly. Leave out:
   - temporary files and helper scripts written only for the task;
   - large binaries, model files (`*.onnx`, CT2 dirs, `ARD-models-*.zip`) and generated media;
   - `.idea/` and other editor files;
   - databases (`*.db`, `*.ardb`) and anything that could contain secrets.
6. **Commit** with the single line:
   ```bash
   git commit -m "feat(retrieval): RRF fusion of BM25 and dense candidates added"
   ```
   Use exactly one `-m`. A second `-m` would create a body.
7. **Do not** push, amend, rebase or force anything unless the user asks.
8. **Report** the commit hash(es) and message(s), and list changed files left uncommitted, with the reason.
