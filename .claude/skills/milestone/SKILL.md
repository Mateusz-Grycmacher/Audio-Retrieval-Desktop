---
name: milestone
description: Start or close a milestone (M0–M9 from docs/HLD.md §13) in Audio Retrieval Desktop. "start" turns the milestone scope into a plan file with small TDD-sized slices and done criteria, on its own branch. "close" runs the heavy checks, audits the docs and records what is done or deferred. Use when the user says e.g. "zaczynamy M2", "start M1", "zamknij M3", "czy M4 jest skończony?", or asks what is left in the current milestone.
---

# Milestones

Milestones are defined in `docs/HLD.md` §13. Progress is tracked in **`docs/milestones/M<n>.md`** (one file per milestone, written in English like the other docs), **not** in HLD. HLD changes only when the milestone *scope* changes, and that is a decision: use the `decision` skill.

Determine the mode from the request: **start** or **close**. For "what is left / status", read the plan file and report without changing anything.

## Start

1. **Preconditions.**
   - The working tree is clean (`git status --short`). If not, ask the user how to proceed.
   - The previous milestone is closed: its plan file says `Status: closed`, or the user explicitly accepts overlapping.
2. **Read** the milestone row in HLD §13 and every HLD/LLD section it references.
3. **Branch:** create `milestone/m<n>-<short-name>` from `dev` (e.g. `milestone/m2-ingest-cli`). Never work on `main`. `dev` is the repository's default branch, so a PR from the milestone branch targets `dev` by default; only release PRs target `main` (the `release` skill).
4. **Slice the scope.** Split it into small slices, each one TDD cycle (`tdd` skill) and one commit (`conventional-commit` skill), roughly ≤ half a day of work. Each slice states:
   - its observable behaviour;
   - the public interface it touches (LLD section);
   - the invariants involved (exclusive modes, interruptibility, DB atomicity, offline, portability);
   - its dependencies on other slices.

   Order the slices so that every one ends green.
5. **Done criteria:** concrete and checkable, derived from the "Outcome" column of HLD §13. Examples: "`ard ingest` indexes the test set", "fast suite green on Ubuntu and Windows CI", "Recall@10 ≥ baseline".
6. **Write `docs/milestones/M<n>.md`**:
   ```markdown
   # M<n> — <name>

   Status: in progress · Branch: milestone/m<n>-... · Start: YYYY-MM-DD

   ## Scope (HLD §13)
   <scope from HLD, without paraphrasing decisions>

   ## Done criteria
   - [ ] ...

   ## Slices
   - [ ] S1 — <behaviour> (LLD §x; invariants: ...)
   - [ ] S2 — ...

   ## Deferred / out of scope
   - ...

   ## Notes
   ```
7. **Show** the slice list and done criteria to the user in a compact form, then commit the plan (`docs: M<n> plan added`) and start S1 with the `tdd` skill, unless the user wants to adjust the plan first.

**During the milestone:**
- After each slice's commit, tick it in the plan file in the same commit.
- **One branch per milestone.** Slices are commits on the milestone branch; there are no per-slice feature branches.
- `dev` must stay **releasable** (ADR-0010), so the milestone branch is merged into `dev` only when the milestone is closed (see Close). Bring `dev` into the milestone branch regularly (`git merge dev`), e.g. after a hotfix, to avoid drift.
- New work discovered mid-milestone becomes a new slice, or goes to "Deferred" if it is out of scope. Do not silently grow the scope.

## Close

1. **Every slice is ticked**, or the user has explicitly moved it to "Deferred".
2. **Heavy checks** on the dev machine, as far as they exist at this stage:
   - `uv run pytest` (fast suite) and `uv run pytest -m "gpu or models or media or slow"`;
   - `tools/eval` against the stored baseline, from M3 on. Report the metrics. A drop below the baseline blocks closing unless the user accepts it. Update the baseline only with the user's approval.
   - CI is green on Ubuntu and Windows, from M1 on.
3. **Reviews over the whole milestone range** (`git log dev..HEAD` or the merge base):
   - `invariant-reviewer` on the full diff;
   - `docs-sync` as a **full audit** of `src/ard/` against `docs/LLD.md`.

   Fix all blockers test-first.
4. **Check the done criteria one by one**, with evidence (command output, metric, test name).
5. **Update the plan file:** `Status: closed · End: YYYY-MM-DD`, ticked criteria, deferred items with the target milestone, and short notes on what was learned or changed. Deferred items that change the scope of a later milestone need the `decision` skill.
6. **Commit** with `docs: M<n> closed`, and report to the user:
   - which criteria were met;
   - the metrics;
   - what was deferred;
   - the suggested next milestone.
7. **Open the PR into `dev`** (`gh pr create --base dev --head milestone/m<n>-…`, title e.g. `feat: M<n> <name> completed`), with the done criteria, metrics and deferred items in the body. **Do not** merge it, tag or push to `main` yourself; the user merges it (merge commit). Releases go through the `release` skill.
