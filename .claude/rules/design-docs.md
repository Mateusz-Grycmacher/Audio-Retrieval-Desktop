# Design documents: docs/HLD.md and docs/LLD.md

The project has two design documents, both written in **English**. Only the GUI is in Polish: Polish GUI labels and messages are quoted as they appear in the app (with an English gloss where useful). Keep the same style and terminology as the existing text.

| | `docs/HLD.md` | `docs/LLD.md` |
|---|---|---|
| Answers | **What** and **why** | **How** (as the code actually does it) |
| Contains | Requirements (R-IDs), scope / out of scope, technology choices with rationale, architecture, data flows, risks, milestones | Modules, classes, public signatures, data structures, DB DDL and migrations, IPC messages, config keys, algorithms with concrete thresholds, error handling, tests, build |
| Changes when | A requirement or design decision changes | Code changes |
| Who decides | The user (decision changes need their approval) | Follows the code |

Do not duplicate content between them. LLD references HLD by section (`HLD §6.4`) instead of restating rationale. HLD does not list signatures or private details.

## Rules for HLD.md

- Change HLD only when the user makes or approves a decision. Never silently change a requirement to match what was easier to implement.
- **Stable identifiers.** Never renumber requirement IDs (R1, R6a…) or top-level sections, because other documents and code comments reference them.
  - A new requirement gets a new ID. Use a suffix (`R5a`) when it refines an existing one.
  - A dropped requirement stays in the table, marked `~~…~~ (removed YYYY-MM-DD: reason)`.
- After an edit, grep HLD for the old term or decision and fix every section it touches. Typical places that drift apart are the requirements table, the diagrams, the stack table, the GUI section, the risks and the milestones.
- Bump `Version` (minor for clarifications, major for changed requirements) and set `Date` in the header.
- When a decision changes something LLD or code already relies on, update LLD in the same change, or list the follow-up explicitly to the user.

## Rules for LLD.md

- **LLD mirrors the code.** Every code change that adds or changes any of these must update `docs/LLD.md` in the same change (same commit):
  - modules;
  - public classes or functions and their signatures;
  - data structures;
  - DB schema or migrations;
  - IPC messages;
  - config keys;
  - algorithms or thresholds;
  - process or thread model;
  - error handling;
  - test layout;
  - build and packaging.
- Pure refactors with no interface or behaviour change and private helpers do not need LLD changes.
- Update the section status marker:
  - `[design]`: designed, no code yet;
  - `[in progress]`: partially implemented, and the text says what is still missing;
  - `[implemented]`: the text matches the code.
- Replace `TODO` items with the real design once they are decided or implemented. Do not leave stale `[design]` sections that the code has diverged from. Rewrite them to match the code.
- Use real names: the module paths, class names and signatures in LLD must match `src/ard/` exactly. When renaming in code, rename in LLD.
- Move details from HLD to LLD when they are implemented, for example the DB DDL from HLD §5. HLD then keeps a short summary and links to LLD.
- Add a row to `Change history` at the bottom: date (YYYY-MM-DD), a short description, and the affected LLD sections.

## Conflicts

- If implementing a task would contradict `docs/HLD.md` (requirement, scope, chosen technology, invariant such as exclusive modes or interruptibility), **stop and ask the user** before writing the code. Explain the conflict and propose either adjusting the implementation or updating HLD.
- If the code and LLD disagree and it is unclear which one is right, ask instead of guessing.

## Checklist before finishing a task that touched code

1. Is `docs/LLD.md` updated (content, status markers, `Change history`)?
2. Do LLD names and signatures match the code?
3. Does anything now contradict `docs/HLD.md`? If so, has it been raised with the user or approved and updated?
4. Did you mention the doc updates in your summary to the user?
