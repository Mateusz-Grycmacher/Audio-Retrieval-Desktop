---
name: decision
description: Record an architecture or product decision as an ADR entry in docs/ADR.md and propagate it to docs/HLD.md, listing the follow-ups in LLD and code. Use when the user makes or changes a significant decision ("zmieniłem zdanie", "robimy jednak…", "zamiast X użyjemy Y", "rezygnujemy z…"), when a task needs a decision that HLD does not cover, when implementation reveals that an HLD decision cannot hold, or when the milestone scope changes. Not for implementation details that only affect LLD.
---

# Decisions (ADR)

`docs/HLD.md` shows the *current* design. The decision log **`docs/ADR.md`** (one file, newest entry at the bottom) keeps the *history*: why something was decided, what was rejected, and what it replaced. This prevents anyone, including future Claude sessions, from "fixing" a deliberate choice.

**Scope:** decisions from now on. Do not create ADRs retroactively for decisions made before this skill existed, unless the user asks.

## What counts as an ADR-worthy decision
- A requirement is added, changed or dropped (an R-ID in HLD).
- A technology, library or model choice (e.g. embedding model, vector backend, packaging format).
- Architecture: process model, modes, data flow, storage, platforms.
- Scope: something moved in or out of a milestone, or out of v1.
- A trade-off with lasting consequences (performance vs quality, UX restrictions).

Implementation details with no HLD impact (a class split, an internal algorithm tweak) belong in LLD only. They need no ADR.

## Procedure

1. **Clarify the decision** with the user if needed, briefly. Know the context, the chosen option and the main alternatives. If the user just stated the decision, do not re-litigate it. Record it and mention any significant risk once.
2. **Number it:** the next free `NNNN` in `docs/ADR.md`, starting at `0001`. Add a row to the index table at the top of the file, then append the entry at the end of the file, written in English:
   ```markdown
   ## ADR-NNNN: <title>

   Status: Accepted · Date: YYYY-MM-DD · Supersedes: — / ADR-XXXX
   Affects: HLD §x, §y; requirements R..

   ### Context
   <the problem, constraints, what prompted the decision — 2–5 sentences>

   ### Decision
   <what was decided, unambiguously>

   ### Alternatives considered
   - <option> — <why it was rejected>

   ### Consequences
   - <positive, negative, risks, what has to change>
   ```
   Statuses: `Proposed` (waiting for the user), `Accepted`, `Superseded by ADR-XXXX`, `Rejected`. When a new ADR replaces an old one, set the old one's status to `Superseded by ADR-NNNN`, both in its entry and in the index table. That is the only edit ever made to an accepted ADR. Never delete or reorder entries.
3. **Update `docs/HLD.md`** following `.claude/rules/design-docs.md`:
   - stable IDs, and dropped requirements struck through;
   - grep for the old terms and fix every affected section: requirements, diagrams, stack table, GUI, risks, milestones;
   - bump `Version` and `Date`;
   - add a reference `(ADR-NNNN)` next to the changed requirement or section.
4. **Impact list:** check `docs/LLD.md`, the code, the tests, `CLAUDE.md`, `.claude/` rules, skills and agents, and the milestone plans (`docs/milestones/`) for anything the decision invalidates.
   - Docs-only follow-ups go in the same change.
   - Code changes are listed for the user as follow-up slices, done through the `tdd` skill. Do not change code inside this skill.
5. **Commit** with the `conventional-commit` skill: `docs(adr): <decision> recorded`, e.g. `docs(adr): exclusive ingest and retrieval modes recorded`. The ADR and the HLD update go in one commit.
6. **Report:** the ADR number, the HLD sections changed, and the follow-up list.
