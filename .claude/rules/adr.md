# Decision log: docs/ADR.md

`docs/ADR.md` is the project's decision log, written in English. `docs/HLD.md` shows the current design, and `docs/ADR.md` records how and why it got there. The step-by-step procedure is in the `decision` skill. This rule defines **when** an ADR is required and the invariants of the file.

## When an ADR is required

Record an ADR (via the `decision` skill) whenever any of these happens in the conversation or in the work:
- A requirement in HLD is added, changed or dropped (R-ID).
- A technology, library, model, storage or packaging choice is made or changed.
- The architecture changes: process or thread model, modes, data flow, platforms, distribution.
- The scope changes: something moves into or out of a milestone or v1.
- Implementation shows that an HLD decision cannot hold, and the user approves an alternative.

Watch for it actively. When the user says something like "zmieniłem zdanie", "robimy jednak…", "zamiast X użyjemy Y" or "rezygnujemy z…", treat it as a decision: record the ADR together with the HLD update, in the same change. Do not update HLD for a decision without an ADR.

**No ADR** for implementation details that only affect `docs/LLD.md` (class structure, internal algorithms, refactors), or for wording fixes in HLD that do not change any decision.

## Invariants of docs/ADR.md

- **Append-only.** New entries go at the end, numbered consecutively (`ADR-0001`, `ADR-0002`, …), never reused. Never delete, renumber or reorder entries.
- **Accepted entries are immutable.** The only allowed edit is the status change to `Superseded by ADR-NNNN`, made when a newer ADR replaces it. To change a decision, write a new ADR with `Supersedes: ADR-XXXX`.
- **The index table** at the top lists every entry (number, title, status, date) and is updated in the same change as the entry.
- **Every entry has** these fields:
  - `Status`, `Date` (YYYY-MM-DD), `Supersedes`, `Affects` (HLD sections and R-IDs);
  - the sections `Context`, `Decision`, `Alternatives considered`, `Consequences`.

  Keep it short: the decision itself must be unambiguous in one or two sentences.
- **Statuses:** `Proposed` (waiting for the user's approval; HLD is not changed yet), `Accepted`, `Superseded by ADR-NNNN`, `Rejected`. Only the user accepts or rejects a proposal.
- **Cross-references:** the changed HLD requirement or section gets a `(ADR-NNNN)` marker. The ADR's `Affects` field points back to it.
- **No retroactive entries** for decisions made before the decision log existed, unless the user asks.

## Commit

The ADR entry and the HLD update it causes go in one commit: `docs(adr): <decision> recorded` (see the `conventional-commit` skill).
