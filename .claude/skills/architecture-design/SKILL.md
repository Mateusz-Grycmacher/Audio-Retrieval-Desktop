---
name: architecture-design
description: Mandatory question-first workflow for designing architecture in Audio Retrieval Desktop. Before writing or changing any design (a docs/LLD.md or docs/HLD.md section, a module, an interface, a data format, a process model) it identifies the important decisions and asks the user about them, then writes the design. Use whenever the user asks to design, plan, detail or specify something ("zaprojektuj", "uszczegółów", "budujemy LLD", "rozpiszmy sekcję", "jak to zrobić?"), when starting a new LLD section, and before implementing anything whose design is not yet in LLD.
---

# Architecture design: questions before design

**Rule:** do not write a design (to LLD, HLD or code) until the user has answered the important questions about it. Writing first and asking afterwards is not allowed, and neither is presenting finished text for approval in place of the questions.

## Procedure

### 1. Gather context (silently)
Read the relevant HLD and LLD sections, `docs/ADR.md`, and existing code if any. Note the HLD requirements (R-IDs) and invariants the design must respect: exclusive modes, interruptibility, DB atomicity, offline, portability.

### 2. List the decisions
Write down every decision the design needs, and classify each one.

**Important: ask the user.** A decision is important if any of these holds:
- it changes **user-visible behaviour** or the GUI (what the user sees, must do, or can lose);
- it affects **data compatibility or formats**: the DB schema, `.ardb`, `config.toml`, `ard://`, the model pack, anything that is hard to change once real data exists;
- it adds a **dependency**, or touches licensing, size or the platform support of the package;
- it defines a **contract between modules** or processes (public interfaces, IPC messages);
- it is a **trade-off** with no clearly correct answer (quality vs speed, safety vs convenience, scope);
- it is **hard to reverse**, or HLD does not settle it, or the obvious option conflicts with HLD.

**Minor: decide yourself, with a sensible default.** For example: internal names, helper structure, local constants that can be tuned later, error message wording, choices fully determined by HLD or by the platform.

### 3. Ask
- Use `AskUserQuestion`. Each question must stand on its own: say what it is about and why it matters, in one or two sentences, in Polish (the user's language).
- Give 2–4 concrete options with their consequences. Put your recommendation **first** and mark it `(Recommended)`.
- Ask at most 4 questions per round. If there are more important decisions, order them by impact and ask in several rounds. Later questions may depend on earlier answers.
- Do not ask about things already decided in HLD, ADR or earlier answers in the conversation. Do not re-litigate the user's decisions.
- Before the first round, list in one short message the **minor decisions** you will take yourself, so the user can object.

### 4. Write the design
- Write the agreed design into `docs/LLD.md` (or `docs/HLD.md`), following `.claude/rules/design-docs.md`: English text, `[design]` status, a `Change history` row.
- If an answer changes a requirement or an HLD decision, record it with the `decision` skill (ADR + HLD update) in the same change.

### 5. Report
Summarize in Polish:
- what was designed;
- which decisions came from the user's answers;
- which minor decisions you took yourself;
- what remains open (a `TODO` in LLD, or a question for a later round).

Then propose the next section or step, **without starting it**.

## Interaction with other skills
- **`tdd`:** when implementation reveals an important decision that LLD does not cover, stop and ask (this skill) before writing tests for it.
- **`decision`:** handles the ADR when an answer changes HLD.
- **`milestone`:** the slice planning at milestone start is a design activity. Important questions about scope and slices are asked before the plan file is written.
