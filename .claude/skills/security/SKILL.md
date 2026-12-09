---
name: security
description: Security and confidentiality rules for Audio Retrieval Desktop. Client recordings, transcripts and materials never leave the dev machine (not in git, tests, docs, commits, PRs, CI or external services); no names, proper nouns, personal data or lecture topics from client sources anywhere in the repository; no keys or tokens in the repo; secure code (parameterized SQL, safe FTS5 queries, untrusted imports, path traversal, safe deserialization) and secure communication (offline app, localhost-only tooling, verified downloads, hardened CI). Use before writing tests, fixtures, eval data, examples, docs (ADR, CHANGELOG, HLD, LLD, WORKFLOW, README, GLOSSARY, TODO), commit messages or PR text; whenever code touches SQL, file paths, imports/exports, parsing of PDFs/media/archives, the network, subprocesses, secrets or CI; and when the user says "bezpieczeństwo", "security", "dane klienta", "poufne", "klucz", "token", "SQL injection".
---

# Security and confidentiality in Audio Retrieval Desktop

Two goals, both mandatory:

1. **Confidentiality of client data.** Everything the client provides stays on the machine it was given to. Nothing derived from it reaches the repository or any outside party.
2. **Secure code and communication.** The app handles untrusted files (media, PDFs, imported databases, model packs) and must not be exploitable through them; tooling that talks to the network does so safely; no secrets are ever committed.

The requirements are HLD R15 and R16 (§8.6), decided in ADR-0011. These rules apply to every artifact of the project, including the ones Claude writes: code, tests, fixtures, docs, commit messages, PR and issue text, release notes, CI logs and Claude memory files.

---

## 1. Client data never leaves the dev machine

### What counts as client data

- Recordings (video and audio) and any audio cut, re-encoded or resampled from them.
- Transcripts, segments, chunks, embeddings and any text quoted from them, also short fragments.
- Session materials: PDFs, `glossary.txt` files, terms or hotwords extracted from them.
- Databases built from client recordings (`index.db`, `.ardb` exports, backups, evaluation copies).
- Metadata that identifies or describes the sources: real file and folder names, session names, `rel_path` values, recording dates, durations tied to a name, speaker or lecturer names.
- Evaluation data built from client sources: query texts, labelled time ranges, corrected reference transcripts, per-query rankings, MLflow artifacts.

When in doubt, treat it as client data.

### Where it may live

Only on the dev machine, **outside git**:
- `ARD_TEST_MEDIA` (a directory outside the repository);
- git-ignored directories (`tools/eval/data/`, `tools/eval/runs/`) and the local MLflow/Postgres volumes;
- the user's own app data directories.

It **never** goes to: git (any branch, including history), GitHub issues/PRs/discussions, CI (artifacts, logs, caches), release assets, the model pack, external services, web searches, pastebins, Claude memory files.

### Tests use synthetic or open data only

- **Synthetic data** is the default:
  - media generated with PyAV in `tmp_path` (tones, silence, noise, specific codecs/containers, broken indexes);
  - text written by us on **neutral, invented topics** unrelated to the client's subject area (e.g. cooking, weather, a made-up board game), with invented names of people and places;
  - fake models from `tests/fakes.py` that return scripted segments.
- **Open-source data** where real Polish speech or text is needed, only with a licence that allows redistribution (e.g. CC0 or CC BY speech corpora, public-domain audiobooks, public-domain or CC BY-SA texts). Record the source URL, licence and attribution for every such asset next to it (e.g. `tests/fixtures/SOURCES.md`). Large open assets are downloaded by a tool on the dev machine, not committed.
- **Tests marked `media`** run against client files in `ARD_TEST_MEDIA`, but the test code and the repository contain **no content from them**:
  - assert structural properties (duration within tolerance, monotonic timestamps, non-empty segments, seek accuracy, status transitions), never expected transcript strings;
  - refer to files by neutral IDs (`sample_01`) mapped to real files by a manifest that lives **outside the repository**, next to the media. Checksums alone may be committed; real names may not;
  - failure messages and logs print IDs and numbers, not file names or text.
- The **evaluation set** (`queries.yaml`, reference transcripts) is built from client sources, so it is client data: keep it outside git. Only aggregate metrics (`baseline.json`) may be committed, with no per-query text.
- Never derive a "synthetic" fixture from a client source by paraphrasing, shortening or renaming it. Synthetic means written from scratch.

### Claude working with client data

- Do not open, print or quote files from `ARD_TEST_MEDIA`, evaluation data, user databases or session PDFs unless the user explicitly asks for that specific file in this conversation. Reading a file sends its content to the model provider.
- When a `media`/`models` test fails, report numbers, IDs and stack traces; trim any transcript text from tool output before discussing it.
- Never put client content into commands that leave the machine (web search queries, `gh` issue/PR bodies, `curl`).

---

## 2. No identifying information in the repository

No file in the repository, no commit message, branch name, PR/issue text, release note („Co nowego”) or Claude memory file may contain:

- the client's name or any name of a person (lecturers, participants, the client's staff);
- names of organizations, institutions, places or products **taken from the client's sources**;
- personal data of any kind (e-mail addresses, phone numbers, IDs, addresses), except the project owner's own git identity;
- the **subject matter** of the recordings: field, course titles, lecture topics, characteristic terms, legal or technical references taken from the materials;
- real file, folder or session names, recording dates, query texts or transcript quotes.

This explicitly covers the design and process documents: `docs/ADR.md`, `docs/CHANGELOG.md`, `docs/HLD.md`, `docs/LLD.md`, `docs/WORKFLOW.md`, `docs/GLOSSARY.md`, `README.md`, `TODO.md`, `CLAUDE.md`, skills, agents and rules. Decisions are described in generic terms:

| Instead of | Write |
|---|---|
| the client's name, the institution | "the client" |
| a lecturer's name | "the lecturer", "speaker A" |
| a real session folder | `Session_2026-01-15/` style **invented** names |
| a real term from the materials | a neutral invented example (`Kodeks kulinarny`, `ISO 99999`) |
| "lectures on <topic>" | "Polish-language lecture recordings" |

Technical facts about the target environment (OS, GPU model, driver versions, VRAM) are not client data and may be documented.

If you find identifying information already in the repository, stop and tell the user: removing it from history (`git filter-repo` + force push) needs their explicit approval.

---

## 3. No secrets in the repository

- No API keys, tokens, passwords, private keys, certificates or `.env` contents in any tracked file, test, example or doc. Use obviously fake placeholders (`<HF_TOKEN>`, `example-password`) in docs.
- Secrets are read from environment variables or a git-ignored `.env` (`.env` and `.env.*` are in `.gitignore`); provide a committed `.env.example` with placeholders only.
- CI secrets live in GitHub repository secrets (e.g. `RELEASE_TOKEN`), are passed to the steps that need them only, and are never echoed.
- Code never logs secrets; config dumps redact keys whose names contain `token`, `key`, `secret` or `password`.
- **If a secret is committed:** do not push (or stop pushing), tell the user immediately, and treat the secret as compromised: it must be **revoked and rotated** first; rewriting history comes second and needs the user's approval.

---

## 4. Secure code

### SQL (SQLite, FTS5, sqlite-vec)

- **Always bind values as parameters** (`?` or `:name`). Never build SQL with f-strings, `%`, `.format()` or concatenation of values, also not for "safe" internal values such as IDs or statuses.
- Identifiers (table, column, `ORDER BY` direction) cannot be bound: take them only from a fixed allow-list defined in code, never from input.
- **FTS5 `MATCH` is a query language of its own.** A user query passed raw can inject operators (`NEAR`, `OR`, `*`, `^`, column filters) or raise syntax errors. Build the `MATCH` expression in code: tokenize (after lemmatization), wrap every token in double quotes with inner `"` doubled, join with the intended operator, then bind the whole expression as a parameter. Test with queries containing `"`, `*`, `:`, `-`, `(`, `NEAR`, `OR` and empty input.
- Vectors for `sqlite-vec` are bound as blobs, never formatted into SQL text.
- `ATTACH DATABASE ? AS src`: the path is a bound parameter; the alias is a literal from code.
- **Imported databases (`.ardb`) are untrusted input:**
  - open/attach them with `PRAGMA trusted_schema = OFF` and never execute SQL text stored in them;
  - validate `meta` (HLD §6.6), run `PRAGMA integrity_check`, and check types and ranges of the values before merging;
  - work on a temporary copy, never on the source file.
- Enable extension loading only to load the bundled `sqlite-vec`, then disable it again (`enable_load_extension(False)`).

### Paths and files

- Every `rel_path` read from the DB (including an imported one) must resolve **inside** the chosen root folder: reject absolute paths, drive letters, `..` components and anything whose resolved path is outside the root.
- Archives (the model pack) are extracted with a zip-slip check on every member, and their contents verified against a checksum manifest before use.
- Temporary files go through `tempfile` in the app's own temp directory; never predictable names in shared directories, beyond the PID-named temp WAVs defined in HLD §2.2.
- User video files are opened read-only (HLD §6.7).

### Parsing untrusted content

- Media are decoded in the ingestion worker process, never in the GUI process, so a crashing decoder cannot take the app down. Handle decoder errors per file.
- PDFs and `glossary.txt`: limit size, page count and line length; catch parser exceptions per file; never execute embedded content (scripts, attachments, links).
- No `eval`, `exec`, `pickle.load`, `torch.load`, `marshal` or `yaml.load` on data from files or the user. Use `json`, `tomllib`, `yaml.safe_load`. Multiprocessing messages between our own processes are plain data (dataclasses/dicts of primitives).
- Models are loaded only from the installed model pack after its checksum is verified (no `trust_remote_code`).

### Processes and dependencies

- No shell: no `shell=True`, no `os.system`; system tools are not called at all (CLAUDE.md, portability rules). If a subprocess is ever unavoidable, pass an argument list.
- Dependencies are pinned in `uv.lock`; a new dependency needs a reason, an active upstream and a compatible licence. Run a vulnerability audit of the lock file (e.g. `pip-audit`) before a release.

---

## 5. Secure communication

- **The app makes zero network connections at runtime (HLD R3).** Any socket, HTTP client or telemetry in `src/ard` is a bug. `HF_HUB_OFFLINE=1` stays set; the fast suite runs with sockets disabled.
- IPC between the GUI and the worker uses `multiprocessing` primitives (queues, pipes, events) only. If a `multiprocessing.connection.Listener` is ever needed, it binds to `127.0.0.1` and uses a random `authkey`.
- **`tools/build_model_pack.py`** (the only code allowed to download):
  - HTTPS only, TLS verification never disabled;
  - models pinned to an exact revision (commit hash), and every downloaded file checked against a recorded SHA-256;
  - tokens taken from the environment, never written to the pack, logs or the repo.
- **`tools/eval`** talks to localhost only: Docker ports are published as `127.0.0.1:<port>:<port>`, never on all interfaces; service passwords come from the git-ignored `.env`; the Ollama client refuses non-localhost hosts.
- **Exported databases contain transcripts**, so an `.ardb` file is client data: it is moved only over the channels the client agreed to (their USB drive, their network share) and never attached to issues, chats or e-mails to third parties.
- **GitHub Actions:** minimal `permissions:` per workflow, third-party actions pinned to a commit SHA, no secrets in workflows triggered from forks, no client data in jobs, caches or artifacts.

---

## 6. Checklist before every commit and PR

1. `git diff --cached --name-only`: no media, databases, `.ardb`, model files, `.env`, eval data or real manifests are staged.
2. Scan the staged diff for secrets and personal data:
   ```bash
   git diff --cached | grep -nEi 'api[_-]?key|token|secret|passw|BEGIN [A-Z ]*PRIVATE KEY|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}'
   ```
   Review every hit; a placeholder is fine, a real value is not.
3. Read the added text (docs, examples, fixtures, test names, comments, the commit message itself) for names, proper nouns, topics, file names or quotes from client sources.
4. New SQL: values bound, identifiers from an allow-list, FTS5 input escaped, with tests for hostile input.
5. New file/path handling: stays inside the root; archives checked for zip slip.
6. No new network access in `src/ard`; tooling downloads are pinned and verified.

If any item fails, fix it before committing. If something sensitive has already been pushed, stop and tell the user (sections 2 and 3).
