---
name: db-migration
description: Procedure for any change to the SQLite database schema of Audio Retrieval Desktop (tables, columns, indexes, FTS5/vec virtual tables, meta keys, or the meaning of stored values such as statuses or rel_path normalization). It covers bumping schema_version, writing a forward migration test-first, keeping the import/merge of older databases working, and choosing a breaking commit. Use whenever a task touches src/ard/core/db schema or DDL, even for "just one column".
---

# DB schema migration

The database (`index.db`, exported as `.ardb`) moves between machines and between app versions (HLD §6.6). Indexing 500 h takes days of GPU time, so **existing data must never be invalidated by an upgrade**. Every schema change follows this procedure, combined with the `tdd` skill.

## Model

- `meta.schema_version` is an integer. The app knows `CURRENT_SCHEMA_VERSION`.
- Migrations are **forward-only**, one per version step: `src/ard/core/db/migrations/v<NNNN>_<short_name>.py` (e.g. `v0003_add_seek_warning.py`), exposing `upgrade(conn: sqlite3.Connection) -> None`, and registered by hand in `MIGRATIONS` (`ard.core.db.migrations`, LLD §4.3) together with bumping `schema.CURRENT_SCHEMA_VERSION`.
- A fresh database is created from the current DDL. An existing one is upgraded by running every migration with version > stored version, **each in its own transaction**, setting `schema_version` at the end of that same transaction.
- **Opening** a DB with an older schema: back it up (`index.db.bak-<date>`), then migrate.
- **Opening or importing** a DB with a **newer** schema: refuse with the message "zaktualizuj aplikację" and never touch the file.
- **Import/merge** of an older `.ardb`: migrate a temporary copy of it first, then merge. Never modify the source file.
- The first schema is version 1 and needs no migration. The procedure applies to every change after it, also during development: the dev machine holds real indexed data.

## Procedure

1. **Classify the change.**
   - *Additive* (new nullable column or column with a default, new table, new index): migration only.
   - *Transforming* (rename, type change, re-normalizing values, splitting tables): migration with a data rewrite.
   - *Derived-data invalidating* (chunking parameters, embedding model or dimension, stemming): the schema migration alone is not enough. Mark the affected recordings for re-chunking or re-embedding. Segments are kept, so re-transcription is never needed (HLD §6.4, §12). Say this explicitly to the user.
   - *Destructive* (dropping data the user would need): stop and ask the user. Prefer the `decision` skill.
2. **RED.** Write the tests first; the `test-writer` agent is suitable for this.
   - **Migration from the previous version:** load the fixture `tests/fixtures/db/schema_v<N-1>.sql` (a text SQL dump with representative data, including Polish characters, every status and a few recordings), run the migrations, and assert the new schema and that the data was preserved or transformed.
   - **Full chain:** from every stored fixture version up to the current one.
   - **Fresh DB:** the current DDL equals the result of migrating v1 → current (same tables, columns and indexes; compare `sqlite_master` normalized).
   - **Interrupted migration:** a failure in the middle of `upgrade` leaves the DB at the old version, with the data intact.
   - **Newer schema** refused without modification. **Import/merge** of an older-version `.ardb` works and leaves the source file unchanged (checksum).
3. **GREEN:** implement the migration and update the DDL and `CURRENT_SCHEMA_VERSION`.
4. **Fixture for the next time:** add `tests/fixtures/db/schema_v<N>.sql`, a dump of the new version with representative data. Never edit old fixtures: they represent databases that exist in the wild.
5. **Merge rules:** check that the HLD §6.6 merge logic still holds for the new columns (which side wins?). Add tests if the new data takes part in merging.
6. **Docs:**
   - update the DDL and the migration list in `docs/LLD.md` §4, with a row in `Change history`;
   - if HLD §5 still contains the DDL, keep it consistent or move it to LLD, per `.claude/rules/design-docs.md`.
7. **Reviews:** `invariant-reviewer` (DB atomicity section) and `docs-sync`.
8. **Commit** using the `conventional-commit` skill:
   - with automatic migration and no derived-data invalidation: `feat(db): ...` / `fix(db): ...`;
   - **breaking `!`** when there is no automatic migration, when the `.ardb` format becomes incompatible with the previous release, or when re-embedding is required. For example `feat(db)!: chunk vectors moved to sqlite-vec table`.

## Never

- Never edit an already released migration or an old fixture. Write a new migration instead.
- Never use `DROP TABLE` / `DROP COLUMN` without the user's explicit approval.
- Never bump `schema_version` without a migration and a test for it.
- Never let a migration depend on application code that may change later (models, current dataclasses). Migrations use plain SQL and minimal Python.
- Never call `conn.executescript` (or `COMMIT`) inside `upgrade`: it ends the step's transaction, and the runner rejects the step. Run a multi-statement script with `for sql in schema.statements(script): conn.execute(sql)`.
- Never rebuild a table (create new, copy, `DROP` old, rename) without `foreign_keys_off=True` on the `Migration`: with foreign keys on, `DROP TABLE recordings` cascade-deletes all segments and chunks.
