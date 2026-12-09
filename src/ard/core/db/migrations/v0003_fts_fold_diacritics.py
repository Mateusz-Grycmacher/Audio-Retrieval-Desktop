"""Schema 3: the full-text index folds diacritics (ADR-0028; LLD §4.3).

The FTS5 table is external content over ``chunks.text_stem``, so it is recreated with the
new tokenizer and rebuilt from the stored text. Plain SQL only.
"""

from __future__ import annotations

import sqlite3

_CREATE = """
CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text_stem, content='chunks', content_rowid='id',
  tokenize = 'unicode61 remove_diacritics 2'
)
"""


def upgrade(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE chunks_fts")
    conn.execute(_CREATE)
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
