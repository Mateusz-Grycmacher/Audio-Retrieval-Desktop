"""Lemmatized `text_stem` and the schema-3 FTS5 tokenizer together (LLD §7.1, §4.3; ADR-0028).

A fresh database from `open_db(create=True)` (current schema), one recording with chunks
written by raw SQL as stage B would (chunk row and explicit FTS row in one transaction).
`MATCH` expressions are always bound parameters. Real `morfeusz2`; synthetic text only.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from ard.core.db.connection import open_db, transaction
from ard.core.text.lemma import Lemmatizer, index_text, query_terms
from dbdata import check_fts_integrity


@pytest.fixture(scope="module")
def lemmatizer() -> Lemmatizer:
    return Lemmatizer()


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    c = open_db(tmp_path / "index.db", create=True)
    try:
        with transaction(c):
            c.execute("INSERT INTO sessions (id, name) VALUES (1, 'Sesja testowa')")
            c.execute(
                "INSERT INTO recordings (id, session_id, rel_path, file_size, file_mtime, "
                "fingerprint, status) VALUES (1, 1, 'Sesja testowa/wykład.avi', 1, 1.0, "
                "'fp-1', 'done')"
            )
        yield c
    finally:
        c.close()


def _add_chunk(conn: sqlite3.Connection, chunk_id: int, text: str, text_stem: str) -> None:
    with transaction(conn):
        conn.execute(
            "INSERT INTO chunks (id, recording_id, idx, start_s, end_s, seg_from, seg_to, text, "
            "text_stem) VALUES (?, 1, ?, 0.0, 45.0, 0, 0, ?, ?)",
            (chunk_id, chunk_id, text, text_stem),
        )
        conn.execute(
            "INSERT INTO chunks_fts (rowid, text_stem) VALUES (?, ?)", (chunk_id, text_stem)
        )


def _match(conn: sqlite3.Connection, expression: str) -> set[int]:
    return {
        int(r[0])
        for r in conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?", (expression,)
        )
    }


def _quoted(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _any_of(word: tuple[str, ...]) -> str:
    return " OR ".join(_quoted(t) for t in word)


def _indexed(conn: sqlite3.Connection, lemmatizer: Lemmatizer, texts: dict[int, str]) -> None:
    for chunk_id, text in texts.items():
        _add_chunk(conn, chunk_id, text, index_text(text, lemmatizer))


# --- lemmas -----------------------------------------------------------------------------


def test_fts_lemma_term_finds_chunk_with_inflected_form(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    _indexed(
        conn,
        lemmatizer,
        {1: "Mowa jest o umowie najmu.", 2: "Kodeks reguluje odpowiedzialność."},
    )
    assert _match(conn, _quoted("umowa")) == {1}


def test_fts_query_terms_of_other_form_find_same_lexeme(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    _indexed(
        conn,
        lemmatizer,
        {1: "Mowa jest o umowie najmu.", 2: "Kodeks reguluje odpowiedzialność."},
    )
    [word] = query_terms("umowę", lemmatizer)
    assert _match(conn, _any_of(word)) == {1}


def test_fts_surface_form_term_still_matches(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    _indexed(conn, lemmatizer, {1: "Mowa jest o umowie najmu."})
    assert _match(conn, _quoted("umowie")) == {1}


# --- diacritics folding (schema 3: unicode61 remove_diacritics 2) ----------------------


@pytest.mark.parametrize(
    ("stored", "query"),
    [("umowę", "umowe"), ("odpowiedzialność", "odpowiedzialnosc"), ("gęstość", "gestosc")],
)
def test_fts_query_without_diacritics_matches_stored_term_with_diacritics(
    conn: sqlite3.Connection, stored: str, query: str
) -> None:
    _add_chunk(conn, 1, stored, stored)
    _add_chunk(conn, 2, "kodeks", "kodeks")
    assert _match(conn, _quoted(query)) == {1}


def test_fts_query_with_diacritics_still_matches(conn: sqlite3.Connection) -> None:
    _add_chunk(conn, 1, "źródła", "źródła")
    assert _match(conn, _quoted("źródła")) == {1}


@pytest.mark.parametrize(
    ("text", "query"),
    [("Podpisano umowę.", "umowe"), ("Ustalono odpowiedzialność stron.", "odpowiedzialnosc")],
)
def test_fts_query_without_diacritics_matches_lemmatized_chunk(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer, text: str, query: str
) -> None:
    _indexed(conn, lemmatizer, {1: text, 2: "Kodeks reguluje najem."})
    assert _match(conn, _quoted(query)) == {1}


def test_fts_lemma_without_diacritics_matches_inflected_chunk(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    # "sad" is the folded lemma "sąd" of "sądu" in the indexed text.
    _indexed(conn, lemmatizer, {1: "Wyrok sądu zapadł wczoraj.", 2: "Mowa jest o umowie."})
    assert _match(conn, _quoted("sad")) == {1}


@pytest.mark.parametrize("query", ["zrodla", "zrodlo", "źródło", "ZRÓDŁA"])
def test_fts_query_terms_without_diacritics_match_word_with_l_stroke(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer, query: str
) -> None:
    # "ł" is folded by the analysis (LLD §7.1), the other letters by FTS5.
    _indexed(conn, lemmatizer, {1: "Wskazano źródła prawa.", 2: "Kodeks reguluje najem."})
    [terms] = query_terms(query, lemmatizer)
    assert _match(conn, " OR ".join(_quoted(t) for t in terms)) == {1}


def test_fts_unrelated_term_does_not_match(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    _indexed(conn, lemmatizer, {1: "Mowa jest o umowie najmu."})
    assert _match(conn, _quoted("kodeks")) == set()


def test_fts_index_stays_consistent_with_chunks(
    conn: sqlite3.Connection, lemmatizer: Lemmatizer
) -> None:
    _indexed(conn, lemmatizer, {1: "Podpisano umowę.", 2: "Ustalono odpowiedzialność stron."})
    check_fts_integrity(conn)
