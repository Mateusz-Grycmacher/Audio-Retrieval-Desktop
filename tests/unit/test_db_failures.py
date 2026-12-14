"""The stored reason of a failure: JSON in `recordings.error_msg` (LLD §6.4, ADR-0033).

The encoding is checked through `repo.mark_error` on a real database, so what is read back
is exactly what the column holds.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ard.core.db import failures, repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo
from ard.ui import strings
from dbdata import rel

INFO = FileInfo(file_size=1, file_mtime=1.0, fingerprint="fp-a")


@pytest.fixture
def conn(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    connection = open_db(tmp_path / "x.db", create=True)
    try:
        yield connection
    finally:
        connection.close()


def _failure(
    detail: str = "technical text",
    *,
    stage: str = "transcription",
    code: str = "ingest.asr",
    **params: Any,
) -> Any:
    return failures.Failure(stage=stage, code=code, params=params, detail=detail)


def _stored(conn: sqlite3.Connection, failure: Any) -> str:
    """`error_msg` after `mark_error` with `failure`."""
    rid = repo.add_recording(conn, rel("Sesja 1/a.avi"), INFO)
    repo.mark_error(conn, rid, failure, fingerprint=INFO.fingerprint)
    (text,) = conn.execute("SELECT error_msg FROM recordings WHERE id = ?", (rid,)).fetchone()
    return str(text)


def _strict_json(text: str) -> Any:
    def refuse(constant: str) -> None:
        raise AssertionError(f"not standard JSON: {constant}")

    return json.loads(text, parse_constant=refuse)


# --- storing and loading ---------------------------------------------------------------


def test_failure_round_trip(conn: sqlite3.Connection) -> None:
    failure = _failure(
        "za mało: „zażółć gęślą jaźń”\n'a' \"b\" \\ {x}",
        stage="embedding",
        code="ingest.insufficient_memory",
        needed_mb=1767,
        ratio=0.5,
        ok=True,
        none=None,
        text="łąka",
    )
    assert failures.load_failure(_stored(conn, failure)) == failure


def test_failure_is_stored_as_a_json_object_with_the_documented_keys(
    conn: sqlite3.Connection,
) -> None:
    stored = _strict_json(_stored(conn, _failure("text", needed_mb=3)))
    assert stored == {
        "stage": "transcription",
        "code": "ingest.asr",
        "params": {"needed_mb": 3},
        "detail": "text",
    }


@pytest.mark.parametrize("char", ["e", "ą", '"', "\\", "\n"])
def test_failure_with_very_long_detail_is_complete_json(
    conn: sqlite3.Connection, char: str
) -> None:
    # Characters that JSON escapes make the encoded text much longer than the detail.
    text = _stored(conn, _failure(char * (3 * repo.ERROR_MSG_MAX), needed_mb=3))
    _strict_json(text)
    assert failures.load_failure(text) == _failure(char * repo.ERROR_MSG_MAX, needed_mb=3)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (["a1", "b2"], ("a1", "b2")),
        (("a1", "b2"), ("a1", "b2")),
        ({"k1": "v1"}, ("k1", "v1")),
        (Path("folder1") / "file1.avi", ("folder1", "file1.avi")),
        (ValueError("reason1"), ("reason1",)),
    ],
    ids=["list", "tuple", "dict", "path", "exception"],
)
def test_failure_param_that_is_no_json_scalar_is_stored_as_text(
    conn: sqlite3.Connection, value: object, expected: tuple[str, ...]
) -> None:
    loaded = failures.load_failure(_stored(conn, _failure(value=value, needed_mb=3)))
    assert isinstance(loaded.params["value"], str)
    assert all(piece in loaded.params["value"] for piece in expected)
    assert loaded.params["needed_mb"] == 3


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "minus_inf"])
def test_failure_param_that_is_not_finite_keeps_the_json_valid(
    conn: sqlite3.Connection, value: float
) -> None:
    text = _stored(conn, _failure(value=value, needed_mb=3))
    _strict_json(text)
    loaded = failures.load_failure(text)
    assert (loaded.code, loaded.params["needed_mb"]) == ("ingest.asr", 3)


# --- loading anything --------------------------------------------------------------------


GOOD = {"stage": "embedding", "code": "ingest.embedding", "params": {}, "detail": "x"}


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("decoding failed: no frames", id="plain_text"),
        pytest.param('{"stage": "embedding", "co', id="cut_json"),
        pytest.param("null", id="null"),
        pytest.param("[1, 2]", id="list"),
        pytest.param("17", id="number"),
        pytest.param('"text"', id="string"),
        pytest.param("{}", id="empty_object"),
        pytest.param("[" * 100_000, id="very_deep"),
        pytest.param(json.dumps(GOOD | {"stage": 1}), id="stage_number"),
        pytest.param(json.dumps(GOOD | {"code": ["a"]}), id="code_list"),
        pytest.param(json.dumps(GOOD | {"params": [1]}), id="params_list"),
        pytest.param(json.dumps(GOOD | {"params": None}), id="params_null"),
        pytest.param(json.dumps(GOOD | {"detail": 5}), id="detail_number"),
        pytest.param(json.dumps(GOOD | {"detail": None}), id="detail_null"),
    ],
)
def test_load_failure_of_anything_else_keeps_it_as_the_detail(text: str) -> None:
    expected = failures.Failure(stage=None, code=None, params={}, detail=text)
    assert failures.load_failure(text) == expected


def test_load_failure_of_a_missing_text_has_no_reason() -> None:
    loaded = failures.load_failure(None)
    assert (loaded.stage, loaded.code, loaded.params) == (None, None, {})


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(), inner, max_size=3),
    max_leaves=6,
)
_NEAR_MISS = st.fixed_dictionaries(
    {}, optional={"stage": _JSON, "code": _JSON, "params": _JSON, "detail": _JSON}
)


@given(text=st.text() | (_JSON | _NEAR_MISS).map(json.dumps))
def test_load_failure_and_its_message_never_raise(text: str) -> None:
    loaded = failures.load_failure(text)
    assert isinstance(loaded.detail, str)
    assert isinstance(loaded.params, dict)
    assert isinstance(strings.failure_message(loaded), str)


# --- the Polish text -----------------------------------------------------------------------


def test_failure_message_fills_the_params(conn: sqlite3.Connection) -> None:
    failure = _failure(code="ingest.insufficient_memory", needed_mb=1767, available_mb=912)
    expected = strings.ERROR_MESSAGES["ingest.insufficient_memory"].format(
        needed_mb=1767, available_mb=912
    )
    assert strings.failure_message(failure) == expected
    assert strings.failure_message(failures.load_failure(_stored(conn, failure))) == expected


def test_failure_message_without_the_params_is_the_template() -> None:
    message = strings.failure_message(_failure(code="ingest.insufficient_memory"))
    assert message == strings.ERROR_MESSAGES["ingest.insufficient_memory"]


def test_failure_message_for_an_unknown_code_is_generic() -> None:
    assert strings.failure_message(_failure(code="ingest.from_the_future")) == strings.ERROR_GENERIC


def test_failure_message_for_a_legacy_text_is_generic() -> None:
    assert strings.failure_message(failures.load_failure("old text")) == strings.ERROR_GENERIC
