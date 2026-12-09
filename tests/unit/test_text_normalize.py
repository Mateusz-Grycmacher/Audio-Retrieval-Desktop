"""`ard.core.text.normalize.normalize` (LLD §7.1): NFC, whitespace runs -> one space, stripped.

Synthetic Polish text only.
"""

from __future__ import annotations

import unicodedata

import pytest

from ard.core.text.normalize import normalize


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


@pytest.mark.parametrize(
    "text",
    ["umowę", "źródło", "odpowiedzialność", "Zażółć gęślą jaźń"],
)
def test_normalize_nfd_input_becomes_nfc(text: str) -> None:
    decomposed = _nfd(text)
    assert decomposed != text  # the input really is decomposed
    assert normalize(decomposed) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("umowa\tkodeks", "umowa kodeks"),
        ("umowa\nkodeks", "umowa kodeks"),
        ("umowa\r\nkodeks", "umowa kodeks"),
        ("umowa   kodeks", "umowa kodeks"),
        ("umowa \t\n  kodeks", "umowa kodeks"),
        ("umowa\u00a0kodeks", "umowa kodeks"),
        ("a  b   c\td", "a b c d"),
    ],
    ids=["tab", "newline", "crlf", "spaces", "mixed", "nbsp", "several_runs"],
)
def test_normalize_whitespace_runs_become_single_space(text: str, expected: str) -> None:
    assert normalize(text) == expected


@pytest.mark.parametrize(
    "text",
    ["  umowa kodeks  ", "\tumowa kodeks\n", "\n\n umowa kodeks \r\n"],
    ids=["spaces", "tab_newline", "newlines"],
)
def test_normalize_strips_leading_and_trailing_whitespace(text: str) -> None:
    assert normalize(text) == "umowa kodeks"


@pytest.mark.parametrize("text", ["", " ", "\t\n  \r\n"], ids=["empty", "space", "whitespace"])
def test_normalize_empty_or_whitespace_only_gives_empty_string(text: str) -> None:
    assert normalize(text) == ""


def test_normalize_keeps_case_and_punctuation() -> None:
    assert normalize("Umowa, RODO i Kodeks.") == "Umowa, RODO i Kodeks."


@pytest.mark.parametrize(
    "text",
    [
        "",
        "umowa",
        _nfd("  Odpowiedzialność\t za\n\nszkodę  "),
        "art. 5 § 2 \u2013 umowa (kodeks)",
        "\u00a0źródła\u00a0",
    ],
    ids=["empty", "plain", "nfd_whitespace", "punctuation", "nbsp"],
)
def test_normalize_is_idempotent(text: str) -> None:
    once = normalize(text)
    assert normalize(once) == once
