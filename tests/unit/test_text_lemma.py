"""`ard.core.text.lemma` (LLD §7.1, ADR-0028): `Lemmatizer.analyse`, `index_text`, `query_terms`.

Uses the real `morfeusz2` with its bundled SGJP dictionary: offline, deterministic for the
pinned dictionary, ~0.04 s to load (one instance per module). Expectations about specific
lemmas use only common, stable dictionary entries. Synthetic Polish text only.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

import pytest

from ard.core.text.lemma import Lemmatizer, index_text, query_terms
from ard.core.text.normalize import normalize

ALNUM = re.compile(r"\w", re.UNICODE)


@pytest.fixture(scope="module")
def lemmatizer() -> Lemmatizer:
    return Lemmatizer()


def _surfaces(words: list[tuple[str, ...]]) -> list[str]:
    return [w[0] for w in words]


def _flat(words: Iterable[tuple[str, ...]]) -> list[str]:
    return [term for word in words for term in word]


def _has_letter_or_digit(term: str) -> bool:
    return any(ch.isalnum() for ch in term)


# --- Lemmatizer.analyse -----------------------------------------------------------------


def test_analyse_single_word_gives_surface_then_lemma(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("umowie") == [("umowie", "umowa")]


def test_analyse_surface_form_is_lower_cased_first_term(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("Umowie") == [("umowie", "umowa")]


@pytest.mark.parametrize("form", ["umowa", "umowy", "umową", "umowie", "umowę"])
def test_analyse_inflected_forms_of_one_noun_share_lemma(lemmatizer: Lemmatizer, form: str) -> None:
    [word] = lemmatizer.analyse(form)
    assert word[0] == form
    assert "umowa" in word


@pytest.mark.parametrize(
    ("form", "lemma"),
    [("kodeksu", "kodeks"), ("sądu", "sąd"), ("źródła", "źródło")],
)
def test_analyse_inflected_form_gets_its_lemma(
    lemmatizer: Lemmatizer, form: str, lemma: str
) -> None:
    [word] = lemmatizer.analyse(form)
    assert word[0] == form
    assert lemma in word


def test_analyse_removes_homonym_suffix_from_lemmas(lemmatizer: Lemmatizer) -> None:
    # Morfeusz returns e.g. "mieć" / "zamek:Sm3~a": the ":<tag>" part is not a term.
    words = lemmatizer.analyse("mieli zamek RODO")
    assert "mieć" in words[0]
    assert all(":" not in term for term in _flat(words))


def test_analyse_lemmas_equal_after_suffix_removal_are_one_term(lemmatizer: Lemmatizer) -> None:
    # Both dictionary lemmas of "zamek" differ only in the homonym suffix.
    assert lemmatizer.analyse("zamek") == [("zamek",)]


def test_analyse_ambiguous_word_gives_every_lemma(lemmatizer: Lemmatizer) -> None:
    [word] = lemmatizer.analyse("mieli")
    assert word[0] == "mieli"
    assert {"mieć", "mielić"} <= set(word[1:])


def test_analyse_lemma_equal_to_surface_is_not_repeated(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("Kodeks Cywilny") == [("kodeks",), ("cywilny",)]


def test_analyse_unknown_word_gives_only_surface_form(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("xyzqw") == [("xyzqw",)]


def test_analyse_unknown_word_is_lower_cased(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("Xyzqw") == [("xyzqw",)]


def test_analyse_drops_punctuation(lemmatizer: Lemmatizer) -> None:
    words = lemmatizer.analyse("umowa, kodeks.")
    assert _surfaces(words) == ["umowa", "kodeks"]


def test_analyse_drops_symbol_without_letter_or_digit(lemmatizer: Lemmatizer) -> None:
    # "§" has a dictionary lemma, but its surface has no letter or digit: not a word.
    assert lemmatizer.analyse("§ 2") == [("2",)]


def test_analyse_no_term_lacks_letter_or_digit(lemmatizer: Lemmatizer) -> None:
    words = lemmatizer.analyse("art. 5 § 2 \u2013 umowa (kodeks) „odpowiedzialność”?!")
    assert words
    assert all(_has_letter_or_digit(term) for term in _flat(words))


def test_analyse_abbreviation_keeps_surface_and_adds_lemma(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("art.") == [("art", "artykuł")]


@pytest.mark.parametrize("number", ["2023", "5", "1990"])
def test_analyse_keeps_numbers(lemmatizer: Lemmatizer, number: str) -> None:
    assert lemmatizer.analyse(number) == [(number,)]


def test_analyse_acronym_kept_lower_cased_as_first_term(lemmatizer: Lemmatizer) -> None:
    [word] = lemmatizer.analyse("RODO")
    assert word[0] == "rodo"


@pytest.mark.parametrize("text", ["RODO", "Kodeks Cywilny", "UMOWA", "Odpowiedzialność Za Szkodę"])
def test_analyse_every_term_is_lower_case(lemmatizer: Lemmatizer, text: str) -> None:
    terms = _flat(lemmatizer.analyse(text))
    assert terms
    assert terms == [t.lower() for t in terms]


def test_analyse_preserves_word_order(lemmatizer: Lemmatizer) -> None:
    words = lemmatizer.analyse("kodeks umowa odpowiedzialność 2023 xyzqw")
    assert _surfaces(words) == ["kodeks", "umowa", "odpowiedzialność", "2023", "xyzqw"]


def test_analyse_repeated_word_appears_once_per_occurrence(lemmatizer: Lemmatizer) -> None:
    words = lemmatizer.analyse("umowa i umowa")
    assert _surfaces(words) == ["umowa", "i", "umowa"]


@pytest.mark.parametrize(
    "text",
    [
        "umowa umowy umową umowie umowę",
        "mieli zamek RODO",
        "Odpowiedzialność za szkodę wynika z kodeksu.",
        "UMOWA Umowa umowa",
    ],
)
def test_analyse_no_duplicate_terms_within_a_word(lemmatizer: Lemmatizer, text: str) -> None:
    for word in lemmatizer.analyse(text):
        assert len(word) == len(set(word)), word


def test_analyse_every_word_has_at_least_its_surface(lemmatizer: Lemmatizer) -> None:
    words = lemmatizer.analyse("Odpowiedzialność za szkodę wynika z kodeksu.")
    assert all(isinstance(w, tuple) and len(w) >= 1 for w in words)
    assert _surfaces(words) == ["odpowiedzialność", "za", "szkodę", "wynika", "z", "kodeksu"]


def test_analyse_agglutinated_form_includes_lemma_of_alternative_segmentation(
    lemmatizer: Lemmatizer,
) -> None:
    # "miałem" is either one noun form or "miał" + "-em": every segmentation is taken.
    terms = set(_flat(lemmatizer.analyse("miałem")))
    assert "mieć" in terms


@pytest.mark.parametrize("text", ["", " ", "\t\n "], ids=["empty", "space", "whitespace"])
def test_analyse_empty_or_whitespace_text_gives_no_words(lemmatizer: Lemmatizer, text: str) -> None:
    assert lemmatizer.analyse(text) == []


def test_analyse_punctuation_only_gives_no_words(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse(", . \u2013 ?!") == []


# --- index_text -------------------------------------------------------------------------


def test_index_text_joins_surface_and_lemma_with_space(lemmatizer: Lemmatizer) -> None:
    assert index_text("Umowie", lemmatizer) == "umowie umowa"


def test_index_text_contains_surface_and_lemma_of_each_word(lemmatizer: Lemmatizer) -> None:
    terms = index_text("Mowa jest o umowie i kodeksu.", lemmatizer).split(" ")
    assert {"umowie", "umowa", "kodeksu", "kodeks"} <= set(terms)


def _fold_l(words: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """``ł`` -> ``l`` in every term, duplicates within a word dropped (LLD §7.1)."""
    out = []
    for terms in words:
        folded: list[str] = []
        for term in terms:
            t = term.replace("ł", "l")
            if t not in folded:
                folded.append(t)
        out.append(tuple(folded))
    return out


def test_index_text_is_terms_of_every_word_in_order(lemmatizer: Lemmatizer) -> None:
    text = "Odpowiedzialność  za\tszkodę, wynikająca z umowy (art. 5)."
    expected = " ".join(_flat(_fold_l(lemmatizer.analyse(normalize(text)))))
    assert index_text(text, lemmatizer) == expected


def test_index_text_uses_single_spaces_without_padding(lemmatizer: Lemmatizer) -> None:
    out = index_text("  umowa,\n\n kodeks  \u2013  2023 ", lemmatizer)
    assert out
    assert out == out.strip()
    assert "  " not in out
    assert not re.search(r"[\t\n\r]", out)


def test_index_text_normalizes_nfd_input_to_nfc(lemmatizer: Lemmatizer) -> None:
    out = index_text(unicodedata.normalize("NFD", "Podpisano umowę."), lemmatizer)
    assert unicodedata.is_normalized("NFC", out)
    assert "umowę" in out.split(" ")
    assert "umowa" in out.split(" ")


def test_index_text_contains_no_punctuation_terms(lemmatizer: Lemmatizer) -> None:
    out = index_text("umowa, kodeks. „odpowiedzialność”? \u2013 § 2!", lemmatizer)
    terms = out.split(" ")
    assert all(_has_letter_or_digit(t) for t in terms)
    assert not set(",.„”?\u2013§!") & set(out)


@pytest.mark.parametrize(
    "text", ["", "   ", ", . \u2013 ?!"], ids=["empty", "spaces", "punctuation"]
)
def test_index_text_without_words_is_empty(lemmatizer: Lemmatizer, text: str) -> None:
    assert index_text(text, lemmatizer) == ""


# --- query_terms ------------------------------------------------------------------------


def test_query_terms_gives_one_tuple_per_query_word(lemmatizer: Lemmatizer) -> None:
    assert query_terms("Umowę  kodeksu", lemmatizer) == [
        ("umowę", "umowa"),
        ("kodeksu", "kodeks"),
    ]


@pytest.mark.parametrize(
    "query",
    [
        "umowa",
        "odpowiedzialność za szkodę",
        "  RODO\tart. 5 ",
        unicodedata.normalize("NFD", "źródła umowy"),
        "mieli zamek?",
        "",
    ],
    ids=["one_word", "phrase", "whitespace_acronym", "nfd", "ambiguous", "empty"],
)
def test_query_terms_equals_analyse_of_normalized_query(lemmatizer: Lemmatizer, query: str) -> None:
    assert query_terms(query, lemmatizer) == _fold_l(lemmatizer.analyse(normalize(query)))


def test_query_terms_normalizes_nfd_query(lemmatizer: Lemmatizer) -> None:
    words = query_terms(unicodedata.normalize("NFD", "źródła"), lemmatizer)
    assert words[0][0] == "źródla"
    assert "źródlo" in words[0]


def test_index_and_query_terms_fold_l_stroke(lemmatizer: Lemmatizer) -> None:
    # FTS5 remove_diacritics does not fold "ł"; the analysis does it on both sides.
    assert "ł" not in index_text("Ważne źródła prawa", lemmatizer)
    assert query_terms("zrodla", lemmatizer)[0][0] == "zrodla"
    assert query_terms("ŹRÓDŁO", lemmatizer)[0][0] == "źródlo"


def test_analyse_keeps_l_stroke(lemmatizer: Lemmatizer) -> None:
    assert lemmatizer.analyse("źródła")[0][0] == "źródła"
