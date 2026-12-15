"""`ard.ingest.script` text side (LLD §6.2 "Script guidance"; HLD §11, ADR-0038).

`clean_pages`, `split_passages`, `passage_terms` and `read_script`. All text is invented;
the PDFs are generated in the test (tests/pdfdata.py). Word frequencies come from the real
`wordfreq` data shipped with the package (offline); the words chosen here are far from the
`RARE_ZIPF` threshold, and preconditions guard the few values a test relies on.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pypdfium2 as pdfium
import pytest
import wordfreq
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core.paths import RelPath, normalize_rel
from ard.ingest import script
from ard.ingest.script import (
    MAX_TERMS,
    PASSAGE_WORDS,
    RARE_ZIPF,
    clean_pages,
    passage_terms,
    read_script,
    split_passages,
)
from pdfdata import make_pdf, pdf_page_texts

P = PASSAGE_WORDS
TERMINATORS = (".", "?", "!", "…")
REL = normalize_rel("Sesja testowa/Skrypt kursu.txt")
PDF_REL = normalize_rel("Sesja testowa/Skrypt kursu.pdf")


def _zipf(word: str) -> float:
    return wordfreq.zipf_frequency(word.lower(), "pl")


def _sentence(n_words: int, tag: str, end: str = ".") -> str:
    """A sentence of exactly ``n_words`` words: capitalized first word, ``end`` at the end."""
    words = [f"Zdanie{tag}"] + [f"słowo{tag}x{i}" for i in range(1, n_words)]
    return " ".join(words) + end


def _sentences(count: int, n_words: int, tag: str, end: str = ".") -> list[str]:
    return [_sentence(n_words, f"{tag}{i}", end) for i in range(count)]


def _words(texts: Sequence[str]) -> list[str]:
    return [w for t in texts for w in t.split()]


def _length_not_dividing(total: int) -> int:
    """A sentence length for which ``total`` words never end exactly at a sentence end."""
    return next(n for n in range(7, 20) if total % n)


# --- clean_pages: running headers and footers -------------------------------------------


def _paged(header: str | None, footer: str | None, n_pages: int) -> list[str]:
    pages = []
    for i in range(1, n_pages + 1):
        lines = []
        if header is not None:
            lines.append(header.replace("{n}", str(i)))
        lines.append(f"Treść strony numer {i} opisuje osobne zagadnienie wykładu.")
        lines.append(f"Kolejne zdanie strony {i} kończy jej akapit.")
        if footer is not None:
            lines.append(footer.replace("{n}", str(i)).replace("{total}", str(n_pages)))
        pages.append("\n".join(lines))
    return pages


def test_clean_pages_keeps_one_entry_per_page() -> None:
    pages = _paged("Kurs mechaniki kwantowej", "Strona {n} z {total}", 4)
    assert len(clean_pages(pages)) == 4


@pytest.mark.parametrize("n_pages", [3, 4, 7])
def test_clean_pages_removes_running_header_repeated_on_every_page(n_pages: int) -> None:
    cleaned = clean_pages(_paged("Kurs mechaniki kwantowej · materiał roboczy", None, n_pages))
    assert all("Kurs mechaniki kwantowej" not in page for page in cleaned)
    for i, page in enumerate(cleaned, start=1):
        assert f"Treść strony numer {i} opisuje osobne zagadnienie wykładu." in page


@pytest.mark.parametrize("n_pages", [3, 5])
def test_clean_pages_removes_page_number_footer_ignoring_digits(n_pages: int) -> None:
    cleaned = clean_pages(_paged(None, "Strona {n} z {total}", n_pages))
    assert all("Strona" not in page for page in cleaned)
    for i, page in enumerate(cleaned, start=1):
        assert f"Kolejne zdanie strony {i} kończy jej akapit." in page


def test_clean_pages_compares_lines_with_whitespace_collapsed() -> None:
    pages = _paged(None, None, 3)
    headers = ["Kurs  fizyki   stosowanej", "Kurs fizyki stosowanej", "  Kurs fizyki\tstosowanej "]
    pages = [f"{h}\n{p}" for h, p in zip(headers, pages, strict=True)]
    cleaned = clean_pages(pages)
    assert all("fizyki" not in page for page in cleaned)


def test_clean_pages_removes_line_repeated_on_exactly_half_of_pages() -> None:
    pages = _paged(None, None, 4)
    pages[0] = "Uwaga dla słuchaczy kursu\n" + pages[0]
    pages[2] = "Uwaga dla słuchaczy kursu\n" + pages[2]
    cleaned = clean_pages(pages)
    assert all("Uwaga dla słuchaczy" not in page for page in cleaned)


@pytest.mark.parametrize(("n_pages", "on_pages"), [(3, [0]), (5, [1, 3]), (7, [0, 2, 4])])
def test_clean_pages_keeps_line_repeated_on_fewer_than_half_of_pages(
    n_pages: int, on_pages: list[int]
) -> None:
    pages = _paged(None, None, n_pages)
    for i in on_pages:
        pages[i] = "Ważna uwaga o egzaminie końcowym.\n\n" + pages[i]
    cleaned = clean_pages(pages)
    for i in on_pages:
        assert "Ważna uwaga o egzaminie końcowym." in cleaned[i]


def test_clean_pages_keeps_repeated_lines_of_two_page_document() -> None:
    cleaned = clean_pages(_paged("Kurs mechaniki kwantowej", "Strona {n} z {total}", 2))
    assert "Kurs mechaniki kwantowej" in cleaned[0]
    assert "Kurs mechaniki kwantowej" in cleaned[1]
    assert "Strona 1 z 2" in cleaned[0]
    assert "Strona 2 z 2" in cleaned[1]


def test_clean_pages_keeps_paragraph_breaks_on_every_page_of_long_document() -> None:
    pages = [
        f"Nagłówek kursu\nPierwszy akapit strony {i}.\n\nDrugi akapit strony {i}.\nStrona {i} z 3"
        for i in range(1, 4)
    ]
    for i, page in enumerate(clean_pages(pages), start=1):
        parts = [p for p in re.split(r"\n[ \t]*\n", page.strip()) if p.strip()]
        assert parts == [f"Pierwszy akapit strony {i}.", f"Drugi akapit strony {i}."]


# --- clean_pages: line joining -----------------------------------------------------------


def test_clean_pages_joins_hyphenated_word_before_lower_case_line() -> None:
    [page] = clean_pages(["Szybkie prze-\nsyłanie danych wymaga łącza."])
    assert "przesyłanie danych" in page
    assert "prze-" not in page


def test_clean_pages_keeps_hyphen_before_capital_letter() -> None:
    [page] = clean_pages(["Wykład prowadził profesor Doliwo-\nDobrowolski z katedry."])
    assert "Doliwo-Dobrowolski z katedry." in page


def test_clean_pages_turns_line_break_inside_paragraph_into_space() -> None:
    [page] = clean_pages(["Pierwsza linia akapitu\ndruga linia akapitu\ntrzecia linia."])
    assert "Pierwsza linia akapitu druga linia akapitu trzecia linia." in page


def test_clean_pages_keeps_empty_line_as_paragraph_break() -> None:
    [page] = clean_pages(["Pierwszy akapit\nw dwóch liniach.\n\nDrugi akapit\nteż w dwóch."])
    parts = [p.strip() for p in re.split(r"\n[ \t]*\n", page.strip())]
    assert parts == ["Pierwszy akapit w dwóch liniach.", "Drugi akapit też w dwóch."]


def test_clean_pages_of_no_pages_is_empty() -> None:
    assert clean_pages([]) == []


# --- split_passages: concrete rules ------------------------------------------------------


def test_split_passages_of_no_text_is_empty() -> None:
    assert split_passages([]) == []
    assert split_passages(["", "  \n\n \t", ""]) == []


def test_split_passages_collapses_whitespace_in_text() -> None:
    pages = ["  Pierwsze   zdanie\tma\n cztery słowa.  Drugie  zdanie\u00a0tutaj.  "]
    assert split_passages(pages) == [(1, "Pierwsze zdanie ma cztery słowa. Drugie zdanie tutaj.")]


def test_split_passages_closes_at_paragraph_break_after_sixty_percent() -> None:
    n_sent = math.ceil(0.6 * P / 5) + 1
    first = _sentences(n_sent, 5, "a")
    second = _sentences(n_sent, 5, "b")
    assert 0.6 * P < n_sent * 5 < P  # precondition: past 60 %, short of the target
    page = " ".join(first) + "\n\n" + " ".join(second)
    assert split_passages([page]) == [(1, " ".join(first)), (1, " ".join(second))]


def test_split_passages_ignores_paragraph_break_before_sixty_percent() -> None:
    n_sent = math.floor(0.4 * P / 5)
    paras = [_sentences(n_sent, 5, tag) for tag in "abc"]
    assert n_sent * 5 < 0.6 * P <= 2 * n_sent * 5 < P  # precondition
    page = "\n\n".join(" ".join(p) for p in paras)
    assert split_passages([page]) == [
        (1, " ".join(paras[0] + paras[1])),
        (1, " ".join(paras[2])),
    ]


def test_split_passages_closes_at_first_sentence_end_after_passage_words() -> None:
    length = _length_not_dividing(P)
    per_passage = math.ceil(P / length)
    sents = _sentences(2 * per_passage + 3, length, "s")
    texts = [t for _, t in split_passages([" ".join(sents)])]
    assert texts == [
        " ".join(sents[:per_passage]),
        " ".join(sents[per_passage : 2 * per_passage]),
        " ".join(sents[2 * per_passage :]),  # the last one may be shorter
    ]


@pytest.mark.parametrize("end", TERMINATORS)
def test_split_passages_cuts_after_each_sentence_terminator(end: str) -> None:
    length = _length_not_dividing(P)
    per_passage = math.ceil(P / length)
    sents = _sentences(per_passage + 2, length, "t", end)
    texts = [t for _, t in split_passages([" ".join(sents)])]
    assert texts == [" ".join(sents[:per_passage]), " ".join(sents[per_passage:])]


def test_split_passages_cuts_before_sentence_starting_with_digit() -> None:
    length = _length_not_dividing(P)
    per_passage = math.ceil(P / length)
    sents = [
        f"{1900 + i} " + " ".join(f"rok{i}x{k}" for k in range(1, length)) + "."
        for i in range(per_passage + 2)
    ]
    texts = [t for _, t in split_passages([" ".join(sents)])]
    assert texts == [" ".join(sents[:per_passage]), " ".join(sents[per_passage:])]


def test_split_passages_period_before_lower_case_is_not_sentence_end() -> None:
    pieces = ["Zwierzęta domowe to"] + ["np. kot albo np. pies i"] * (P // 3) + ["inne."]
    sentence = " ".join(pieces)
    assert len(sentence.split()) > 2 * P  # precondition
    assert split_passages([sentence]) == [(1, sentence)]


def test_split_passages_sentence_longer_than_passage_words_is_own_passage() -> None:
    before = "Krótki wstęp do tematu."
    long_sentence = _sentence(P + 20, "dlugie")
    after = "Krótkie zakończenie tematu."
    texts = [t for _, t in split_passages([f"{before} {long_sentence} {after}"])]
    assert texts == [before, long_sentence, after]


def test_split_passages_page_is_page_of_first_sentence() -> None:
    length = _length_not_dividing(P)
    per_page = math.ceil(0.6 * P / length) + 1
    assert per_page * length < P < 2 * per_page * length  # precondition
    pages = [" ".join(_sentences(per_page, length, f"p{n}")) for n in (1, 2)]
    assert [page for page, _ in split_passages(pages)] == [1, 2]


def test_split_passages_numbers_pages_from_one_with_empty_pages() -> None:
    pages = ["", "Jedyne zdanie skryptu leży na trzeciej stronie.", ""]
    pages.insert(1, "  ")
    assert split_passages(pages) == [(3, "Jedyne zdanie skryptu leży na trzeciej stronie.")]


# --- split_passages: properties ----------------------------------------------------------


Doc = tuple[list[str], list[str], set[int], list[int], list[int]]


@st.composite
def documents(draw: st.DrawFn) -> Doc:
    """Pages of paragraphs of sentences; returns pages, words, sentence starts, word pages and
    sentence lengths (word indices refer to the flat word list)."""
    words: list[str] = []
    starts: set[int] = set()
    word_pages: list[int] = []
    lengths: list[int] = []
    pages: list[str] = []
    counter = itertools.count()
    for page_no in range(1, draw(st.integers(1, 4)) + 1):
        paragraphs = []
        for _ in range(draw(st.integers(0, 3))):
            sentences = []
            for _ in range(draw(st.integers(1, 6))):
                n = draw(st.one_of(st.integers(1, 30), st.integers(P - 10, P + 25)))
                c = next(counter)
                sent = [f"Zdanie{c}"]
                for k in range(1, n):
                    middle = k < n - 1 and draw(st.booleans()) and draw(st.booleans())
                    sent.append("np." if middle else f"słowo{c}x{k}")
                sent[-1] += draw(st.sampled_from(TERMINATORS))
                starts.add(len(words))
                words.extend(sent)
                word_pages.extend([page_no] * n)
                lengths.append(n)
                sentences.append(" ".join(sent))
            paragraphs.append(" ".join(sentences))
        pages.append("\n\n".join(paragraphs))
    return pages, words, starts, word_pages, lengths


_PROPERTY = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


@_PROPERTY
@given(documents())
def test_split_passages_keeps_every_word_in_order(doc: Doc) -> None:
    pages, words, *_ = doc
    assert _words([t for _, t in split_passages(pages)]) == words


@_PROPERTY
@given(documents())
def test_split_passages_never_cuts_inside_sentence(doc: Doc) -> None:
    pages, _, starts, *_ = doc
    passages = split_passages(pages)
    position = 0
    for _, text in passages:
        assert position in starts
        position += len(text.split())


@_PROPERTY
@given(documents())
def test_split_passages_page_is_page_of_first_word(doc: Doc) -> None:
    pages, _, _, word_pages, _ = doc
    position = 0
    for page, text in split_passages(pages):
        assert page == word_pages[position]
        position += len(text.split())


@_PROPERTY
@given(documents())
def test_split_passages_text_is_trimmed_single_spaced(doc: Doc) -> None:
    for _, text in split_passages(doc[0]):
        assert text
        assert text == " ".join(text.split())


@_PROPERTY
@given(documents())
def test_split_passages_grows_past_target_only_by_its_last_sentence(doc: Doc) -> None:
    pages, _, starts, _, lengths = doc
    length_at = dict(zip(sorted(starts), lengths, strict=True))
    position = 0
    for _, text in split_passages(pages):
        n = len(text.split())
        last_start = max(s for s in starts if position <= s < position + n)
        assert last_start - position < P
        assert last_start + length_at[last_start] == position + n
        position += n


@_PROPERTY
@given(documents())
def test_split_passages_long_sentence_is_alone(doc: Doc) -> None:
    pages, words, starts, _pages, lengths = doc
    texts = [t for _, t in split_passages(pages)]
    for start, n in zip(sorted(starts), lengths, strict=True):
        if n > P:
            assert " ".join(words[start : start + n]) in texts


# --- passage_terms -----------------------------------------------------------------------


def test_passage_terms_includes_rare_word() -> None:
    assert _zipf("fotokatalizator") < RARE_ZIPF  # precondition
    assert "fotokatalizator" in passage_terms(
        "Badacze opisali nowy fotokatalizator w laboratorium."
    )


def test_passage_terms_includes_capitalized_common_word_inside_sentence() -> None:
    assert _zipf("Warszawie") >= RARE_ZIPF  # precondition: only capitalization makes it a term
    assert "Warszawie" in passage_terms("Konferencja odbyła się wczoraj w Warszawie.")


@pytest.mark.parametrize(
    "text",
    [
        "Dzisiaj omówimy kilka rzeczy.",
        "To był długi tydzień. Dzisiaj omówimy kilka rzeczy.",
        "Czy to jasne? Dzisiaj omówimy kilka rzeczy.",
        "Uwaga! Dzisiaj omówimy kilka rzeczy.",
    ],
)
def test_passage_terms_excludes_common_capitalized_word_at_sentence_start(text: str) -> None:
    assert _zipf("Dzisiaj") >= RARE_ZIPF  # precondition
    assert "Dzisiaj" not in passage_terms(text)


def test_passage_terms_includes_acronym_even_at_sentence_start() -> None:
    assert _zipf("ONZ") >= RARE_ZIPF  # precondition: only the capitals make it a term
    assert "ONZ" in passage_terms("ONZ powstała po wojnie jako wspólna organizacja.")


@pytest.mark.parametrize("word", ["COX-2", "H2O", "B12"])
def test_passage_terms_includes_word_with_digits(word: str) -> None:
    assert word in passage_terms(f"Na wykładzie omawiano związek {word} oraz jego rolę.")


@pytest.mark.parametrize("word", ["jest", "który", "bardzo", "oraz", "wiele"])
def test_passage_terms_excludes_common_words(word: str) -> None:
    text = "Ten temat jest bardzo ważny, który opisuje wiele zjawisk oraz procesów."
    assert word not in passage_terms(text)


@pytest.mark.parametrize("word", ["xq", "AB", "B1", "Ul"])
def test_passage_terms_excludes_words_shorter_than_three_characters(word: str) -> None:
    assert word not in passage_terms(f"Na tablicy zapisano symbol {word} oraz kilka innych znaków.")


def test_passage_terms_strips_punctuation() -> None:
    terms = passage_terms("Pokazano (Warszawie) fotokatalizator, a potem „heliograf”; koniec.")
    assert {"Warszawie", "fotokatalizator", "heliograf"} <= set(terms)
    assert all(t[0].isalnum() and t[-1].isalnum() for t in terms)


def test_passage_terms_keeps_inflected_forms_as_written() -> None:
    terms = passage_terms("Wspominamy prawnika Gajusza. Gajusz napisał podręcznik dla uczniów.")
    assert {"Gajusza", "Gajusz"} <= set(terms)


def test_passage_terms_drops_duplicates_case_sensitively() -> None:
    terms = passage_terms(
        "Heliograf to stary przyrząd. Mamy heliograf i drugi heliograf obok, a fotokatalizator "
        "leży dalej, fotokatalizator."
    )
    assert terms.count("heliograf") == 1
    assert terms.count("fotokatalizator") == 1
    assert "Heliograf" in terms


def test_passage_terms_orders_rarest_first_then_by_first_occurrence() -> None:
    expected = ["heliograf", "trybologia", "sekstant", "pszczelarz", "enzymu", "Warszawie"]
    zipfs = [_zipf(w) for w in expected]
    assert zipfs[0] == zipfs[1] < zipfs[2] < zipfs[3] < zipfs[4] < RARE_ZIPF <= zipfs[5]
    text = (
        "Na spotkaniu w Warszawie pszczelarz mówił o budowie enzymu, a potem pokazał sekstant, "
        "heliograf i trybologia."
    )
    terms = passage_terms(text)
    assert [t for t in terms if t in expected] == expected


def _invented_words(count: int) -> list[str]:
    syllables = ["bra", "kel", "zom", "plu", "wit", "gry", "sno", "drem"]
    found = []
    for a, b, c in itertools.product(syllables, repeat=3):
        word = a + b + c
        if wordfreq.zipf_frequency(word, "pl") == 0.0:
            found.append(word)
        if len(found) == count:
            return found
    raise AssertionError("not enough invented words")


def test_passage_terms_keeps_at_most_max_terms() -> None:
    words = _invented_words(2 * MAX_TERMS)
    terms = passage_terms(" ".join(words) + ".")
    assert terms == tuple(words[:MAX_TERMS])


def test_passage_terms_of_empty_text_is_empty() -> None:
    assert passage_terms("") == ()


# --- read_script: TXT --------------------------------------------------------------------

LECTURE = (
    "Pierwszy rozdział omawia ul i matkę pszczelą. Robotnice budują plastry z wosku.\n"
    "Pszczelarz rozpala podkurzacz i wyjmuje ramki.\n\n"
    "Drugi rozdział dotyczy wulkanów. Stratowulkan buduje się z popiołu i lawy.\n"
    "Wulkanolodzy mierzą drgania sejsmografem.\n"
)


def _write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_read_script_txt_with_bom_gives_passages_on_page_one(tmp_path: Path) -> None:
    data = b"\xef\xbb\xbf" + LECTURE.encode("utf-8")
    result = read_script(_write(tmp_path, "skrypt.txt", data), REL)
    assert result.rel_path == REL
    assert result.sha256 == hashlib.sha256(data).hexdigest()
    assert result.warnings == ()
    assert result.passages
    assert [p.index for p in result.passages] == list(range(len(result.passages)))
    assert all(p.page == 1 for p in result.passages)
    assert _words([p.text for p in result.passages]) == LECTURE.split()


@pytest.mark.parametrize("name", ["SKRYPT.TXT", "Skrypt.Txt"])
def test_read_script_suffix_is_case_insensitive(tmp_path: Path, name: str) -> None:
    result = read_script(_write(tmp_path, name, LECTURE.encode("utf-8")), REL)
    assert _words([p.text for p in result.passages]) == LECTURE.split()


def test_read_script_txt_without_bom_reads_same_text(tmp_path: Path) -> None:
    with_bom = read_script(_write(tmp_path, "a.txt", b"\xef\xbb\xbf" + LECTURE.encode()), REL)
    without = read_script(_write(tmp_path, "b.txt", LECTURE.encode("utf-8")), REL)
    assert [p.text for p in with_bom.passages] == [p.text for p in without.passages]


def test_read_script_passage_terms_are_terms_of_its_text(tmp_path: Path) -> None:
    result = read_script(_write(tmp_path, "skrypt.txt", LECTURE.encode("utf-8")), REL)
    for passage in result.passages:
        assert passage.terms == passage_terms(passage.text)


def test_read_script_txt_cleans_lines(tmp_path: Path) -> None:
    text = "Szybkie prze-\nsyłanie danych\nwymaga dobrego łącza.\n"
    result = read_script(_write(tmp_path, "skrypt.txt", text.encode("utf-8")), REL)
    assert [p.text for p in result.passages] == ["Szybkie przesyłanie danych wymaga dobrego łącza."]


def test_read_script_txt_not_utf8_is_read_as_windows_1250_with_warning(tmp_path: Path) -> None:
    text = "Sąd rozpatrzył sprawę własności gruntu. Wyrok zapadł po żmudnej rozprawie."
    result = read_script(_write(tmp_path, "skrypt.txt", text.encode("cp1250")), REL)
    assert [p.text for p in result.passages] == [text]
    assert len(result.warnings) == 1
    assert "1250" in result.warnings[0]


def test_read_script_txt_utf8_gives_no_encoding_warning(tmp_path: Path) -> None:
    text = "Sąd rozpatrzył sprawę własności gruntu."
    assert read_script(_write(tmp_path, "skrypt.txt", text.encode("utf-8")), REL).warnings == ()


def test_read_script_larger_than_max_bytes_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "MAX_BYTES", 100)
    data = ("Zdanie skryptu o kodyfikacji prawa. " * 10).encode("utf-8")
    result = read_script(_write(tmp_path, "skrypt.txt", data), REL)
    assert result.passages == ()
    assert len(result.warnings) == 1


@pytest.mark.parametrize("bad", ["\ufffd", "\x02", "\x07"])
def test_passage_terms_skips_words_with_replacement_or_control_characters(bad: str) -> None:
    terms = passage_terms(f"Badacze opisali fotokataliza{bad}tor oraz fotokatalizator wczoraj.")
    assert "fotokatalizator" in terms
    assert not [term for term in terms if bad in term]


@pytest.mark.parametrize("marker", ["\x02", "\u00ad"])
def test_clean_pages_joins_word_split_by_pdf_soft_hyphen(marker: str) -> None:
    [page] = clean_pages([f"Szybkie prze{marker}\nsyłanie danych wymaga łącza."])
    assert "przesyłanie danych wymaga łącza." in page


def test_clean_pages_removes_control_characters() -> None:
    [page] = clean_pages(["Tekst\x07 z\x00 dziwnymi\x1b znakami."])
    assert page == "Tekst z dziwnymi znakami."


@pytest.mark.parametrize("data", [b"", b"   \n\n \t\r\n", b"\xef\xbb\xbf", b"\xef\xbb\xbf \n"])
def test_read_script_txt_without_text_gives_no_passages_and_warning(
    tmp_path: Path, data: bytes
) -> None:
    result = read_script(_write(tmp_path, "skrypt.txt", data), REL)
    assert result.passages == ()
    assert len(result.warnings) >= 1
    assert result.sha256 == hashlib.sha256(data).hexdigest()


def test_read_script_cuts_text_beyond_max_chars_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "MAX_CHARS", 80)
    text = " ".join(f"Zdanie numer{i} opisuje kolejny fragment." for i in range(20))
    assert len(text) > 400  # precondition
    result = read_script(_write(tmp_path, "skrypt.txt", text.encode("utf-8")), REL)
    joined = " ".join(p.text for p in result.passages)
    assert joined.startswith("Zdanie numer0 opisuje")
    assert len(joined) <= 80
    assert len(result.warnings) >= 1


@pytest.mark.parametrize(
    "name", ["skrypt.docx", "skrypt.doc", "skrypt.md", "skrypt", "skrypt.txt.bak"]
)
def test_read_script_unsupported_suffix_raises_value_error(tmp_path: Path, name: str) -> None:
    path = _write(tmp_path, name, LECTURE.encode("utf-8"))
    with pytest.raises(ValueError):
        read_script(path, RelPath(f"Sesja testowa/{name}"))


def test_read_script_missing_file_raises_os_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_script(tmp_path / "brak.txt", REL)


# --- read_script: PDF --------------------------------------------------------------------

HEADER = "Materialy kursu - wersja robocza"


def _body(page: int, count: int) -> list[str]:
    return [f"Punkt{page}x{i} opisuje zagadnienie kursu w prosty sposob." for i in range(count)]


def _pdf_pages(n_pages: int, per_page: int = 12) -> list[list[str]]:
    return [[HEADER, *_body(n, per_page), f"Strona {n} z {n_pages}"] for n in range(1, n_pages + 1)]


def test_read_script_pdf_drops_headers_and_footers(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "skrypt.pdf", _pdf_pages(3))
    assert all(HEADER in t and "Strona" in t for t in pdf_page_texts(path))  # precondition
    result = read_script(path, PDF_REL)
    assert result.passages
    for passage in result.passages:
        assert "Materialy kursu" not in passage.text
        assert "Strona" not in passage.text
    assert result.warnings == ()


def test_read_script_pdf_keeps_body_words_in_order(tmp_path: Path) -> None:
    pages = _pdf_pages(3)
    result = read_script(make_pdf(tmp_path / "skrypt.pdf", pages), PDF_REL)
    body = [w for page in pages for line in page[1:-1] for w in line.split()]
    assert _words([p.text for p in result.passages]) == body


def test_read_script_pdf_passage_page_is_page_of_first_sentence(tmp_path: Path) -> None:
    pages = _pdf_pages(3)
    result = read_script(make_pdf(tmp_path / "skrypt.pdf", pages), PDF_REL)
    assert result.passages[0].page == 1
    for passage in result.passages:
        first = passage.text.split()[0]
        assert first.startswith(f"Punkt{passage.page}x")


def test_read_script_pdf_sha256_is_of_file_bytes(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "skrypt.pdf", _pdf_pages(3))
    result = read_script(path, PDF_REL)
    assert result.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result.rel_path == PDF_REL


def test_read_script_pdf_without_text_layer_gives_no_passages_and_warning(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "skan.pdf", [[], [], []])
    result = read_script(path, PDF_REL)
    assert result.passages == ()
    assert len(result.warnings) >= 1


def test_read_script_pdf_reads_at_most_max_pages_with_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "MAX_PAGES", 2)
    path = make_pdf(tmp_path / "skrypt.pdf", _pdf_pages(4, per_page=4))
    result = read_script(path, PDF_REL)
    joined = " ".join(p.text for p in result.passages)
    assert "Punkt1x0" in joined
    assert "Punkt2x3" in joined
    assert "Punkt3x" not in joined
    assert "Punkt4x" not in joined
    assert all(p.page <= 2 for p in result.passages)
    assert len(result.warnings) >= 1


def test_read_script_broken_pdf_raises(tmp_path: Path) -> None:
    path = _write(tmp_path, "skrypt.pdf", b"%PDF-1.7\nto nie jest prawdziwy plik PDF\n")
    with pytest.raises((OSError, pdfium.PdfiumError)):
        read_script(path, PDF_REL)
