"""`ard.ingest.script.align` (LLD §6.2 "Script guidance"; HLD §11, ADR-0038, ADR-0039).

Uses the real Morfeusz 2 `Lemmatizer` (offline, ~0.04 s to load, one per module). The
passages are invented Polish texts on unrelated topics, each with its own rare words, so
the expected paths follow from the LLD scoring (TF-IDF cosine over lemma features, Viterbi
with the transition costs of LLD) with a wide margin. The expectations assume the LLD
constants (`MIN_MATCH`, `STEP_COST`, `JUMP_COST`, `BACK_COST`, `NONE_COST`, `OCR_WEIGHT`);
if S18 retunes them, revisit the "weak window" cases first.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core.errors import IngestCancelled
from ard.core.paths import normalize_rel
from ard.core.text.lemma import Lemmatizer
from ard.ingest import script
from ard.ingest.script import Passage, SessionScript, align

PASSAGES = (
    # 0: an oil lamp
    "Ignacy Łukasiewicz był farmaceutą ze Lwowa. Razem z Janem Zehem oczyścił ropę naftową "
    "przez destylację i otrzymał naftę. W 1853 roku skonstruował pierwszą lampę naftową, którą "
    "oświetlono salę operacyjną szpitala. Później założył kopalnię ropy w Bóbrce oraz destylarnię "
    "nafty, a dochody przeznaczał na szkoły i drogi w Galicji.",
    # 1: volcanoes
    "Wulkan tarczowy powstaje z rzadkiej lawy bazaltowej, która rozlewa się szeroko i tworzy "
    "łagodne stoki. Stratowulkan buduje się z warstw popiołu, lapilli i zastygłej lawy "
    "andezytowej. Gdy w komorze magmowej rośnie ciśnienie gazów, dochodzi do erupcji "
    "eksplozywnej, a chmura piroklastyczna spływa po zboczu z ogromną prędkością. Wulkanolodzy "
    "mierzą drgania sejsmografem i badają skład fumaroli.",
    # 2: bees
    "W ulu żyje jedna matka pszczela, kilka tysięcy robotnic i w sezonie trutnie. Robotnice "
    "budują plastry z wosku, zbierają nektar i pyłek, a w komórkach przerabiają nektar na miód. "
    "Pszczelarz rozpala podkurzacz, wyjmuje ramki z ula i sprawdza czerw. Zimą rodzina tworzy "
    "kłąb i ogrzewa się drżeniem mięśni, zjadając zapasy miodu i pierzgi.",
    # 3: telescopes
    "Teleskop zwierciadlany skupia światło na wklęsłym zwierciadle paraboloidalnym. Refraktor "
    "używa obiektywu z soczewek, który daje aberrację chromatyczną. Astronom ustawia montaż "
    "paralaktyczny tak, aby oś była równoległa do osi obrotu Ziemi, i śledzi gwiazdozbiory przez "
    "okular. Spektroskop rozszczepia światło gwiazdy na widmo i pozwala zmierzyć jej temperaturę.",
    # 4: sailing ships
    "Szkuner ma dwa maszty z ożaglowaniem skośnym, a fregata nosi żagle rejowe na trzech "
    "masztach. Sternik trzyma kurs według kompasu, a bosman pilnuje olinowania, wantów i fałów. "
    "Przy silnym wietrze załoga refuje grot, żeby zmniejszyć powierzchnię żagla. Nawigator "
    "wyznacza pozycję sekstantem, mierząc wysokość Słońca nad horyzontem w południe.",
    # 5: bread
    "Zakwas żytni przygotowuje się z mąki i wody, dokarmiając go przez kilka dni. Piekarz "
    "miesza zaczyn z mąką, solą i kminkiem, a ciasto rośnie w koszyku z wikliny. Bochenek "
    "piecze się w piecu chlebowym opalanym drewnem bukowym, aż skórka stanie się chrupiąca. "
    "Dobrze wypieczony chleb na zakwasie długo zachowuje świeżość i lekko kwaśny smak.",
)

# Speech about something no passage mentions (no shared word or lemma).
OFF_TOPIC = (
    "Rowerzysta smaruje łańcuch, pompuje dętkę i reguluje przerzutkę przed wyścigiem kolarskim.",
    "Kolarze jadą peletonem po szutrowej trasie, a mechanik wymienia szprychy w obręczy koła.",
    "Na mecie sędzia odczytuje fotokomórkę, a zwycięzca dostaje żółtą koszulkę i bukiet.",
)

_SENTENCE_END = re.compile(r"(?<=[.?!…])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ0-9])")


def sentences(index: int) -> list[str]:
    return _SENTENCE_END.split(PASSAGES[index])


def make_script(texts: Sequence[str]) -> SessionScript:
    """A script built directly from passage texts; `align` uses only the text."""
    return SessionScript(
        rel_path=normalize_rel("Sesja testowa/Skrypt kursu.txt"),
        sha256="0" * 64,
        passages=tuple(Passage(index=i, page=1, text=t, terms=()) for i, t in enumerate(texts)),
        warnings=(),
    )


SCRIPT = make_script(PASSAGES)
# Passages 1 and 4 are the same text: a window about it matches both equally.
TWIN_SCRIPT = make_script(
    [PASSAGES[0], PASSAGES[1], PASSAGES[2], PASSAGES[3], PASSAGES[1], PASSAGES[5]]
)


@pytest.fixture(scope="module")
def lemmatizer() -> Lemmatizer:
    return Lemmatizer()


# --- shape and errors --------------------------------------------------------------------


def test_align_passages_own_text_in_order_maps_to_their_indices(lemmatizer: Lemmatizer) -> None:
    assert align(list(PASSAGES), SCRIPT, lemmatizer) == [0, 1, 2, 3, 4, 5]


def test_align_sentences_of_passages_in_order_map_to_their_passages(
    lemmatizer: Lemmatizer,
) -> None:
    windows = [s for i in range(len(PASSAGES)) for s in sentences(i)]
    expected = [i for i in range(len(PASSAGES)) for _ in sentences(i)]
    assert align(windows, SCRIPT, lemmatizer) == expected


def test_align_empty_script_gives_none_for_every_window(lemmatizer: Lemmatizer) -> None:
    assert align(list(PASSAGES[:3]), make_script([]), lemmatizer) == [None, None, None]


def test_align_no_windows_gives_empty_list(lemmatizer: Lemmatizer) -> None:
    assert align([], SCRIPT, lemmatizer) == []
    assert align([], SCRIPT, lemmatizer, ocr=[]) == []


@pytest.mark.parametrize("ocr_len", [0, 2, 4])
def test_align_ocr_of_other_length_raises_value_error(lemmatizer: Lemmatizer, ocr_len: int) -> None:
    with pytest.raises(ValueError):
        align(list(PASSAGES[:3]), SCRIPT, lemmatizer, ocr=[""] * ocr_len)


@pytest.mark.parametrize("after", [-1, len(PASSAGES), len(PASSAGES) + 5])
def test_align_after_outside_script_raises_value_error(lemmatizer: Lemmatizer, after: int) -> None:
    with pytest.raises(ValueError):
        align(list(PASSAGES[:2]), SCRIPT, lemmatizer, after=after)


# --- path shape ----------------------------------------------------------------------------


def test_align_off_topic_run_maps_to_none_then_continues_forward(lemmatizer: Lemmatizer) -> None:
    windows = [PASSAGES[0], PASSAGES[1], *OFF_TOPIC, PASSAGES[2], PASSAGES[3]]
    assert align(windows, SCRIPT, lemmatizer) == [0, 1, None, None, None, 2, 3]


def test_align_off_topic_only_gives_none(lemmatizer: Lemmatizer) -> None:
    assert align(list(OFF_TOPIC), SCRIPT, lemmatizer) == [None, None, None]


def test_align_moves_back_on_several_windows_about_earlier_passage(lemmatizer: Lemmatizer) -> None:
    back = sentences(1)[:3]
    windows = [PASSAGES[0], PASSAGES[1], PASSAGES[2], PASSAGES[3], *back]
    assert align(windows, SCRIPT, lemmatizer) == [0, 1, 2, 3, 1, 1, 1]


def test_align_jumps_forward_past_skipped_passages(lemmatizer: Lemmatizer) -> None:
    windows = [PASSAGES[0], *sentences(4)[:3]]
    assert align(windows, SCRIPT, lemmatizer) == [0, 4, 4, 4]


def test_align_single_weak_window_between_windows_of_passage_keeps_passage(
    lemmatizer: Lemmatizer,
) -> None:
    # On its own the middle window leans to passage 3 (telescopes); the path stays in 2.
    weak = (
        "Robotnice zbierają nektar. Astronom patrzy przez teleskop zwierciadlany na "
        "gwiazdozbiory i widmo."
    )
    s = sentences(2)
    windows = [s[0], s[1], weak, s[2], s[3]]
    assert align(windows, SCRIPT, lemmatizer) == [2, 2, 2, 2, 2]


def test_align_weak_but_above_min_match_windows_keep_passage(lemmatizer: Lemmatizer) -> None:
    weak = "Tu widać stratowulkan."
    windows = [PASSAGES[0], weak, weak, weak, PASSAGES[2]]
    assert align(windows, SCRIPT, lemmatizer) == [0, 1, 1, 1, 2]


# --- after ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("after", "expected"),
    [(None, 1), (0, 1), (3, 4), (4, 4)],
)
def test_align_after_prefers_nearest_forward_of_equal_matches(
    lemmatizer: Lemmatizer, after: int | None, expected: int
) -> None:
    windows = sentences(1)[:2]
    assert align(windows, TWIN_SCRIPT, lemmatizer, after=after) == [expected, expected]


def test_align_tie_goes_to_lower_passage_index(lemmatizer: Lemmatizer) -> None:
    assert align([PASSAGES[1]] * 3, TWIN_SCRIPT, lemmatizer) == [1, 1, 1]


# --- ocr --------------------------------------------------------------------------------------


def _mixed_windows() -> list[str]:
    """Speech that matches passages 1 and 2 about equally (2 slightly better)."""
    mix = sentences(1)[0] + " " + sentences(2)[0]
    return [PASSAGES[0], mix, mix]


def test_align_slide_text_decides_ambiguous_speech(lemmatizer: Lemmatizer) -> None:
    windows = _mixed_windows()
    ocr = ["", PASSAGES[1], PASSAGES[1]]
    assert align(windows, SCRIPT, lemmatizer, ocr=ocr) == [0, 1, 1]


def test_align_slide_text_of_other_passage_decides_ambiguous_speech(
    lemmatizer: Lemmatizer,
) -> None:
    windows = _mixed_windows()
    ocr = ["", PASSAGES[2], PASSAGES[2]]
    assert align(windows, SCRIPT, lemmatizer, ocr=ocr) == [0, 2, 2]


def test_align_slide_text_places_garbled_speech(lemmatizer: Lemmatizer) -> None:
    garbled = "Yyy no i tutaj widzimy to co było mówione wcześniej no właśnie tak."
    windows = [PASSAGES[0], garbled, garbled, PASSAGES[3]]
    ocr = ["", PASSAGES[2], PASSAGES[2], ""]
    assert align(windows, SCRIPT, lemmatizer, ocr=ocr) == [0, 2, 2, 3]


def test_align_empty_slide_texts_behave_as_no_ocr(lemmatizer: Lemmatizer) -> None:
    # Weak speech windows: dividing their score by (1 + OCR_WEIGHT) would drop them to None.
    weak = "Tu widać stratowulkan."
    windows = [PASSAGES[0], weak, weak, weak, PASSAGES[2]]
    expected = [0, 1, 1, 1, 2]
    assert align(windows, SCRIPT, lemmatizer, ocr=None) == expected
    assert align(windows, SCRIPT, lemmatizer, ocr=[""] * len(windows)) == expected


# --- lemma features -----------------------------------------------------------------------


def _surface_words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"\w+", text) if len(w) >= 3}


def test_align_matches_inflected_forms_of_passage_words(lemmatizer: Lemmatizer) -> None:
    window = "Łukasiewiczowi zawdzięczamy lampy naftowe, destylarnie i kopalnie."
    assert not _surface_words(window) & _surface_words(PASSAGES[0])  # precondition
    assert align([window], SCRIPT, lemmatizer) == [0]


def test_align_ignores_case_of_words(lemmatizer: Lemmatizer) -> None:
    windows = [p.upper() for p in PASSAGES]
    assert align(windows, SCRIPT, lemmatizer) == [0, 1, 2, 3, 4, 5]


# --- properties ----------------------------------------------------------------------------

_PIECES = [s for i in range(len(PASSAGES)) for s in sentences(i)] + [*OFF_TOPIC, "", "yyy"]
_window = st.lists(st.sampled_from(_PIECES), min_size=1, max_size=3).map(" ".join)

_PROPERTY = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


AlignInputs = tuple[list[str], list[str] | None, int | None]


@st.composite
def align_inputs(draw: st.DrawFn) -> AlignInputs:
    windows = draw(st.lists(_window, max_size=8))
    ocr = draw(st.none() | st.lists(_window, min_size=len(windows), max_size=len(windows)))
    after = draw(st.none() | st.integers(0, len(PASSAGES) - 1))
    return windows, ocr, after


@_PROPERTY
@given(align_inputs())
def test_align_returns_one_valid_entry_per_window(
    lemmatizer: Lemmatizer, inputs: AlignInputs
) -> None:
    windows, ocr, after = inputs
    result = align(windows, SCRIPT, lemmatizer, ocr=ocr, after=after)
    assert len(result) == len(windows)
    assert all(r is None or (type(r) is int and 0 <= r < len(PASSAGES)) for r in result)


@_PROPERTY
@given(align_inputs())
def test_align_is_deterministic(lemmatizer: Lemmatizer, inputs: AlignInputs) -> None:
    windows, ocr, after = inputs
    first = align(windows, SCRIPT, lemmatizer, ocr=ocr, after=after)
    assert align(list(windows), SCRIPT, lemmatizer, ocr=ocr, after=after) == first


@_PROPERTY
@given(align_inputs())
def test_align_all_empty_ocr_equals_no_ocr(lemmatizer: Lemmatizer, inputs: AlignInputs) -> None:
    windows, _ocr, after = inputs
    assert align(windows, SCRIPT, lemmatizer, ocr=[""] * len(windows), after=after) == align(
        windows, SCRIPT, lemmatizer, after=after
    )


# --- cancellation and the path search ---------------------------------------------------


def test_align_stops_when_cancelled(lemmatizer: Lemmatizer) -> None:
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(IngestCancelled):
        align(list(PASSAGES), SCRIPT, lemmatizer, cancel=cancel)


def test_align_runs_with_cancel_not_set(lemmatizer: Lemmatizer) -> None:
    cancel = threading.Event()
    assert align(list(PASSAGES), SCRIPT, lemmatizer, cancel=cancel) == [0, 1, 2, 3, 4, 5]


def _dense_reference(scores: np.ndarray, after: int | None) -> list[int | None]:
    """The path search of LLD §6.2 written as a plain dense Viterbi over every transition."""
    count, n = scores.shape

    def move(a: int, b: int) -> float:
        step = b - a
        if step == 0:
            return 0.0
        if step in (1, 2):
            return script.STEP_COST
        return script.JUMP_COST if step > 2 else script.BACK_COST

    size = 2 * n + 1
    gain = np.full((size, size), -np.inf)
    for a in range(n):
        for b in range(n):
            gain[a, b] = -move(a, b)
            gain[n + a, b] = -(move(a, b) + script.NONE_COST)
        gain[a, n + a] = -script.NONE_COST
        gain[n + a, n + a] = 0.0
        gain[2 * n, a] = -script.NONE_COST
    gain[2 * n, 2 * n] = 0.0
    emit = [np.concatenate([scores[i], np.full(n + 1, script.MIN_MATCH)]) for i in range(count)]
    if after is None:
        value = np.full(size, -np.inf)
        value[:n] = 0.0
        value[2 * n] = 0.0
    else:
        value = gain[after].copy()
    value = value + emit[0]
    back = np.zeros((count, size), dtype=int)
    for i in range(1, count):
        options = value[:, None] + gain
        back[i] = np.argmax(options, axis=0)
        value = options[back[i], np.arange(size)] + emit[i]
    state = int(np.argmax(value))
    path = [state]
    for i in range(count - 1, 0, -1):
        state = int(back[i, state])
        path.append(state)
    path.reverse()
    return [s if s < n else None for s in path]


@settings(max_examples=150, deadline=None)
@given(
    st.integers(1, 9).flatmap(
        lambda n: st.tuples(
            st.lists(st.lists(st.integers(0, 20), min_size=n, max_size=n), min_size=1, max_size=12),
            st.none() | st.integers(0, n - 1),
        )
    )
)
def test_path_search_equals_dense_viterbi(case: tuple[list[list[int]], int | None]) -> None:
    raw, after = case
    scores = np.array(raw, dtype=float) / 40  # 0 .. 0.5 in steps that make ties frequent
    assert script._viterbi(scores, after) == _dense_reference(scores, after)
