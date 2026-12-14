"""ASR logic: `transcribe`, sanitizing and the hallucination filter (LLD §6.2 "ASR",
HLD §6.3, ADR-0004).

The engine is `FakeASR` (LLD §10.3): no model, no GPU. Targets are reached through the
module attribute (`asr.transcribe`, …), so a missing name fails each test on its own
instead of breaking collection. All texts are synthetic.
"""

from __future__ import annotations

import gc
import math
import threading
import unicodedata
import weakref
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ard.core import errors
from ard.core.db import repo
from ard.core.db.types import SegmentIn, Word
from ard.ingest import asr, audio
from fakes import CUDA_OOM_MESSAGE, CountingFlag, FakeASR

SAMPLES = np.zeros(16_000, dtype=np.float32)  # 1 s of silence; FakeASR ignores the content
GOOD_LOGPROB = -0.2
LOW_NO_SPEECH = 0.05


# --- helpers -----------------------------------------------------------------


def _words(text: str, start: float, end: float, prob: float = 0.9) -> tuple[Word, ...]:
    tokens = text.split()
    if not tokens:
        return ()
    step = (end - start) / len(tokens)
    return tuple(
        Word(f" {tok}", start + i * step, start + (i + 1) * step, prob)
        for i, tok in enumerate(tokens)
    )


def seg(
    text: str,
    start: float = 0.0,
    end: float | None = None,
    *,
    words: tuple[Word, ...] | None = None,
    avg_logprob: float = GOOD_LOGPROB,
    no_speech_prob: float = LOW_NO_SPEECH,
) -> asr.RawSegment:
    """A RawSegment; by default with evenly timed words built from the text."""
    if end is None:
        end = start + 2.0
    if words is None:
        words = _words(text, start, end)
    return asr.RawSegment(
        start_s=start,
        end_s=end,
        text=text,
        words=words,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
    )


def spaced(*texts: str) -> list[asr.RawSegment]:
    """Consecutive segments, 3 s apart, with the given texts."""
    return [seg(t, start=3.0 * i, end=3.0 * i + 2.0) for i, t in enumerate(texts)]


def drops(report: asr.FilterReport, reason: str) -> int:
    return report.dropped.get(reason, 0)


def total_dropped(report: asr.FilterReport) -> int:
    return sum(report.dropped.values())


def _cpu_engine(**kwargs: object) -> FakeASR:
    return FakeASR(name="fake-asr/cpu/int8", device="cpu", **kwargs)  # type: ignore[arg-type]


# --- constants ---------------------------------------------------------------


def test_asr_language_is_polish() -> None:
    assert asr.LANGUAGE == "pl"


def test_asr_beam_size_is_five() -> None:
    assert asr.BEAM_SIZE == 5


def test_asr_vad_parameters_match_hld() -> None:
    assert asr.VAD_PARAMETERS == {"min_silence_duration_ms": 500}


def test_asr_phrase_lists_hold_folded_phrases() -> None:
    assert "napisy wykonane przez" in asr.ALWAYS_DROP
    assert "dziekuje za uwage" in asr.SILENCE_ONLY
    for phrase in (*asr.ALWAYS_DROP, *asr.SILENCE_ONLY):
        assert phrase == phrase.strip()
        assert phrase == phrase.casefold()
        assert phrase.isascii(), phrase


# --- filter: kept segments ---------------------------------------------------


def test_filter_keeps_ordinary_lecture_segments_unchanged() -> None:
    raw = spaced("Dzisiaj omówimy pierwszy temat.", "Zaczniemy od definicji.")
    kept, report = asr.filter_segments(raw)
    assert [s.text for s in kept] == ["Dzisiaj omówimy pierwszy temat.", "Zaczniemy od definicji."]
    assert [(s.start_s, s.end_s) for s in kept] == [(0.0, 2.0), (3.0, 5.0)]
    assert [s.words for s in kept] == [raw[0].words, raw[1].words]
    assert total_dropped(report) == 0
    assert report.collapsed == 0
    assert report.dropped_segments == ()


def test_filter_returns_segment_in_objects() -> None:
    kept, _ = asr.filter_segments(spaced("Zaczniemy od definicji."))
    assert all(isinstance(s, SegmentIn) for s in kept)


def test_filter_of_no_segments_is_empty() -> None:
    kept, report = asr.filter_segments([])
    assert kept == []
    assert total_dropped(report) == 0
    assert report.collapsed == 0
    assert report.dropped_segments == ()


# --- filter: no_speech -------------------------------------------------------


def test_filter_drops_no_speech_segment_with_low_logprob() -> None:
    raw = [seg("Coś tam.", no_speech_prob=0.61, avg_logprob=-1.01)]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "no_speech") == 1
    assert report.dropped_segments == tuple(raw)


@pytest.mark.parametrize(
    ("no_speech_prob", "avg_logprob"),
    [
        pytest.param(0.6, -1.5, id="no_speech_at_threshold"),
        pytest.param(0.9, -1.0, id="logprob_at_threshold"),
        pytest.param(0.95, -0.3, id="quiet_real_speech_good_logprob"),
        pytest.param(0.2, -2.0, id="low_no_speech_bad_logprob"),
    ],
)
def test_filter_keeps_segment_outside_strict_no_speech_rule(
    no_speech_prob: float, avg_logprob: float
) -> None:
    raw = [seg("Coś tam.", no_speech_prob=no_speech_prob, avg_logprob=avg_logprob)]
    kept, report = asr.filter_segments(raw)
    assert [s.text for s in kept] == ["Coś tam."]
    assert drops(report, "no_speech") == 0


# --- filter: phrase ----------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Napisy wykonane przez XYZ",
        "NAPISY WYKONANE PRZEZ",
        "napisy, wykonane... przez: XYZ!",
        "  Napisy   wykonane przez  ",
        "Subskrybuj kanał!",
        "Zostaw łapkę w górę.",
        "ZOSTAW ŁAPKĘ",
        "Tłumaczenie: XYZ",
        "TLUMACZENIE: XYZ",
    ],
)
def test_filter_drops_credit_phrase_by_folded_prefix(text: str) -> None:
    raw = [seg(text)]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "phrase") == 1
    assert report.dropped_segments == tuple(raw)


def test_filter_drops_credit_phrase_regardless_of_no_speech_prob() -> None:
    raw = [seg("Napisy wykonane przez XYZ", no_speech_prob=0.0, avg_logprob=-0.05)]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "phrase") == 1


def test_filter_drops_every_always_drop_phrase() -> None:
    raw = spaced(*asr.ALWAYS_DROP)
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "phrase") == len(raw)


def test_filter_keeps_sentence_with_credit_words_in_the_middle() -> None:
    text = "Dzisiaj omówimy napisy wykonane przez studentów."
    kept, report = asr.filter_segments([seg(text)])
    assert [s.text for s in kept] == [text]
    assert total_dropped(report) == 0


# --- filter: phrase_in_silence -----------------------------------------------


def test_filter_keeps_silence_phrase_said_in_speech() -> None:
    kept, report = asr.filter_segments([seg("Dziękuję za uwagę.", no_speech_prob=0.1)])
    assert [s.text for s in kept] == ["Dziękuję za uwagę."]
    assert total_dropped(report) == 0


@pytest.mark.parametrize(
    "text",
    ["Dziękuję za uwagę.", "DZIĘKUJĘ ZA UWAGĘ!", "Dziękuję.", "Do zobaczenia!", "Dzień dobry"],
)
def test_filter_drops_silence_phrase_with_raised_no_speech(text: str) -> None:
    raw = [seg(text, no_speech_prob=0.5)]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "phrase_in_silence") == 1
    assert report.dropped_segments == tuple(raw)


def test_filter_keeps_silence_phrase_at_no_speech_threshold() -> None:
    kept, report = asr.filter_segments([seg("Dziękuję za uwagę.", no_speech_prob=0.3)])
    assert len(kept) == 1
    assert drops(report, "phrase_in_silence") == 0


def test_filter_silence_phrase_needs_exact_match() -> None:
    text = "Dziękuję za uwagę i do zobaczenia w przyszłym tygodniu."
    kept, report = asr.filter_segments([seg(text, no_speech_prob=0.5)])
    assert [s.text for s in kept] == [text]
    assert drops(report, "phrase_in_silence") == 0


def test_filter_drops_every_silence_only_phrase_in_silence() -> None:
    raw = [
        seg(p, start=3.0 * i, end=3.0 * i + 2.0, no_speech_prob=0.5)
        for i, p in enumerate(asr.SILENCE_ONLY)
    ]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "phrase_in_silence") == len(raw)


# --- filter: repetition loops ------------------------------------------------


def test_filter_collapses_bigram_repeated_four_times() -> None:
    raw = seg("to jest to jest to jest to jest test", start=0.0, end=9.0)
    kept, report = asr.filter_segments([raw])
    assert len(kept) == 1
    assert kept[0].text == "to jest test"
    assert report.collapsed == 1
    assert total_dropped(report) == 0


def test_filter_collapse_keeps_first_occurrence_words_with_their_timestamps() -> None:
    raw = seg("to jest to jest to jest to jest test", start=0.0, end=9.0)
    kept, _ = asr.filter_segments([raw])
    w = raw.words
    assert kept[0].words == (w[0], w[1], w[8])


def test_filter_collapse_rebuilds_text_from_kept_words() -> None:
    raw = seg("a potem to jest to jest to jest to jest koniec", start=0.0, end=11.0)
    kept, _ = asr.filter_segments([raw])
    words = kept[0].words
    assert words is not None
    assert kept[0].text == "".join(w.text for w in words).strip()
    assert kept[0].text == "a potem to jest koniec"


def test_filter_keeps_bigram_repeated_three_times() -> None:
    text = "to jest to jest to jest test"
    raw = seg(text, start=0.0, end=7.0)
    kept, report = asr.filter_segments([raw])
    assert kept[0].text == text
    assert kept[0].words == raw.words
    assert report.collapsed == 0


def test_filter_collapses_six_gram_loop() -> None:
    gram = "jeden dwa trzy cztery pięć sześć"
    raw = seg(" ".join([gram] * 4), start=0.0, end=24.0)
    kept, report = asr.filter_segments([raw])
    assert kept[0].text == gram
    assert report.collapsed == 1


def test_filter_keeps_seven_gram_repeated_four_times() -> None:
    text = " ".join(["jeden dwa trzy cztery pięć sześć siedem"] * 4)
    kept, report = asr.filter_segments([seg(text, start=0.0, end=28.0)])
    assert kept[0].text == text
    assert report.collapsed == 0


def test_filter_loop_only_segment_keeps_one_occurrence() -> None:
    raw = seg("tak tak tak tak tak tak", start=0.0, end=6.0)
    kept, report = asr.filter_segments([raw])
    assert [s.text for s in kept] == ["tak"]
    assert kept[0].words == (raw.words[0],)
    assert report.collapsed == 1
    assert total_dropped(report) == 0


def test_filter_collapses_loop_in_segment_without_words() -> None:
    raw = seg("tak tak tak tak tak", start=0.0, end=5.0, words=())
    kept, report = asr.filter_segments([raw])
    assert [s.text for s in kept] == ["tak"]
    assert report.collapsed == 1


# --- filter: repeated_segment ------------------------------------------------


def test_filter_drops_third_and_later_identical_consecutive_segments() -> None:
    raw = spaced("Bardzo dobrze.", "Bardzo dobrze.", "bardzo dobrze", "BARDZO DOBRZE!")
    kept, report = asr.filter_segments(raw)
    assert [s.start_s for s in kept] == [0.0, 3.0]
    assert drops(report, "repeated_segment") == 2
    assert report.dropped_segments == (raw[2], raw[3])


def test_filter_keeps_non_consecutive_duplicates() -> None:
    raw = spaced("Bardzo dobrze.", "Bardzo dobrze.", "Dalej.", "Bardzo dobrze.", "Bardzo dobrze.")
    kept, report = asr.filter_segments(raw)
    assert len(kept) == 5
    assert drops(report, "repeated_segment") == 0


# --- filter: empty -----------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_filter_drops_empty_segment(text: str) -> None:
    raw = [seg(text, words=())]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "empty") == 1
    assert report.dropped_segments == tuple(raw)


# --- filter: report ----------------------------------------------------------


def test_filter_report_counts_each_reason_separately() -> None:
    raw = [
        seg("Pierwsze zdanie.", 0.0, 2.0),
        seg("Napisy wykonane przez XYZ", 3.0, 5.0),
        seg("Szum.", 6.0, 8.0, no_speech_prob=0.9, avg_logprob=-1.5),
        seg("Dziękuję.", 9.0, 10.0, no_speech_prob=0.5),
        seg("   ", 11.0, 12.0, words=()),
        seg("Drugie zdanie.", 13.0, 14.0),
        seg("Drugie zdanie.", 15.0, 16.0),
        seg("Drugie zdanie.", 17.0, 18.0),
        seg("no no no no no", 19.0, 20.0),
        seg("Trzecie zdanie.", float("nan"), 22.0),
    ]
    kept, report = asr.filter_segments(raw)
    assert {r: drops(report, r) for r in ("invalid", "no_speech", "phrase")} == {
        "invalid": 1,
        "no_speech": 1,
        "phrase": 1,
    }
    assert drops(report, "phrase_in_silence") == 1
    assert drops(report, "empty") == 1
    assert drops(report, "repeated_segment") == 1
    assert report.collapsed == 1
    assert [s.text for s in kept] == [
        "Pierwsze zdanie.",
        "Drugie zdanie.",
        "Drugie zdanie.",
        "no",
    ]
    assert len(report.dropped_segments) == 6
    for dropped in (raw[1], raw[2], raw[3], raw[4], raw[7]):
        assert dropped in report.dropped_segments
    assert any(d is raw[9] for d in report.dropped_segments)


# --- sanitizing --------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(float("nan"), 2.0, id="nan_start"),
        pytest.param(0.0, float("nan"), id="nan_end"),
        pytest.param(float("inf"), float("inf"), id="inf_both"),
        pytest.param(0.0, float("inf"), id="inf_end"),
        pytest.param(float("-inf"), 1.0, id="minus_inf_start"),
        pytest.param(-0.5, 2.0, id="negative_start"),
        pytest.param(-3.0, -1.0, id="negative_both"),
    ],
)
def test_filter_drops_segment_with_invalid_times(start: float, end: float) -> None:
    raw = [seg("Zdanie.", start, end, words=())]
    kept, report = asr.filter_segments(raw)
    assert kept == []
    assert drops(report, "invalid") == 1
    assert len(report.dropped_segments) == 1
    assert report.dropped_segments[0].text == "Zdanie."


def test_filter_clamps_end_before_start_to_start() -> None:
    kept, report = asr.filter_segments([seg("Zdanie.", 5.0, 4.0, words=())])
    assert [(s.start_s, s.end_s) for s in kept] == [(5.0, 5.0)]
    assert total_dropped(report) == 0


def test_filter_clamps_out_of_order_start_to_previous_start() -> None:
    raw = [seg("Pierwsze.", 10.0, 12.0, words=()), seg("Drugie.", 8.0, 13.0, words=())]
    kept, _ = asr.filter_segments(raw)
    assert [(s.start_s, s.end_s) for s in kept] == [(10.0, 12.0), (10.0, 13.0)]


@pytest.mark.parametrize(("prob", "expected"), [(1.3, 1.0), (-0.2, 0.0), (0.0, 0.0), (1.0, 1.0)])
def test_filter_clamps_word_probability(prob: float, expected: float) -> None:
    word = Word(" słowo", 0.5, 1.0, prob)
    kept, _ = asr.filter_segments([seg("słowo", 0.0, 2.0, words=(word,))])
    assert kept[0].words is not None
    assert kept[0].words[0].prob == expected


def test_filter_clamps_word_times_into_segment() -> None:
    words = (Word(" pierwsze", 0.5, 2.5, 0.9), Word(" drugie", 3.5, 5.0, 0.9))
    kept, _ = asr.filter_segments([seg("pierwsze drugie", 1.0, 4.0, words=words)])
    assert kept[0].words is not None
    assert [(w.start_s, w.end_s) for w in kept[0].words] == [(1.0, 2.5), (3.5, 4.0)]
    assert [w.text for w in kept[0].words] == [" pierwsze", " drugie"]


def test_filter_normalizes_text_to_nfc_and_strips() -> None:
    nfd = unicodedata.normalize("NFD", "Zażółć gęślą jaźń.")
    kept, _ = asr.filter_segments([seg(f"  {nfd} \n", words=())])
    assert kept[0].text == "Zażółć gęślą jaźń."
    assert unicodedata.is_normalized("NFC", kept[0].text)


# Hypothesis: whatever the engine yields, the filter output passes the repository checks.

_TEXTS = st.sampled_from(
    [
        "",
        "  ",
        "Zdanie.",
        "Drugie zdanie.",
        "tak tak tak tak tak",
        "Napisy wykonane przez XYZ",
        "Dziękuję za uwagę.",
        unicodedata.normalize("NFD", " Zażółć gęślą jaźń "),
    ]
)
_TIMES = st.one_of(
    st.floats(min_value=-10.0, max_value=1e5),
    st.sampled_from([math.nan, math.inf, -math.inf]),
)
_PROBS = st.floats(allow_nan=True, allow_infinity=True)


@st.composite
def _raw_segments(draw: st.DrawFn) -> list[asr.RawSegment]:
    out = []
    for _ in range(draw(st.integers(0, 8))):
        text = draw(_TEXTS)
        words = tuple(
            Word(f" {tok}", draw(_TIMES), draw(_TIMES), draw(_PROBS))
            for tok in (text.split() if draw(st.booleans()) else [])
        )
        out.append(
            asr.RawSegment(
                start_s=draw(_TIMES),
                end_s=draw(_TIMES),
                text=text,
                words=words,
                avg_logprob=draw(st.floats(-5.0, 0.0)),
                no_speech_prob=draw(st.floats(0.0, 1.0)),
            )
        )
    return out


@settings(max_examples=300, suppress_health_check=[HealthCheck.too_slow])
@given(raw=_raw_segments())
def test_filter_output_always_passes_repository_validation(raw: Sequence[asr.RawSegment]) -> None:
    kept, report = asr.filter_segments(raw)
    repo._validate(kept)
    assert len(kept) + total_dropped(report) == len(raw)
    assert len(report.dropped_segments) == total_dropped(report)
    for s in kept:
        assert s.text
        assert s.text == s.text.strip()
        assert unicodedata.is_normalized("NFC", s.text)
        for w in s.words or ():
            assert s.start_s <= w.start_s <= w.end_s <= s.end_s
            assert math.isfinite(w.prob)


# --- transcribe --------------------------------------------------------------


def test_transcribe_returns_filtered_segments_and_report() -> None:
    script = spaced("Pierwsze zdanie.", "Napisy wykonane przez XYZ", "Drugie zdanie.")
    t = asr.transcribe(FakeASR(script=script), SAMPLES, batch_size=2)
    assert isinstance(t, asr.Transcript)
    assert [s.text for s in t.segments] == ["Pierwsze zdanie.", "Drugie zdanie."]
    assert isinstance(t.segments, tuple)
    assert drops(t.report, "phrase") == 1
    assert t.batch_size == 2


def test_transcribe_sets_asr_model_to_engine_name() -> None:
    engine = FakeASR(script=spaced("Zdanie."), name="large-v3/cuda/float16")
    t = asr.transcribe(engine, SAMPLES, batch_size=2)
    assert t.asr_model == "large-v3/cuda/float16"


def test_transcribe_passes_batch_size_hotwords_and_prompt_to_engine() -> None:
    engine = FakeASR(script=spaced("Zdanie."))
    asr.transcribe(
        engine, SAMPLES, batch_size=2, hotwords="termin inny", initial_prompt="Wykład o czymś."
    )
    assert len(engine.calls) == 1
    call = engine.calls[0]
    assert (call.batch_size, call.hotwords, call.initial_prompt) == (
        2,
        "termin inny",
        "Wykład o czymś.",
    )
    assert call.samples_len == SAMPLES.size


def test_transcribe_defaults_to_no_hotwords_and_no_prompt() -> None:
    engine = FakeASR(script=spaced("Zdanie."))
    asr.transcribe(engine, SAMPLES, batch_size=1)
    assert (engine.calls[0].hotwords, engine.calls[0].initial_prompt) == (None, None)


def test_transcribe_with_no_segments_is_a_valid_silent_transcript() -> None:
    t = asr.transcribe(FakeASR(script=()), SAMPLES, batch_size=2)
    assert t.segments == ()
    assert total_dropped(t.report) == 0
    assert t.batch_size == 2
    assert t.asr_model == "fake-asr/cuda/float16"


def test_transcribe_with_everything_filtered_is_a_valid_transcript() -> None:
    t = asr.transcribe(FakeASR(script=spaced("Subskrybuj kanał!")), SAMPLES, batch_size=2)
    assert t.segments == ()
    assert drops(t.report, "phrase") == 1


# cancellation


def test_transcribe_checks_cancel_before_every_segment() -> None:
    script = spaced("Jeden.", "Dwa.", "Trzy.", "Cztery.")
    flag = CountingFlag()
    asr.transcribe(FakeASR(script=script), SAMPLES, batch_size=2, cancel=flag)
    assert flag.calls >= len(script)


@pytest.mark.parametrize("set_after", [0, 1, 2, 3])
def test_transcribe_cancel_raises_ingest_cancelled(set_after: int) -> None:
    script = spaced("Jeden.", "Dwa.", "Trzy.", "Cztery.", "Pięć.")
    engine = FakeASR(script=script)
    with pytest.raises(errors.IngestCancelled):
        asr.transcribe(engine, SAMPLES, batch_size=2, cancel=CountingFlag(set_after))
    assert engine.yielded <= set_after + 1
    assert engine.yielded < len(script)


def test_transcribe_cancel_during_retry_after_oom_raises_ingest_cancelled() -> None:
    script = spaced("Jeden.", "Dwa.", "Trzy.", "Cztery.", "Pięć.")
    engine = FakeASR(script=script, oom_at_batch_size=2, oom_after=2)
    with pytest.raises(errors.IngestCancelled):
        asr.transcribe(engine, SAMPLES, batch_size=2, cancel=CountingFlag(4))
    assert engine.yielded < 2 + len(script)


# out of memory and engine errors (ADR-0004)


def test_transcribe_halves_batch_on_oom_and_keeps_only_the_retry() -> None:
    script = spaced("Jeden.", "Dwa.", "Trzy.", "Cztery.", "Pięć.")
    engine = FakeASR(script=script, oom_at_batch_size=2, oom_after=3)
    reduced: list[int] = []
    t = asr.transcribe(engine, SAMPLES, batch_size=2, on_batch_reduced=reduced.append)
    assert reduced == [1]
    assert [c.batch_size for c in engine.calls] == [2, 1]
    assert t.batch_size == 1
    assert [s.text for s in t.segments] == ["Jeden.", "Dwa.", "Trzy.", "Cztery.", "Pięć."]


@pytest.mark.parametrize(
    ("start", "oom_at", "expected_calls", "expected_reduced"),
    [
        pytest.param(4, 2, [4, 2, 1], [2, 1], id="4_to_1"),
        pytest.param(8, 3, [8, 4, 2], [4, 2], id="8_to_2"),
        pytest.param(3, 2, [3, 1], [1], id="odd_3_to_1"),
    ],
)
def test_transcribe_halves_batch_until_it_fits(
    start: int, oom_at: int, expected_calls: list[int], expected_reduced: list[int]
) -> None:
    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=oom_at, oom_after=0)
    reduced: list[int] = []
    t = asr.transcribe(engine, SAMPLES, batch_size=start, on_batch_reduced=reduced.append)
    assert [c.batch_size for c in engine.calls] == expected_calls
    assert reduced == expected_reduced
    assert t.batch_size == expected_calls[-1]
    assert [s.text for s in t.segments] == ["Zdanie."]


def test_transcribe_retry_passes_hotwords_and_prompt_again() -> None:
    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=2, oom_after=0)
    asr.transcribe(engine, SAMPLES, batch_size=2, hotwords="termin", initial_prompt="Wstęp.")
    assert [(c.hotwords, c.initial_prompt) for c in engine.calls] == [
        ("termin", "Wstęp."),
        ("termin", "Wstęp."),
    ]


@pytest.mark.parametrize("start", [1, 2, 4])
def test_transcribe_oom_at_batch_one_on_cuda_raises_gpu_failure(start: int) -> None:
    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=1, oom_after=0)
    with pytest.raises(errors.GpuFailure):
        asr.transcribe(engine, SAMPLES, batch_size=start)
    assert engine.calls[-1].batch_size == 1


def test_transcribe_oom_at_batch_one_on_cpu_is_out_of_host_memory() -> None:
    engine = _cpu_engine(script=spaced("Zdanie."), oom_at_batch_size=1, oom_after=0)
    with pytest.raises(errors.OutOfMemory):
        asr.transcribe(engine, SAMPLES, batch_size=2)
    assert [c.batch_size for c in engine.calls] == [2, 1]


class OrtError(Exception):
    """ONNX Runtime (the VAD, always on the CPU) raises its own Exception classes."""


@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("mkl_malloc: failed to allocate memory"),
        RuntimeError("std::bad_alloc"),
        OrtError("bad allocation"),
        OrtError("Failed to allocate memory for requested buffer of size 1024"),
    ],
    ids=["mkl", "bad_alloc", "msvc", "vad"],
)
def test_transcribe_host_allocation_error_is_out_of_memory(device: str, error: Exception) -> None:
    engine = FakeASR(script=spaced("Jeden."), error=error)
    engine.device = device  # type: ignore[assignment]
    with pytest.raises(errors.OutOfMemory):
        asr.transcribe(engine, SAMPLES, batch_size=1)


def test_transcribe_other_runtime_error_on_cuda_raises_gpu_failure_without_retry() -> None:
    engine = FakeASR(
        script=spaced("Jeden.", "Dwa."), error=RuntimeError("CUDA error: unknown"), error_after=1
    )
    reduced: list[int] = []
    with pytest.raises(errors.GpuFailure):
        asr.transcribe(engine, SAMPLES, batch_size=2, on_batch_reduced=reduced.append)
    assert len(engine.calls) == 1
    assert reduced == []


def test_transcribe_other_runtime_error_on_cpu_raises_asr_failed() -> None:
    engine = _cpu_engine(script=spaced("Jeden."), error=RuntimeError("bad input"))
    with pytest.raises(errors.AsrFailed) as info:
        asr.transcribe(engine, SAMPLES, batch_size=2)
    assert not isinstance(info.value, errors.GpuFailure)
    assert len(engine.calls) == 1


# is_out_of_memory


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError(CUDA_OOM_MESSAGE),
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        RuntimeError("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED"),
        RuntimeError("cuDNN failed with status CUDNN_STATUS_ALLOC_FAILED"),
        RuntimeError("CUDA failed with error cudaErrorMemoryAllocation"),
    ],
    ids=["ctranslate2_cuda", "cuda_alloc", "cublas_alloc", "cudnn_alloc", "cuda_alloc_enum"],
)
def test_is_out_of_memory_true_for_oom_errors(exc: BaseException) -> None:
    assert asr.is_out_of_memory(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("cuDNN failure"),
        ValueError("out of memory"),
        OSError("out of memory"),
        KeyboardInterrupt(),
        MemoryError("out of memory"),
    ],
    ids=["illegal_access", "cudnn", "value_error", "os_error", "keyboard_interrupt", "host_memory"],
)
def test_is_out_of_memory_false_for_other_errors(exc: BaseException) -> None:
    assert asr.is_out_of_memory(exc) is False


@pytest.mark.parametrize(
    "text",
    ["Tłumaczenie maszynowe to ważna dziedzina.", "Napisy na slajdach są za małe."],
)
def test_filter_keeps_sentence_starting_with_credit_label_without_colon(text: str) -> None:
    raw = [asr.RawSegment(0.0, 2.0, text, (), -0.2, 0.05)]
    kept, report = asr.filter_segments(raw)
    assert [k.text for k in kept] == [text]
    assert report.dropped == {}


# --- review findings (M2 S6) -----------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize(
    "error",
    [ValueError("bad input"), IndexError("out of range"), KeyError("x"), Exception("ort fail")],
    ids=["value", "index", "key", "plain"],
)
def test_transcribe_other_engine_errors_fail_only_the_recording(
    device: str, error: Exception
) -> None:
    engine = FakeASR(script=list(spaced("Jeden.", "Dwa.")), error=error, error_after=1)
    engine.device = device  # type: ignore[assignment]
    with pytest.raises(errors.AsrFailed):
        asr.transcribe(engine, np.zeros(16_000, dtype=np.float32), batch_size=2)


def test_transcribe_host_memory_error_is_out_of_memory_without_retry() -> None:
    engine = FakeASR(script=list(spaced("Jeden.")), error=MemoryError(), error_after=0)
    with pytest.raises(errors.OutOfMemory):
        asr.transcribe(engine, np.zeros(16_000, dtype=np.float32), batch_size=4)
    assert [c.batch_size for c in engine.calls] == [4]


def test_transcribe_closes_engine_generator_on_cancel() -> None:
    engine = FakeASR(script=list(spaced("Jeden.", "Dwa.", "Trzy.")))
    flag = threading.Event()
    calls = {"n": 0}

    class Flag:
        def is_set(self) -> bool:
            calls["n"] += 1
            return calls["n"] > 1

    with pytest.raises(errors.IngestCancelled):
        asr.transcribe(engine, np.zeros(16_000, dtype=np.float32), batch_size=1, cancel=Flag())
    assert engine.closed == 1
    assert not flag.is_set()


def test_transcribe_closes_engine_generator_after_each_oom_attempt() -> None:
    engine = FakeASR(script=list(spaced("Jeden.", "Dwa.")), oom_at_batch_size=2, oom_after=1)
    asr.transcribe(engine, np.zeros(16_000, dtype=np.float32), batch_size=4)
    assert engine.closed == len(engine.calls) == 3


@pytest.mark.parametrize(
    "text",
    [
        "Dziękuję za obejrzenie, w następnym nagraniu omówimy całki oznaczone i ich zastosowania.",
        "Napisy: w tym slajdzie widzimy napisy w dwóch językach obok siebie.",
    ],
)
def test_filter_keeps_long_segment_starting_with_a_credit_phrase(text: str) -> None:
    kept, report = asr.filter_segments([seg(text, start=0.0, end=20.0)])
    assert [k.text for k in kept] == [text]
    assert report.dropped == {}


def test_filter_report_keeps_collapsed_segments_for_measurement() -> None:
    raw = seg("to jest to jest to jest to jest test", start=0.0, end=9.0)
    _, report = asr.filter_segments([raw])
    assert report.collapsed == 1
    assert report.collapsed_segments == (raw,)


# --- transcribe_parts (ADR-0032, M2 S8a) --------------------------------------------------------


def part(start_s: float, *, last: bool = False, seconds: float = 1.0) -> audio.AudioPart:
    """A silent part; its length identifies it in `FakeASR.calls`."""
    samples = np.zeros(round(seconds * audio.SAMPLE_RATE), dtype=np.float32)
    return audio.AudioPart(samples=samples, start_s=start_s, last=last)


def three_parts() -> Iterator[audio.AudioPart]:
    """Parts of 1, 2 and 3 s at 0, 10 and 20 s (so each one is recognizable by its length)."""
    yield part(0.0, seconds=1.0)
    yield part(10.0, seconds=2.0)
    yield part(20.0, seconds=3.0, last=True)


def _call_seconds(engine: FakeASR) -> list[float]:
    return [c.samples_len / audio.SAMPLE_RATE for c in engine.calls]


def test_transcribe_parts_shifts_segment_times_by_part_start() -> None:
    engine = FakeASR(scripts=[spaced("Jeden.", "Dwa."), spaced("Trzy."), spaced("Cztery.")])
    t = asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert [s.text for s in t.segments] == ["Jeden.", "Dwa.", "Trzy.", "Cztery."]
    assert [(s.start_s, s.end_s) for s in t.segments] == [
        (0.0, 2.0),
        (3.0, 5.0),
        (10.0, 12.0),
        (20.0, 22.0),
    ]
    assert _call_seconds(engine) == [1.0, 2.0, 3.0]


def test_transcribe_parts_shifts_word_times_by_part_start() -> None:
    second = [seg("drugie zdanie", 1.0, 3.0)]
    engine = FakeASR(scripts=[spaced("Pierwsze."), second])
    t = asr.transcribe_parts(engine, [part(0.0), part(100.5, last=True)], batch_size=2)
    words = t.segments[1].words
    assert words is not None
    assert [w.text for w in words] == [" drugie", " zdanie"]
    assert [w.start_s for w in words] == pytest.approx([101.5, 102.5])
    assert [w.end_s for w in words] == pytest.approx([102.5, 103.5])
    assert [w.prob for w in words] == [0.9, 0.9]


def test_transcribe_parts_single_part_at_zero_equals_transcribe() -> None:
    script = [
        *spaced("Pierwsze zdanie.", "Napisy wykonane przez XYZ", "tak tak tak tak tak"),
        seg("Koniec.", 12.0, 13.0),
    ]
    whole = asr.transcribe(FakeASR(script=script), SAMPLES, batch_size=2)
    parts = [part(0.0, last=True)]
    assert asr.transcribe_parts(FakeASR(script=script), parts, batch_size=2) == whole


def test_transcribe_parts_passes_hotwords_and_prompt_for_every_part() -> None:
    engine = FakeASR(scripts=[spaced("Jeden."), spaced("Dwa."), spaced("Trzy.")])
    asr.transcribe_parts(
        engine, three_parts(), batch_size=2, hotwords="termin", initial_prompt="Wstęp."
    )
    assert [(c.batch_size, c.hotwords, c.initial_prompt) for c in engine.calls] == [
        (2, "termin", "Wstęp.")
    ] * 3


def test_transcribe_parts_batch_size_below_one_is_value_error() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        asr.transcribe_parts(FakeASR(), [part(0.0, last=True)], batch_size=0)


# filter over all parts


def test_transcribe_parts_repeated_segment_rule_works_across_a_cut() -> None:
    engine = FakeASR(
        scripts=[
            spaced("Wstęp.", "Bardzo dobrze.", "Bardzo dobrze."),
            spaced("Bardzo dobrze.", "Dalej."),
        ]
    )
    t = asr.transcribe_parts(engine, [part(0.0), part(10.0, last=True)], batch_size=2)
    assert [s.text for s in t.segments] == ["Wstęp.", "Bardzo dobrze.", "Bardzo dobrze.", "Dalej."]
    assert t.segments[-1].start_s == 13.0
    assert drops(t.report, "repeated_segment") == 1


def test_transcribe_parts_report_covers_all_parts() -> None:
    engine = FakeASR(
        scripts=[
            spaced("Napisy wykonane przez XYZ", "Jeden."),
            spaced("tak tak tak tak tak", "Subskrybuj kanał!"),
            [seg("Szum.", no_speech_prob=0.9, avg_logprob=-1.5), seg("no no no no no", 3.0)],
        ]
    )
    t = asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert t.report.dropped == {"phrase": 2, "no_speech": 1}
    assert t.report.collapsed == 2
    assert len(t.report.dropped_segments) == 3
    assert len(t.report.collapsed_segments) == 2


def test_transcribe_parts_segment_past_the_cut_keeps_starts_non_decreasing() -> None:
    # The engine may place a segment after the end of its part; the next part starts earlier.
    engine = FakeASR(scripts=[[seg("Pierwsze.", 11.5, 12.5)], [seg("Drugie.", 0.5, 4.0)]])
    t = asr.transcribe_parts(engine, [part(0.0), part(10.0, last=True)], batch_size=2)
    assert [(s.start_s, s.end_s) for s in t.segments] == [(11.5, 12.5), (11.5, 14.0)]
    repo._validate(list(t.segments))


def test_transcribe_parts_without_parts_is_an_empty_transcript() -> None:
    engine = FakeASR(script=spaced("Zdanie."))
    t = asr.transcribe_parts(engine, iter(()), batch_size=2)
    assert t == asr.Transcript((), asr.FilterReport({}, 0, (), ()), 2, engine.name)
    assert engine.calls == []


def test_transcribe_parts_silent_parts_give_an_empty_transcript() -> None:
    engine = FakeASR(scripts=[(), (), ()])
    t = asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert t.segments == ()
    assert total_dropped(t.report) == 0
    assert len(engine.calls) == 3


def test_transcribe_parts_silent_part_between_speech_keeps_later_times() -> None:
    engine = FakeASR(scripts=[spaced("Jeden."), (), spaced("Trzy.")])
    t = asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert [(s.text, s.start_s) for s in t.segments] == [("Jeden.", 0.0), ("Trzy.", 20.0)]


# out of memory and engine errors


def test_transcribe_parts_oom_restarts_only_the_current_part() -> None:
    second = spaced("Drugie.", "Trzecie.")
    engine = FakeASR(
        scripts=[spaced("Pierwsze."), second, second, spaced("Czwarte.")],
        oom_at_batch_size=4,
        oom_after=1,
        oom_from_call=1,
    )
    reduced: list[int] = []
    t = asr.transcribe_parts(engine, three_parts(), batch_size=4, on_batch_reduced=reduced.append)
    assert [(c.samples_len // 16_000, c.batch_size) for c in engine.calls] == [
        (1, 4),
        (2, 4),
        (2, 2),
        (3, 2),  # the smaller batch stays for the following parts
    ]
    assert reduced == [2]
    assert t.batch_size == 2
    assert [(s.text, s.start_s) for s in t.segments] == [
        ("Pierwsze.", 0.0),
        ("Drugie.", 10.0),
        ("Trzecie.", 13.0),
        ("Czwarte.", 20.0),
    ]


def test_transcribe_parts_reports_every_batch_step_once() -> None:
    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=2, oom_from_call=1)
    reduced: list[int] = []
    t = asr.transcribe_parts(engine, three_parts(), batch_size=4, on_batch_reduced=reduced.append)
    assert [c.batch_size for c in engine.calls] == [4, 4, 2, 1, 1]
    assert reduced == [2, 1]
    assert t.batch_size == 1


@pytest.mark.parametrize(
    ("device", "error", "expected"),
    [
        pytest.param("cuda", RuntimeError("CUDA error"), errors.GpuFailure, id="cuda_runtime"),
        pytest.param("cpu", RuntimeError("bad input"), errors.AsrFailed, id="cpu_runtime"),
        pytest.param("cuda", ValueError("bad input"), errors.AsrFailed, id="value_error"),
        pytest.param("cuda", OSError("engine io"), errors.AsrFailed, id="engine_os_error"),
        pytest.param("cuda", MemoryError(), errors.OutOfMemory, id="host_memory"),
    ],
)
def test_transcribe_parts_engine_error_in_a_later_part_is_mapped(
    device: str, error: Exception, expected: type[Exception]
) -> None:
    engine = FakeASR(script=spaced("Zdanie."), error=error, error_from_call=1)
    engine.device = device  # type: ignore[assignment]
    with pytest.raises(errors.ArdError) as info:
        asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert type(info.value) is expected
    assert len(engine.calls) == 2


def test_transcribe_parts_oom_at_batch_one_in_a_later_part_is_gpu_failure() -> None:
    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=1, oom_from_call=1)
    with pytest.raises(errors.GpuFailure):
        asr.transcribe_parts(engine, three_parts(), batch_size=2)
    assert [c.batch_size for c in engine.calls] == [2, 2, 1]


def test_transcribe_parts_cancel_in_a_later_part_raises_and_closes_the_engine() -> None:
    engine = FakeASR(script=spaced("Jeden.", "Dwa.", "Trzy."))
    flag = CountingFlag(set_after=5)  # at least one check per segment: set inside the second part
    with pytest.raises(errors.IngestCancelled):
        asr.transcribe_parts(engine, three_parts(), batch_size=2, cancel=flag)
    assert len(engine.calls) == 2
    assert 3 < engine.yielded < 6
    assert engine.closed == 2


# errors of the parts iterator


@pytest.mark.parametrize("parts_before", [0, 1])
@pytest.mark.parametrize(
    "error",
    [
        errors.IngestCancelled("cancelled"),
        errors.InsufficientMemory("too little", needed_mb=900, available_mb=800),
        errors.AudioDecodeFailed("damaged"),
        OSError("disk gone"),
        RuntimeError(CUDA_OOM_MESSAGE),
    ],
    ids=["cancelled", "memory", "decode", "os_error", "runtime_with_oom_text"],
)
def test_transcribe_parts_iterator_error_passes_unchanged(
    error: Exception, parts_before: int
) -> None:
    def parts() -> Iterator[audio.AudioPart]:
        for i in range(parts_before):
            yield part(10.0 * i)
        raise error

    engine = FakeASR(script=spaced("Zdanie."))
    reduced: list[int] = []
    with pytest.raises(type(error)) as info:
        asr.transcribe_parts(engine, parts(), batch_size=4, on_batch_reduced=reduced.append)
    assert info.value is error
    assert len(engine.calls) == parts_before
    assert reduced == []


# memory


@pytest.mark.parametrize("oom", [False, True], ids=["no_retry", "after_oom_retry"])
def test_transcribe_parts_drops_samples_before_requesting_the_next_part(oom: bool) -> None:
    alive_at_next_request: list[bool] = []

    def parts() -> Iterator[audio.AudioPart]:
        for i in range(3):
            current = part(10.0 * i, last=i == 2)
            ref = weakref.ref(current.samples)
            yield current
            del current  # from here only transcribe_parts could keep the samples alive
            gc.collect()
            alive_at_next_request.append(ref() is not None)

    engine = FakeASR(script=spaced("Zdanie."), oom_at_batch_size=4 if oom else None)
    asr.transcribe_parts(engine, parts(), batch_size=4)
    assert alive_at_next_request == [False, False, False]


@pytest.mark.parametrize("kind", ["gpu", "memory", "other", "cancel"])
def test_transcribe_parts_kept_error_holds_no_audio(kind: str) -> None:
    raised: dict[str, BaseException | None] = {
        "gpu": RuntimeError("device lost"),
        "memory": MemoryError(),
        "other": ValueError("bad input"),
        "cancel": None,
    }
    refs: list[weakref.ref[np.ndarray]] = []

    def parts() -> Iterator[audio.AudioPart]:
        handed_over = [part(0.0, last=True)]
        refs.append(weakref.ref(handed_over[0].samples))
        yield handed_over.pop()  # the generator itself must not keep the part

    engine = FakeASR(script=spaced("Zdanie."), error=raised[kind], error_after=0)
    cancel = CountingFlag(0) if kind == "cancel" else None
    with pytest.raises(errors.IngestError) as info:
        asr.transcribe_parts(engine, parts(), batch_size=1, cancel=cancel)
    gc.collect()
    assert info.value.__traceback__ is not None  # the error is still held
    assert refs[0]() is None


# progress (stage A, LLD §6.5)


def test_transcribe_parts_on_progress_gets_segment_ends_in_the_recordings_time() -> None:
    engine = FakeASR(script=spaced("Jeden.", "Dwa."))  # ends at 2 s and 5 s in every part
    ends: list[float] = []
    asr.transcribe_parts(
        engine, [part(0.0), part(10.0, last=True)], batch_size=2, on_progress=ends.append
    )
    assert ends == pytest.approx([2.0, 5.0, 12.0, 15.0])


def test_transcribe_parts_on_progress_comes_while_the_engine_runs() -> None:
    engine = FakeASR(script=spaced("Jeden.", "Dwa.", "Trzy."))
    yielded: list[int] = []
    asr.transcribe_parts(
        engine,
        [part(0.0, last=True)],
        batch_size=2,
        on_progress=lambda _: yielded.append(engine.yielded),
    )
    assert yielded == [1, 2, 3]


def test_transcribe_parts_on_progress_skips_non_finite_ends() -> None:
    script = [
        seg("Jeden.", 0.0, 1.0),
        seg("Dwa.", 1.0, math.nan, words=()),
        seg("Trzy.", 2.0, math.inf, words=()),
        seg("Cztery.", 3.0, 4.0),
    ]
    ends: list[float] = []
    asr.transcribe_parts(
        FakeASR(script=script),
        [part(10.0, last=True)],
        batch_size=2,
        on_progress=ends.append,
    )
    assert ends == pytest.approx([11.0, 14.0])


def test_transcribe_parts_on_progress_starts_the_part_again_after_oom() -> None:
    engine = FakeASR(script=spaced("Jeden.", "Dwa."), oom_at_batch_size=4, oom_after=1)
    ends: list[float] = []
    asr.transcribe_parts(engine, [part(10.0, last=True)], batch_size=4, on_progress=ends.append)
    assert ends == pytest.approx([12.0, 12.0, 15.0])


def test_transcribe_parts_error_of_on_progress_is_not_an_engine_error() -> None:
    def broken(_: float) -> None:
        raise KeyError("queue")

    with pytest.raises(KeyError):
        asr.transcribe_parts(
            FakeASR(script=spaced("Jeden.")),
            [part(0.0, last=True)],
            batch_size=2,
            on_progress=broken,
        )


def test_whisper_engine_without_the_vad_model_does_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Loaded lazily it would fail every recording of the stage instead (LLD §6.4).
    from faster_whisper import vad

    def missing() -> None:
        raise OrtError("Load model from silero_vad_v6.onnx failed. File doesn't exist")

    monkeypatch.setattr(vad, "get_vad_model", missing)
    for name in ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json"):
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(errors.ModelInitFailed, match="VAD"):
        asr.WhisperEngine(tmp_path, device="cpu", compute_type="int8", label="large-v3")
