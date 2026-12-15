"""Script guidance: passages of the session script and their alignment (LLD §6.2, ADR-0038).

The script is untrusted input (R16): pages and characters are capped. `align` is a pure
function; the second ASR pass that uses it is in the pipeline (S17).
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ard.core.errors import IngestCancelled
from ard.core.paths import RelPath

if TYPE_CHECKING:
    from ard.core.text.lemma import Lemmatizer
    from ard.ingest.asr import CancelFlag

__all__ = [
    "BACK_COST",
    "JUMP_COST",
    "MAX_BYTES",
    "MAX_CHARS",
    "MAX_PAGES",
    "MAX_TERMS",
    "MIN_MATCH",
    "NONE_COST",
    "OCR_WEIGHT",
    "PASSAGE_WORDS",
    "RARE_ZIPF",
    "SHORT_LINE_WORDS",
    "STEP_COST",
    "WINDOW_S",
    "Passage",
    "SessionScript",
    "align",
    "clean_pages",
    "passage_terms",
    "read_script",
    "split_passages",
]

PASSAGE_WORDS = 150  # target length of a passage
MAX_BYTES = 200_000_000  # untrusted script (R16): a larger file is not read
MAX_PAGES = 500  # untrusted PDF (R16): pages read at most
MAX_CHARS = 2_000_000  # untrusted script: characters kept at most
MAX_TERMS = 30  # terms kept per passage
SHORT_LINE_WORDS = 5  # a line this short without a sentence end: digits ignored
RARE_ZIPF = 3.5  # wordfreq zipf_frequency("pl") below this: a rare word
WINDOW_S = 30.0  # pass-1 transcript compared in windows of about this length
OCR_WEIGHT = 2.0  # slide text weighs this much more than speech (ADR-0039)
MIN_MATCH = 0.1  # the score of a window in a no-passage state; tuned in S18
STEP_COST = 0.02  # moving one or two passages forward
JUMP_COST = 0.15  # moving further forward
BACK_COST = 0.3  # moving back
NONE_COST = 0.05  # entering or leaving "no passage"


@dataclass(frozen=True)
class Passage:
    index: int  # order in the script, from 0
    page: int  # page of its first sentence, from 1 (TXT: 1)
    text: str  # as in the script, whitespace collapsed to single spaces
    terms: tuple[str, ...]  # rare words, names and acronyms of the passage, rarest first


@dataclass(frozen=True)
class SessionScript:
    rel_path: RelPath
    sha256: str  # of the file bytes
    passages: tuple[Passage, ...]
    warnings: tuple[str, ...]  # English log lines: no text (a scan), pages or text capped


_LINE_DIGITS = re.compile(r"\d+")
_PARAGRAPH = re.compile(r"\n[ \t\r\f\v]*\n")
_TERMINATORS = (".", "?", "!", "…")
_SOFT_HYPHENS = ("\x02", "\u00ad")  # pdfium reports a hyphen at a line break as one of these
_EDGE_PUNCTUATION = "\"'„”“«»\u201a\u2018\u2019()[]{}<>.,;:!?…\u2013—-/\\*"


def clean_pages(pages: Sequence[str]) -> list[str]:
    """One cleaned text per page: running headers and footers dropped, lines of a paragraph
    joined (hyphenated words rejoined), paragraph breaks kept as an empty line."""
    split = [_lines(page) for page in pages]
    repeated: set[str] = set()
    if len(split) >= 3:
        seen = Counter(key for lines in split for key in {_key(line) for line in lines} if key)
        repeated = {key for key, count in seen.items() if count >= len(split) / 2}
    return [_join([line for line in lines if _key(line) not in repeated]) for lines in split]


def _lines(page: str) -> list[str]:
    """Lines without control characters; a PDF soft hyphen at a line end becomes "-"."""
    lines = []
    for line in page.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = line.rstrip()
        if stripped.endswith(_SOFT_HYPHENS):
            stripped = stripped[:-1] + "-"
        lines.append("".join(ch for ch in stripped if _printable(ch)))
    return lines


def _printable(ch: str) -> bool:
    return ch == "\t" or not unicodedata.category(ch).startswith("C")


def _key(line: str) -> str:
    """Whitespace collapsed; in a short line that is not a sentence (a page number, "Strona 2
    z 3") digits do not count, any other line must repeat exactly."""
    words = line.split()
    joined = " ".join(words)
    if len(words) <= SHORT_LINE_WORDS and not joined.endswith(_TERMINATORS):
        return _LINE_DIGITS.sub("#", joined)
    return joined


def _join(lines: list[str]) -> str:
    paragraphs: list[str] = []
    current = ""
    for raw in lines:
        line = " ".join(raw.split())
        if not line:
            if current:
                paragraphs.append(current)
            current = ""
        elif not current:
            current = line
        elif current.endswith("-") and len(current) > 1 and current[-2].isalpha():
            if line[0].islower():
                current = current[:-1] + line  # a word hyphenated at the line end
            else:
                current += line  # a hyphenated name: "Doliwo-" + "Dobrowolski"
        else:
            current += " " + line
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)


def split_passages(pages: Sequence[str]) -> list[tuple[int, str]]:
    """`(page, text)` of every passage: cut only at sentence ends, closed at a paragraph break
    (a page end is one) after 60 % of `PASSAGE_WORDS`, or after `PASSAGE_WORDS`."""
    target = PASSAGE_WORDS
    passages: list[tuple[int, str]] = []
    current: list[str] = []
    first_page = 0

    def close() -> None:
        nonlocal current
        if current:
            passages.append((first_page, " ".join(current)))
        current = []

    for page, sentence, paragraph_end in _sentences(pages):
        if len(sentence) > target:
            close()
            first_page, current = page, sentence
            close()
            continue
        if not current:
            first_page = page
        current = current + sentence
        if len(current) >= target or (paragraph_end and len(current) >= 0.6 * target):
            close()
    close()
    return passages


def _sentences(pages: Sequence[str]) -> list[tuple[int, list[str], bool]]:
    """`(page, words, ends a paragraph)` of every sentence; a paragraph's end also ends one."""
    found: list[tuple[int, list[str], bool]] = []
    for number, page in enumerate(pages, start=1):
        for paragraph in _PARAGRAPH.split(page.replace("\r\n", "\n")):
            words = paragraph.split()
            start = 0
            for i, word in enumerate(words):
                last = i == len(words) - 1
                if last or (word.endswith(_TERMINATORS) and _opens(words[i + 1])):
                    found.append((number, words[start : i + 1], last))
                    start = i + 1
    return found


def _opens(word: str) -> bool:
    first = word.lstrip(_EDGE_PUNCTUATION)[:1]
    return first.isupper() or first.isdigit()


def passage_terms(text: str) -> tuple[str, ...]:
    """Rare words, names (capitalized inside a sentence), acronyms and words with digits."""
    from wordfreq import zipf_frequency

    found: dict[str, tuple[float, int]] = {}
    previous = ""
    for position, token in enumerate(text.split()):
        word = token.strip(_EDGE_PUNCTUATION)
        at_start = position == 0 or previous.endswith(_TERMINATORS)
        previous = token
        if len(word) < 3 or word in found or not all(map(_printable, word)) or "\ufffd" in word:
            continue
        zipf = zipf_frequency(word.lower(), "pl")
        capitals = sum(ch.isupper() for ch in word)
        if (
            zipf < RARE_ZIPF
            or capitals >= 2
            or any(ch.isdigit() for ch in word)
            or (word[0].isupper() and not at_start)
        ):
            found[word] = (zipf, position)
    ordered = sorted(found, key=lambda w: found[w])
    return tuple(ordered[:MAX_TERMS])


def read_script(path: Path, rel_path: RelPath) -> SessionScript:
    """Passages of a PDF or TXT session script. Raises `ValueError` for another suffix,
    `OSError` or `pypdfium2.PdfiumError` for an unreadable file."""
    suffix = path.suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise ValueError(f"unsupported session script type: {path.suffix or path.name}")
    warnings: list[str] = []
    size = path.stat().st_size
    if size > MAX_BYTES:
        warnings.append(f"the session script has {size} bytes, over {MAX_BYTES}; it is not used")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return SessionScript(rel_path, digest, (), tuple(warnings))
    data = path.read_bytes()
    pages = [_decode(data, warnings)] if suffix == ".txt" else _pdf_pages(data, warnings)
    pages = _capped(pages, warnings)
    passages = tuple(
        Passage(index=i, page=page, text=text, terms=passage_terms(text))
        for i, (page, text) in enumerate(split_passages(clean_pages(pages)))
    )
    if not passages:
        warnings.append("the session script holds no text (a scan?); it is not used")
    return SessionScript(rel_path, hashlib.sha256(data).hexdigest(), passages, tuple(warnings))


def _decode(data: bytes, warnings: list[str]) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append("the session script is not UTF-8; it is read as Windows-1250")
        return data.decode("cp1250", errors="replace")


def _pdf_pages(data: bytes, warnings: list[str]) -> list[str]:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(data)
    try:
        count = len(document)
        if count > MAX_PAGES:
            warnings.append(f"the session script has {count} pages; only {MAX_PAGES} are read")
        pages = []
        chars = 0
        for index in range(min(count, MAX_PAGES)):
            if chars > MAX_CHARS:
                break  # `_capped` cuts the text and warns
            page = document[index]
            try:
                textpage = page.get_textpage()
                try:
                    pages.append(textpage.get_text_range())
                    chars += len(pages[-1])
                finally:
                    textpage.close()
            finally:
                page.close()
        return pages
    finally:
        document.close()


def _capped(pages: list[str], warnings: list[str]) -> list[str]:
    left = MAX_CHARS
    kept: list[str] = []
    for page in pages:
        if len(page) > left:
            kept.append(page[:left])
            warnings.append(f"the session script is longer than {MAX_CHARS} characters; cut")
            break
        kept.append(page)
        left -= len(page)
    return kept


def align(
    windows: Sequence[str],
    script: SessionScript,
    lemmatizer: Lemmatizer,
    *,
    ocr: Sequence[str] | None = None,
    after: int | None = None,
    cancel: CancelFlag | None = None,
) -> list[int | None]:
    """The passage each window talks about, or `None` (LLD §6.2: TF-IDF cosine over lemma
    features, Viterbi over passage and no-passage states with the transition costs)."""
    if ocr is not None and len(ocr) != len(windows):
        raise ValueError(f"ocr has {len(ocr)} entries for {len(windows)} windows")
    n = len(script.passages)
    if after is not None and not 0 <= after < n:
        raise ValueError(f"after={after} is not a passage of the script")
    if not windows:
        return []
    if n == 0:
        return [None] * len(windows)
    bags = [_features(p.text, lemmatizer) for p in script.passages]
    frequency = Counter(f for bag in bags for f in set(bag))
    idf = {f: math.log((1 + n) / (1 + frequency[f])) + 1 for f in sorted(frequency)}
    column = {f: i for i, f in enumerate(idf)}
    weights = np.array(list(idf.values()))

    def vector(text: str | Counter[str]) -> np.ndarray:
        bag = _features(text, lemmatizer) if isinstance(text, str) else text
        v = np.zeros(len(column))
        for feature, count in bag.items():
            if feature in column:
                v[column[feature]] = count
        v *= weights
        norm = float(np.linalg.norm(v))
        return v / norm if norm else v

    passages = np.array([vector(bag) for bag in bags])
    scores = np.empty((len(windows), n))
    for i, text in enumerate(windows):
        if cancel is not None and cancel.is_set():
            raise IngestCancelled("cancelled while aligning the session script")
        speech = np.round(passages @ vector(text), 12)
        slide = ocr[i] if ocr is not None else ""
        if slide.strip():
            shown = np.round(passages @ vector(slide), 12)
            speech = (speech + OCR_WEIGHT * shown) / (1 + OCR_WEIGHT)
        scores[i] = speech  # rounded so that equal texts tie exactly
    return _viterbi(scores, after)


def _features(text: str, lemmatizer: Lemmatizer) -> Counter[str]:
    bag: Counter[str] = Counter()
    for word in lemmatizer.analyse(text):
        if len(word[0]) >= 3:
            bag.update(word[1:] or word[:1])
    return bag


def _first_max_from_left(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per position: the maximum of `values[: i + 1]` and the lowest index that reaches it."""
    running = np.maximum.accumulate(values)
    previous = np.concatenate([[-np.inf], running[:-1]])
    return running, np.maximum.accumulate(np.where(values > previous, np.arange(len(values)), 0))


def _first_max_from_right(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per position: the maximum of `values[i:]` and the lowest index that reaches it."""
    flipped = values[::-1]
    running = np.maximum.accumulate(flipped)
    previous = np.concatenate([[-np.inf], running[:-1]])
    reached = np.maximum.accumulate(np.where(flipped >= previous, np.arange(len(values)), 0))
    return running[::-1], (len(values) - 1 - reached)[::-1]


def _sources(group: np.ndarray, extra: float, offset: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """For every target passage b: the best source in `group` (passage or no-passage states
    numbered from `offset`) for each kind of move, as (value, source state)."""
    n = len(group)
    rows = np.arange(n)
    found = [(group + -(0.0 + extra), rows + offset)]
    for step in (1, 2):
        value = np.full(n, -np.inf)
        value[step:] = (group + -(STEP_COST + extra))[: n - step]
        found.append((value, rows - step + offset))
    best, at = _first_max_from_left(group + -(JUMP_COST + extra))
    value, source = np.full(n, -np.inf), np.zeros(n, dtype=np.int64)
    value[3:], source[3:] = best[: n - 3], at[: n - 3] + offset
    found.append((value, source))
    best, at = _first_max_from_right(group + -(BACK_COST + extra))
    value, source = np.full(n, -np.inf), np.zeros(n, dtype=np.int64)
    value[: n - 1], source[: n - 1] = best[1:], at[1:] + offset
    found.append((value, source))
    return found


def _viterbi(scores: np.ndarray, after: int | None) -> list[int | None]:
    """The best path over the states passage i (0..n-1), no passage after i (n..2n-1) and no
    passage yet (2n), in O(n) per window: a move costs only by its kind (stay, one or two
    forward, further forward, back), so the best source of each kind is a running maximum.
    A tie goes to the lowest source state: the lower passage first, then no passage."""
    count, n = scores.shape
    size = 2 * n + 1
    rows = np.arange(n)
    no_passage = np.full(n + 1, MIN_MATCH)
    value = np.full(size, -np.inf)
    if after is None:
        value[:n] = 0.0
        value[2 * n] = 0.0
    else:
        value[:n] = [-_move(after, b) for b in range(n)]
        value[n + after] = -NONE_COST
    value = value + np.concatenate([scores[0], no_passage])
    back = np.zeros((count, size), dtype=np.int64)
    for i in range(1, count):
        found = _sources(value[:n], 0.0, 0) + _sources(value[n : 2 * n], NONE_COST, n)
        found.append((np.full(n, value[2 * n] + -NONE_COST), np.full(n, 2 * n)))
        values = np.stack([v for v, _ in found])
        sources = np.stack([s for _, s in found])
        new = np.empty(size)
        new[:n] = values.max(axis=0)
        back[i, :n] = np.where(values == new[:n], sources, size).min(axis=0)
        enter = value[:n] + -NONE_COST  # no passage after b: entered from passage b ...
        stay = value[n : 2 * n] + 0.0  # ... or kept
        new[n : 2 * n] = np.maximum(enter, stay)
        back[i, n : 2 * n] = np.where(enter >= stay, rows, rows + n)
        new[2 * n] = value[2 * n] + 0.0
        back[i, 2 * n] = 2 * n
        value = new + np.concatenate([scores[i], no_passage])
    state = int(np.argmax(value))
    path = [state]
    for i in range(count - 1, 0, -1):
        state = int(back[i, state])
        path.append(state)
    path.reverse()
    return [s if s < n else None for s in path]


def _move(a: int, b: int) -> float:
    step = b - a
    if step == 0:
        return 0.0
    if step in (1, 2):
        return STEP_COST
    return JUMP_COST if step > 2 else BACK_COST
