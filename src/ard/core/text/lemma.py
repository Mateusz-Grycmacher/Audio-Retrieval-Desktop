"""Polish lemmatization with Morfeusz 2 (LLD §7.1, ADR-0028)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from ard.core.text.normalize import normalize

__all__ = ["Lemmatizer", "index_text", "query_terms"]

# FTS5 remove_diacritics folds ą, ę, ó, ś, ź, ż, ć, ń but not ł (not a combining mark).
_FOLD_L = str.maketrans({"ł": "l"})


def _has_alnum(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class Lemmatizer:
    """Wraps ``morfeusz2.Morfeusz(generate=False, expand_tags=False)``; not thread-safe."""

    def __init__(self) -> None:
        import morfeusz2  # native module; imported lazily so importing ard stays cheap

        self._morf: Any = morfeusz2.Morfeusz(generate=False, expand_tags=False)

    @property
    def dictionary_id(self) -> str:
        return str(self._morf.dict_id())

    def analyse(self, text: str) -> list[tuple[str, ...]]:
        """Per word: the lower-cased surface form, then its distinct lower-cased lemmas."""
        edges = [
            (start, end, orth, lemma, tag)
            for start, end, (orth, lemma, tag, _names, _quals) in self._morf.analyse(text)
            if not tag.startswith("interp")
        ]
        if not edges:
            return []
        # A word is the span between two nodes that no edge crosses (alternative
        # segmentations of one form, e.g. an agglutinated verb, stay in one word).
        cut = set()
        for node in {n for s, e, *_ in edges for n in (s, e)}:
            if not any(s < node < e for s, e, *_ in edges):
                cut.add(node)
        bounds = sorted(cut)
        groups: dict[int, list[tuple[int, int, str, str, str]]] = defaultdict(list)
        for edge in edges:
            groups[max(b for b in bounds if b <= edge[0])].append(edge)
        words: list[tuple[str, ...]] = []
        for start in sorted(groups):
            group = groups[start]
            surface = _surface(group, start)
            if not _has_alnum(surface):
                continue
            terms = [surface.lower()]
            for _s, _e, _orth, lemma, tag in group:
                if tag.startswith("aglt"):
                    continue
                term = lemma.split(":", 1)[0].lower()
                if _has_alnum(term) and term not in terms:
                    terms.append(term)
            words.append(tuple(terms))
        return words


def _surface(group: list[tuple[int, int, str, str, str]], start: int) -> str:
    end = max(e for _s, e, *_ in group)
    for s, e, orth, *_ in group:
        if s == start and e == end:
            return orth
    parts: list[str] = []
    node = start
    while node < end:
        s, e, orth, *_ = min((x for x in group if x[0] == node), key=lambda x: x[1])
        parts.append(orth)
        node = e
    return "".join(parts)


def _fold(words: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    folded: list[tuple[str, ...]] = []
    for terms in words:
        out: list[str] = []
        for term in terms:
            t = term.translate(_FOLD_L)
            if t not in out:
                out.append(t)
        folded.append(tuple(out))
    return folded


def index_text(text: str, lemmatizer: Lemmatizer) -> str:
    """The ``chunks.text_stem`` of ``text``: every word's terms joined with single spaces."""
    return " ".join(t for terms in _fold(lemmatizer.analyse(normalize(text))) for t in terms)


def query_terms(query: str, lemmatizer: Lemmatizer) -> list[tuple[str, ...]]:
    """The terms of every query word, as for ``index_text``."""
    return _fold(lemmatizer.analyse(normalize(query)))
