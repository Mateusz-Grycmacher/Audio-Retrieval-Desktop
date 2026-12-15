"""Lecture texts: `lectures/*.toml` read and checked (LLD §13.2)."""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

Audio = Literal["mp3_cbr", "mp3_vbr", "pcm"]
QueryType = Literal["term", "name", "phrase", "descriptive"]
_SPOKEN = re.compile(r"\{([^{}|]+)\|([^{}|]+)\}")


@dataclass(frozen=True)
class Sentence:
    text: str  # as in the transcript and the PDF
    spoken: str  # as given to the voice


@dataclass(frozen=True)
class Passage:
    heading: str
    sentences: tuple[Sentence, ...]
    answer: str | None  # from the audience, after the first question
    chapter: str | None  # heading of the session script chapter it talks about; None: not in it
    slide: tuple[str, ...] | None  # points of its slide; None: made from the lecture's terms


@dataclass(frozen=True)
class Query:
    type: QueryType
    text: str
    first: int  # sentences of the lecturer, counted from 0, both ends included
    last: int


@dataclass(frozen=True)
class Lecture:
    id: str
    session: str
    file: str
    title: str
    voice: str
    seed: int
    audio: Audio
    index: bool
    passages: tuple[Passage, ...]
    terms: dict[str, str]
    queries: tuple[Query, ...]

    @property
    def rel_path(self) -> str:
        return f"{self.session}/{self.file}"


def read_lecture(path: Path) -> Lecture:
    """Raises `ValueError` or `KeyError` for a file that does not follow the format."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    passages = tuple(_passage(p) for p in data["passages"])
    sentences = [s.text for p in passages for s in p.sentences]
    if data["audio"] not in get_args(Audio):
        raise ValueError(f"{path.name}: unknown audio format {data['audio']!r}")
    return Lecture(
        id=path.stem,
        session=data["session"],
        file=data["file"],
        title=data["title"],
        voice=data["voice"],
        seed=data["seed"],
        audio=data["audio"],
        index=data["index"],
        passages=passages,
        terms=data["terms"],
        queries=tuple(_query(q, sentences, path.name) for q in data["queries"]),
    )


def _passage(data: dict[str, object]) -> Passage:
    sentences = data["sentences"]
    assert isinstance(sentences, list)
    answer = data.get("answer")
    found = tuple(
        Sentence(text=_SPOKEN.sub(r"\1", s), spoken=_SPOKEN.sub(r"\2", s)) for s in sentences
    )
    if answer is not None and not any(s.text.endswith("?") for s in found):
        raise ValueError(f"an answer without a question: {answer!r}")
    chapter = data.get("chapter")
    slide = data.get("slide")
    if slide is not None and not isinstance(slide, list):
        raise ValueError(f"slide must be a list of points: {slide!r}")
    return Passage(
        str(data["heading"]),
        found,
        None if answer is None else str(answer),
        None if chapter is None else str(chapter),
        None if slide is None else tuple(str(p) for p in slide),
    )


def _query(data: dict[str, str], sentences: list[str], name: str) -> Query:
    kind = data["type"]
    if kind not in get_args(QueryType):
        raise ValueError(f"{name}: unknown query type {kind!r}")
    first, last = (_only(data[key], sentences, name) for key in ("from", "to"))
    if first > last:
        raise ValueError(f"{name}: the range of {data['text']!r} ends before it starts")
    return Query(kind, data["text"], first, last)  # type: ignore[arg-type]


def _only(fragment: str, sentences: list[str], name: str) -> int:
    found = [i for i, sentence in enumerate(sentences) if fragment in sentence]
    if len(found) != 1:
        raise ValueError(f"{name}: {fragment!r} is in {len(found)} sentences, expected one")
    return found[0]


@dataclass(frozen=True)
class Chapter:
    heading: str
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class SessionScript:
    """One script shared by the lectures of a session (`scripts/*.toml`, ADR-0038)."""

    id: str
    session: str
    file: str
    title: str
    chapters: tuple[Chapter, ...]


def read_script(path: Path) -> SessionScript:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    chapters = tuple(
        Chapter(str(c["heading"]), tuple(str(p) for p in c["paragraphs"])) for c in data["chapters"]
    )
    if len({c.heading for c in chapters}) != len(chapters):
        raise ValueError(f"{path.name}: chapter headings repeat")
    if "skrypt" not in data["file"].lower():
        raise ValueError(f"{path.name}: the file name must contain 'skrypt' (ADR-0022)")
    return SessionScript(path.stem, data["session"], data["file"], data["title"], chapters)


def check_chapters(lecture: Lecture, script: SessionScript | None) -> None:
    """Every `chapter` of the lecture names a chapter of its session script."""
    headings = set() if script is None else {c.heading for c in script.chapters}
    for passage in lecture.passages:
        if passage.chapter is not None and passage.chapter not in headings:
            raise ValueError(f"{lecture.id}: no script chapter {passage.chapter!r}")
