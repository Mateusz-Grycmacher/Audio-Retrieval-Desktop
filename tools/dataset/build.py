"""Builds the set: speech, the timeline of a lecture, AVI, PDF and reference files (LLD §13)."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import tomllib
import wave
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import numpy as np
from fpdf import FPDF
from piper import PiperVoice, SynthesisConfig
from tools.dataset.lecture import (
    Lecture,
    SessionScript,
    check_chapters,
    read_lecture,
    read_script,
)
from tools.dataset.slides import FRAME, Slide, film, slide_for
from tools.dataset.sound import RATE, Hall, Sound, clip, distant_clip, overlaid, place

from ard.ingest.scan import fingerprint

HERE = Path(__file__).parent
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")  # dev machine (Linux)
VOICES = ("darkman", "mc_speech")
FPS = 5
AUDIENCE = (
    "Masz notatki z zeszłego tygodnia?",
    "Nie wiem, chyba to będzie na kolokwium.",
    "Podasz mi długopis?",
    "O której dzisiaj kończymy?",
    "Zapisałeś ten skrót?",
    "Ciszej, nic nie słychać.",
)


@dataclass(frozen=True)
class SpokenSentence:
    start_s: float
    end_s: float
    text: str
    spoken: str
    speaker: Literal["lecturer", "audience"] = "lecturer"
    chapter: str | None = None  # of the session script (ADR-0038); None: not in it, or no script


@dataclass(frozen=True)
class Event:
    at_s: float
    what: str


@dataclass(frozen=True)
class Recording:
    sound: Sound
    sentences: tuple[SpokenSentence, ...]
    events: tuple[Event, ...]
    slides: tuple[tuple[float, Slide], ...]  # start, slide (ADR-0039)


class Sources:
    """The voices and clips of `sources.toml`, all in one folder, checked by SHA-256."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        listed = tomllib.loads((HERE / "sources.toml").read_text(encoding="utf-8"))
        for name, source in listed.items():
            path = folder / name
            if not path.is_file():
                raise SystemExit(f"missing {path}; get it from {source['url']}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
                raise SystemExit(f"{path}: not the file listed in sources.toml")
        self._voices = {
            name: PiperVoice.load(str(folder / f"pl_PL-{name}-medium.onnx")) for name in VOICES
        }

    def speech(self, voice: str, text: str, tempo: float = 1.0) -> Sound:
        """`tempo` above 1 is faster."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as out:
            config = SynthesisConfig(length_scale=1 / tempo)
            self._voices[voice].synthesize_wav(text, out, syn_config=config)
        buffer.seek(0)
        with wave.open(buffer, "rb") as made:
            assert (made.getframerate(), made.getnchannels()) == (RATE, 1)
            pcm = np.frombuffer(made.readframes(made.getnframes()), dtype=np.int16)
        return pcm.astype(np.float64) / 32768.0

    def clip(self, name: str, seconds: float | None = None) -> Sound:
        return clip(self._folder / name, seconds)


# --- the sound of a lecture ----------------------------------------------------------------------


def record(lecture: Lecture, sources: Sources) -> Recording:
    rng = np.random.default_rng(lecture.seed)
    hall = Hall(rng)
    student = next(v for v in VOICES if v != lecture.voice)
    sentences: list[SpokenSentence] = []
    pieces: list[tuple[float, Sound]] = []
    events: list[Event] = []
    slides: list[tuple[float, Slide]] = []
    camera = np.random.default_rng(lecture.seed + 7919)  # apart from `rng`: speech unchanged
    t = 1.5
    for passage in lecture.passages:
        slides.append((t - 0.5, slide_for(lecture, passage, camera)))
        answer = passage.answer
        for sentence in passage.sentences:
            tempo = 1 / rng.uniform(0.78, 1.28)
            distance = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
            x = sources.speech(lecture.voice, sentence.spoken, tempo)
            pieces.append((t, hall.at_distance(x, distance) * hall.wobble(len(x), 4.0)))
            end = t + len(x) / RATE
            sentences.append(
                SpokenSentence(
                    round(t, 3),
                    round(end, 3),
                    sentence.text,
                    sentence.spoken,
                    chapter=passage.chapter,
                )
            )
            t = end + float(rng.uniform(0.3, 1.4))
            if answer is not None and sentence.text.endswith("?"):
                x = 2.0 * hall.at_distance(sources.speech(student, answer), 7.0)
                pieces.append((end + 0.6, x))
                start, end = end + 0.6, end + 0.6 + len(x) / RATE
                sentences.append(
                    SpokenSentence(
                        round(start, 3), round(end, 3), answer, answer, "audience", passage.chapter
                    )
                )
                t = end + 0.6
                answer = None
        t += float(rng.uniform(1.0, 3.0))  # the next slide
    total = np.zeros(int((t + 5.0) * RATE))
    for at, x in pieces:
        place(total, x, at)
    total += hall.room_tone(len(total))
    for event, x in _disturbances(rng, hall, sources, student, sentences):
        place(total, x, event.at_s)
        events.append(event)
    events.sort(key=lambda event: event.at_s)
    return Recording(
        sound=0.6 * total / np.max(np.abs(total)),
        sentences=tuple(sentences),
        events=tuple(events),
        slides=tuple(slides),
    )


def _disturbances(
    rng: np.random.Generator,
    hall: Hall,
    sources: Sources,
    student: str,
    sentences: Sequence[SpokenSentence],
) -> Iterator[tuple[Event, Sound]]:
    """Every 4-9 s from the beginning to the end, never the same kind twice in a row."""

    def far(low: float, high: float) -> float:
        return float(rng.uniform(low, high))

    def whispered() -> Sound:
        return hall.whisper(sources.speech(student, str(rng.choice(AUDIENCE))))

    kinds = {
        "knock on the desk": lambda: 2.5 * hall.at_distance(hall.knock(), 1.0),
        "chair": lambda: 2.5 * hall.at_distance(hall.knock(1.5), 5.0),
        "microphone bumped": lambda: 2.0 * hall.at_distance(hall.knock(2.0), 0.1),
        "cough": lambda: distant_clip(sources.clip("cough_151217.mp3"), far(3, 8)),
        "cough, another person": lambda: distant_clip(
            sources.clip("cough_650914.mp3", 1.2), far(3, 8)
        ),
        "cough, farther": lambda: 2.0 * hall.at_distance(hall.cough(), far(4, 8)),
        "lecturer clears the throat": lambda: 0.5 * hall.at_distance(hall.throat_clear(), 0.3),
        "sneeze": lambda: distant_clip(sources.clip("sneeze_167642.mp3"), far(4, 8)),
        "whisper": lambda: 0.6 * hall.at_distance(whispered(), far(3, 6)),
        "two whispered talks": lambda: (
            0.7 * hall.at_distance(overlaid(whispered(), whispered(), 0.7), 5.0)
        ),
        "giggle": lambda: 0.6 * distant_clip(sources.clip("laugh_452750.mp3", 2.5), 6.0),
        "laughter": lambda: 0.8 * distant_clip(sources.clip("laugh_581528.mp3", 3.5), 6.0),
    }
    names = list(kinds)
    weights = np.array([0.3 if n in ("microphone bumped", "laughter") else 1.0 for n in names])
    last, at, end = "", 2.0, sentences[-1].end_s
    while at < end - 3:
        chances = np.where(np.array(names) == last, 0.0, weights)
        last = str(rng.choice(names, p=chances / chances.sum()))
        yield Event(round(at, 3), last), kinds[last]()
        at += float(rng.uniform(4, 9))
    applause = 6.0 * distant_clip(sources.clip("applause_614437.mp3", 4.0), 6.0)
    yield Event(round(end + 0.8, 3), "applause"), applause


# --- files ---------------------------------------------------------------------------------------


def write_avi(path: Path, lecture: Lecture, recording: Recording) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", format="avi") as out:
        codec = "pcm_s16le" if lecture.audio == "pcm" else "libmp3lame"
        video = out.add_stream("mpeg4", rate=FPS)
        video.width, video.height = FRAME
        video.pix_fmt = "yuv420p"
        video.codec_context.gop_size = 10 * FPS
        audio = out.add_stream(codec, rate=RATE, layout="mono")
        if lecture.audio == "mp3_vbr":
            audio.codec_context.flags |= av.codec.context.Flags.qscale
            audio.codec_context.global_quality = 4 * 118  # LAME -V4
        elif lecture.audio == "mp3_cbr":
            audio.codec_context.bit_rate = 64_000
        pcm = (np.clip(recording.sound, -1, 1) * 32767).astype(np.int16)
        camera = np.random.default_rng(lecture.seed + 104729)
        pictures = [(at, film(slide, camera)) for at, slide in recording.slides]
        for second in range(len(pcm) // RATE + 1):
            for n in range(second * FPS, (second + 1) * FPS):
                shown = [p for at, p in pictures if at <= n / FPS] or [pictures[0][1]]
                frame = av.VideoFrame.from_image(shown[-1])
                frame.pts, frame.time_base = n, Fraction(1, FPS)
                out.mux(video.encode(frame))
            block = pcm[second * RATE : (second + 1) * RATE]
            if len(block):
                sound = av.AudioFrame.from_ndarray(block[None], format="s16", layout="mono")
                sound.sample_rate = RATE
                sound.pts, sound.time_base = second * RATE, Fraction(1, RATE)
                out.mux(audio.encode(sound))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))
    if not lecture.index:
        data = bytearray(path.read_bytes())
        at = data.rfind(b"idx1")
        assert at > 0
        data[at : at + 4] = b"JUNK"
        path.write_bytes(data)


def write_pdf(path: Path, lecture: Lecture) -> None:
    pdf = FPDF()
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    pdf.add_font("dejavu", fname=FONT)
    pdf.add_page()

    def write(text: str, size: int, gap: int) -> None:
        pdf.set_font("dejavu", size=size)
        pdf.multi_cell(0, size * 0.55, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(gap)

    write(lecture.title, 18, 2)
    write("Skrypt do wykładu. Treść wymyślona na potrzeby testów programu.", 9, 6)
    for number, passage in enumerate(lecture.passages, 1):
        write(f"{number}. {passage.heading}", 13, 1)
        write(" ".join(s.text for s in passage.sentences), 10, 4)
    write("Słowniczek", 13, 1)
    for term, meaning in lecture.terms.items():
        write(f"{term}: {meaning}", 10, 1)
    pdf.output(str(path))


class _Script(FPDF):
    def __init__(self, script: SessionScript) -> None:
        super().__init__()
        self.script = script

    def header(self) -> None:
        self.set_font("dejavu", size=8)
        self.cell(0, 5, f"{self.script.title} · materiał dla słuchaczy", align="R")
        self.ln(10)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("dejavu", size=8)
        self.cell(0, 5, f"Strona {self.page_no()} z {{nb}}", align="C")


def write_script_pdf(path: Path, script: SessionScript) -> None:
    """A continuous session script with a running header and page numbers (ADR-0038)."""
    pdf = _Script(script)
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=UTC))
    pdf.add_font("dejavu", fname=FONT)
    pdf.add_page()
    pdf.set_font("dejavu", size=18)
    pdf.multi_cell(0, 9, script.title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("dejavu", size=9)
    pdf.multi_cell(
        0, 5, "Treść wymyślona na potrzeby testów programu.", new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(6)
    for number, chapter in enumerate(script.chapters, 1):
        pdf.set_font("dejavu", size=13)
        pdf.multi_cell(0, 7, f"{number}. {chapter.heading}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.set_font("dejavu", size=10.5)
        for paragraph in chapter.paragraphs:
            pdf.multi_cell(0, 5.5, paragraph, align="J", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2.5)
        pdf.ln(3)
    pdf.output(str(path))


def _copy_base(base: Path, out: Path) -> tuple[list[object], list[object]]:
    """Copies a built set unchanged (checked against its manifest); returns its recordings and
    queries."""
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    for name, sha in sorted(manifest.items()):
        if name in ("reference/queries.yaml", "LICENSE.txt"):
            continue
        data = (base / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{base}: {name} does not match its manifest")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    labelled = json.loads((base / "reference" / "queries.yaml").read_text(encoding="utf-8"))
    return list(labelled["recordings"]), list(labelled["queries"])


def build(names: Sequence[str], sources_dir: Path, out: Path, base: Path | None = None) -> None:
    """Builds the lectures `names` into the new folder `out`. Without names: all lectures, or with
    `base` (an earlier built set, copied unchanged) all that it does not hold."""
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    recordings: list[object] = []
    queries: list[object] = []
    if base is not None:
        recordings, queries = _copy_base(base, out)
    held = {r["rel_path"] for r in recordings}  # type: ignore[index]
    paths = sorted((HERE / "lectures").glob("*.toml"))
    every = [read_lecture(p) for p in paths]
    lectures = [x for x in every if x.id in names or (not names and x.rel_path not in held)]
    if missing := set(names) - {lecture.id for lecture in lectures}:
        raise SystemExit(f"no such lecture: {', '.join(sorted(missing))}")
    if twice := [x.id for x in lectures if x.rel_path in held]:
        raise SystemExit(f"already in the base set: {', '.join(twice)}")
    scripts = {s.session: s for s in map(read_script, sorted((HERE / "scripts").glob("*.toml")))}
    for lecture in lectures:
        check_chapters(lecture, scripts.get(lecture.session))
    sources = Sources(sources_dir)
    for script in scripts.values():
        if any(x.session == script.session for x in lectures):
            write_script_pdf(_mkdir(out / "root" / script.session) / script.file, script)
    for lecture in lectures:
        recording = record(lecture, sources)
        video = out / "root" / lecture.session / lecture.file
        write_avi(video, lecture, recording)
        if lecture.session not in scripts:
            write_pdf(video.with_name(f"skrypt_{video.stem}.pdf"), lecture)
        duration = len(recording.sound) / RATE
        _write_json(
            out / "reference" / lecture.session / f"{video.stem}.json",
            {
                "rel_path": lecture.rel_path,
                "duration_s": round(duration, 3),
                "sentences": [asdict(s) for s in recording.sentences],
                "events": [asdict(e) for e in recording.events],
                "terms": sorted(lecture.terms),
                "slides": _slide_times(recording, duration),
            },
        )
        recordings.append(
            {"rel_path": lecture.rel_path, "fingerprint": fingerprint(video, video.stat().st_size)}
        )
        told = [s for s in recording.sentences if s.speaker == "lecturer"]
        for number, query in enumerate(lecture.queries, 1):
            place_of = {
                "rel_path": lecture.rel_path,
                "start_s": told[query.first].start_s,
                "end_s": told[query.last].end_s,
            }
            queries.append(
                {
                    "id": f"{lecture.id}_{number:02d}",
                    "text": query.text,
                    "type": query.type,
                    "relevant": [place_of],
                    "source": "synthetic",
                }
            )
        print(
            f"{lecture.id}: {duration / 60:.1f} min, {len(recording.sentences)} sentences, "
            f"{len(recording.events)} events, {len(lecture.queries)} queries, "
            f"{video.stat().st_size / 1e6:.1f} MB"
        )
    _write_json(
        out / "reference" / "queries.yaml",
        {"version": 1, "recordings": recordings, "queries": queries},
    )
    shutil.copyfile(HERE / "LICENSE.txt", out / "LICENSE.txt")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    _write_json(
        out / "manifest.json",
        {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    )


def _slide_times(recording: Recording, duration: float) -> list[dict[str, object]]:
    """What the camera showed and when: `lines` empty when no slide was visible."""
    starts = [at for at, _ in recording.slides] + [duration]
    return [
        {
            "start_s": round(max(at, 0.0), 3),
            "end_s": round(end, 3),
            "lines": list(slide.lines),
            "view": slide.view,
        }
        for (at, slide), end in zip(recording.slides, starts[1:], strict=True)
    ]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
