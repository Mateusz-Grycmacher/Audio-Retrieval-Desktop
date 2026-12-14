"""Local check of recordings by eye: copies with subtitles and a technical report (LLD §14).

`uv run python -m tools.media_check FILE ... --out NEW_FOLDER --whisper MODEL_FOLDER`

For every recording: `sample_NN.mkv` (the original picture and sound, not re-encoded, with a
subtitle track), `sample_NN.srt`, and an entry in `report.json`. The recordings are only read.
The output holds the client's speech: the folder must lie outside any git repository (HLD §8.6).
The screen shows neutral numbers only; `names.json` in the folder maps them to the files.
"""

from __future__ import annotations

import argparse
import json
import logging
import textwrap
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import av

from ard.core.db.types import Word
from ard.core.errors import ArdError
from ard.core.models.device import detect_device
from ard.ingest.asr import RawSegment, Transcript, WhisperEngine, transcribe_parts
from ard.ingest.audio import AudioReader, avi_has_index

log = logging.getLogger("tools.media_check")

LINE = 42  # characters; two lines at most
CUE_S = 6.0
PAUSE_S = 0.8  # a longer silence ends a subtitle
DROPPED = "[odrzucone przez filtr] "  # what the application would not store


@dataclass(frozen=True)
class Cue:
    start_s: float
    end_s: float
    text: str


def cues_of(transcript: Transcript) -> list[Cue]:
    """Subtitles of the stored segments and, marked, of those that the filter dropped."""
    cues: list[Cue] = []
    for segment in transcript.segments:
        cues += _split(segment.words or (), segment.start_s, segment.end_s, segment.text)
    dropped: Sequence[RawSegment] = transcript.report.dropped_segments
    for raw in dropped:
        cues.append(Cue(raw.start_s, max(raw.end_s, raw.start_s + 1.0), DROPPED + raw.text.strip()))
    return sorted((c for c in cues if c.text), key=lambda c: c.start_s)


def _split(words: Sequence[Word], start_s: float, end_s: float, text: str) -> Iterator[Cue]:
    if not words:
        yield Cue(start_s, end_s, text.strip())
        return
    line: list[Word] = []
    for word in words:
        if line:
            length = len(_joined([*line, word]))
            full = length > 2 * LINE - 6 or word.end_s - line[0].start_s > CUE_S
            sentence = line[-1].text.rstrip().endswith((".", "?", "!"))
            if full or sentence or word.start_s - line[-1].end_s > PAUSE_S:
                yield Cue(line[0].start_s, line[-1].end_s, _joined(line))
                line = []
        line.append(word)
    yield Cue(line[0].start_s, line[-1].end_s, _joined(line))


def _joined(words: Sequence[Word]) -> str:
    return " ".join(w.text.strip() for w in words if w.text.strip())


def write_srt(path: Path, cues: Sequence[Cue]) -> None:
    blocks = [
        f"{n}\n{_stamp(c.start_s)} --> {_stamp(max(c.end_s, c.start_s + 0.3))}\n"
        + "\n".join(textwrap.wrap(c.text, LINE))
        for n, c in enumerate(cues, 1)
    ]
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_video(recording: Path, srt: Path, out: Path) -> None:
    """The first video and audio stream copied as they are, plus the subtitles, shown by default."""
    with (
        av.open(str(recording), options={"fflags": "+genpts"}) as source,
        av.open(str(srt), format="srt") as text,
        av.open(str(out), "w", format="matroska") as target,
    ):
        streams = [*source.streams.video[:1], *source.streams.audio[:1]]
        copies = {s.index: target.add_stream_from_template(s) for s in streams}
        subtitles = target.add_stream_from_template(text.streams.subtitles[0])
        subtitles.disposition = av.stream.Disposition.default
        waiting = [p for p in text.demux() if p.pts is not None]
        for packet in source.demux(streams):
            if packet.dts is None:
                continue
            now = float(packet.dts * packet.time_base)
            while waiting and float(waiting[0].pts * waiting[0].time_base) <= now:
                cue = waiting.pop(0)
                cue.stream = subtitles
                target.mux(cue)
            packet.stream = copies[packet.stream.index]
            target.mux(packet)


def check(
    recording: Path, name: str, out: Path, engine: WhisperEngine, batch: int
) -> dict[str, object]:
    started = time.perf_counter()
    with AudioReader(recording) as audio:
        header_s = audio.header_s
        transcript = transcribe_parts(
            engine,
            audio.parts(),
            batch_size=batch,
            on_progress=lambda s: print(f"\r  {s / 60:6.1f} min", end="", flush=True),
        )
        media = audio.media
    print("\r" + " " * 14 + "\r", end="")
    elapsed = time.perf_counter() - started
    cues = cues_of(transcript)
    srt = out / f"{name}.srt"
    write_srt(srt, cues)
    result: dict[str, object] = {
        **asdict(media),
        "header_s": header_s,
        "size_mb": round(recording.stat().st_size / 1e6, 1),
        "has_index": avi_has_index(recording) if media.container == "avi" else None,
        "segments": len(transcript.segments),
        "dropped": transcript.report.dropped,
        "collapsed": transcript.report.collapsed,
        "asr_model": transcript.asr_model,
        "batch_size": transcript.batch_size,
        "seconds": round(elapsed, 1),
        "speed": round(media.duration_s / elapsed, 1),
        "subtitled_video": None,
    }
    if media.video_codec is not None and cues:
        video = out / f"{name}.mkv"
        try:
            write_video(recording, srt, video)
            result["subtitled_video"] = video.name
        except (av.error.FFmpegError, ValueError):
            log.exception("%s: no copy with subtitles", name)
            video.unlink(missing_ok=True)
    return result


def _new_folder(path: Path) -> Path:
    path = path.resolve()
    if any((folder / ".git").exists() for folder in (path, *path.parents)):
        raise SystemExit("--out must lie outside any git repository: it will hold client data")
    if path.exists() and any(path.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _line(name: str, r: dict[str, object]) -> str:
    header = "?" if r["header_s"] is None else f"{float(str(r['header_s'])):.1f}"
    notes = [
        *(["no AVI index"] if r["has_index"] is False else []),
        *(["seeking may be inaccurate"] if r["seek_warning"] else []),
        *([f"dropped {r['dropped']}"] if r["dropped"] else []),
        *(["only the .srt file, no video copy"] if r["subtitled_video"] is None else []),
    ]
    return (
        f"{name}: {r['container']}, {r['video_codec']} + {r['audio_codec']}, "
        f"{float(str(r['duration_s'])):.1f} s (header {header} s), {r['segments']} segments, "
        f"{r['speed']}x real time" + (f"; {'; '.join(notes)}" if notes else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.media_check", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("recordings", nargs="+", type=Path, metavar="FILE")
    parser.add_argument("--out", type=Path, required=True, help="new folder, outside git")
    parser.add_argument("--whisper", type=Path, required=True, help="faster-whisper model folder")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    out = _new_folder(args.out)
    # Messages of libraries may hold file names: they go to the file, never to the screen.
    logging.basicConfig(filename=out / "log.txt", encoding="utf-8", level=logging.INFO)
    device = detect_device(args.device)
    if device.chosen != args.device:
        raise SystemExit(f"the GPU cannot be used: {device.reason}; or add --device cpu")
    names = {f"sample_{n:02d}": str(p.resolve()) for n, p in enumerate(args.recordings, 1)}
    _write_json(out / "names.json", names)
    compute = "float16" if device.chosen == "cuda" else "int8"
    try:
        engine = WhisperEngine(
            args.whisper, device=device.chosen, compute_type=compute, label="whisper"
        )
    except ArdError as exc:
        log.exception("the model cannot be loaded")
        raise SystemExit(f"the model cannot be loaded ({exc.code}); see log.txt") from None
    report: dict[str, object] = {}
    failed = 0
    try:
        for name, recording in zip(names, args.recordings, strict=True):
            try:
                result = check(recording, name, out, engine, args.batch_size)
                print(_line(name, result))
            except Exception as exc:
                log.exception("%s failed", name)
                failed += 1
                result = {"error": getattr(exc, "code", type(exc).__name__)}
                print(f"{name}: ERROR {result['error']} (details in log.txt)")
            report[name] = result
            _write_json(out / "report.json", report)
    except KeyboardInterrupt:
        print("\nstopped; the finished recordings are in the folder")
        raise SystemExit(130) from None
    raise SystemExit(1 if failed else 0)


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
