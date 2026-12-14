"""A small archive for the tests of the ingestion stages (LLD §6.5).

`Lab` is a source folder with tiny WAV files plus a real database in `tmp_path`, and runs the
stages with the fakes. Every run is checked against the message protocol of LLD §6.1.
Synthetic data only.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import media
from ard.core.config import AsrConfig, ChunkingConfig
from ard.core.db import failures, repo
from ard.core.db.connection import open_db
from ard.core.db.types import FileInfo, IndexInfo, MediaInfo, RecordingRow, SegmentIn, SegmentRow
from ard.ingest import asr, pipeline, scan
from dbdata import rel
from fakes import CountingFlag, FakeASR, FakeEmbedder, StateFlag

PLENTY = 64 * 1024**3
APP_VERSION = "0.3.0-test"
INDEX = IndexInfo(
    embedding_model="fake-embedder", embedding_model_revision="rev-1", embedding_dim=1024
)
ASR_MODEL = "fake-asr/cuda/float16"
STORED_MEDIA = MediaInfo(
    duration_s=150.0, container="avi", video_codec="mpeg4", audio_codec="mp3", seek_warning=False
)


def segment(text: str, start: float, end: float) -> asr.RawSegment:
    return asr.RawSegment(start, end, text, (), -0.2, 0.05)


# Two segments of a one-second recording.
SCRIPT = (segment("Pierwsze zdanie.", 0.0, 0.25), segment("Drugie zdanie.", 0.25, 0.75))


def simple_stem(text: str) -> str:
    return text.casefold()


class Lab:
    """Source folder + database + the messages of the last run."""

    def __init__(self, base: Path, *, root_name: str = "zrodlo") -> None:
        self.root = base / root_name
        self.root.mkdir(parents=True)
        self.db_path = base / "ard.db"
        self.conn = open_db(self.db_path, create=True)
        self.messages: list[Any] = []
        self.on_message: Callable[[Any], None] | None = None

    def close(self) -> None:
        self.conn.close()

    # --- contents ---------------------------------------------------------------------

    def path(self, rel_path: str) -> Path:
        return self.root.joinpath(*rel_path.split("/"))

    def info(self, rel_path: str) -> FileInfo:
        path = self.path(rel_path)
        stat = path.stat()
        return FileInfo(stat.st_size, stat.st_mtime, scan.fingerprint(path, stat.st_size))

    def register(self, rel_path: str) -> int:
        """The file on disk as a new recording."""
        return repo.add_recording(self.conn, rel(rel_path), self.info(rel_path))

    def add_audio(self, rel_path: str, seconds: float = 1.0) -> int:
        media.gap_wav(self.path(rel_path), seconds)
        return self.register(rel_path)

    def add_damaged(self, rel_path: str) -> int:
        self.path(rel_path).parent.mkdir(parents=True, exist_ok=True)
        media.random_bytes(self.path(rel_path))
        return self.register(rel_path)

    def add_transcribed(self, rel_path: str, texts: Sequence[str]) -> int:
        """A recording after stage A (5 s per text), without a file on disk."""
        fingerprint = f"fp2:{rel_path}"
        rid = repo.add_recording(self.conn, rel(rel_path), FileInfo(1000, 1.0, fingerprint))
        repo.commit_transcription(
            self.conn,
            rid,
            [SegmentIn(5.0 * i, 5.0 * i + 4.5, text) for i, text in enumerate(texts)],
            fingerprint=fingerprint,
            media=STORED_MEDIA,
            asr_model=ASR_MODEL,
            glossary_hash=None,
            app_version="0.2.0-test",
        )
        return rid

    # --- state -------------------------------------------------------------------------

    def row(self, rid: int) -> RecordingRow:
        row = repo.get_recording(self.conn, rid)
        assert row is not None
        return row

    def status(self, rid: int) -> str:
        return self.row(rid).status

    def segments(self, rid: int) -> list[SegmentRow]:
        return repo.list_segments(self.conn, rid)

    def chunk_texts(self, rid: int) -> list[str]:
        sql = "SELECT text FROM chunks WHERE recording_id = ? ORDER BY idx"
        return [str(r[0]) for r in self.conn.execute(sql, (rid,))]

    def stored_failure(self, rid: int) -> Any:
        return failures.load_failure(self.row(rid).error_msg)

    def count_transactions(self) -> list[str]:
        """A list that grows by one with every transaction started from now on."""
        begun: list[str] = []

        def trace(sql: str) -> None:
            if sql.upper().startswith("BEGIN"):
                begun.append(sql)

        self.conn.set_trace_callback(trace)
        return begun

    # --- runs ---------------------------------------------------------------------------

    def job(self, *recording_ids: int, batch_size: int = 2, **changes: Any) -> Any:
        values: dict[str, Any] = {
            "db_path": self.db_path,
            "root": self.root,
            "models_dir": self.root.parent / "models",
            "device": "cpu",
            "recording_ids": recording_ids,
            "fingerprints": tuple(self.row(rid).fingerprint for rid in recording_ids),
            "asr": AsrConfig(batch_size=batch_size),
            "chunking": ChunkingConfig(),
            "app_version": APP_VERSION,
        }
        return pipeline.IngestJob(**(values | changes))

    def _emit(self, message: Any) -> None:
        self.messages.append(message)
        if self.on_message is not None:
            self.on_message(message)

    def transcribe(
        self,
        job: Any,
        engine: FakeASR | None = None,
        *,
        cancel: CountingFlag | StateFlag | None = None,
        stop: CountingFlag | StateFlag | None = None,
        available_memory: Callable[[], int | None] = lambda: PLENTY,
        limits: Any = None,
    ) -> Any:
        self.messages = []
        result = pipeline.run_transcription(
            self.conn,
            job,
            FakeASR(script=SCRIPT) if engine is None else engine,
            emit=self._emit,
            cancel=cancel or CountingFlag(),
            stop_after_current=stop or CountingFlag(),
            available_memory=available_memory,
            limits=limits,
        )
        check_protocol(self.messages, result, "transcription")
        return result

    def embed(
        self,
        job: Any,
        embedder: FakeEmbedder | None = None,
        *,
        index: IndexInfo = INDEX,
        stem: Callable[[str], str] = simple_stem,
        cancel: CountingFlag | StateFlag | None = None,
        stop: CountingFlag | StateFlag | None = None,
    ) -> Any:
        self.messages = []
        result = pipeline.run_embedding(
            self.conn,
            job,
            FakeEmbedder() if embedder is None else embedder,
            index=index,
            stem=stem,
            emit=self._emit,
            cancel=cancel or CountingFlag(),
            stop_after_current=stop or CountingFlag(),
        )
        check_protocol(self.messages, result, "embedding")
        return result

    # --- messages of the last run ---------------------------------------------------------

    def of_type(self, name: str) -> list[Any]:
        return [m for m in self.messages if type(m).__name__ == name]

    def started(self) -> list[int]:
        return [m.recording_id for m in self.of_type("RecordingStarted")]

    def failed(self) -> list[tuple[int, type[Exception], bool]]:
        """(recording, kind of error, stored) of every `RecordingFailed`."""
        found = self.of_type("RecordingFailed")
        return [(m.recording_id, type(m.error), m.stored) for m in found]


def failure_key(message: Any) -> tuple[Any, ...]:
    """A `RecordingFailed` as plain values: pickled errors compare by identity."""
    error = message.error
    return (
        message.recording_id,
        message.rel_path,
        message.stage,
        message.stored,
        type(error),
        error.detail,
        repr(error.params),
    )


def check_protocol(
    sent: Sequence[Any], result: Any, stage: str, *, supervised: bool = False
) -> None:
    """The message order of LLD §6.1 and §6.5, whatever happened in the run.

    With `supervised`, the messages crossed a process boundary (failures are compared by
    value) and a restarted worker may announce the current recording again.
    """
    assert type(sent[0]).__name__ == "StageStarted"
    assert type(sent[-1]).__name__ == "StageFinished"
    if supervised:
        assert (result.outcome, result.done) == (sent[-1].outcome, sent[-1].done)
        assert type(result.error) is type(sent[-1].error)
    else:
        assert result is sent[-1]
    assert (sent[0].stage, result.stage) == (stage, stage)
    assert (result.error is not None) == (result.outcome == "failed")

    current: int | None = None  # the recording between its first and its last message
    done: list[int] = []
    failed: list[Any] = []
    for message in sent[1:-1]:
        name = type(message).__name__
        if name == "RecordingStarted":
            assert current is None or (supervised and current == message.recording_id)
            current = message.recording_id
            continue
        assert message.recording_id == current, f"{name} outside its recording"
        if name == "RecordingDone":
            done.append(message.recording_id)
            current = None
        elif name == "RecordingFailed":
            assert message.stage == stage
            failed.append(message)
            current = None
        else:
            assert name in ("Progress", "BatchReduced")
    assert result.done == tuple(done)
    if supervised:
        if result.outcome == "failed":  # a series of crashes puts its recordings back
            kept = {m.recording_id: m.stored for m in result.failed}
            failed = [dataclasses.replace(m, stored=kept[m.recording_id]) for m in failed]
        assert [failure_key(m) for m in result.failed] == [failure_key(m) for m in failed]
    else:
        assert [id(m) for m in result.failed] == [id(m) for m in failed]
    if current is not None:  # only a stage that ended early leaves a recording open
        assert result.outcome in ("cancelled", "failed")


def assert_clean(error: BaseException | None) -> None:
    """The error keeps no frames (and no audio) alive."""
    assert error is not None
    assert error.__traceback__ is None
    assert error.__cause__ is None
    assert error.__context__ is None
