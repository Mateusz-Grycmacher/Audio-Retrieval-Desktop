"""Input and output types of the repository functions; LLD §4.4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ard.core.paths import RelPath

__all__ = [
    "ChunkIn",
    "FileInfo",
    "IndexInfo",
    "MediaInfo",
    "RecordingRow",
    "SegmentIn",
    "SegmentRow",
    "SessionRow",
    "Status",
    "Word",
]

Status = Literal["pending", "transcribed", "done", "error"]


@dataclass(frozen=True)
class FileInfo:
    """What the scan knows about a file on disk."""

    file_size: int
    file_mtime: float
    fingerprint: str


@dataclass(frozen=True)
class MediaInfo:
    """Results of audio extraction in stage A."""

    duration_s: float
    container: str | None
    video_codec: str | None
    audio_codec: str | None
    seek_warning: bool


@dataclass(frozen=True)
class Word:
    text: str
    start_s: float
    end_s: float
    prob: float


@dataclass(frozen=True)
class SegmentIn:
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] | None = None


@dataclass(frozen=True)
class SegmentRow:
    id: int
    recording_id: int
    idx: int
    start_s: float
    end_s: float
    text: str
    words: tuple[Word, ...] | None


@dataclass(frozen=True)
class SessionRow:
    id: int
    name: str


@dataclass(frozen=True)
class ChunkIn:
    """A chunk from stage B; ``seg_from``..``seg_to`` is an inclusive segment idx range."""

    start_s: float
    end_s: float
    seg_from: int
    seg_to: int
    text: str
    text_stem: str


@dataclass(frozen=True)
class IndexInfo:
    """What the vectors and chunks of a database were made with (index ``meta`` keys)."""

    embedding_model: str
    embedding_model_revision: str
    embedding_dim: int


@dataclass(frozen=True)
class RecordingRow:
    """Every column of ``recordings``."""

    id: int
    session_id: int
    rel_path: RelPath
    file_size: int
    file_mtime: float
    fingerprint: str
    duration_s: float | None
    container: str | None
    video_codec: str | None
    audio_codec: str | None
    seek_warning: bool
    status: Status
    error_msg: str | None
    asr_model: str | None
    glossary_hash: str | None
    processed_at: str | None
    origin_host: str | None
    origin_db_id: str | None
    asr_app_version: str | None
    index_app_version: str | None
    chunking_params: str | None
