"""Messages of the ingestion stages, sent from the worker to the GUI or CLI; LLD §6.1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ard.core.db.failures import Stage
from ard.core.errors import ArdError
from ard.core.paths import RelPath

__all__ = [
    "BatchReduced",
    "Outcome",
    "Progress",
    "RecordingDone",
    "RecordingFailed",
    "RecordingStarted",
    "Stage",
    "StageFinished",
    "StageMessage",
    "StageStarted",
]

Outcome = Literal["completed", "stopped", "cancelled", "failed"]


@dataclass(frozen=True)
class StageStarted:
    stage: Stage
    total_recordings: int


@dataclass(frozen=True)
class RecordingStarted:
    recording_id: int
    rel_path: RelPath
    duration_s: float | None


@dataclass(frozen=True)
class Progress:
    recording_id: int
    fraction: float  # 0..1, not decreasing


@dataclass(frozen=True)
class BatchReduced:
    recording_id: int
    old_batch_size: int
    new_batch_size: int


@dataclass(frozen=True)
class RecordingDone:
    recording_id: int
    status: Literal["transcribed", "done"]


@dataclass(frozen=True)
class RecordingFailed:
    recording_id: int
    rel_path: RelPath
    stage: Stage
    error: ArdError
    stored: bool  # False: the recording keeps its status and stays in the queue (ADR-0033)


@dataclass(frozen=True)
class StageFinished:
    stage: Stage
    outcome: Outcome
    done: tuple[int, ...]
    failed: tuple[RecordingFailed, ...]
    error: ArdError | None = None  # only with outcome "failed"


StageMessage = (
    StageStarted
    | RecordingStarted
    | Progress
    | BatchReduced
    | RecordingDone
    | RecordingFailed
    | StageFinished
)
