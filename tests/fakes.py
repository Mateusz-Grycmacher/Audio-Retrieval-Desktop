"""Fakes for expensive or OS-level dependencies (LLD §10.3)."""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ard.core.errors import GpuFailure, IngestCancelled
from ard.core.models.device import GpuInfo
from ard.core.platform import CudaLibsReport, FileLock

if TYPE_CHECKING:  # ard.ingest.asr is imported lazily, so this module imports without it
    from ard.ingest.asr import RawSegment

CUDA_OOM_MESSAGE = "CUDA failed with error out of memory"  # CTranslate2's out-of-memory text


@dataclass(frozen=True)
class ReplaceCall:
    src: Path
    dst: Path
    src_bytes: bytes  # content of src at the moment atomic_replace was called


@dataclass
class FakePlatform:
    """A `Platform` that records `atomic_replace` and `lock_file` calls and can fail them.

    Without `fail_with`, `atomic_replace` really replaces `dst` with `src`, like the
    real implementations do. Without `lock_fail_with`, `lock_file` opens (creating) the
    file and returns a `FileLock` on it, but takes no OS lock.
    """

    name: Literal["linux", "windows"] = "linux"
    fail_with: BaseException | None = None
    replace_calls: list[ReplaceCall] = field(default_factory=list)
    lock_fail_with: BaseException | None = None
    lock_calls: list[Path] = field(default_factory=list)
    cuda_report: CudaLibsReport = field(
        default_factory=lambda: CudaLibsReport(loaded=(), missing=(), error=None)
    )
    cuda_calls: int = 0
    memory: int | None = None  # what available_memory() reports (bytes; None = unknown)
    memory_calls: int = 0

    def prepare_cuda_libs(self) -> CudaLibsReport:
        self.cuda_calls += 1
        return self.cuda_report

    def atomic_replace(self, src: Path, dst: Path) -> None:
        self.replace_calls.append(ReplaceCall(src, dst, src.read_bytes()))
        if self.fail_with is not None:
            raise self.fail_with
        src.replace(dst)

    def lock_file(self, path: Path) -> FileLock:
        self.lock_calls.append(path)
        if self.lock_fail_with is not None:
            raise self.lock_fail_with
        return FileLock(path, os.open(path, os.O_RDWR | os.O_CREAT))

    def system_dirs(self) -> tuple[Path, ...]:
        return ()

    def children_without_ctrl_c(self) -> AbstractContextManager[None]:
        return nullcontext()

    def available_memory(self) -> int | None:
        self.memory_calls += 1
        return self.memory


@dataclass
class FakeClock:
    """A virtual `Clock` (LLD §5.1): `sleep` advances `now` and records the duration; no waiting."""

    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass
class FakeGpuProbe:
    """A scripted `GpuProbe` (LLD §5.1).

    `gpu_info()` returns `info`. `free_mb()` returns the next value of `free_values`; the
    last value repeats, and an empty script gives `None`. With `clock` set, the virtual
    time of every `free_mb()` call is recorded in `free_call_times`.
    """

    info: GpuInfo | None = None
    free_values: list[int | None] = field(default_factory=list)
    clock: FakeClock | None = None
    gpu_info_calls: int = 0
    free_calls: int = 0
    free_call_times: list[float] = field(default_factory=list)

    def gpu_info(self) -> GpuInfo | None:
        self.gpu_info_calls += 1
        return self.info

    def free_mb(self) -> int | None:
        index = min(self.free_calls, len(self.free_values) - 1)
        self.free_calls += 1
        if self.clock is not None:
            self.free_call_times.append(self.clock.monotonic())
        return self.free_values[index] if self.free_values else None


@dataclass
class CountingFlag:
    """A `CancelFlag` whose `is_set()` turns True after `set_after` calls (never if None)."""

    set_after: int | None = None
    calls: int = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.set_after is not None and self.calls > self.set_after


@dataclass
class StateFlag:
    """A `CancelFlag` that is set while `condition()` is true (e.g. once a fake was called)."""

    condition: Callable[[], bool]

    def is_set(self) -> bool:
        return self.condition()


@dataclass
class MemorySequence:
    """`available_memory` that returns the given values in order (the last one repeats)."""

    values: list[int | None]
    calls: int = 0
    seen: list[int | None] = field(default_factory=list)

    def __call__(self) -> int | None:
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        self.seen.append(value)
        return value


@dataclass(frozen=True)
class AsrCall:
    """One `FakeASR.segments` call."""

    batch_size: int
    hotwords: str | None
    initial_prompt: str | None
    samples_len: int


@dataclass
class FakeASR:
    """A scripted `AsrEngine` (LLD §6.2 "ASR", §10.3).

    Every `segments()` call records an `AsrCall` and returns a generator that yields the
    scripted `RawSegment`s (the samples are ignored). With `oom_at_batch_size` set, a call
    whose `batch_size` is at or above it raises a CUDA out-of-memory `RuntimeError` after
    yielding `oom_after` segments (ADR-0004). With `error` set, the generator raises it
    after yielding `error_after` segments. `yielded` counts the segments handed out over
    all calls. `scripts` (parts of a recording, ADR-0032) replaces `script` with one script
    per call, retries included; the last one repeats. `oom_from_call` and `error_from_call`
    (0-based call index) leave the earlier calls without a failure. `device` mirrors the
    device part of `name` ("<label>/<device>/<compute>"); tests keep both consistent.
    `on_call(index, samples)` runs at the start of every call, while the recording is being
    transcribed (e.g. to change the file or the database); its exceptions are engine errors.
    """

    script: Sequence[RawSegment] = ()
    name: str = "fake-asr/cuda/float16"
    device: Literal["cuda", "cpu"] = "cuda"
    oom_at_batch_size: int | None = None
    oom_after: int = 0
    error: BaseException | None = None
    error_after: int = 0
    calls: list[AsrCall] = field(default_factory=list)
    yielded: int = 0
    closed: int = 0  # generators finished or closed (finally ran)
    scripts: Sequence[Sequence[RawSegment]] | None = None
    oom_from_call: int = 0
    error_from_call: int = 0
    on_call: Callable[[int, Any], None] | None = None

    def segments(
        self,
        samples: Any,
        *,
        batch_size: int,
        hotwords: str | None,
        initial_prompt: str | None,
    ) -> Iterator[RawSegment]:
        index = len(self.calls)
        self.calls.append(AsrCall(batch_size, hotwords, initial_prompt, len(samples)))
        if self.on_call is not None:
            self.on_call(index, samples)
        script = self.script
        if self.scripts:
            script = self.scripts[min(index, len(self.scripts) - 1)]
        oom = (
            self.oom_at_batch_size is not None
            and batch_size >= self.oom_at_batch_size
            and index >= self.oom_from_call
        )
        error = self.error if index >= self.error_from_call else None
        return self._run(script, oom, error)

    def _run(
        self, script: Sequence[RawSegment], oom: bool, error: BaseException | None
    ) -> Iterator[RawSegment]:
        try:
            yield from self._script(script, oom, error)
        finally:
            self.closed += 1

    def _script(
        self, script: Sequence[RawSegment], oom: bool, error: BaseException | None
    ) -> Iterator[RawSegment]:
        for i, segment in enumerate(script):
            if oom and i == self.oom_after:
                raise RuntimeError(CUDA_OOM_MESSAGE)
            if error is not None and i == self.error_after:
                raise error
            self.yielded += 1
            yield segment
        if oom:
            raise RuntimeError(CUDA_OOM_MESSAGE)
        if error is not None:
            raise error


FAKE_EMBED_DIM = 1024
FAKE_MAX_LENGTH = 512  # mirrors ard.core.models.onnx.MAX_LENGTH (LLD §5.4)
_TOKEN = re.compile(r"\w+")


@dataclass(frozen=True)
class EmbedCall:
    """One `FakeEmbedder` call: "query" or "passages", the texts and the batch size used."""

    kind: Literal["query", "passages"]
    texts: tuple[str, ...]
    batch_size: int


@dataclass
class FakeEmbedder:
    """A deterministic `Embedder` (LLD §5.4, §10.3); no model, no GPU.

    A text's vector is the sum of hashed one-hot vectors (BLAKE2b, stable across processes)
    of its lowercased word tokens (``\\w+``), L2-normalized; a text without tokens gives a
    zero vector. Texts sharing words are similar, so ranking tests are meaningful.
    `count_tokens` is the number of whitespace words plus the two special tokens, and a
    text over `FAKE_MAX_LENGTH` of them is a `ValueError`, like the real embedder.
    `embed_query` embeds the text as is (no query prefix: the fake has no asymmetry).
    `embed_passages` checks `cancel` before every batch of `batch_size` texts
    (`IngestCancelled`) and records each batch's size in `batches`. After `close()`
    embedding raises `RuntimeError`. With `oom_at_batch_size` set, the batch size is halved
    from that size on, like the real embedder does on CUDA out-of-memory (ADR-0004): reported
    through `on_batch_reduced`, kept for the following calls, `GpuFailure` at size 1. A text
    containing `nan_for` gets a vector of NaN. `on_call(index, texts)` runs at the start of
    every `embed_passages` call and may raise.
    """

    name: str = "fake-embedder"
    dim: int = FAKE_EMBED_DIM
    device: Literal["cuda", "cpu"] = "cpu"
    batch_size: int = 16
    calls: list[EmbedCall] = field(default_factory=list)
    batches: list[int] = field(default_factory=list)
    closed: bool = False
    oom_at_batch_size: int | None = None
    nan_for: str | None = None
    on_call: Callable[[int, Sequence[str]], None] | None = None
    max_batch: int | None = None  # set by the halving

    def count_tokens(self, text: str) -> int:
        return len(text.split()) + 2

    def embed_query(self, text: str) -> np.ndarray:
        self._check_open()
        self.calls.append(EmbedCall("query", (text,), 1))
        return self._vector(text)

    def embed_passages(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,  # None: the current size, 16 (as OnnxEmbedder)
        cancel: Any = None,
        on_batch_reduced: Callable[[int], None] | None = None,
    ) -> np.ndarray:
        self._check_open()
        if batch_size is None:
            batch_size = self.batch_size
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        size = min(batch_size, self.max_batch or batch_size)
        self.calls.append(EmbedCall("passages", tuple(texts), size))
        if self.on_call is not None:
            self.on_call(len(self.calls) - 1, texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        start = 0
        while start < len(texts):
            if cancel is not None and cancel.is_set():
                raise IngestCancelled("embedding cancelled")
            if self.oom_at_batch_size is not None and size >= self.oom_at_batch_size:
                if size == 1:
                    raise GpuFailure("embedding failed on the GPU: out of memory")
                size //= 2
                self.batch_size = self.max_batch = size
                if on_batch_reduced is not None:
                    on_batch_reduced(size)
                continue
            batch = texts[start : start + size]
            self.batches.append(len(batch))
            for i, text in enumerate(batch, start):
                out[i] = self._vector(text)
            start += len(batch)
        return out

    def close(self) -> None:
        self.closed = True

    def _check_open(self) -> None:
        if self.closed:
            raise RuntimeError("FakeEmbedder is closed")

    def _vector(self, text: str) -> np.ndarray:
        if self.count_tokens(text) > FAKE_MAX_LENGTH:
            raise ValueError(f"text has more than {FAKE_MAX_LENGTH} tokens")
        if self.nan_for is not None and self.nan_for in text:
            return np.full(self.dim, np.nan, dtype=np.float32)
        v = np.zeros(self.dim, dtype=np.float64)
        for token in _TOKEN.findall(text.casefold()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            v[int.from_bytes(digest, "little") % self.dim] += 1.0
        norm = np.linalg.norm(v)
        if norm > 0:
            v /= norm
        return v.astype(np.float32)
