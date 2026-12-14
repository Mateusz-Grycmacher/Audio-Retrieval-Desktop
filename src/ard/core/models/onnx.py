"""Retrieval models on ONNX Runtime; LLD §5.4.

Implemented: the embedding model (``OnnxEmbedder``), used by stage B and by search, so
passages and queries go through identical code (HLD §8.2). The reranker comes in M3.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
import numpy.typing as npt

from ard.core.errors import (
    EmbeddingFailed,
    GpuFailure,
    IngestCancelled,
    ModelInitFailed,
    ModelMissing,
    OutOfMemory,
)

if TYPE_CHECKING:
    from ard.core.models.registry import ModelEntry

__all__ = [
    "EMBED_BATCH",
    "EMBED_BATCH_CPU",
    "MAX_LENGTH",
    "QUERY_PREFIX",
    "Embedder",
    "OnnxEmbedder",
    "is_out_of_memory",
    "token_counter",
]

log = logging.getLogger(__name__)

MAX_LENGTH = 512  # model input limit in tokens, special tokens included
QUERY_PREFIX = "zapytanie: "  # mmlw query prefix; passages get none (HLD §7)
EMBED_BATCH = 16  # default passage batch size on the GPU
# About 1 s per passage on the CPU; cancel is checked between batches (HLD §2.2: 5 s).
EMBED_BATCH_CPU = 1

_MODEL_FILE = "model.onnx"
_TOKENIZER_FILE = "tokenizer.json"
_PAD_TOKEN, _PAD_ID = "<pad>", 1  # the exported position ids depend on this id
_OOM_MARKERS = (
    "out of memory",
    "failed to allocate memory",
    "cudaerrormemoryallocation",
    "bfcarena",
)

Vectors = npt.NDArray[np.float32]
DeviceName = Literal["cuda", "cpu"]


class _CancelFlag(Protocol):
    def is_set(self) -> bool: ...


class Embedder(Protocol):
    """``OnnxEmbedder``, or ``FakeEmbedder`` in tests (LLD §5.4, §10.3)."""

    name: str
    dim: int
    device: DeviceName
    batch_size: int

    def count_tokens(self, text: str) -> int: ...

    def embed_query(self, text: str) -> Vectors: ...

    def embed_passages(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        cancel: _CancelFlag | None = None,
        on_batch_reduced: Callable[[int], None] | None = None,
    ) -> Vectors: ...

    def close(self) -> None: ...


def is_out_of_memory(exc: BaseException) -> bool:
    """An ONNX Runtime CUDA allocation failure (ORT raises its own Exception classes)."""
    if not isinstance(exc, Exception) or isinstance(exc, MemoryError):
        return False  # host RAM: a smaller batch does not help
    message = str(exc).lower()
    return any(marker in message for marker in _OOM_MARKERS)


def _normalize(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # a zero vector stays zero
    return (vectors / norms).astype(np.float32, copy=False)


def token_counter(model_dir: Path) -> Callable[[str], int]:
    """``OnnxEmbedder.count_tokens`` without loading the model."""
    path = model_dir / _TOKENIZER_FILE
    if not path.is_file():
        raise ModelMissing(f"embedding model file missing: {path.name}", role="embedding")
    try:
        tokenizer = _load_tokenizer(path)
    except Exception as exc:
        raise ModelInitFailed(f"cannot load the tokenizer: {exc}") from None
    return lambda text: len(tokenizer.encode(text).ids)


def _load_tokenizer(path: Path) -> Any:
    from tokenizers import Tokenizer

    tokenizer: Any = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if tokenizer.token_to_id(_PAD_TOKEN) != _PAD_ID:
        raise ValueError(f"the tokenizer's pad token {_PAD_TOKEN} must have id {_PAD_ID}")
    return tokenizer


class OnnxEmbedder:
    """The embedding model on ONNX Runtime with a ``tokenizers`` tokenizer (LLD §5.4)."""

    def __init__(self, model_dir: Path, *, name: str, dim: int, device: DeviceName) -> None:
        model = model_dir / _MODEL_FILE
        tokenizer = model_dir / _TOKENIZER_FILE
        for path in (model, tokenizer):
            if not path.is_file():
                raise ModelMissing(f"embedding model file missing: {path.name}", role="embedding")
        self.name = name
        self.dim = dim
        self.device: DeviceName = device
        self.batch_size = EMBED_BATCH if device == "cuda" else EMBED_BATCH_CPU
        self._max_batch: int | None = None  # set by the out-of-memory halving
        try:
            import onnxruntime as ort

            self._tokenizer: Any = _load_tokenizer(tokenizer)
            if device == "cuda":
                providers: list[Any] = [
                    ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
                    "CPUExecutionProvider",
                ]
            else:
                providers = ["CPUExecutionProvider"]
            self._session: Any = ort.InferenceSession(str(model), providers=providers)
        except Exception as exc:
            raise ModelInitFailed(f"cannot load the embedding model: {exc}") from None
        if device == "cuda" and "CUDAExecutionProvider" not in self._session.get_providers():
            self._session = None
            raise ModelInitFailed("the CUDA execution provider is not available")
        try:
            warm = self._embed_batch(["a"])
        except Exception as exc:
            self._session = None
            raise ModelInitFailed(f"embedding model warm-up failed: {exc}") from None
        if not np.isfinite(warm).all():
            self._session = None
            raise ModelInitFailed("embedding model warm-up gave non-finite values")
        if warm.shape != (1, dim):
            self._session = None
            raise ModelInitFailed(f"embedding dimension {warm.shape[-1]}, expected {dim}")

    @classmethod
    def from_entry(cls, entry: ModelEntry, device: DeviceName) -> OnnxEmbedder:
        if entry.dim is None:
            raise ModelInitFailed(f"model {entry.id} has no dimension in the manifest")
        return cls(entry.path, name=entry.id, dim=entry.dim, device=device)

    # --- public -------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text).ids)

    def embed_query(self, text: str) -> Vectors:
        vectors: Vectors = self.embed_passages([QUERY_PREFIX + text], batch_size=1)
        return np.asarray(vectors[0], dtype=np.float32)

    def embed_passages(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        cancel: _CancelFlag | None = None,
        on_batch_reduced: Callable[[int], None] | None = None,
    ) -> Vectors:
        if self._session is None:
            raise RuntimeError("the embedding model is closed")
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError(f"batch_size must be at least 1, got {batch_size}")
            size = min(batch_size, self._max_batch or batch_size)
        else:
            size = self.batch_size
        encodings = [self._tokenizer.encode(t) for t in texts]
        for i, enc in enumerate(encodings):
            if len(enc.ids) > MAX_LENGTH:
                raise ValueError(f"text {i} has {len(enc.ids)} tokens, over {MAX_LENGTH}")
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(encodings[i].ids))
        start = 0
        while start < len(order):
            if cancel is not None and cancel.is_set():
                raise IngestCancelled("cancelled during embedding")
            batch = order[start : start + size]
            feed = self._feed([encodings[i] for i in batch])
            try:
                vectors = self._run(feed)
            except IngestCancelled:
                raise
            except MemoryError as exc:
                raise OutOfMemory(f"embedding ran out of host memory: {exc}") from None
            except Exception as exc:
                if self.device != "cuda":
                    if is_out_of_memory(exc):
                        raise OutOfMemory(f"embedding ran out of host memory: {exc}") from None
                    raise EmbeddingFailed(
                        f"embedding failed: {type(exc).__name__}: {exc}"
                    ) from None
                if is_out_of_memory(exc) and size > 1:
                    size //= 2
                    self.batch_size = self._max_batch = size
                    log.warning("embedding out of memory; retrying with batch size %d", size)
                    if on_batch_reduced is not None:
                        on_batch_reduced(size)
                    continue
                raise GpuFailure(f"embedding failed on the GPU: {exc}") from None
            if not np.isfinite(vectors).all():  # e.g. an fp16 overflow; would break KNN silently
                raise EmbeddingFailed("the embedding model gave non-finite values")
            out[batch] = vectors
            start += len(batch)
        return out

    def close(self) -> None:
        self._session = None

    # --- internals ----------------------------------------------------------------

    def _feed(self, encodings: Sequence[Any]) -> dict[str, npt.NDArray[np.int64]]:
        width = max(len(e.ids) for e in encodings)
        ids = np.full((len(encodings), width), _PAD_ID, dtype=np.int64)
        mask = np.zeros((len(encodings), width), dtype=np.int64)
        for row, enc in enumerate(encodings):
            ids[row, : len(enc.ids)] = enc.ids
            mask[row, : len(enc.ids)] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def _run(self, feed: dict[str, npt.NDArray[np.int64]]) -> Vectors:
        """One ONNX Runtime call; CLS pooling and L2 normalization (the test seam)."""
        hidden = self._session.run(None, feed)[0]
        return _normalize(np.asarray(hidden[:, 0, :], dtype=np.float32))

    def _embed_batch(self, texts: Sequence[str]) -> Vectors:
        return self._run(self._feed([self._tokenizer.encode(t) for t in texts]))
