"""`FakeEmbedder` keeps the `Embedder` contract (LLD §5.4, §10.3). Synthetic texts only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from ard.core import errors
from ard.core.models.onnx import Embedder
from fakes import FakeEmbedder

TEXTS = [
    "Całka oznaczona funkcji ciągłej",
    "całka nieoznaczona i pochodna funkcji",
    "Rejs żaglówką po jeziorze",
    "",
    "Macierz odwrotna istnieje gdy wyznacznik jest różny od zera",
]


@dataclass
class CountingFlag:
    set_after: int | None = None
    calls: int = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.set_after is not None and self.calls > self.set_after


def test_fake_embedder_defaults_match_lld() -> None:
    e = FakeEmbedder()
    assert (e.name, e.dim, e.device) == ("fake-embedder", 1024, "cpu")


def test_fake_embedder_is_deterministic_across_instances() -> None:
    np.testing.assert_array_equal(
        FakeEmbedder().embed_passages(TEXTS), FakeEmbedder().embed_passages(TEXTS)
    )


def test_fake_embedder_rows_are_normalized_float32_and_empty_text_is_zero() -> None:
    out = FakeEmbedder().embed_passages(TEXTS)
    assert out.shape == (len(TEXTS), 1024)
    assert out.dtype == np.float32
    norms = np.linalg.norm(out, axis=1)
    np.testing.assert_allclose(np.delete(norms, 3), 1.0, atol=1e-6)
    assert norms[3] == 0.0


def test_fake_embedder_texts_sharing_words_are_closer() -> None:
    e = FakeEmbedder()
    q = e.embed_query("całka funkcji")
    p = e.embed_passages(TEXTS)
    scores = p @ q
    assert scores[0] > scores[2]
    assert scores[1] > scores[2]
    assert int(np.argmax(scores)) in (0, 1)


def test_fake_embedder_is_case_insensitive() -> None:
    e = FakeEmbedder()
    np.testing.assert_array_equal(e.embed_query("CAŁKA Funkcji"), e.embed_query("całka funkcji"))


def test_fake_embedder_count_tokens_is_words_plus_two() -> None:
    assert FakeEmbedder().count_tokens("jeden dwa trzy") == 5
    assert FakeEmbedder().count_tokens("") == 2


def test_fake_embedder_honours_batch_size_and_records_calls() -> None:
    e = FakeEmbedder()
    e.embed_passages(TEXTS, batch_size=2)
    assert e.batches == [2, 2, 1]
    assert e.calls[-1].kind == "passages"
    assert e.calls[-1].texts == tuple(TEXTS)
    assert e.calls[-1].batch_size == 2


@pytest.mark.parametrize("set_after", [0, 1, 2])
def test_fake_embedder_checks_cancel_before_every_batch(set_after: int) -> None:
    e = FakeEmbedder()
    with pytest.raises(errors.IngestCancelled):
        e.embed_passages(TEXTS, batch_size=2, cancel=CountingFlag(set_after))
    assert len(e.batches) == set_after


def test_fake_embedder_rejects_text_over_max_length() -> None:
    with pytest.raises(ValueError):
        FakeEmbedder().embed_passages(["słowo " * 511])


def test_fake_embedder_after_close_raises_runtime_error() -> None:
    e = FakeEmbedder()
    e.close()
    with pytest.raises(RuntimeError):
        e.embed_passages(TEXTS)


def test_fake_embedder_batch_size_none_uses_its_current_size() -> None:
    fake = FakeEmbedder(batch_size=2)
    embedder: Embedder = fake
    embedder.embed_passages(["a", "b", "c"], batch_size=None)
    assert fake.batches == [2, 1]
