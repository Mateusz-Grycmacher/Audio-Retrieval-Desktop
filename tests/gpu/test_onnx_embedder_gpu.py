"""`OnnxEmbedder` with the real embedding model on CUDA (LLD §5.4, §10.5).

Dev machine only (`gpu` + `models`). The model directory (with `model.onnx` and
`tokenizer.json`) comes from `ARD_TEST_EMBEDDING_DIR`; skipped with a reason when unset.
Passages are synthetic Polish texts built from generic topic sentences with a seeded RNG.
Load time, throughput and peak VRAM are printed (run with `-s`), never asserted.
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ard.core import platform
from ard.core.models import onnx as onnx_mod

pytestmark = [pytest.mark.gpu, pytest.mark.models, pytest.mark.timeout(900)]

DIM = 1024
SEED = 20261210
PASSAGE_WORDS = 180

TOPICS: dict[str, list[str]] = {
    "astronomia": [
        "Teleskop zbiera światło odległych gwiazd i galaktyk.",
        "Planety krążą wokół Słońca po orbitach eliptycznych.",
        "Obserwacje nieba najlepiej prowadzić z dala od świateł miasta.",
        "Księżyc ma fazy, ponieważ widzimy różną część jego oświetlonej strony.",
        "Komety mają warkocze skierowane zawsze od Słońca.",
        "Gwiazdy różnią się jasnością, temperaturą i barwą.",
    ],
    "ogrodnictwo": [
        "Pomidory sadzimy w ciepłym i nasłonecznionym miejscu ogrodu.",
        "Glebę przed siewem warto spulchnić i nawieźć kompostem.",
        "Podlewanie najlepiej wykonywać rano lub wieczorem.",
        "Chwasty odbierają roślinom wodę i składniki odżywcze.",
        "Drzewa owocowe przycina się zwykle późną zimą.",
        "Nasiona marchwi kiełkują powoli i potrzebują wilgoci.",
    ],
    "żeglarstwo": [
        "Żaglówka płynie dzięki sile wiatru działającej na żagle.",
        "Przed rejsem należy sprawdzić prognozę pogody na jeziorze.",
        "Kamizelka ratunkowa jest obowiązkowa dla każdego członka załogi.",
        "Zwrot przez sztag wykonuje się, przechodząc dziobem przez linię wiatru.",
        "Ster pozwala utrzymać kurs łodzi względem brzegu.",
        "Węzeł ósemkowy zabezpiecza linę przed wysunięciem z bloczka.",
    ],
    "kuchnia": [
        "Ciasto drożdżowe musi wyrosnąć w ciepłym miejscu.",
        "Zupę pomidorową gotujemy na wywarze z warzyw.",
        "Mąkę przesiewamy, aby ciasto było lżejsze i puszyste.",
        "Pierogi lepimy z cienko rozwałkowanego ciasta.",
        "Przyprawy dodajemy pod koniec duszenia mięsa.",
        "Piekarnik nagrzewamy przed włożeniem blachy z ciastem.",
    ],
    "kolej": [
        "Pociąg pospieszny zatrzymuje się tylko na większych stacjach.",
        "Rozkład jazdy zmienia się zwykle w grudniu.",
        "Bilet należy skasować przed wejściem do wagonu.",
        "Semafor pokazuje maszyniście, czy tor jest wolny.",
        "Lokomotywa elektryczna pobiera prąd z sieci trakcyjnej.",
        "Peron drugi znajduje się za przejściem podziemnym.",
    ],
}
QUERIES = {
    "astronomia": "jak obserwować gwiazdy przez teleskop",
    "ogrodnictwo": "kiedy sadzić pomidory i jak podlewać ogród",
    "żeglarstwo": "jak sterować żaglówką na wietrze",
    "kuchnia": "jak upiec ciasto drożdżowe",
    "kolej": "gdzie zatrzymuje się pociąg pospieszny",
}


def _env_dir(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    path = Path(value)
    if not (path / "model.onnx").is_file() or not (path / "tokenizer.json").is_file():
        pytest.fail(f"{name} does not hold model.onnx and tokenizer.json")
    return path


def _passage(rng: random.Random, topic: str) -> str:
    words: list[str] = []
    while len(words) < PASSAGE_WORDS:
        words.extend(rng.choice(TOPICS[topic]).split())
    return " ".join(words[:PASSAGE_WORDS])


def _passages(n: int) -> tuple[list[str], list[str]]:
    rng = random.Random(SEED)  # noqa: S311 - synthetic text, not security
    names = sorted(TOPICS)
    topics = [names[i % len(names)] for i in range(n)]
    return [_passage(rng, t) for t in topics], topics


@pytest.fixture(scope="module")
def model_dir() -> Path:
    path = _env_dir("ARD_TEST_EMBEDDING_DIR")
    libs = platform.current().prepare_cuda_libs()  # as detect_device does in the app (LLD §5.1)
    if libs.error or libs.missing:
        pytest.skip(f"CUDA libraries unavailable: {libs}")
    return path


class _VramSampler:
    """Polls used VRAM of GPU 0 with pynvml in a thread; reports the peak in MiB."""

    def __init__(self) -> None:
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.baseline_mb = self._used_mb()
        self.peak_mb = self.baseline_mb
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _used_mb(self) -> float:
        return float(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used) / 2**20

    def _loop(self) -> None:
        while not self._stop.wait(0.01):
            self.peak_mb = max(self.peak_mb, self._used_mb())

    def __enter__(self) -> _VramSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._used_mb())
        self._nvml.nvmlShutdown()


@pytest.fixture(scope="module")
def cuda_embedder(model_dir: Path) -> Iterator[Any]:
    with _VramSampler() as vram:
        t0 = time.perf_counter()
        e = onnx_mod.OnnxEmbedder(model_dir, name="embedding", dim=DIM, device="cuda")
        load_s = time.perf_counter() - t0
        passages, _ = _passages(64)
        t0 = time.perf_counter()
        e.embed_passages(passages, batch_size=onnx_mod.EMBED_BATCH)
        rate = len(passages) / (time.perf_counter() - t0)
    print(
        f"\nembedding cuda: load {load_s:.2f} s, {rate:.1f} passages/s at batch "
        f"{onnx_mod.EMBED_BATCH}, peak VRAM +{vram.peak_mb - vram.baseline_mb:.0f} MiB "
        f"(batch size now {e.batch_size})"
    )
    yield e
    e.close()


def test_onnx_embedder_cuda_output_has_model_dim(cuda_embedder: Any) -> None:
    assert cuda_embedder.device == "cuda"
    assert cuda_embedder.dim == DIM
    out = cuda_embedder.embed_passages(_passages(2)[0])
    assert out.shape == (2, DIM)
    assert out.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-3)
    assert cuda_embedder.embed_query("pytanie testowe").shape == (DIM,)


def test_onnx_embedder_cuda_matches_cpu(model_dir: Path, cuda_embedder: Any) -> None:
    passages, _ = _passages(20)
    gpu = cuda_embedder.embed_passages(passages)
    cpu_embedder = onnx_mod.OnnxEmbedder(model_dir, name="embedding", dim=DIM, device="cpu")
    try:
        t0 = time.perf_counter()
        cpu = cpu_embedder.embed_passages(passages)
        rate = len(passages) / (time.perf_counter() - t0)
    finally:
        cpu_embedder.close()
    print(f"\nembedding cpu: {rate:.2f} passages/s")
    cosine = np.sum(gpu.astype(np.float64) * cpu.astype(np.float64), axis=1)
    assert cosine.min() >= 0.9999, cosine


def test_onnx_embedder_query_ranks_passage_of_its_topic_first(cuda_embedder: Any) -> None:
    passages, topics = _passages(len(TOPICS))  # one passage per topic
    p = cuda_embedder.embed_passages(passages)
    for topic, query in QUERIES.items():
        scores = p @ cuda_embedder.embed_query(query)
        assert topics[int(np.argmax(scores))] == topic, (topic, scores)


def test_onnx_embedder_padding_does_not_change_a_short_passage(cuda_embedder: Any) -> None:
    """RoBERTa position ids depend on the pad id; a wrong one shifts only padded rows."""
    short = "Teleskop zbiera światło odległych gwiazd i galaktyk."
    long = _passages(1)[0][0]
    alone = cuda_embedder.embed_passages([short])[0]
    padded = cuda_embedder.embed_passages([short, long], batch_size=2)[0]
    assert float(alone @ padded) >= 0.9999


def test_onnx_embedder_vram_at_the_longest_batch(cuda_embedder: Any) -> None:
    """Prints the worst-case peak: a full batch of texts close to MAX_LENGTH."""
    words = " ".join(_passages(4)[0]).split()
    while cuda_embedder.count_tokens(" ".join(words)) > onnx_mod.MAX_LENGTH:
        words.pop()
    with _VramSampler() as vram:
        out = cuda_embedder.embed_passages([" ".join(words)] * onnx_mod.EMBED_BATCH)
    assert np.isfinite(out).all()
    print(f"\n{onnx_mod.EMBED_BATCH} x {onnx_mod.MAX_LENGTH} tokens: {vram.peak_mb:.0f} MiB used")
