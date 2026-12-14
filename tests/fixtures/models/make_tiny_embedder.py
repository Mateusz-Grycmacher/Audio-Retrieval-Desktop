"""Generate the tiny embedding model fixture (LLD §10.2): ``tiny_embedder/``.

Run from the repository root (needs ``onnx`` from the ``spike`` group):

    uv run --group spike python -I tests/fixtures/models/make_tiny_embedder.py

Writes ``model.onnx`` and ``tokenizer.json``. Both are committed; the SHA-256 of each is
pinned in ``tests/unit/test_onnx_embedder.py`` (rerun this script and update the pins
only on a deliberate change). The output is byte-for-byte deterministic.

Model: inputs ``input_ids`` and ``attention_mask`` ([B, T] int64), output
``last_hidden_state`` ([B, T, DIM] float32). Every position holds the mask-weighted mean
of the rows of a fixed embedding table (``TABLE``, seeded) over the non-padding tokens, so
the first-token (CLS) vector depends on the whole text and padding does not change it.

Tokenizer: WordLevel over a small synthetic vocabulary, whitespace split (punctuation stays
inside a word, so ``zapytanie:`` is one token), template ``<s> $A </s>``; no padding or
truncation configured (the embedder sets them).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers, processors

OUT_DIR = Path(__file__).resolve().parent / "tiny_embedder"
DIM = 8
SEED = 20261210
OPSET = 17
IR_VERSION = 10

SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]  # ids 0, 1, 2, 3
WORDS = [
    "zapytanie:",
    "wykład",
    "sesja",
    "pomiar",
    "wynik",
    "metoda",
    "próba",
    "zbiór",
    "wartość",
    "funkcja",
    "przykład",
    "zadanie",
    "dowód",
    "twierdzenie",
    "liczba",
    "macierz",
    "wektor",
    "przestrzeń",
    "granica",
    "całka",
    "pochodna",
    "szereg",
    "ciąg",
    "zbieżność",
    "równanie",
    "układ",
    "rozwiązanie",
    "warunek",
    "założenie",
    "wniosek",
    "definicja",
    "własność",
    "kolejny",
    "pierwszy",
    "drugi",
    "trzeci",
    "ostatni",
    "duży",
    "mały",
    "prosty",
    "złożony",
    "ważny",
    "teraz",
    "potem",
    "dlatego",
    "jednak",
    "oraz",
    "albo",
    "jest",
    "mamy",
    "widać",
    "liczymy",
]


def vocab() -> dict[str, int]:
    tokens = SPECIALS + WORDS
    assert len(set(tokens)) == len(tokens)
    return {t: i for i, t in enumerate(tokens)}


def table(size: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return rng.standard_normal((size, DIM)).astype(np.float32)


def build_model(weights: np.ndarray) -> onnx.ModelProto:
    b, t = "batch", "seq"
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, [b, t]),
        helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [b, t]),
    ]
    outputs = [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, [b, t, DIM])]
    inits = [
        numpy_helper.from_array(weights, "table"),
        numpy_helper.from_array(np.array([2], dtype=np.int64), "axis2"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axis1"),
    ]
    nodes = [
        helper.make_node("Gather", ["table", "input_ids"], ["emb"], axis=0),  # [B,T,D]
        helper.make_node("Cast", ["attention_mask"], ["maskf"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["maskf", "axis2"], ["mask3"]),  # [B,T,1]
        helper.make_node("Mul", ["emb", "mask3"], ["weighted"]),
        helper.make_node("ReduceSum", ["weighted", "axis1"], ["total"], keepdims=1),  # [B,1,D]
        helper.make_node("ReduceSum", ["mask3", "axis1"], ["count"], keepdims=1),  # [B,1,1]
        helper.make_node("Div", ["total", "count"], ["mean"]),  # [B,1,D]
        helper.make_node("Shape", ["emb"], ["emb_shape"]),
        helper.make_node("Expand", ["mean", "emb_shape"], ["last_hidden_state"]),  # [B,T,D]
    ]
    graph = helper.make_graph(nodes, "tiny_embedder", inputs, outputs, inits)
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", OPSET)],
        producer_name="ard-tests",
        producer_version="1",
    )
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def build_tokenizer(v: dict[str, int]) -> Tokenizer:
    tok = Tokenizer(models.WordLevel(vocab=v, unk_token="<unk>"))  # noqa: S106 - a token, not a secret
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", v["<s>"]), ("</s>", v["</s>"])],
    )
    tok.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>"])
    return tok


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v = vocab()
    model = build_model(table(len(v)))
    (OUT_DIR / "model.onnx").write_bytes(model.SerializeToString(deterministic=True))
    build_tokenizer(v).save(str(OUT_DIR / "tokenizer.json"), pretty=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
