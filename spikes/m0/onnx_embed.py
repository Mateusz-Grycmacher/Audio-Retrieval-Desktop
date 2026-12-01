"""S5: embedding model and reranker as ONNX on the CUDA and CPU execution providers.

Exports the models (dev machine, network) into the git-ignored out/onnx/, converts them to
fp16, then measures load time, VRAM, throughput, fp16-vs-fp32 agreement and VRAM release
after repeated load/unload. Texts are synthetic, on neutral invented topics.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from _common import OUT, preload_cuda, save

MODELS = {
    "embedding": (
        "sdadas/mmlw-retrieval-roberta-large",
        "782c6d05aa3b87be810e06d1c798e2fa666b026a",
        "feature-extraction",
    ),
    "reranker": (
        "sdadas/polish-reranker-roberta-v3",
        "8943df3d4ffa6b829bd80acf3a9aca17c553da4e",
        "text-classification",
    ),
}
ONNX = OUT / "onnx"
MAX_LEN = 512

SENTENCES = [
    "Ciasto drożdżowe najlepiej wyrasta w ciepłym miejscu, przykryte lnianą ściereczką.",
    "Rano nad jeziorem unosiła się gęsta mgła, a wiatr ucichł zupełnie przed południem.",
    "W wymyślonej grze planszowej gracze zbierają kolorowe żetony i budują mosty.",
    "Zupę pomidorową doprawia się bazylią, solą i odrobiną śmietany na sam koniec.",
    "Prognoza zapowiada przelotne opady deszczu oraz wyraźne ochłodzenie w weekend.",
    "Każda runda zaczyna się od rzutu dwiema kośćmi i przesunięcia pionka o sumę oczek.",
]


def passage(i: int) -> str:
    words = " ".join(SENTENCES[(i + k) % len(SENTENCES)] for k in range(12))
    return " ".join(words.split()[:180])  # ~ one chunk (HLD §6.4)


# --- Export -------------------------------------------------------------------


def export(role: str) -> Path:
    """Export with torch.onnx (legacy TorchScript exporter) and convert a copy to fp16."""
    repo, rev, task = MODELS[role]
    out = ONNX / role
    fp16 = out / "model_fp16.onnx"
    if fp16.exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    import shutil

    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoModelForSequenceClassification

    cls = AutoModel if task == "feature-extraction" else AutoModelForSequenceClassification
    hf = cls.from_pretrained(repo, revision=rev).float().eval()  # some repos store fp16 weights

    class Wrapper(torch.nn.Module):
        """Keyword arguments and a plain tensor output (transformers 5 forward signature)."""

        def __init__(self) -> None:
            super().__init__()
            self.m = hf

        def forward(self, input_ids, attention_mask):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
            return out.last_hidden_state if task == "feature-extraction" else out.logits

    model = Wrapper().eval()
    shutil.copyfile(hf_hub_download(repo, "tokenizer.json", revision=rev), out / "tokenizer.json")
    ids = torch.ones((2, 16), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (ids, torch.ones_like(ids)),
            str(out / "model.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=["output"],
            dynamic_axes={
                "input_ids": {0: "b", 1: "s"},
                "attention_mask": {0: "b", 1: "s"},
                "output": {0: "b"},
            },
            opset_version=17,
            dynamo=False,
        )
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m16 = convert_float_to_float16(onnx.load(str(out / "model.onnx")), keep_io_types=True)
    onnx.save(m16, str(fp16))
    return out


# --- Measurement (each run in its own process) -----------------------------------


def vram_used() -> int:
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    return pynvml.nvmlDeviceGetMemoryInfo(h).used // 2**20


def run(role: str, provider: str, precision: str) -> dict:
    preload_cuda()
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    d = ONNX / role
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_truncation(MAX_LEN)
    tok.enable_padding(pad_id=1, pad_token="<pad>")  # noqa: S106 (RoBERTa pad token, not a secret)
    model = d / ("model_fp16.onnx" if precision == "fp16" else "model.onnx")
    providers = (
        [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
    )

    base = vram_used()
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model), providers=providers)
    load_s = time.perf_counter() - t0
    names = {i.name for i in sess.get_inputs()}

    def feed(enc):
        f = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        if "token_type_ids" in names:
            f["token_type_ids"] = np.zeros_like(f["input_ids"])
        return f

    peak = base
    r: dict = {
        "role": role,
        "provider": sess.get_providers()[0],
        "precision": precision,
        "load_s": round(load_s, 2),
    }
    if role == "embedding":
        texts = [passage(i) for i in range(64)]
        batch = 16
        t0 = time.perf_counter()
        vecs = []
        for i in range(0, len(texts), batch):
            out = sess.run(None, feed(tok.encode_batch(texts[i : i + batch])))[0]
            vecs.append(out[:, 0, :])  # CLS pooling (1_Pooling/config.json)
            peak = max(peak, vram_used())
        r["passages_per_s"] = round(len(texts) / (time.perf_counter() - t0), 1)
        v = np.concatenate(vecs)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        np.save(OUT / f"emb_{provider}_{precision}.npy", v)
        t0 = time.perf_counter()
        for _ in range(10):
            sess.run(None, feed(tok.encode_batch(["zapytanie: jak upiec ciasto drożdżowe"])))
        r["query_ms"] = round((time.perf_counter() - t0) * 100, 1)
        r["dim"] = int(v.shape[1])
    else:
        q = "Jak długo wyrasta ciasto drożdżowe?"
        pairs = [(q, passage(i)) for i in range(50)]  # top-50 candidates after fusion (HLD §7)
        t0 = time.perf_counter()
        scores = []
        for i in range(0, len(pairs), 10):
            enc = tok.encode_batch(pairs[i : i + 10])
            scores.append(sess.run(None, feed(enc))[0][:, 0])
            peak = max(peak, vram_used())
        r["rerank_50_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        np.save(OUT / f"rr_{provider}_{precision}.npy", np.concatenate(scores))
    r["vram_delta_mb"] = peak - base

    # Repeated unload/load in the same process: does VRAM go back down?
    after = []
    for _ in range(3):
        del sess
        gc.collect()
        after.append(vram_used() - base)
        sess = ort.InferenceSession(str(model), providers=providers)
    del sess
    gc.collect()
    after.append(vram_used() - base)
    r["vram_after_unload_mb"] = after
    return r


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--run":
        print(json.dumps(run(sys.argv[2], sys.argv[3], sys.argv[4])))
        return
    for role in MODELS:
        export(role)
    runs = []
    for role in MODELS:
        for provider, precision in (
            ("CUDAExecutionProvider", "fp16"),
            ("CUDAExecutionProvider", "fp32"),
            ("CPUExecutionProvider", "fp32"),
        ):
            proc = subprocess.run(  # noqa: S603 (own script, argument list)
                [sys.executable, __file__, "--run", role, provider, precision],
                capture_output=True,
                text=True,
                cwd=Path(__file__).parent,
                env={**os.environ},
                check=False,
            )
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
            res = (
                json.loads(lines[-1])
                if lines
                else {"role": role, "provider": provider, "error": proc.stderr[-800:]}
            )
            print(res, file=sys.stderr)
            runs.append(res)

    import numpy as np

    cmp = {}
    for prefix in ("emb", "rr"):
        a = OUT / f"{prefix}_CUDAExecutionProvider_fp16.npy"
        b = OUT / f"{prefix}_CPUExecutionProvider_fp32.npy"
        if a.exists() and b.exists():
            x, y = np.load(a), np.load(b)
            if prefix == "emb":
                cmp["embedding_cosine_min"] = round(float(np.min(np.sum(x * y, axis=1))), 6)
            else:
                cmp["reranker_max_abs_diff"] = round(float(np.max(np.abs(x - y))), 5)
                cmp["reranker_same_order"] = bool((np.argsort(-x) == np.argsort(-y)).all())
    sizes = {
        p.relative_to(ONNX).as_posix(): round(p.stat().st_size / 2**20)
        for p in ONNX.rglob("*.onnx*")
    }
    save("onnx_embed", {"runs": runs, "fp16_gpu_vs_fp32_cpu": cmp, "file_sizes_mb": sizes})


if __name__ == "__main__":
    main()
