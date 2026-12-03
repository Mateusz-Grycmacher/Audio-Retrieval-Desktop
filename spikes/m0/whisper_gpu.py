"""S4: faster-whisper large-v3 on the RTX 3060: peak VRAM, real-time factor, batch size.

Uses open Polish speech (OPEN_MEDIA.md). Every configuration runs in its own process,
so the peak VRAM of one run does not leak into the next. No transcript text is stored.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from _common import OUT, preload_cuda, save

AUDIO = OUT / "open" / "pl_speech_01.mp3"
SECONDS = 600  # first 10 minutes
# Run 1 (batch 8/12/16, beam 5, fp16 and int8_float16) ran out of memory on 6 GB; see M0 notes.
CONFIGS = [
    {"model": "large-v3", "device": "cuda", "compute": "float16", "batch": 1, "beam": 5},
    {"model": "large-v3", "device": "cuda", "compute": "float16", "batch": 2, "beam": 5},
    {"model": "large-v3", "device": "cuda", "compute": "float16", "batch": 4, "beam": 5},
    {"model": "large-v3", "device": "cuda", "compute": "float16", "batch": 4, "beam": 1},
    {"model": "large-v3", "device": "cuda", "compute": "float16", "batch": 8, "beam": 1},
    {"model": "large-v3", "device": "cuda", "compute": "int8_float16", "batch": 4, "beam": 5},
    {"model": "large-v3", "device": "cuda", "compute": "int8_float16", "batch": 8, "beam": 5},
    {"model": "large-v3-turbo", "device": "cuda", "compute": "float16", "batch": 8, "beam": 5},
]


# Hugging Face revisions the M0 numbers were measured on.
REVISIONS = {
    "large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
}


def load_audio(path: Path, seconds: int):
    import av
    import numpy as np

    res = av.AudioResampler(format="flt", layout="mono", rate=16_000)
    chunks, n = [], 0
    with av.open(str(path)) as c:
        for frame in c.decode(audio=0):
            for out in res.resample(frame):
                arr = out.to_ndarray()[0]
                chunks.append(arr)
                n += arr.size
            if n >= seconds * 16_000:
                break
    return np.concatenate(chunks)[: seconds * 16_000]


class VramPeak:
    def __init__(self) -> None:
        import pynvml

        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.base = self.used()
        self.peak = self.base
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()

    def used(self) -> int:
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used // 2**20

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.used())
            self._stop.wait(0.05)

    def stop(self) -> dict:
        self._stop.set()
        self._t.join()
        return {"vram_base_mb": self.base, "vram_peak_delta_mb": self.peak - self.base}


def run_one(cfg: dict) -> dict:
    preload_cuda()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    seconds = cfg.get("seconds", SECONDS)
    audio = load_audio(AUDIO, seconds)
    vram = VramPeak()
    t0 = time.perf_counter()
    model = WhisperModel(
        cfg["model"],
        device=cfg["device"],
        compute_type=cfg["compute"],
        revision=REVISIONS[cfg["model"]],
    )
    load_s = time.perf_counter() - t0
    pipe = BatchedInferencePipeline(model=model)
    t0 = time.perf_counter()
    segments, _info = pipe.transcribe(
        audio,
        language="pl",
        task="transcribe",
        batch_size=cfg["batch"],
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        beam_size=cfg.get("beam", 5),
        condition_on_previous_text=False,
    )
    segs = list(segments)
    asr_s = time.perf_counter() - t0
    words = sum(len(s.words or []) for s in segs)
    r = {
        **cfg,
        "audio_s": seconds,
        "load_s": round(load_s, 1),
        "asr_s": round(asr_s, 1),
        "rtf": round(asr_s / seconds, 4),
        "x_realtime": round(seconds / asr_s, 1),
        "segments": len(segs),
        "words": words,
        "last_end_s": round(segs[-1].end, 1) if segs else None,
        "monotonic": all(a.start <= b.start for a, b in itertools.pairwise(segs)),
    }
    r.update(vram.stop())
    return r


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--run":
        print(json.dumps(run_one(json.loads(sys.argv[2]))))
        return
    results = []
    for cfg in CONFIGS:
        proc = subprocess.run(  # noqa: S603 (own script, argument list)
            [sys.executable, __file__, "--run", json.dumps(cfg)],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
            env={**os.environ},
            check=False,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        res = json.loads(lines[-1]) if lines else {**cfg, "error": proc.stderr[-800:]}
        print(res, file=sys.stderr)
        results.append(res)
    save("whisper_gpu", {"runs": results})


if __name__ == "__main__":
    main()
