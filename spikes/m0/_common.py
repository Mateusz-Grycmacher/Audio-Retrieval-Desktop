"""Shared helpers for the M0 spikes (dev machine only, not part of the app)."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

OUT = Path(__file__).parent / "out"


def preload_cuda() -> list[str]:
    """Load the CUDA libraries shipped in the nvidia-*-cu12 wheels (Linux).

    Returns the loaded library names. On Windows the equivalent is os.add_dll_directory.
    """
    import nvidia  # namespace package from the nvidia-*-cu12 wheels

    loaded: list[str] = []
    order = ["cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn"]
    roots = [Path(p) for p in nvidia.__path__]
    for pkg in order:
        for root in roots:
            lib_dir = root / pkg / "lib"
            if not lib_dir.is_dir():
                continue
            for lib in sorted(lib_dir.glob("lib*.so*")):
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(lib.name)
                except OSError:
                    pass
    return loaded


def save(name: str, report: dict) -> Path:
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"-> {path}", file=sys.stderr)
    return path
