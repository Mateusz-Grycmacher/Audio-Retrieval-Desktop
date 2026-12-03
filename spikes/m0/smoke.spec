# PyInstaller spec for the M0 smoke app (onedir). Build from spikes/m0:
#   uv run --all-groups python make_tiny_onnx.py
#   uv run --all-groups pyinstaller smoke.spec --noconfirm --workpath out/build --distpath out/dist
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

import sqlite_vec
import nvidia

# The nvidia-*-cu12 wheels are namespace packages, which collect_dynamic_libs does not find:
# copy their lib/ (Linux) or bin/ (Windows) folders explicitly, keeping the layout.
nvidia_pkgs = ["cuda_runtime", "nvjitlink", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn"]
binaries = []
sub = "bin" if sys.platform == "win32" else "lib"
pattern = "*.dll" if sys.platform == "win32" else "lib*.so*"
for root in map(Path, nvidia.__path__):
    for pkg in nvidia_pkgs:
        for f in (root / pkg / sub).glob(pattern):
            binaries.append((str(f), f"nvidia/{pkg}/{sub}"))
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
for f in Path(sqlite_vec.__file__).parent.glob("vec0.*"):
    binaries.append((str(f), "sqlite_vec"))

a = Analysis(
    ["smoke_app.py"],
    binaries=binaries,
    datas=[("out/smoke/tiny.onnx", "."), *collect_data_files("faster_whisper")],
    hiddenimports=["sqlite_vec", "ctranslate2", "pynvml", "onnxruntime", "faster_whisper"],
    excludes=["torch", "transformers", "onnx", "mlflow", "tkinter", "PySide6.QtWebEngineCore",
              "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick3D"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ard-smoke", console=True)
coll = COLLECT(exe, a.binaries, a.datas, name="ard-smoke")
