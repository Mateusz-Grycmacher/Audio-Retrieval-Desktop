# PyInstaller spec for Audio Retrieval Desktop (LLD §11.2), onedir, Linux and Windows.
# Run from the repository root:
#   uv run --group build pyinstaller build/ard.spec --noconfirm --workpath build/.work --distpath dist
import sys
from pathlib import Path

import nvidia
import sqlite_vec
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

WINDOWS = sys.platform == "win32"
ROOT = Path(SPECPATH).parent  # noqa: F821 - defined by PyInstaller

# The nvidia-*-cu12 wheels are namespace packages, which collect_dynamic_libs does not find:
# copy their lib/ (Linux) or bin/ (Windows) folders explicitly, keeping the layout that
# ard.core.platform expects (M0 finding).
NVIDIA_PKGS = ["cuda_runtime", "nvjitlink", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn"]
sub = "bin" if WINDOWS else "lib"
pattern = "*.dll" if WINDOWS else "lib*.so*"
binaries = []
for root in map(Path, nvidia.__path__):
    for pkg in NVIDIA_PKGS:
        for f in (root / pkg / sub).glob(pattern):
            binaries.append((str(f), f"nvidia/{pkg}/{sub}"))
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
for f in Path(sqlite_vec.__file__).parent.glob("vec0.*"):
    binaries.append((str(f), "sqlite_vec"))

datas = [*copy_metadata("ard"), *collect_data_files("faster_whisper"), *collect_data_files("wordfreq")]

EXCLUDES = [
    # dev-only and heavy libraries that must never be bundled
    "torch", "transformers", "onnx", "mlflow", "ranx", "jiwer", "ollama",
    "tkinter", "scipy", "pyarrow", "numba", "pandas", "matplotlib", "IPython",
    "pytest", "hypothesis", "mypy",
    # Qt modules the app does not use
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
    "PySide6.Qt3DInput", "PySide6.Qt3DLogic", "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
    "PySide6.QtQuick3D", "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtGraphsWidgets",
    "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtBluetooth", "PySide6.QtNfc",
    "PySide6.QtPositioning", "PySide6.QtLocation", "PySide6.QtSensors", "PySide6.QtSerialPort",
    "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtSql", "PySide6.QtTest",
    "PySide6.QtTextToSpeech", "PySide6.QtSpatialAudio", "PySide6.QtHttpServer",
]

a = Analysis(
    [str(ROOT / "build" / "ard_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=["ard.selftest", "ard.ui.main_window", "sqlite_vec", "ctranslate2", "pynvml",
                   "onnxruntime", "faster_whisper", "av", "morfeusz2", "_morfeusz2",
                   "ard.core.text.lemma", "wordfreq", "pypdfium2", "ard.ingest.script"],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
icon = str(ROOT / "build" / "icons" / "ard.ico")

if WINDOWS:
    # ARD.exe: the GUI, no console. ard-cli.exe: selftest and the CLI, with a console.
    gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ARD", console=False, icon=icon)
    cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ard-cli", console=True, icon=icon)
    coll = COLLECT(gui, cli, a.binaries, a.datas, name="ard")
else:
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ard", console=True)
    coll = COLLECT(exe, a.binaries, a.datas, name="ard")
