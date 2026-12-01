"""S7: PyInstaller smoke app: start, CUDA or CPU fallback with a message, AVI playback.

    smoke_app [--selftest] [video]

With --selftest it runs headless checks, writes smoke_report.json next to the executable
and exits; otherwise it opens a window that plays the given AVI file (or asks for one).
Self-contained on purpose (no imports from the spikes), so the same file builds on Windows.
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import os
import platform
import sys
import time
from pathlib import Path

# Polish GUI texts (R10), kept together like ard.ui.strings.
TXT_GPU = "Tryb GPU: {gpu}, sterownik {driver}"
TXT_CPU = "Tryb CPU: {reason}"
TXT_PICK = "Wybierz plik wideo"


def base_dir() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parent))


def load_cuda_libs() -> int:
    """Make the CUDA libraries from the nvidia-*-cu12 wheels loadable (bundled or in the venv)."""
    roots = [base_dir() / "nvidia"]
    try:
        import nvidia

        roots += [Path(p) for p in nvidia.__path__]
    except ImportError:
        pass
    n = 0
    order = ["cuda_runtime", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn"]
    for root in roots:
        for pkg in order:
            if sys.platform == "win32":
                d = root / pkg / "bin"
                if d.is_dir():
                    os.add_dll_directory(str(d))
                    n += 1
            else:
                for lib in sorted((root / pkg / "lib").glob("lib*.so*")):
                    try:
                        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                        n += 1
                    except OSError:
                        pass
    return n


def detect_device() -> dict:
    r: dict = {"device": "cpu"}
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        r["gpu"] = pynvml.nvmlDeviceGetName(h)
        r["driver"] = pynvml.nvmlSystemGetDriverVersion()
        pynvml.nvmlShutdown()
    except Exception as exc:
        r["reason"] = f"brak sterownika NVIDIA ({type(exc).__name__})"
        return r
    r["cuda_libs"] = load_cuda_libs()
    try:
        import onnxruntime as ort

        model = base_dir() / "tiny.onnx"
        sess = ort.InferenceSession(
            str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        r["ort_providers"] = sess.get_providers()
        import numpy as np

        a = np.ones((8, 8), dtype=np.float32)
        sess.run(None, {"a": a, "b": a})
        if sess.get_providers()[0] == "CUDAExecutionProvider":
            r["device"] = "cuda"
        else:
            r["reason"] = "CUDA niedostępna w ONNX Runtime"
    except Exception as exc:
        r["reason"] = f"błąd ONNX Runtime ({type(exc).__name__})"
    try:
        import ctranslate2

        r["ct2_cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception as exc:
        r["ct2_error"] = type(exc).__name__
    return r


def status_text(dev: dict) -> str:
    if dev["device"] == "cuda":
        return TXT_GPU.format(gpu=dev.get("gpu"), driver=dev.get("driver"))
    return TXT_CPU.format(reason=dev.get("reason", "?"))


def selftest(video: Path | None) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEventLoop, QTimer, QUrl
    from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    rep: dict = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "frozen": getattr(sys, "frozen", False),
    }
    t0 = time.perf_counter()
    rep["device"] = detect_device()
    rep["device_s"] = round(time.perf_counter() - t0, 2)
    rep["status_text"] = status_text(rep["device"])
    try:
        import sqlite3

        import av
        import sqlite_vec

        c = sqlite3.connect(":memory:")
        c.enable_load_extension(True)
        sqlite_vec.load(c)
        c.enable_load_extension(False)
        rep["sqlite_vec"] = c.execute("select vec_version()").fetchone()[0]
        rep["pyav"] = av.__version__
    except Exception as exc:
        rep["libs_error"] = repr(exc)
    # Load the native inference libraries on the CPU even without a GPU, so a missing
    # Visual C++ runtime or DLL shows up on a clean Windows.
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(base_dir() / "tiny.onnx"), providers=["CPUExecutionProvider"]
        )
        a = np.ones((8, 8), dtype=np.float32)
        rep["ort_cpu_ok"] = bool(sess.run(None, {"a": a, "b": a})[0][0, 0] == 8.0)
        rep["ort_version"] = ort.__version__
    except Exception as exc:
        rep["ort_cpu_error"] = repr(exc)
    try:
        import ctranslate2

        rep["ct2_version"] = ctranslate2.__version__
        rep["ct2_cpu_compute_types"] = sorted(ctranslate2.get_supported_compute_types("cpu"))
    except Exception as exc:
        rep["ct2_error"] = repr(exc)
    if video:
        player, sink, frames = QMediaPlayer(), QVideoSink(), []
        player.setVideoSink(sink)
        sink.videoFrameChanged.connect(lambda f: frames.append(f.startTime() / 1e6))
        player.setSource(QUrl.fromLocalFile(str(video)))
        player.play()
        loop = QEventLoop()
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        player.setPosition(60_000)
        frames.clear()
        QTimer.singleShot(1500, loop.quit)
        loop.exec()
        rep["video"] = {
            "duration_s": player.duration() / 1000,
            "error": player.errorString(),
            "frames_after_seek": len(frames),
            "first_after_seek_s": frames[0] if frames else None,
        }
        player.stop()
    out = (
        Path(sys.executable).parent / "smoke_report.json"
        if rep["frozen"]
        else Path("smoke_report.json")
    )
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    app.quit()
    return 0


def gui(video: Path | None) -> int:
    from PySide6.QtCore import QUrl
    from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
    from PySide6.QtMultimediaWidgets import QVideoWidget
    from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QVBoxLayout, QWidget

    app = QApplication(sys.argv)
    w = QWidget()
    w.setWindowTitle("ARD smoke test")
    lay = QVBoxLayout(w)
    label = QLabel(status_text(detect_device()))
    vw = QVideoWidget()
    lay.addWidget(label)
    lay.addWidget(vw, 1)
    w.resize(800, 520)
    w.show()
    if video is None:
        name, _ = QFileDialog.getOpenFileName(w, TXT_PICK, "", "Wideo (*.avi *.mp4 *.mkv)")
        video = Path(name) if name else None
    player, audio = QMediaPlayer(), QAudioOutput()
    player.setAudioOutput(audio)
    player.setVideoOutput(vw)
    if video:
        player.setSource(QUrl.fromLocalFile(str(video)))
        player.play()
    return app.exec()


def main() -> int:
    multiprocessing.freeze_support()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    video = Path(args[0]) if args else None
    return selftest(video) if "--selftest" in sys.argv else gui(video)


if __name__ == "__main__":
    sys.exit(main())
