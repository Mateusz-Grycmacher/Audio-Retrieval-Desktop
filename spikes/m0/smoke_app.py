"""S7: PyInstaller smoke app: start, CUDA or CPU fallback with a message, AVI playback.

    smoke_app [--selftest] [--asr MODEL_DIR AUDIO] [video]

With --selftest it runs headless checks, writes smoke_report.json next to the executable
and exits; --asr also transcribes the first 10 minutes of AUDIO with Whisper (no text is
stored); otherwise it opens a window that plays the given AVI file (or asks for one).
Self-contained on purpose (no imports from the spikes), so the same file builds on Windows.
"""

from __future__ import annotations

import ctypes
import io
import json
import multiprocessing
import os
import platform
import sys
import threading
import time
from pathlib import Path

# Polish GUI texts (R10), kept together like ard.ui.strings.
TXT_GPU = "Tryb GPU: {gpu}, sterownik {driver}"
TXT_CPU = "Tryb CPU: {reason}"
TXT_PICK = "Wybierz plik wideo"


DLL_DIRS: list = []  # handles keep the search directories registered


def preload_dlls(folder: Path) -> int:
    n = 0
    # Dependencies first: cublasLt before cublas, cudnn sub-libraries before cudnn64_9.
    for lib in sorted(folder.glob("*.dll"), key=lambda p: ("cublasLt" not in p.name, p.name)):
        try:
            ctypes.WinDLL(str(lib))  # type: ignore[attr-defined]
            n += 1
        except OSError:
            pass
    return n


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
    order = ["cuda_runtime", "nvjitlink", "cublas", "cufft", "curand", "cuda_nvrtc", "cudnn"]
    for root in roots:
        for pkg in order:
            if sys.platform == "win32":
                d = root / pkg / "bin"
                if d.is_dir():
                    # The directory alone is not enough: ONNX Runtime does not search it for
                    # cublasLt64_12.dll (error 126). Loaded modules are found by base name.
                    DLL_DIRS.append(os.add_dll_directory(str(d)))
                    n += preload_dlls(d)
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


def asr_check(model_dir: Path, audio: Path, device: str) -> dict:
    """Whisper on the detected device with the parameters of HLD 6.3."""
    import av
    import numpy as np
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    # faster_whisper.decode_audio passes `metadata_errors` to av.open, which PyAV 19 rejects;
    # the app decodes with PyAV itself (HLD 6.2), so the smoke test does the same.
    chunks = []
    res = av.AudioResampler(format="flt", layout="mono", rate=16_000)
    with av.open(str(audio)) as c:
        for frame in c.decode(audio=0):
            chunks += [f.to_ndarray()[0] for f in res.resample(frame)]
    pcm = np.concatenate(chunks)[: 600 * 16_000]
    peak, stop = [0], threading.Event()

    def poll() -> None:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        while not stop.is_set():
            peak[0] = max(peak[0], pynvml.nvmlDeviceGetMemoryInfo(h).used // 2**20)
            stop.wait(0.05)

    if device == "cuda":
        threading.Thread(target=poll, daemon=True).start()
    t0 = time.perf_counter()
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(str(model_dir), device=device, compute_type=compute)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    segments, _ = BatchedInferencePipeline(model=model).transcribe(
        pcm,
        language="pl",
        batch_size=2,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    segs = list(segments)
    asr_s = time.perf_counter() - t0
    stop.set()
    audio_s = len(pcm) / 16_000
    return {
        "device": device,
        "compute": compute,
        "batch": 2,
        "audio_s": round(audio_s, 1),
        "load_s": round(load_s, 1),
        "asr_s": round(asr_s, 1),
        "x_realtime": round(audio_s / asr_s, 1),
        "segments": len(segs),
        "words": sum(len(s.words or []) for s in segs),
        "vram_peak_mb_total": peak[0],
    }


def status_text(dev: dict) -> str:
    if dev["device"] == "cuda":
        return TXT_GPU.format(gpu=dev.get("gpu"), driver=dev.get("driver"))
    return TXT_CPU.format(reason=dev.get("reason", "?"))


def selftest(video: Path | None, asr: tuple[Path, Path] | None) -> int:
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
    if asr:
        try:
            rep["asr"] = asr_check(*asr, rep["device"]["device"])
        except Exception as exc:
            rep["asr_error"] = repr(exc)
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
    # Redirected output on Windows uses the ANSI code page, which lacks Polish letters.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    argv = sys.argv[1:]
    asr = None
    if "--asr" in argv:
        i = argv.index("--asr")
        asr = (Path(argv[i + 1]), Path(argv[i + 2]))
        del argv[i : i + 3]
    args = [a for a in argv if not a.startswith("--")]
    video = Path(args[0]) if args else None
    return selftest(video, asr) if "--selftest" in argv else gui(video)


if __name__ == "__main__":
    sys.exit(main())
