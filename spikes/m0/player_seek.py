"""S6: QMediaPlayer (FFmpeg backend) on AVI files: duration, playback and seek accuracy.

After setPosition(t) the first video frame delivered to a QVideoSink is compared with t.
Runs on the generated files from S3 and on the client's sample when ARD_TEST_MEDIA is set
(reported by neutral IDs only). Headless: QT_QPA_PLATFORM=offscreen.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from _common import OUT, save
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer, QUrl
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtWidgets import QApplication

TIMEOUT_MS = 5000


def wait(signal, predicate, timeout=TIMEOUT_MS) -> bool:
    loop = QEventLoop()
    ok = {"v": predicate()}

    def check(*_):
        if predicate():
            ok["v"] = True
            loop.quit()

    if ok["v"]:
        return True
    signal.connect(check)
    QTimer.singleShot(timeout, loop.quit)
    loop.exec()
    signal.disconnect(check)
    return ok["v"]


def probe(path: Path) -> dict:
    player = QMediaPlayer()
    sink = QVideoSink()
    player.setVideoSink(sink)
    frames: list[float] = []
    sink.videoFrameChanged.connect(lambda f: frames.append(f.startTime() / 1e6))
    r: dict = {}
    t0 = time.perf_counter()
    player.setSource(QUrl.fromLocalFile(str(path)))
    loaded = wait(
        player.mediaStatusChanged,
        lambda: (
            player.mediaStatus()
            in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.InvalidMedia)
        ),
    )
    r["load_ms"] = round((time.perf_counter() - t0) * 1000)
    r["status"] = player.mediaStatus().name
    if not loaded or player.mediaStatus() == QMediaPlayer.MediaStatus.InvalidMedia:
        r["error"] = player.errorString() or "not loaded"
        return r
    r["duration_s"] = round(player.duration() / 1000, 3)
    r["seekable"] = player.isSeekable()

    player.play()
    r["plays"] = wait(sink.videoFrameChanged, lambda: len(frames) > 3)
    dur = player.duration() / 1000
    targets = [t for t in (30.0, 90.0, dur / 2, dur - 20) if 0 < t < dur]
    errs, lat = [], []
    for target in targets:
        frames.clear()
        t0 = time.perf_counter()
        player.setPosition(int(target * 1000))
        got = wait(sink.videoFrameChanged, lambda tg=target: any(f >= tg - 15 for f in frames))
        lat.append(round((time.perf_counter() - t0) * 1000))
        hit = [f for f in frames if f >= target - 15]
        errs.append(round(hit[0] - target, 3) if got and hit else None)
    player.stop()
    r["seek_errors_s"] = errs
    r["seek_latency_ms"] = lat
    return r


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    from PySide6.QtMultimedia import QMediaFormat  # noqa: F401  (ensures the plugin loads)

    report: dict = {
        "qt": QCoreApplication.applicationVersion() or "",
        "generated": {},
        "client": {},
    }
    import PySide6

    report["pyside6"] = PySide6.__version__
    for p in sorted((OUT / "gen").glob("*.avi")):
        report["generated"][p.stem] = probe(p)
    media = os.environ.get("ARD_TEST_MEDIA")
    if media:
        files = sorted(Path(media).rglob("*.avi")) + sorted(Path(media).rglob("*.AVI"))
        for i, f in enumerate(files, 1):
            report["client"][f"sample_{i:02d}"] = probe(f)
    else:
        report["client"] = "ARD_TEST_MEDIA not set"
    save("player_seek", report)
    app.quit()


if __name__ == "__main__":
    main()
