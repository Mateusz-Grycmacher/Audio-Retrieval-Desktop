"""Build self-test: ``ard selftest`` (LLD §11.3).

Checks that a build (from source or packaged) can run its components. CI runs it on
every built package. Qt and ``ard.core`` are imported lazily, inside the checks, so a
broken component shows up as one failed check instead of a crash at import.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Check", "CheckResult", "default_checks", "main", "run_checks"]

Check = Callable[[], str]


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run_checks(checks: Sequence[tuple[str, Check]]) -> list[CheckResult]:
    """Run every check in order; an exception fails only that check."""
    results: list[CheckResult] = []
    for name, check in checks:
        try:
            detail = check()
        except Exception as exc:  # every failure is reported, none escapes
            results.append(CheckResult(name, False, f"{type(exc).__name__}: {exc}"))
        else:
            results.append(CheckResult(name, True, detail))
    return results


def _check_version() -> str:
    from importlib.metadata import version

    return version("ard")


def _check_qt() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import __version__ as pyside_version
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    player = QMediaPlayer()
    player.deleteLater()
    del app
    return f"PySide6 {pyside_version}"


def _check_av() -> str:
    import av

    ffmpeg = av.library_versions.get("libavformat", ())
    return f"PyAV {av.__version__}, libavformat {'.'.join(map(str, ffmpeg))}"


def _database_check(work_dir: Path) -> Check:
    def check() -> str:
        from ard.core.db.connection import open_db

        conn = open_db(work_dir / "selftest.db", create=True)
        try:
            (vec,) = conn.execute("SELECT vec_version()").fetchone()
            (sqlite,) = conn.execute("SELECT sqlite_version()").fetchone()
        finally:
            conn.close()
        return f"SQLite {sqlite}, sqlite-vec {vec}"

    return check


def _check_onnxruntime() -> str:
    import onnxruntime

    providers = ", ".join(onnxruntime.get_available_providers())
    return f"onnxruntime {onnxruntime.__version__}: {providers}"


def _check_ctranslate2() -> str:
    import ctranslate2

    devices = ctranslate2.get_cuda_device_count()
    return f"ctranslate2 {ctranslate2.__version__}, CUDA devices: {devices}"


def _check_lemmatizer() -> str:
    from ard.core.text.lemma import Lemmatizer

    lemmatizer = Lemmatizer()
    words = lemmatizer.analyse("umowie")
    if not words or "umowa" not in words[0]:
        raise RuntimeError(f"unexpected analysis of a test word: {words!r}")
    return f"morfeusz2, dictionary {lemmatizer.dictionary_id}"


def _check_device() -> str:
    from ard.core.models.device import detect_device

    report = detect_device("auto")
    if report.chosen == "cuda":
        return "cuda"
    return f"cpu ({report.fallback})"


def default_checks(work_dir: Path) -> list[tuple[str, Check]]:
    return [
        ("version", _check_version),
        ("qt", _check_qt),
        ("av", _check_av),
        ("database", _database_check(work_dir)),
        ("onnxruntime", _check_onnxruntime),
        ("ctranslate2", _check_ctranslate2),
        ("lemmatizer", _check_lemmatizer),
        ("device", _check_device),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Print one line per check and a summary; 0 when every check passed, else 1."""
    del argv  # no options yet
    work_dir = Path(tempfile.mkdtemp(prefix="ard-selftest-"))
    try:
        results = run_checks(default_checks(work_dir))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    for r in results:
        print(f"{'ok  ' if r.ok else 'FAIL'} {r.name}: {r.detail}")
    failed = sum(not r.ok for r in results)
    if failed:
        print(f"selftest failed ({failed} of {len(results)})")
        return 1
    print("selftest passed")
    return 0
