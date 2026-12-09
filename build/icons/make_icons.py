"""Draw the application icon (LLD §11.2): an original design, no third-party artwork.

A blue rounded square with white sound-wave bars, rendered with Qt. Run from the
repository root to regenerate both files:
    QT_QPA_PLATFORM=offscreen uv run python build/icons/make_icons.py
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath

SIZE = 256
BACKGROUND = "#1f5fa8"
BARS = (0.18, 0.36, 0.56, 0.30, 0.46, 0.22)  # bar heights as a fraction of the size


def draw(n: int) -> QImage:
    img = QImage(n, n, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    margin = n * 0.04
    path = QPainterPath()
    path.addRoundedRect(QRectF(margin, margin, n - 2 * margin, n - 2 * margin), n * 0.18, n * 0.18)
    p.fillPath(path, QColor(BACKGROUND))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ffffff"))
    width, gap = n * 0.075, n * 0.045
    x = (n - (len(BARS) * width + (len(BARS) - 1) * gap)) / 2
    for h in BARS:
        height = n * h
        p.drawRoundedRect(QRectF(x, n * 0.5 - height / 2, width, height), width / 2, width / 2)
        x += width + gap
    p.end()
    return img


def main() -> None:
    app = QGuiApplication([])
    out = Path(__file__).parent
    image = draw(SIZE)
    for name in ("ard.png", "ard.ico"):
        if not image.save(str(out / name)):
            raise SystemExit(f"cannot write {name}")
    del app


if __name__ == "__main__":
    main()
