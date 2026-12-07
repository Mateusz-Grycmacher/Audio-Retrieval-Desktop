"""Main window: shared bar, tabs, menu; LLD §8.2.

Until the GUI is built (M5), ``MainWindow`` is a placeholder that shows the version, so
an installed build opens a window (M1a).
"""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow

from ard.ui import strings


class MainWindow(QMainWindow):
    def __init__(self, version: str) -> None:
        super().__init__()
        self.setWindowTitle(strings.APP_TITLE)
        label = QLabel(strings.PLACEHOLDER.format(version=version))
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        self.setCentralWidget(label)
        self.resize(640, 360)


def run_gui(version: str) -> int:
    """Start Qt, show the main window and run the event loop; returns its exit code."""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = MainWindow(version)
    window.show()
    return app.exec()
