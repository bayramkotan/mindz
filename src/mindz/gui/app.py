"""Start the desktop window."""
from __future__ import annotations

import sys


def run(argv: list[str] | None = None) -> int:
    from PySide6.QtCore import Qt
    from importlib import resources

    from PySide6.QtGui import QGuiApplication, QIcon, QPixmap
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import UI_FONT, font, load_fonts

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("mindz")
    app.setOrganizationName("bayramkotan")
    app.setStyle("Fusion")
    load_fonts()
    app.setFont(font(10, family=UI_FONT))
    pm = QPixmap()
    pm.loadFromData(resources.files("mindz.assets").joinpath("icon.png").read_bytes())
    app.setWindowIcon(QIcon(pm))
    win = MainWindow()
    win.show()
    return app.exec()
