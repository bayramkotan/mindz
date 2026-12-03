"""Draw the mindz app icon (a 3×3 attention map on an ink tile) into
src/mindz/assets/icon.png. PyInstaller turns it into .ico / .icns.

    python tools/make_icon.py
"""
from __future__ import annotations

import os
import pathlib

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPen, QRadialGradient  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
ATTN = [[0.95, 0.20, 0.10], [0.55, 0.85, 0.15], [0.15, 0.45, 1.0]]
MINT = QColor("#5BE0B3")


def draw(size: int = 512) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 512.0
    tile = QRectF(24 * s, 24 * s, 464 * s, 464 * s)
    g = QLinearGradient(tile.topLeft(), tile.bottomRight())
    g.setColorAt(0, QColor("#1B242C"))
    g.setColorAt(1, QColor("#0B0F13"))
    p.setPen(QPen(QColor("#2A3742"), 4 * s))
    p.setBrush(g)
    p.drawRoundedRect(tile, 112 * s, 112 * s)
    pad, gap = 104 * s, 20 * s
    cell = (464 * s - 2 * (pad - 24 * s) - 2 * gap) / 3
    x0 = y0 = pad
    for r in range(3):
        for c in range(3):
            k = ATTN[r][c]
            rect = QRectF(x0 + c * (cell + gap), y0 + r * (cell + gap), cell, cell)
            if k > 0.8:
                halo = QRadialGradient(rect.center(), cell * 1.1)
                h = QColor(MINT)
                h.setAlpha(70)
                halo.setColorAt(0, h)
                h.setAlpha(0)
                halo.setColorAt(1, h)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(halo)
                p.drawEllipse(rect.center(), cell * 1.1, cell * 1.1)
            col = QColor(MINT)
            col.setAlphaF(0.14 + 0.86 * k)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rect, cell * 0.26, cell * 0.26)
    p.end()
    return img


if __name__ == "__main__":
    app = QGuiApplication([])
    out = ROOT / "src" / "mindz" / "assets" / "icon.png"
    draw().save(str(out))
    print(out)
