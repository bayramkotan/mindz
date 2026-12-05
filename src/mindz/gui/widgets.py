"""Small hand-drawn widgets: transport icons, the logo, topic cards, the step timeline."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QWidget

from . import theme
from .theme import Palette


# ------------------------------------------------------------------ icons
def icon(kind: str, color: QColor, size: int = 22) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    s = size

    def tri(x0, pointing_right=True, w=None):
        w = w or s * 0.42
        path = QPainterPath()
        if pointing_right:
            path.moveTo(x0, s * 0.24)
            path.lineTo(x0 + w, s * 0.5)
            path.lineTo(x0, s * 0.76)
        else:
            path.moveTo(x0 + w, s * 0.24)
            path.lineTo(x0, s * 0.5)
            path.lineTo(x0 + w, s * 0.76)
        path.closeSubpath()
        p.drawPath(path)

    def bar(x0, w=None):
        p.drawRoundedRect(QRectF(x0, s * 0.24, w or s * 0.12, s * 0.52), 1.2, 1.2)

    if kind == "play":
        tri(s * 0.34, True, s * 0.42)
    elif kind == "pause":
        bar(s * 0.30, s * 0.14)
        bar(s * 0.56, s * 0.14)
    elif kind == "next":
        tri(s * 0.26, True, s * 0.36)
        bar(s * 0.64)
    elif kind == "prev":
        bar(s * 0.24)
        tri(s * 0.38, False, s * 0.36)
    elif kind == "first":
        bar(s * 0.16)
        tri(s * 0.30, False, s * 0.28)
        tri(s * 0.54, False, s * 0.28)
    elif kind == "last":
        tri(s * 0.18, True, s * 0.28)
        tri(s * 0.42, True, s * 0.28)
        bar(s * 0.72)
    elif kind == "loop":
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, s * 0.09, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        r = QRectF(s * 0.2, s * 0.28, s * 0.6, s * 0.44)
        p.drawArc(r, 30 * 16, 300 * 16)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        path = QPainterPath()
        path.moveTo(s * 0.70, s * 0.18)
        path.lineTo(s * 0.86, s * 0.34)
        path.lineTo(s * 0.64, s * 0.40)
        path.closeSubpath()
        p.drawPath(path)
    p.end()
    return QIcon(pm)


# ------------------------------------------------------------------ logo
ATTN = [[0.95, 0.20, 0.10], [0.55, 0.85, 0.15], [0.15, 0.45, 1.0]]


def draw_mark(p: QPainter, rect: QRectF, pal: Palette) -> None:
    """The mindz mark: a 3×3 attention map on a rounded tile."""
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(pal.raised)
    p.drawRoundedRect(rect, rect.width() * 0.26, rect.width() * 0.26)
    pad = rect.width() * 0.18
    gap = rect.width() * 0.06
    cell = (rect.width() - 2 * pad - 2 * gap) / 3
    for r in range(3):
        for c in range(3):
            k = ATTN[r][c]
            col = QColor(pal.accent)
            col.setAlphaF(0.16 + 0.84 * k)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(rect.x() + pad + c * (cell + gap), rect.y() + pad + r * (cell + gap), cell, cell),
                              cell * 0.28, cell * 0.28)


class Logo(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette()
        self.tagline = ""
        self.setFixedHeight(58)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        draw_mark(p, QRectF(4, 9, 40, 40), pal)
        f = QFont(theme.DISPLAY_FONT)
        f.setPixelSize(25)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(pal.text)
        p.drawText(QRectF(56, 4, 200, 32), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "mindz")
        f2 = QFont(theme.UI_FONT)
        f2.setPixelSize(11)
        p.setFont(f2)
        p.setPen(pal.muted)
        p.drawText(QRectF(57, 34, self.width() - 60, 18), Qt.AlignmentFlag.AlignLeft, self.tagline)
        p.end()


# ------------------------------------------------------------------ topic glyphs
def draw_glyph(p: QPainter, key: str, r: QRectF, fg: QColor, accent: QColor) -> None:
    """A tiny picture of each topic for its card."""
    s = r.width()
    x0, y0 = r.x(), r.y()

    def P(u, v):
        return QPointF(x0 + u * s, y0 + v * s)

    p.setBrush(Qt.BrushStyle.NoBrush)
    if key == "linreg":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg)
        for u, v in ((0.22, 0.72), (0.36, 0.6), (0.48, 0.62), (0.6, 0.42), (0.74, 0.36), (0.82, 0.24)):
            p.drawEllipse(P(u, v), s * 0.045, s * 0.045)
        p.setPen(QPen(accent, s * 0.07, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(P(0.16, 0.8), P(0.86, 0.2))
    elif key == "kmeans":
        p.setPen(Qt.PenStyle.NoPen)
        for (cu, cv), col in (((0.3, 0.32), accent), ((0.7, 0.36), fg), ((0.48, 0.74), accent.darker(140))):
            p.setBrush(col)
            for du, dv in ((-0.09, 0.0), (0.08, -0.05), (0.02, 0.09), (0.0, -0.1)):
                p.drawEllipse(P(cu + du, cv + dv), s * 0.04, s * 0.04)
    elif key == "mlp":
        L = [[(0.2, 0.36), (0.2, 0.64)], [(0.5, 0.24), (0.5, 0.5), (0.5, 0.76)], [(0.8, 0.5)]]
        p.setPen(QPen(fg, s * 0.025))
        for a, b in zip(L, L[1:]):
            for u in a:
                for v in b:
                    p.drawLine(P(*u), P(*v))
        p.setPen(Qt.PenStyle.NoPen)
        for k, layer in enumerate(L):
            p.setBrush(accent if k == 1 else fg)
            for u in layer:
                p.drawEllipse(P(*u), s * 0.07, s * 0.07)
    elif key == "tokens":
        p.setPen(Qt.PenStyle.NoPen)
        for (u, v, w), col in (((0.14, 0.3, 0.3), fg), ((0.48, 0.3, 0.38), accent), ((0.14, 0.56, 0.44), accent),
                               ((0.62, 0.56, 0.24), fg)):
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x0 + u * s, y0 + v * s, w * s, 0.16 * s), s * 0.05, s * 0.05)
    elif key == "attention":
        p.setPen(Qt.PenStyle.NoPen)
        xs = (0.18, 0.4, 0.62, 0.84)
        p.setBrush(fg)
        for u in xs:
            p.drawEllipse(P(u, 0.72), s * 0.05, s * 0.05)
        for (a, b), wgt in (((3, 0), 0.075), ((3, 1), 0.03), ((2, 1), 0.05)):
            path = QPainterPath(P(xs[a], 0.66))
            mid = (xs[a] + xs[b]) / 2
            path.quadTo(P(mid, 0.66 - abs(xs[a] - xs[b]) * 0.95), P(xs[b], 0.66))
            p.setPen(QPen(accent, s * wgt, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
    elif key == "logreg":
        path = QPainterPath(P(0.12, 0.78))
        path.cubicTo(P(0.5, 0.78), P(0.5, 0.22), P(0.88, 0.22))
        p.setPen(QPen(accent, s * 0.07, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg)
        for u, v in ((0.2, 0.78), (0.32, 0.78), (0.68, 0.22), (0.8, 0.22)):
            p.drawEllipse(P(u, v), s * 0.045, s * 0.045)
    elif key == "overfit":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg)
        pts = ((0.15, 0.6), (0.3, 0.4), (0.45, 0.55), (0.6, 0.35), (0.75, 0.5), (0.88, 0.3))
        for u, v in pts:
            p.drawEllipse(P(u, v), s * 0.04, s * 0.04)
        path = QPainterPath(P(*pts[0]))
        for a, b in zip(pts, pts[1:]):
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + (0.2 if b[1] < a[1] else -0.2))
            path.quadTo(P(*mid), P(*b))
        p.setPen(QPen(accent, s * 0.05, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
    elif key == "knn":
        p.setPen(QPen(accent, s * 0.04, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(P(0.5, 0.5), s * 0.26, s * 0.26)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fg)
        for u, v in ((0.35, 0.4), (0.62, 0.36), (0.58, 0.66), (0.15, 0.2), (0.85, 0.82)):
            p.drawEllipse(P(u, v), s * 0.045, s * 0.045)
        p.setBrush(accent)
        p.drawEllipse(P(0.5, 0.5), s * 0.06, s * 0.06)
    elif key == "tree":
        p.setPen(QPen(fg, s * 0.04))
        for a, b in (((0.5, 0.22), (0.28, 0.52)), ((0.5, 0.22), (0.72, 0.52)), ((0.72, 0.52), (0.58, 0.8)),
                     ((0.72, 0.52), (0.86, 0.8))):
            p.drawLine(P(*a), P(*b))
        p.setPen(Qt.PenStyle.NoPen)
        for (u, v), col in (((0.5, 0.22), fg), ((0.28, 0.52), accent), ((0.72, 0.52), fg), ((0.58, 0.8), accent),
                            ((0.86, 0.8), accent)):
            p.setBrush(col)
            p.drawEllipse(P(u, v), s * 0.07, s * 0.07)
    elif key == "conv":
        p.setPen(Qt.PenStyle.NoPen)
        for r in range(4):
            for c in range(4):
                col = QColor(fg)
                col.setAlphaF(0.35 if (r + c) % 2 else 0.6)
                p.setBrush(col)
                p.drawRect(QRectF(x0 + (0.14 + c * 0.18) * s, y0 + (0.14 + r * 0.18) * s, 0.15 * s, 0.15 * s))
        p.setPen(QPen(accent, s * 0.05))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(x0 + 0.3 * s, y0 + 0.3 * s, 0.52 * s, 0.52 * s), s * 0.05, s * 0.05)
    elif key == "embed":
        p.setPen(QPen(fg, s * 0.03))
        p.drawLine(P(0.18, 0.82), P(0.82, 0.82))
        p.drawLine(P(0.18, 0.82), P(0.18, 0.18))
        p.setPen(Qt.PenStyle.NoPen)
        for (u, v), col in (((0.35, 0.35), accent), ((0.45, 0.28), accent), ((0.7, 0.65), fg), ((0.62, 0.72), fg)):
            p.setBrush(col)
            p.drawEllipse(P(u, v), s * 0.055, s * 0.055)
    elif key == "block":
        p.setPen(Qt.PenStyle.NoPen)
        for k, col in enumerate((fg, accent, fg)):
            p.setBrush(col)
            p.drawRoundedRect(QRectF(x0 + 0.18 * s, y0 + (0.16 + k * 0.24) * s, 0.64 * s, 0.17 * s), s * 0.05, s * 0.05)
    elif key == "learnattn":
        p.setPen(Qt.PenStyle.NoPen)
        for r in range(3):
            for c in range(3):
                col = QColor(accent if r == c else fg)
                col.setAlphaF(1.0 if r == c else 0.3)
                p.setBrush(col)
                p.drawRoundedRect(QRectF(x0 + (0.17 + c * 0.23) * s, y0 + (0.17 + r * 0.23) * s, 0.19 * s, 0.19 * s),
                                  s * 0.04, s * 0.04)
    elif key == "beam":
        p.setPen(QPen(fg, s * 0.035))
        for a, b in (((0.18, 0.5), (0.48, 0.3)), ((0.18, 0.5), (0.48, 0.7)), ((0.48, 0.3), (0.8, 0.2)),
                     ((0.48, 0.3), (0.8, 0.42)), ((0.48, 0.7), (0.8, 0.8))):
            p.drawLine(P(*a), P(*b))
        p.setPen(QPen(accent, s * 0.06, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(P(0.18, 0.5), P(0.48, 0.3))
        p.drawLine(P(0.48, 0.3), P(0.8, 0.42))
    elif key == "qlearn":
        p.setPen(Qt.PenStyle.NoPen)
        for r in range(3):
            for c in range(3):
                col = QColor(fg)
                col.setAlphaF(0.25)
                if (r, c) == (0, 2):
                    col = QColor(accent)
                p.setBrush(col)
                p.drawRoundedRect(QRectF(x0 + (0.14 + c * 0.25) * s, y0 + (0.14 + r * 0.25) * s, 0.21 * s, 0.21 * s),
                                  s * 0.04, s * 0.04)
        p.setBrush(fg)
        p.drawEllipse(P(0.245, 0.745), s * 0.06, s * 0.06)
    elif key == "diffusion":
        p.setPen(Qt.PenStyle.NoPen)
        for k in range(14):
            ang = k / 14 * 6.283
            r = 0.26
            jit = (0.12 if k % 3 else 0.0)
            u = 0.5 + (r + jit * ((k * 7) % 5 - 2) / 4) * math.cos(ang)
            v = 0.5 + (r + jit * ((k * 3) % 5 - 2) / 4) * math.sin(ang)
            p.setBrush(accent if k % 2 else fg)
            p.drawEllipse(P(u, v), s * 0.035, s * 0.035)
    elif key == "sampling":
        p.setPen(Qt.PenStyle.NoPen)
        for k, h in enumerate((0.56, 0.36, 0.22, 0.12)):
            p.setBrush(accent if k == 1 else fg)
            p.drawRoundedRect(QRectF(x0 + (0.16 + k * 0.18) * s, y0 + (0.8 - h) * s, 0.13 * s, h * s), s * 0.03, s * 0.03)
        p.setBrush(accent)
        p.drawEllipse(P(0.4, 0.3), s * 0.05, s * 0.05)


class TopicCard(QAbstractButton):
    def __init__(self, key: str, title: str, sub: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        self.title = title
        self.sub = sub
        self.pal = Palette()
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(56)
        self._hover = False

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def sizeHint(self):
        return QSize(220, 56)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        if on or self._hover:
            p.setPen(QPen(pal.accent if on else pal.line, 1.3 if on else 1))
            p.setBrush(pal.raised if on else pal.surface2)
            p.drawRoundedRect(r, 11, 11)
        if on:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.accent)
            p.drawRoundedRect(QRectF(r.x() + 1, r.y() + 14, 3, r.height() - 28), 1.5, 1.5)
        tile = QRectF(r.x() + 10, r.y() + 8, 38, 38)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.bg)
        p.drawRoundedRect(tile, 9, 9)
        draw_glyph(p, self.key, tile, pal.muted if not on else pal.text, pal.accent)
        f = QFont(theme.UI_FONT)
        f.setPixelSize(14)
        f.setWeight(QFont.Weight.DemiBold)
        p.setFont(f)
        p.setPen(pal.text)
        p.drawText(QRectF(tile.right() + 12, r.y() + 8, r.width() - 70, 20), Qt.AlignmentFlag.AlignLeft, self.title)
        f.setPixelSize(11)
        f.setWeight(QFont.Weight.Normal)
        p.setFont(f)
        p.setPen(pal.muted)
        p.drawText(QRectF(tile.right() + 12, r.y() + 28, r.width() - 70, 18), Qt.AlignmentFlag.AlignLeft, self.sub)
        p.end()


# ------------------------------------------------------------------ timeline
class Timeline(QWidget):
    """Every frame as a tick, grouped by step / round / word; drag or click to scrub."""

    seek = Signal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette()
        self.trace = None
        self.index = 0
        self.progress = 1.0
        self.titles: list[str] = []
        self.setFixedHeight(46)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hover = -1

    def set_trace(self, trace, titles: list[str]) -> None:
        self.trace = trace
        self.titles = titles
        self.update()

    def set_index(self, i: int, progress: float = 1.0) -> None:
        self.index = i
        self.progress = progress
        self.update()

    def _x(self, i: int) -> float:
        n = max(1, len(self.trace) - 1)
        return 12 + (self.width() - 24) * i / n

    def _i(self, x: float) -> int:
        n = max(1, len(self.trace) - 1)
        return int(round((x - 12) / max(1, self.width() - 24) * n))

    def mousePressEvent(self, e):
        if self.trace:
            self.seek.emit(max(0, min(len(self.trace) - 1, self._i(e.position().x()))))

    def mouseMoveEvent(self, e):
        if not self.trace:
            return
        i = max(0, min(len(self.trace) - 1, self._i(e.position().x())))
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.seek.emit(i)
        if i != self._hover:
            self._hover = i
            self.setToolTip(f"{i + 1} · {self.titles[i]}" if i < len(self.titles) else "")
            self.update()

    def leaveEvent(self, e):
        self._hover = -1
        self.update()

    def group_label(self, t: int) -> str:
        words = self.trace.meta.get("words")
        if self.trace.model == "attention" and words and 0 <= t < len(words):
            return words[t]
        return f"#{t}"

    def paintEvent(self, e) -> None:
        if not self.trace:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        n = len(self.trace)
        y = 20.0
        groups: dict[int, list[int]] = {}
        for i, fr in enumerate(self.trace.frames):
            groups.setdefault(fr.t, []).append(i)
        f = QFont(theme.MONO_FONT)
        f.setPixelSize(10)
        p.setFont(f)
        cur_t = self.trace[self.index].t
        last_end = -1e9
        for t, idx in groups.items():
            if t < 0 or len(idx) < 2:
                continue
            x0, x1 = self._x(idx[0]) - 3, self._x(idx[-1]) + 3
            cur = t == cur_t
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(pal.accent if cur else pal.line)
            c.setAlphaF(0.20 if cur else 0.55)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x0, y - 8, x1 - x0, 16), 8, 8)
            lab = self.group_label(t)
            w = p.fontMetrics().horizontalAdvance(lab) + 6
            if x0 >= last_end or cur:
                p.setPen(pal.accent if cur else pal.muted)
                p.drawText(QRectF(x0, y + 9, max(w, x1 - x0), 14), Qt.AlignmentFlag.AlignLeft, lab)
                last_end = x0 + w
        for i in range(n):
            x = self._x(i)
            done = i <= self.index
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.accent if done else pal.line2)
            r = 2.6 if i != self._hover else 4.2
            p.drawEllipse(QPointF(x, y), r, r)
        x = self._x(self.index)
        p.setPen(QPen(pal.text, 2))
        p.setBrush(pal.accent)
        p.drawEllipse(QPointF(x, y), 7, 7)
        p.end()
