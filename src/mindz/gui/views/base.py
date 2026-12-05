"""Shared canvas: virtual coordinates, hit regions, wires with travelling pulses,
heat-map vectors and matrices."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QLinearGradient, QMouseEvent, QPainter, QPainterPath, QPen,
                           QRadialGradient, QTransform)
from PySide6.QtWidgets import QToolTip, QWidget

from .. import theme
from ..theme import Palette


TEXT_SCALE = 1.18   # diagrams are drawn in virtual pixels; text a bit larger reads better once scaled down


def F(size: float, weight=QFont.Weight.Normal, family: str | None = None) -> QFont:
    f = QFont(family or theme.UI_FONT)
    f.setPixelSize(max(1, int(round(size * TEXT_SCALE * theme.DIAGRAM_SCALE))))
    f.setWeight(weight)
    return f


def MF(size: float, weight=QFont.Weight.Normal) -> QFont:
    return F(size, weight, theme.MONO_FONT)


def DF(size: float, weight=QFont.Weight.DemiBold) -> QFont:
    return F(size, weight, theme.DISPLAY_FONT)


def poly_path(points) -> QPainterPath:
    path = QPainterPath(QPointF(*points[0]))
    for p in points[1:]:
        path.lineTo(QPointF(*p))
    return path


def rounded_poly(points, radius: float = 14) -> QPainterPath:
    """Polyline with rounded corners (looks like a hand-drawn schematic, not a CAD grid)."""
    if len(points) < 3:
        return poly_path(points)
    path = QPainterPath(QPointF(*points[0]))
    for k in range(1, len(points) - 1):
        p0, p1, p2 = (np.array(points[k - 1], float), np.array(points[k], float), np.array(points[k + 1], float))
        d1 = p0 - p1
        d2 = p2 - p1
        l1, l2 = np.linalg.norm(d1), np.linalg.norm(d2)
        r = min(radius, l1 / 2, l2 / 2)
        a = p1 + d1 / l1 * r
        b = p1 + d2 / l2 * r
        path.lineTo(QPointF(*a))
        path.quadTo(QPointF(*p1), QPointF(*b))
    path.lineTo(QPointF(*points[-1]))
    return path


class Canvas(QWidget):
    """Base for all topic views. Subclasses draw in a fixed virtual space
    (``VW`` × ``VH``) that is scaled to fit the widget."""

    VW = 1200.0
    VH = 680.0
    clicked = Signal(str, str, QPointF)   # concept, element, global position
    hovered = Signal(str)                  # concept ('' when nothing)
    dataEdited = Signal(list)              # your points after a click, a drag or a removal

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(640, 380)
        self.setLayoutDirection(Qt.LayoutDirection.LeftToRight)   # diagrams read left to right in every language
        self.pal = Palette()
        self.lang = "tr"
        self.trace = None
        self.frame = None
        self.index = 0
        self.progress = 1.0
        self._hits: list[tuple[QPainterPath, str, str]] = []
        self._hover: str = ""
        self._xf = QTransform()
        # editing your own points: the view sets data_plot to the Plot its data are drawn in
        self.data_plot = None
        self.edit_kind = None          # None (not editing), "xy", "pts" or "cls"
        self.edit_data: list = []
        self.edit_hint = ""
        self._drag = -1

    # ------------------------------------------------------------ state
    def set_palette(self, pal: Palette) -> None:
        self.pal = pal
        self.update()

    def set_lang(self, lang: str) -> None:
        self.lang = lang
        self.update()

    def set_trace(self, trace) -> None:
        self.trace = trace
        self.update()

    def set_frame(self, index: int, progress: float) -> None:
        if self.trace is None:
            return
        self.index = index
        self.frame = self.trace[index]
        self.progress = progress
        self.update()

    def val(self, key, default=None):
        if self.frame is None:
            return default
        return self.frame.values.get(key, default)

    def is_active(self, key: str) -> bool:
        return self.frame is not None and key in self.frame.active

    def wire_on(self, key: str) -> bool:
        return self.frame is not None and key in self.frame.wires

    # ------------------------------------------------------------ hit testing
    def hit(self, shape, element: str, concept: str) -> None:
        if isinstance(shape, QRectF):
            path = QPainterPath()
            path.addRoundedRect(shape.adjusted(-4, -4, 4, 4), 8, 8)
        else:
            path = shape
        self._hits.append((path, element, concept))

    def _hit_at(self, pos) -> tuple[str, str]:
        inv, ok = self._xf.inverted()
        if not ok:
            return "", ""
        v = inv.map(QPointF(pos))
        for path, el, concept in reversed(self._hits):
            if path.contains(v):
                return el, concept
        return "", ""

    def value_for(self, element: str):
        """Value shown in the hover read-out of an element: ``frame.values[element]`` if there is one."""
        if self.frame is None or not element:
            return None, ""
        key = element.split(":", 1)[0]
        v = self.frame.values.get(key)
        return v, key

    # ------------------------------------------------------------ editing points
    def set_edit(self, kind, data, hint: str = "") -> None:
        self.edit_kind = kind
        self.edit_data = [list(r) for r in (data or [])]
        self.edit_hint = hint
        self._drag = -1
        self.setCursor(Qt.CursorShape.CrossCursor if kind else Qt.CursorShape.ArrowCursor)
        self.update()

    def _to_data(self, pos):
        """Widget position → data coordinates of the edited plot (None outside it)."""
        if self.data_plot is None:
            return None
        inv, ok = self._xf.inverted()
        if not ok:
            return None
        v = inv.map(QPointF(pos))
        pl = self.data_plot
        if not pl.r.adjusted(-6, -6, 6, 6).contains(v):
            return None
        x = pl.x0 + (v.x() - pl.r.left()) / pl.r.width() * (pl.x1 - pl.x0)
        y = pl.y0 + (pl.r.bottom() - v.y()) / pl.r.height() * (pl.y1 - pl.y0)
        return min(max(x, min(pl.x0, pl.x1)), max(pl.x0, pl.x1)), min(max(y, min(pl.y0, pl.y1)), max(pl.y0, pl.y1))

    def _nearest(self, pos, radius: float = 11.0) -> int:
        if self.data_plot is None or not self.edit_data:
            return -1
        inv, ok = self._xf.inverted()
        v = inv.map(QPointF(pos))
        best, bi = radius, -1
        for i, r in enumerate(self.edit_data):
            q = self.data_plot.pt(r[0], r[1])
            d = math.hypot(q.x() - v.x(), q.y() - v.y())
            if d < best:
                best, bi = d, i
        return bi

    def _edit_press(self, e: QMouseEvent) -> bool:
        if not self.edit_kind:
            return False
        xy = self._to_data(e.position())
        if xy is None:
            return False
        mods = e.modifiers()
        near = self._nearest(e.position())
        remove = (e.button() == Qt.MouseButton.MiddleButton or
                  (e.button() == Qt.MouseButton.LeftButton and mods & Qt.KeyboardModifier.ControlModifier) or
                  (e.button() == Qt.MouseButton.RightButton and near >= 0 and self.edit_kind != "cls"))
        if remove:
            if near >= 0:
                self.edit_data.pop(near)
                self.dataEdited.emit([list(r) for r in self.edit_data])
            return True
        if e.button() == Qt.MouseButton.LeftButton and near >= 0 and not (mods & Qt.KeyboardModifier.ShiftModifier):
            self._drag = near
            return True
        if e.button() == Qt.MouseButton.RightButton and near >= 0 and self.edit_kind == "cls":
            self.edit_data[near][2] = 1 - int(self.edit_data[near][2])        # right click on a point: other class
            self.dataEdited.emit([list(r) for r in self.edit_data])
            return True
        if e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if self.edit_kind == "cls":
                c = 1 if (e.button() == Qt.MouseButton.RightButton or mods & Qt.KeyboardModifier.ShiftModifier) else 0
                self.edit_data.append([round(xy[0], 4), round(xy[1], 4), c])
            elif e.button() == Qt.MouseButton.LeftButton:
                self.edit_data.append([round(xy[0], 4), round(xy[1], 4)])
            else:
                return True
            self.dataEdited.emit([list(r) for r in self.edit_data])
            return True
        return False

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        if self._drag >= 0:
            self._drag = -1
            self.dataEdited.emit([list(r) for r in self.edit_data])

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        if self._drag >= 0:
            xy = self._to_data(e.position())
            if xy is not None:
                self.edit_data[self._drag][0], self.edit_data[self._drag][1] = round(xy[0], 4), round(xy[1], 4)
                self.update()
            return
        el, concept = self._hit_at(e.position())
        if el != self._hover:
            self._hover = el
            self.setCursor(Qt.CursorShape.PointingHandCursor if el else Qt.CursorShape.ArrowCursor)
            self.hovered.emit(concept)
            self.update()
            v, key = self.value_for(el)
            if v is not None:
                a = np.asarray(v, dtype=float)
                if a.ndim <= 1:
                    txt = f"{key} = [" + ", ".join("—" if x != x else f"{x:.4f}" for x in a.ravel()) + "]"
                else:
                    rows = ["  [" + ", ".join("—" if x != x else f"{x:+.2f}" for x in r) + "]" for r in a]
                    txt = f"{key} =\n" + "\n".join(rows)
                QToolTip.showText(e.globalPosition().toPoint(), txt, self)
            else:
                QToolTip.hideText()

    def leaveEvent(self, e) -> None:
        self._hover = ""
        self.hovered.emit("")
        self.update()

    def mousePressEvent(self, e: QMouseEvent) -> None:
        if self._edit_press(e):
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        el, concept = self._hit_at(e.position())
        if concept:
            self.clicked.emit(concept, el, e.globalPosition())

    # ------------------------------------------------------------ painting
    def paintEvent(self, e) -> None:
        p = QPainter(self)
        self._xf = self.paint_into(p, self.width(), self.height())
        p.end()

    def paint_into(self, p: QPainter, width: float, height: float, *, grid: bool = True,
                   overlay: bool = True) -> QTransform:
        """Draw the current frame into any painter (screen, image, SVG, PDF) of the given size."""
        p.setLayoutDirection(Qt.LayoutDirection.LeftToRight)   # numbers like −1 must not be mirrored in RTL languages
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        base = QTransform(p.transform())
        p.fillRect(QRectF(0, 0, width, height), self.pal.bg)
        if grid:
            self._draw_grid(p, width, height)
        s = min(width / self.VW, height / self.VH)
        ox = (width - self.VW * s) / 2
        oy = (height - self.VH * s) / 2
        xf = QTransform().translate(ox, oy).scale(s, s)
        p.setTransform(xf * base)
        self._xf = xf
        self._hits = []
        self.data_plot = None
        if self.frame is not None:
            self.draw(p)
            if overlay and self.edit_kind and self.data_plot is not None:
                self._draw_edit(p)
        p.setTransform(base)
        return xf

    def _draw_edit(self, p: QPainter) -> None:
        """Editing overlay: a dashed frame round the plot, your points on top, and how to use the mouse."""
        pl, pal = self.data_plot, self.pal
        p.save()
        p.setPen(QPen(pal.accent, 1.6, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(pl.r.adjusted(-6, -6, 6, 6), 8, 8)
        if self._drag >= 0:
            for i, r in enumerate(self.edit_data):
                q = pl.pt(r[0], r[1])
                col = pal.cat(int(r[2])) if self.edit_kind == "cls" else pal.accent
                p.setPen(QPen(pal.text if i == self._drag else pal.bg, 2 if i == self._drag else 1))
                p.setBrush(col)
                p.drawEllipse(q, 7 if i == self._drag else 5, 7 if i == self._drag else 5)
        if self.edit_hint:
            p.setFont(F(10.5, QFont.Weight.DemiBold))
            fm = p.fontMetrics()
            w = fm.horizontalAdvance(self.edit_hint) + 24
            rect = QRectF(pl.r.center().x() - w / 2, pl.r.bottom() - 30, w, 24)
            bg = QColor(pal.raised)
            bg.setAlphaF(0.92)
            p.setPen(QPen(pal.accent, 1))
            p.setBrush(bg)
            p.drawRoundedRect(rect, 12, 12)
            p.setPen(pal.text)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.edit_hint)
        p.restore()

    def _draw_grid(self, p: QPainter, width: float, height: float) -> None:
        """Faint dot grid: the 'engineering paper' the diagrams sit on."""
        c = QColor(self.pal.line)
        c.setAlpha(110)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        step = 22
        for x in range(step // 2, int(width), step):
            for y in range(step // 2, int(height), step):
                p.drawEllipse(QPointF(x, y), 0.9, 0.9)

    def draw(self, p: QPainter) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    # ------------------------------------------------------------ primitives
    def hover_ring(self, p: QPainter, rect: QRectF, element: str, radius: float = 12) -> None:
        if self._hover == element:
            pen = QPen(self.pal.accent, 1.6, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-6, -6, 6, 6), radius + 4, radius + 4)

    def glow(self, p: QPainter, center: QPointF, radius: float, color: QColor, strength: float = 0.55) -> None:
        g = QRadialGradient(center, radius)
        c1 = QColor(color)
        c1.setAlphaF(strength)
        c2 = QColor(color)
        c2.setAlphaF(0.0)
        g.setColorAt(0.0, c1)
        g.setColorAt(1.0, c2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(g))
        p.drawEllipse(center, radius, radius)

    def wire(self, p: QPainter, points, key: str, color: QColor | None = None, width: float = 2.2,
             arrow: bool = True, concept: str = "", dashed: bool = False) -> None:
        on = self.wire_on(key)
        path = rounded_poly(points)
        base = QColor(color) if (color is not None and on) else (self.pal.wire_on if on else self.pal.wire)
        if on and color is None:
            base = self.pal.wire_on
        if on:
            halo = QColor(base)
            halo.setAlphaF(0.18)
            p.setPen(QPen(halo, width + 7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        pen = QPen(base, width + (0.6 if on else 0), Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if arrow:
            self._arrowhead(p, points[-2], points[-1], base, 8 if on else 7)
        if on and 0.0 <= self.progress < 1.0:
            self._pulse(p, path, base)
        if concept:
            stroker_path = QPainterPath(path)
            from PySide6.QtGui import QPainterPathStroker
            st = QPainterPathStroker()
            st.setWidth(14)
            self.hit(st.createStroke(stroker_path), key, concept)

    def _pulse(self, p: QPainter, path: QPainterPath, color: QColor) -> None:
        t = self.progress
        ease = 1 - (1 - t) ** 3
        for k, (dt, r, a) in enumerate(((0.0, 6.5, 1.0), (-0.05, 4.5, 0.45), (-0.10, 3.0, 0.22))):
            q = ease + dt
            if q < 0:
                continue
            pt = path.pointAtPercent(min(1.0, q))
            self.glow(p, pt, r * 3.2, color, 0.35 * a)
            c = QColor(self.pal.text if k == 0 else color)
            c.setAlphaF(a)
            p.setBrush(c)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(pt, r * 0.75, r * 0.75)

    def _arrowhead(self, p: QPainter, a, b, color: QColor, size: float = 7) -> None:
        ax, ay = a
        bx, by = b
        ang = math.atan2(by - ay, bx - ax)
        tip = QPointF(bx, by)
        l = QPointF(bx - size * math.cos(ang - 0.45), by - size * math.sin(ang - 0.45))
        r = QPointF(bx - size * math.cos(ang + 0.45), by - size * math.sin(ang + 0.45))
        path = QPainterPath(tip)
        path.lineTo(l)
        path.lineTo(r)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPath(path)

    def vector(self, p: QPainter, rect: QRectF, values, *, horizontal: bool = True, unit_color: QColor | None = None,
               show_numbers: bool = True, scale: float = 1.0, digits: int = 2, highlight: int | None = None,
               labels=None) -> None:
        """Row (or column) of heat cells. ``unit_color`` → 0…1 gate colouring."""
        vals = np.asarray(values, dtype=float).ravel() if values is not None else None
        n = len(vals) if vals is not None else 4
        gap = 3.0
        if horizontal:
            cw = (rect.width() - gap * (n - 1)) / n
            cells = [QRectF(rect.x() + k * (cw + gap), rect.y(), cw, rect.height()) for k in range(n)]
        else:
            ch = (rect.height() - gap * (n - 1)) / n
            cells = [QRectF(rect.x(), rect.y() + k * (ch + gap), rect.width(), ch) for k in range(n)]
        plate = QRectF(rect).adjusted(-3, -3, 3, 3)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.pal.bg)
        p.drawRoundedRect(plate, 6, 6)
        for k, cell in enumerate(cells):
            v = vals[k] if vals is not None else float("nan")
            col = self.pal.unit(v, unit_color) if unit_color is not None else self.pal.heat(v, scale)
            p.setPen(QPen(self.pal.line2 if highlight != k else self.pal.accent, 1.0 if highlight != k else 2.0))
            p.setBrush(col)
            p.drawRoundedRect(cell, 4, 4)
            if show_numbers and v == v:
                lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
                p.setPen(QColor("#111316") if lum > 150 else self.pal.text)
                size = min(cell.height() * 0.46, cell.width() * 0.30)
                p.setFont(MF(size))
                txt = f"{v:.{digits}f}".replace("-0.00", "0.00")
                if txt.startswith("0.") or txt.startswith("-0."):
                    txt = txt.replace("0.", ".", 1)
                p.drawText(cell, Qt.AlignmentFlag.AlignCenter, txt)
            if labels is not None:
                p.setPen(self.pal.muted)
                p.setFont(MF(11))
                if horizontal:
                    p.drawText(QRectF(cell.x(), cell.bottom() + 2, cell.width(), 16), Qt.AlignmentFlag.AlignCenter, labels[k])
                else:
                    p.drawText(QRectF(cell.x() - 26, cell.y(), 22, cell.height()),
                               Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, labels[k])

    def matrix(self, p: QPainter, x: float, y: float, cell: float, m, *, numbers: bool = True, scale: float = 1.0,
               pixel: bool = False, digits: int = 0, gap: float = 2.0) -> QRectF:
        m = np.asarray(m, dtype=float)
        R, C = m.shape
        for r in range(R):
            for c in range(C):
                v = m[r, c]
                rc = QRectF(x + c * (cell + gap), y + r * (cell + gap), cell, cell)
                if pixel:
                    col = self.pal.pixel_on if v > 0.5 else self.pal.pixel_off
                else:
                    col = self.pal.heat(v, scale)
                p.setPen(QPen(self.pal.line, 1))
                p.setBrush(col)
                p.drawRoundedRect(rc, 3, 3)
                if numbers and v == v and not pixel:
                    lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
                    p.setPen(QColor("#111316") if lum > 150 else self.pal.text)
                    p.setFont(MF(cell * 0.38))
                    txt = f"{v:.{digits}f}"
                    if txt == "-0":
                        txt = "0"
                    p.drawText(rc, Qt.AlignmentFlag.AlignCenter, txt)
        return QRectF(x, y, C * (cell + gap) - gap, R * (cell + gap) - gap)

    def sym(self, p: QPainter, x: float, y: float, base: str, sub: str = "", color: QColor | None = None,
            size: float = 14, right: bool = False) -> QRectF:
        """Math symbol with a real subscript, e.g. c + 't−1' (Unicode subscripts render badly in most fonts)."""
        from PySide6.QtGui import QFontMetricsF
        fb = MF(size, QFont.Weight.DemiBold)
        fs = MF(size * 0.68, QFont.Weight.Medium)
        wb = QFontMetricsF(fb).horizontalAdvance(base)
        ws = QFontMetricsF(fs).horizontalAdvance(sub) if sub else 0.0
        x0 = x - (wb + ws + 1) if right else x
        p.setPen(color or self.pal.text)
        p.setFont(fb)
        p.drawText(QPointF(x0, y), base)
        if sub:
            p.setFont(fs)
            p.drawText(QPointF(x0 + wb + 1, y + size * 0.32), sub)
        return QRectF(x0, y - size, wb + ws + 1, size * 1.4)

    def label(self, p: QPainter, rect: QRectF, text: str, size: float = 13, color: QColor | None = None,
              align=Qt.AlignmentFlag.AlignCenter, weight=QFont.Weight.Medium, mono: bool = False) -> None:
        p.setPen(color or self.pal.muted)
        p.setFont(MF(size, weight) if mono else F(size, weight))
        p.drawText(rect, align, text)

    def node_box(self, p: QPainter, rect: QRectF, title: str, color: QColor, element: str, concept: str,
                 sub: str = "", radius: float = 12) -> None:
        on = self.is_active(element)
        if on:
            self.glow(p, rect.center(), max(rect.width(), rect.height()) * 0.9, color, 0.30)
        grad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        top = QColor(self.pal.raised if not on else color)
        bot = QColor(self.pal.surface2 if not on else color.darker(118))
        grad.setColorAt(0, top)
        grad.setColorAt(1, bot)
        p.setBrush(QBrush(grad))
        p.setPen(QPen(color if on else self.pal.line2, 1.6 if on else 1.2))
        p.drawRoundedRect(rect, radius, radius)
        # coloured spine on the left: reads as "this box belongs to that gate"
        if not on:
            spine = QRectF(rect.x() + 1, rect.y() + 8, 3, rect.height() - 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            p.drawRoundedRect(spine, 1.5, 1.5)
        txt_col = QColor("#121418") if on else self.pal.text
        p.setPen(txt_col)
        p.setFont(DF(18 if len(title) <= 4 else 15))
        if sub:
            p.drawText(QRectF(rect.x(), rect.y() + 3, rect.width(), rect.height() * 0.62), Qt.AlignmentFlag.AlignCenter, title)
            p.setFont(F(10.5, QFont.Weight.Medium))
            c = QColor(txt_col)
            c.setAlphaF(0.72)
            p.setPen(c)
            p.drawText(QRectF(rect.x(), rect.y() + rect.height() * 0.52, rect.width(), rect.height() * 0.4),
                       Qt.AlignmentFlag.AlignCenter, sub)
        else:
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, title)
        self.hover_ring(p, rect, element, radius)
        self.hit(rect, element, concept)

    def op_node(self, p: QPainter, center, symbol: str, element: str, concept: str, color: QColor | None = None,
                r: float = 15) -> None:
        c = QPointF(*center)
        on = self.is_active(element)
        col = color or self.pal.accent
        if on:
            self.glow(p, c, r * 2.6, col, 0.4)
        p.setPen(QPen(col if on else self.pal.line2, 1.6))
        p.setBrush(col if on else self.pal.raised)
        p.drawEllipse(c, r, r)
        p.setPen(QColor("#121418") if on else self.pal.text)
        p.setFont(F(r * 1.15 if len(symbol) == 1 else r * 0.75, QFont.Weight.DemiBold))
        p.drawText(QRectF(c.x() - r, c.y() - r - 1, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, symbol)
        rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        self.hover_ring(p, rect, element, r)
        self.hit(rect, element, concept)

    def prob_bars(self, p: QPainter, rect: QRectF, probs, labels, guess: int | None, target: int | None,
                  color: QColor | None = None) -> None:
        n = len(labels)
        gap = 6
        bw = (rect.width() - gap * (n - 1)) / n
        base_y = rect.bottom() - 20
        hmax = rect.height() - 40
        for k in range(n):
            x = rect.x() + k * (bw + gap)
            track = QRectF(x, rect.y() + 18, bw, hmax)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self.pal.surface2)
            p.drawRoundedRect(track, 4, 4)
            if probs is not None:
                v = float(probs[k])
                h = max(2.0, hmax * v)
                bar = QRectF(x, base_y - h, bw, h)
                col = QColor(color or self.pal.accent)
                if guess is not None and k != guess:
                    col = QColor(self.pal.line2)
                p.setBrush(col)
                p.drawRoundedRect(bar, 4, 4)
                p.setPen(self.pal.muted if k != guess else self.pal.text)
                p.setFont(MF(10))
                p.drawText(QRectF(x - 6, rect.y(), bw + 12, 16), Qt.AlignmentFlag.AlignCenter, f"{v*100:.0f}%")
            p.setPen(self.pal.text if k == target else self.pal.muted)
            p.setFont(MF(13, QFont.Weight.DemiBold if k == target else QFont.Weight.Normal))
            lr = QRectF(x - 4, base_y + 2, bw + 8, 18)
            p.drawText(lr, Qt.AlignmentFlag.AlignCenter, labels[k])
            if k == target:
                p.setPen(QPen(self.pal.good, 2))
                p.drawLine(QPointF(x + bw * 0.2, base_y + 20), QPointF(x + bw * 0.8, base_y + 20))

    # ------------------------------------------------------------ panels and plots
    def panel(self, p: QPainter, rect: QRectF, title: str = "", element: str = "", concept: str = "") -> None:
        """A quiet card with an eyebrow title; clicking the card opens ``concept``."""
        p.setPen(QPen(self.pal.line, 1))
        p.setBrush(self.pal.surface)
        p.drawRoundedRect(rect, 14, 14)
        if title:
            p.setPen(self.pal.faint)
            f = F(10, QFont.Weight.DemiBold)
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.4)
            p.setFont(f)
            p.drawText(QRectF(rect.x() + 16, rect.y() + 10, rect.width() - 32, 18),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        if element and concept:
            self.hit(rect, element, concept)

    def chip(self, p: QPainter, rect: QRectF, text: str, fill: QColor, fg: QColor | None = None, *,
             border: QColor | None = None, size: float = 13, radius: float = 7, mono: bool = True,
             weight=QFont.Weight.Medium) -> None:
        p.setPen(QPen(border, 1.6) if border is not None else Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawRoundedRect(rect, radius, radius)
        p.setPen(fg or self.pal.text)
        p.setFont(MF(size, weight) if mono else F(size, weight))
        p.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def ink_on(self, col: QColor) -> QColor:
        lum = 0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()
        return QColor("#0E1114") if lum > 150 else QColor(self.pal.text)

    def mix(self, a: QColor, b: QColor, k: float) -> QColor:
        k = max(0.0, min(1.0, float(k)))
        return QColor(int(a.red() + (b.red() - a.red()) * k), int(a.green() + (b.green() - a.green()) * k),
                      int(a.blue() + (b.blue() - a.blue()) * k))


class Plot:
    """Maps data coordinates (x0…x1, y0…y1) into a rectangle of the canvas."""

    def __init__(self, rect: QRectF, x0: float, x1: float, y0: float, y1: float) -> None:
        self.r = rect
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def pt(self, x: float, y: float) -> QPointF:
        return QPointF(self.r.left() + (x - self.x0) / (self.x1 - self.x0) * self.r.width(),
                       self.r.bottom() - (y - self.y0) / (self.y1 - self.y0) * self.r.height())

    def axes(self, p: QPainter, pal, ticks_x=(), ticks_y=(), label_x: str = "", label_y: str = "") -> None:
        grid = QColor(pal.line)
        grid.setAlpha(150)
        p.setFont(MF(10))
        for tx in ticks_x:
            a = self.pt(tx, self.y0)
            p.setPen(QPen(grid, 1, Qt.PenStyle.DotLine))
            p.drawLine(a, self.pt(tx, self.y1))
            p.setPen(pal.faint)
            p.drawText(QRectF(a.x() - 20, a.y() + 4, 40, 14), Qt.AlignmentFlag.AlignCenter, f"{tx:g}")
        for ty in ticks_y:
            a = self.pt(self.x0, ty)
            p.setPen(QPen(grid, 1, Qt.PenStyle.DotLine))
            p.drawLine(a, self.pt(self.x1, ty))
            p.setPen(pal.faint)
            p.drawText(QRectF(a.x() - 34, a.y() - 7, 28, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       f"{ty:g}")
        p.setPen(pal.muted)
        p.setFont(MF(12, QFont.Weight.DemiBold))
        if label_x:
            p.drawText(QRectF(self.r.right() + 8, self.r.bottom() - 9, 40, 18), Qt.AlignmentFlag.AlignLeft |
                       Qt.AlignmentFlag.AlignVCenter, label_x)
        if label_y:
            p.drawText(QRectF(self.r.left() - 9, self.r.top() - 30, 40, 18), Qt.AlignmentFlag.AlignLeft |
                       Qt.AlignmentFlag.AlignVCenter, label_y)


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def curve(canvas: "Canvas", p: QPainter, rect: QRectF, values, *, color: QColor | None = None, xmax: int | None = None,
          label: str = "", fmt: str = "{:.3f}") -> None:
    """Small line chart (loss over steps); the last value is marked and printed."""
    pal = canvas.pal
    vals = [float(v) for v in (values if values is not None else []) if v == v and abs(float(v)) < 1e12]
    p.setPen(QPen(pal.line, 1))
    for k in range(4):
        y = rect.top() + rect.height() * k / 3
        p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
    if label:
        p.setPen(pal.faint)
        p.setFont(MF(10))
        p.drawText(QRectF(rect.left(), rect.bottom() + 3, rect.width(), 14), Qt.AlignmentFlag.AlignLeft, label)
    if not vals:
        return
    top = max(vals) or 1.0
    n = max(len(vals) - 1, 1, (xmax or 0) - 1)
    path = QPainterPath()
    for i, v in enumerate(vals):
        pt = QPointF(rect.left() + rect.width() * i / n, rect.bottom() - rect.height() * max(0.0, v) / top)
        path.moveTo(pt) if i == 0 else path.lineTo(pt)
    col = color or pal.accent
    fill = QPainterPath(path)
    fill.lineTo(QPointF(rect.left() + rect.width() * (len(vals) - 1) / n, rect.bottom()))
    fill.lineTo(QPointF(rect.left(), rect.bottom()))
    fill.closeSubpath()
    g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    c1 = QColor(col)
    c1.setAlphaF(0.28)
    c2 = QColor(col)
    c2.setAlphaF(0.0)
    g.setColorAt(0, c1)
    g.setColorAt(1, c2)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(g))
    p.drawPath(fill)
    p.setPen(QPen(col, 2.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    last = path.currentPosition()
    canvas.glow(p, last, 12, col, 0.5)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawEllipse(last, 4, 4)
    p.setPen(pal.text)
    p.setFont(MF(12, QFont.Weight.DemiBold))
    p.drawText(QRectF(rect.left(), rect.top() - 18, rect.width(), 16), Qt.AlignmentFlag.AlignRight, fmt.format(vals[-1]))
