"""Linear regression: the data and the line on the left, the loss surface with the
path of gradient descent on the right, the loss curve and the parameters below."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen

from ...core.i18n import ui
from .base import Canvas, DF, F, MF, Plot, curve, ease

X0, X1, Y0, Y1 = -2.6, 4.6, -3.0, 7.0
W0, W1, B0, B1 = -1.4, 2.2, -1.2, 4.6


class LinRegView(Canvas):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._img = None
        self._img_key = None

    def set_trace(self, trace) -> None:
        self._img = None
        super().set_trace(trace)

    def set_palette(self, pal) -> None:
        self._img = None
        super().set_palette(pal)

    # ------------------------------------------------------------ loss surface image
    def _surface(self) -> QImage:
        if self._img is not None:
            return self._img
        x, y = self.trace.meta["x"], self.trace.meta["y"]
        N = 220
        ws = np.linspace(W0, W1, N)
        bs = np.linspace(B1, B0, N)
        Wg, Bg = np.meshgrid(ws, bs)
        L = np.mean((Wg[..., None] * x + Bg[..., None] - y) ** 2, axis=2)
        lv = np.log(L + 1e-3)
        lo, hi = lv.min(), np.percentile(lv, 98)
        t = np.clip((lv - lo) / (hi - lo), 0, 1)
        bg = np.array([self.pal.surface.red(), self.pal.surface.green(), self.pal.surface.blue()], float)
        ac = np.array([self.pal.accent.red(), self.pal.accent.green(), self.pal.accent.blue()], float)
        k = (1 - t) ** 2.2 * 0.62
        rgb = bg + (ac - bg) * k[..., None]
        # contour lines: where the band index changes
        band = np.floor(t * 12)
        edge = np.zeros_like(band, bool)
        edge[:, 1:] |= band[:, 1:] != band[:, :-1]
        edge[1:, :] |= band[1:, :] != band[:-1, :]
        line = np.array([self.pal.line2.red(), self.pal.line2.green(), self.pal.line2.blue()], float)
        rgb[edge] = rgb[edge] * 0.45 + line * 0.55
        arr = np.ascontiguousarray(np.dstack([rgb, np.full(rgb.shape[:2], 255.0)]).astype(np.uint8))
        img = QImage(arr.data, N, N, 4 * N, QImage.Format.Format_RGBA8888).copy()
        self._img = img
        return img

    # ------------------------------------------------------------ drawing
    def draw(self, p: QPainter) -> None:
        pal, fr, meta = self.pal, self.frame, self.trace.meta
        x, y = meta["x"], meta["y"]
        L = self.lang
        ph = fr.phase
        path = np.asarray(self.val("path", [[*meta["start"]]]), float).reshape(-1, 2)
        w, b = float(self.val("w")), float(self.val("b"))
        if ph in ("lr_update", "lr_step") and len(path) >= 2 and self.progress < 1:
            e = ease(self.progress)
            w = path[-2][0] + (path[-1][0] - path[-2][0]) * e
            b = path[-2][1] + (path[-1][1] - path[-2][1]) * e

        # ---------------- data and line
        left = QRectF(20, 16, 650, 470)
        self.panel(p, left, ui(L, "data_line"))
        pr = QRectF(left.x() + 52, left.y() + 44, left.width() - 80, left.height() - 84)
        pl = Plot(pr, X0, X1, Y0, Y1)
        self.data_plot = pl
        pl.axes(p, pal, ticks_x=(-2, 0, 2, 4), ticks_y=(-2, 0, 2, 4, 6), label_x="x", label_y="y")
        p.save()
        p.setClipRect(pr.adjusted(-2, -2, 2, 2))
        # best line at the end
        if ph == "lr_done":
            wo, bo = meta["wopt"], meta["bopt"]
            p.setPen(QPen(pal.good, 1.6, Qt.PenStyle.DashLine))
            p.drawLine(pl.pt(X0, wo * X0 + bo), pl.pt(X1, wo * X1 + bo))
        # residuals and their squares
        show_err = ph in ("lr_error", "lr_loss", "lr_grad")
        if show_err:
            bad = QColor(pal.bad)
            for xi, yi in zip(x, y):
                yh = w * xi + b
                a, c = pl.pt(xi, yi), pl.pt(xi, yh)
                if ph == "lr_loss":
                    side = abs(c.y() - a.y())
                    sq = QRectF(a.x(), min(a.y(), c.y()), side, side)
                    fill = QColor(bad)
                    fill.setAlphaF(0.10)
                    p.setPen(QPen(QColor(bad.red(), bad.green(), bad.blue(), 90), 1))
                    p.setBrush(fill)
                    p.drawRect(sq)
                p.setPen(QPen(bad, 2.0))
                p.drawLine(a, c)
                stroke = QPainterPath(a)
                stroke.lineTo(c)
                st = QPainterPathStroker()
                st.setWidth(10)
                self.hit(st.createStroke(stroke), "err", "residual")
        # current line
        line_on = "line" in fr.active
        col = pal.accent
        if line_on:
            halo = QColor(col)
            halo.setAlphaF(0.18)
            p.setPen(QPen(halo, 9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(pl.pt(X0, w * X0 + b), pl.pt(X1, w * X1 + b))
        p.setPen(QPen(col, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        a, c = pl.pt(X0, w * X0 + b), pl.pt(X1, w * X1 + b)
        p.drawLine(a, c)
        lp = QPainterPath(a)
        lp.lineTo(c)
        st = QPainterPathStroker()
        st.setWidth(14)
        self.hit(st.createStroke(lp), "line", "model_line")
        # predictions on the line
        if ph == "lr_predict":
            for xi in x:
                q = pl.pt(xi, w * xi + b)
                p.setPen(QPen(col, 1.6))
                p.setBrush(pal.surface)
                p.drawEllipse(q, 4.2, 4.2)
        # data points
        for xi, yi in zip(x, y):
            q = pl.pt(xi, yi)
            p.setPen(QPen(pal.surface, 1.6))
            p.setBrush(pal.h)
            p.drawEllipse(q, 5.6, 5.6)
            self.hit(QRectF(q.x() - 7, q.y() - 7, 14, 14), "points", "dataset")
        p.restore()
        p.setPen(pal.text)
        p.setFont(MF(14, QFont.Weight.DemiBold))
        sign = "+" if b >= 0 else "−"
        p.drawText(QRectF(pr.x() + 10, pr.y() + 6, 360, 22), Qt.AlignmentFlag.AlignLeft,
                   f"ŷ = {w:.2f}·x {sign} {abs(b):.2f}")

        # ---------------- loss surface
        right = QRectF(690, 16, 490, 470)
        self.panel(p, right, ui(L, "loss_surface"))
        sr = QRectF(right.x() + 52, right.y() + 44, right.width() - 76, right.height() - 84)
        p.drawImage(sr, self._surface())
        self.hit(sr, "surface", "loss_surface")
        sp = Plot(sr, W0, W1, B0, B1)
        sp.axes(p, pal, ticks_x=(-1, 0, 1, 2), ticks_y=(0, 2, 4), label_x="w", label_y="b")
        p.save()
        p.setClipRect(sr)
        wo, bo = meta["wopt"], meta["bopt"]
        o = sp.pt(wo, bo)
        p.setPen(QPen(pal.good, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawLine(QPointF(o.x() - 6, o.y() - 6), QPointF(o.x() + 6, o.y() + 6))
        p.drawLine(QPointF(o.x() - 6, o.y() + 6), QPointF(o.x() + 6, o.y() - 6))
        self.hit(QRectF(o.x() - 9, o.y() - 9, 18, 18), "opt", "convergence")
        pts = [sp.pt(pw, pb) for pw, pb in path]
        if len(pts) > 1:
            pp = QPainterPath(pts[0])
            for q in pts[1:]:
                pp.lineTo(q)
            p.setPen(QPen(pal.text, 1.4))
            p.drawPath(pp)
            st = QPainterPathStroker()
            st.setWidth(12)
            self.hit(st.createStroke(pp), "path", "gradient_descent")
        for k, q in enumerate(pts[:-1]):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.text)
            p.drawEllipse(q, 2.4, 2.4)
        cur = sp.pt(w, b)
        self.glow(p, cur, 18, pal.accent, 0.6)
        p.setPen(QPen(pal.bg, 1.6))
        p.setBrush(pal.accent)
        p.drawEllipse(cur, 6.5, 6.5)
        # gradient arrow
        if ph in ("lr_grad", "lr_update") and self.val("dw") is not None:
            dw, db = float(self.val("dw")), float(self.val("db"))
            base_w, base_b = (path[-2] if ph == "lr_update" and len(path) > 1 else path[-1])
            start = sp.pt(base_w, base_b)
            sx = sr.width() / (W1 - W0)
            sy = sr.height() / (B1 - B0)
            # screen direction of −∇L (w grows to the right, b grows upwards)
            dx, dy = -dw * sx, db * sy
            m = math.hypot(dx, dy) or 1.0
            end = QPointF(start.x() + dx / m * 80, start.y() + dy / m * 80)
            self.wire(p, [(start.x(), start.y()), (end.x(), end.y())], "grad", pal.o, width=2.6, concept="gradient")
            p.setPen(pal.o)
            p.setFont(MF(13, QFont.Weight.DemiBold))
            p.drawText(QRectF(end.x() + 6, end.y() - 10, 60, 20), Qt.AlignmentFlag.AlignLeft, "−∇L")
        p.restore()

        # ---------------- loss curve
        bot = QRectF(20, 502, 650, 162)
        self.panel(p, bot, ui(L, "loss_curve"), "losscurve", "mse")
        losses = self.val("losses")
        curve(self, p, QRectF(bot.x() + 20, bot.y() + 40, bot.width() - 40, bot.height() - 64), losses,
              xmax=int(self.trace.frames[-1].t) or None, label=ui(L, "iteration") + f"  1 … {int(self.trace.frames[-1].t)}",
              fmt="L = {:.4f}")

        # ---------------- parameters
        par = QRectF(690, 502, 490, 162)
        self.panel(p, par, "θ = (w, b)", "params", "parameters")
        cells = [("w", f"{w:+.3f}", "parameters"), ("b", f"{b:+.3f}", "parameters"),
                 ("η", f"{meta['lr']:g}", "learning_rate")]
        if self.val("dw") is not None and ph not in ("lr_data", "lr_init", "lr_predict", "lr_error", "lr_loss"):
            cells += [("∂L/∂w", f"{float(self.val('dw')):+.3f}", "gradient"), ("∂L/∂b", f"{float(self.val('db')):+.3f}", "gradient")]
        cw = (par.width() - 32 - 8 * (len(cells) - 1)) / len(cells)
        for k, (name, val, concept) in enumerate(cells):
            r = QRectF(par.x() + 16 + k * (cw + 8), par.y() + 44, cw, 92)
            p.setPen(QPen(pal.line, 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(r, 10, 10)
            p.setPen(pal.muted)
            p.setFont(MF(12))
            p.drawText(QRectF(r.x(), r.y() + 12, r.width(), 18), Qt.AlignmentFlag.AlignCenter, name)
            p.setPen(pal.o if concept == "gradient" else (pal.accent if name != "η" else pal.text))
            p.setFont(MF(17 if len(cells) <= 3 else 14, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.x(), r.y() + 40, r.width(), 32), Qt.AlignmentFlag.AlignCenter, val)
            self.hover_ring(p, r, "p" + name, 10)
            self.hit(r, "p" + name, concept)
        if meta.get("diverged") and ph == "lr_diverged":
            p.setPen(pal.bad)
            p.setFont(DF(30))
            p.drawText(left, Qt.AlignmentFlag.AlignCenter, ui(L, "diverged").upper())
