"""Neural network: the network with its weights on the left, the decision region it
draws on the right, the loss below. The final frame shows the line of every hidden neuron."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen

from ...core.i18n import ui
from .base import Canvas, F, MF, Plot, curve


class MLPView(Canvas):
    def _edge(self, p, a: QPointF, b: QPointF, w: float, g: float | None, key: str, concept: str, scale: float) -> None:
        pal = self.pal
        col = QColor(pal.pos if w >= 0 else pal.neg)
        width = 0.8 + 5.0 * min(1.0, abs(w) / scale)
        col.setAlphaF(0.35 + 0.6 * min(1.0, abs(w) / scale))
        if g is not None:
            gc = QColor(pal.g)
            gw = 2 + 10 * min(1.0, abs(g) / max(1e-9, self._gmax))
            gc.setAlphaF(0.30 * (0.4 + 0.6 * min(1.0, self.progress * 1.5)))
            p.setPen(QPen(gc, gw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(a, b)
        p.setPen(QPen(col, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(a, b)
        path = QPainterPath(a)
        path.lineTo(b)
        from PySide6.QtGui import QPainterPathStroker
        st = QPainterPathStroker()
        st.setWidth(9)
        self.hit(st.createStroke(path), key, concept)

    def _node(self, p, c: QPointF, r: float, label: str, value, key: str, concept: str, ring: QColor | None = None,
              unit: bool = False) -> None:
        pal = self.pal
        on = key.split(":")[0] in self.frame.active or (ring is not None)
        if value is not None and value == value:
            col = pal.unit(value, pal.pos) if unit else pal.heat(value, 1.0)
        else:
            col = pal.raised
        if key.split(":")[0] in self.frame.active:
            self.glow(p, c, r * 2.2, pal.accent, 0.35)
        p.setPen(QPen(ring or (pal.accent if on else pal.line2), 2.4 if ring is not None else 1.6))
        p.setBrush(col)
        p.drawEllipse(c, r, r)
        p.setPen(self.ink_on(col))
        if value is not None and value == value:
            p.setFont(MF(11, QFont.Weight.DemiBold))
            p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, f"{value:.2f}")
        else:
            p.setFont(F(13, QFont.Weight.DemiBold))
            p.drawText(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r), Qt.AlignmentFlag.AlignCenter, label)
        rect = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        self.hover_ring(p, rect, key, r)
        self.hit(rect, key, concept)

    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        X, yc = np.asarray(self.val("X")), np.asarray(self.val("yc"))
        W1, b1, W2 = self.val("W1"), self.val("b1"), self.val("W2")
        H = meta["hidden"]
        sx, sz, sh, so = self.val("sx"), self.val("sz"), self.val("sh"), self.val("so")
        gW1, gW2 = self.val("gW1"), self.val("gW2")
        show_grad = ph in ("nn_backward", "nn_update") and gW1 is not None
        self._gmax = max(float(np.abs(gW1).max()) if gW1 is not None else 1e-9,
                         float(np.abs(gW2).max()) if gW2 is not None else 1e-9)
        lines = ph == "nn_done"

        # ---------------- network
        net = QRectF(20, 16, 560, 448)
        self.panel(p, net, ui(L, "network"))
        xin, xh, xo = net.x() + 92, net.x() + 290, net.x() + 470
        cy = net.y() + 236
        ins = [QPointF(xin, cy - 70), QPointF(xin, cy + 70)]
        gap = min(78.0, 340.0 / max(1, H - 1)) if H > 1 else 0
        hid = [QPointF(xh, cy + (j - (H - 1) / 2) * gap) for j in range(H)]
        out = QPointF(xo, cy)
        if W1 is not None:
            scale = max(1.0, float(np.abs(W1).max()), float(np.abs(W2).max()))
            for j in range(H):
                for i in range(2):
                    self._edge(p, ins[i], hid[j], float(W1[j][i]), float(gW1[j][i]) if show_grad else None,
                               "W1", "weights", scale)
                self._edge(p, hid[j], out, float(W2[j]), float(gW2[j]) if show_grad else None, "W2", "weights", scale)
        r_h = min(24.0, gap * 0.36) if H > 1 else 24.0
        for i, c in enumerate(ins):
            self._node(p, c, 24, f"x{'₁₂'[i]}", float(sx[i]) if sx is not None else None, f"in:{i}", "input_layer")
        for j, c in enumerate(hid):
            val = float(sh[j]) if (sh is not None and ph not in ("nn_hidden",)) else (float(sz[j]) if sz is not None else None)
            ring = pal.cat(j + 2) if lines else None
            self._node(p, c, r_h, f"h{j + 1}", val, f"h:{j}", "activation" if ph == "nn_act" else "neuron", ring=ring)
        self._node(p, out, 26, "ŷ", float(so) if so is not None else None, "out", "output_neuron", unit=True)
        p.setPen(pal.faint)
        p.setFont(MF(11))
        for xx, t in ((xin, "x"), (xh, "tanh"), (xo, "σ")):
            p.drawText(QRectF(xx - 40, net.bottom() - 36, 80, 16), Qt.AlignmentFlag.AlignCenter, t)
        if show_grad:
            p.setPen(pal.g)
            p.setFont(MF(12, QFont.Weight.DemiBold))
            p.drawText(QRectF(net.x() + 20, net.y() + 34, net.width() - 40, 18), Qt.AlignmentFlag.AlignRight, "← ∂L/∂W")
        if sx is not None and so is not None:
            p.setPen(pal.muted)
            p.setFont(MF(12))
            p.drawText(QRectF(out.x() - 60, out.y() + 32, 120, 18), Qt.AlignmentFlag.AlignCenter,
                       f"y = {int(yc[meta['sample']])}")

        # ---------------- loss
        lr = QRectF(20, 480, 560, 184)
        self.panel(p, lr, ui(L, "loss_curve") + " · " + "BCE", "losscurve", "cross_entropy")
        losses = self.val("losses")
        total = self.trace.frames[-1].t
        acc = self.val("acc")
        curve(self, p, QRectF(lr.x() + 20, lr.y() + 46, lr.width() - 40, lr.height() - 74), losses, xmax=total,
              label=f"{ui(L, 'epoch')} 0 … {total}", fmt="L = {:.4f}")
        if acc is not None:
            p.setPen(pal.good)
            p.setFont(MF(12, QFont.Weight.DemiBold))
            p.drawText(QRectF(lr.x() + 16, lr.y() + 10, lr.width() - 32, 18), Qt.AlignmentFlag.AlignRight,
                       f"{ui(L, 'accuracy')} {acc * 100:.0f}%")

        # ---------------- region
        reg = QRectF(596, 16, 584, 648)
        self.panel(p, reg, ui(L, "region"))
        side = min(reg.width() - 70, reg.height() - 90)
        pr = QRectF(reg.x() + 46, reg.y() + 46, side, side)
        lim = meta["lim"]
        pl = Plot(pr, -lim, lim, -lim, lim)
        self.data_plot = pl
        grid = self.val("grid")
        if grid is not None:
            G = np.asarray(grid)
            n = G.shape[0]
            bg = np.array([pal.surface.red(), pal.surface.green(), pal.surface.blue()], float)
            pos = np.array([pal.pos.red(), pal.pos.green(), pal.pos.blue()], float)
            neg = np.array([pal.neg.red(), pal.neg.green(), pal.neg.blue()], float)
            t = (G - 0.5) * 2
            tgt = np.where(t[..., None] >= 0, pos, neg)
            k = (np.abs(t) ** 0.7 * 0.5)[..., None]
            rgb = bg + (tgt - bg) * k
            arr = np.ascontiguousarray(np.dstack([rgb, np.full((n, n), 255.0)]).astype(np.uint8))
            img = QImage(arr.data, n, n, 4 * n, QImage.Format.Format_RGBA8888).copy()
            img = img.scaled(int(side), int(side), Qt.AspectRatioMode.IgnoreAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
            p.drawImage(pr, img)
            # the 0.5 contour: marching squares on the grid
            p.setPen(QPen(pal.text, 2.0))
            cell = side / (n - 1)
            for r in range(n - 1):
                for c in range(n - 1):
                    v = [G[r, c] - .5, G[r, c + 1] - .5, G[r + 1, c + 1] - .5, G[r + 1, c] - .5]
                    corners = [(c, r), (c + 1, r), (c + 1, r + 1), (c, r + 1)]
                    pts = []
                    for e in range(4):
                        a, b = v[e], v[(e + 1) % 4]
                        if (a < 0) != (b < 0):
                            tt = a / (a - b)
                            (x0, y0), (x1, y1) = corners[e], corners[(e + 1) % 4]
                            pts.append(QPointF(pr.x() + (x0 + (x1 - x0) * tt) * cell, pr.y() + (y0 + (y1 - y0) * tt) * cell))
                    if len(pts) >= 2:
                        p.drawLine(pts[0], pts[1])
                        if len(pts) == 4:
                            p.drawLine(pts[2], pts[3])
        self.hit(pr, "grid", "decision_boundary")
        pl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(-1, 0, 1), label_x="x₁", label_y="x₂")
        p.save()
        p.setClipRect(pr)
        if lines and W1 is not None:
            for j in range(H):
                w1, w2, bb = float(W1[j][0]), float(W1[j][1]), float(b1[j])
                col = QColor(pal.cat(j + 2))
                p.setPen(QPen(col, 1.8, Qt.PenStyle.DashLine))
                if abs(w2) > abs(w1):
                    a, b = pl.pt(-lim, -(w1 * -lim + bb) / w2), pl.pt(lim, -(w1 * lim + bb) / w2)
                else:
                    a, b = pl.pt(-(w2 * -lim + bb) / w1, -lim), pl.pt(-(w2 * lim + bb) / w1, lim)
                p.drawLine(a, b)
        for i, (xi, ci) in enumerate(zip(X, yc)):
            q = pl.pt(*xi)
            col = pal.pos if ci > 0.5 else pal.neg
            p.setPen(QPen(pal.bg, 1.4))
            p.setBrush(col)
            p.drawEllipse(q, 4.6, 4.6)
            self.hit(QRectF(q.x() - 6, q.y() - 6, 12, 12), "points", "classification")
        if sx is not None:
            q = pl.pt(*sx)
            self.glow(p, q, 22, pal.accent, 0.6)
            p.setPen(QPen(pal.accent, 2.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(q, 10, 10)
        p.restore()
        # legend
        ly = pr.bottom() + 22
        for k2, (col, name) in enumerate(((pal.neg, ui(L, "class0")), (pal.pos, ui(L, "class1")))):
            x = pr.x() + k2 * 120
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawEllipse(QPointF(x + 6, ly + 8), 5, 5)
            p.setPen(pal.muted)
            p.setFont(F(12))
            p.drawText(QRectF(x + 16, ly, 100, 16), Qt.AlignmentFlag.AlignVCenter, name)
        p.setPen(pal.muted)
        p.setFont(MF(11))
        p.drawText(QRectF(pr.right() - 220, ly, 220, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                   "— f(x) = 0.5")
