"""Views of the extra machine-learning lessons: logistic regression, overfitting,
k nearest neighbours and the decision tree."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen

from ...core.i18n import ui
from .base import Canvas, F, MF, Plot, curve, ease


def grid_image(pal, G, cols, alpha=0.5, size=None):
    """Probability grid (n×n in [0, 1], two classes) or label grid (ints) → QImage."""
    G = np.asarray(G, float)
    n = G.shape[0]
    bg = np.array([pal.surface.red(), pal.surface.green(), pal.surface.blue()], float)
    C = np.array([[c.red(), c.green(), c.blue()] for c in cols], float)
    if len(cols) == 2 and G.max() <= 1.0 and not np.all(np.mod(G, 1) == 0):
        t = (G - 0.5) * 2
        tgt = np.where(t[..., None] >= 0, C[1], C[0])
        k = (np.abs(t) ** 0.7 * alpha)[..., None]
    else:
        tgt = C[np.clip(G.astype(int), 0, len(cols) - 1)]
        k = np.full(G.shape + (1,), alpha * 0.45)
    rgb = bg + (tgt - bg) * k
    arr = np.ascontiguousarray(np.dstack([rgb, np.full((n, n), 255.0)]).astype(np.uint8))
    img = QImage(arr.data, n, n, 4 * n, QImage.Format.Format_RGBA8888).copy()
    if size:
        img = img.scaled(int(size), int(size), Qt.AspectRatioMode.IgnoreAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
    return img


def class_cols(pal, nc):
    return [pal.neg, pal.pos] if nc == 2 else [pal.cat(k) for k in range(nc)]


def draw_points(view, p, pl, X, y, cols, concept="classification", r=4.6, faded=None):
    pal = view.pal
    for i, (xi, ci) in enumerate(zip(X, y)):
        q = pl.pt(*xi)
        col = QColor(cols[int(ci)])
        if faded is not None and faded[i]:
            col.setAlphaF(0.35)
        p.setPen(QPen(pal.bg, 1.3))
        p.setBrush(col)
        p.drawEllipse(q, r, r)
        view.hit(QRectF(q.x() - 6, q.y() - 6, 12, 12), "points", concept)


def line_in_plot(pl, w1, w2, b, lim):
    if abs(w2) > abs(w1):
        return pl.pt(-lim, -(w1 * -lim + b) / w2), pl.pt(lim, -(w1 * lim + b) / w2)
    return pl.pt(-(w2 * -lim + b) / w1, -lim), pl.pt(-(w2 * lim + b) / w1, lim)


# ====================================================================== logistic regression
class LogRegView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        X, y = np.asarray(self.val("X")), np.asarray(self.val("yc"))
        w, b = np.asarray(self.val("w")), float(self.val("b"))
        lim = meta["lim"]
        reg = QRectF(20, 16, 600, 648)
        self.panel(p, reg, ui(L, "region"))
        side = min(reg.width() - 70, reg.height() - 80)
        pr = QRectF(reg.x() + 46, reg.y() + 46, side, side)
        pl = Plot(pr, -lim, lim, -lim, lim)
        self.data_plot = pl
        p.drawImage(pr, grid_image(pal, self.val("grid"), [pal.neg, pal.pos], size=side))
        self.hit(pr, "grid", "decision_boundary")
        pl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(-1, 0, 1), label_x="x₁", label_y="x₂")
        p.save()
        p.setClipRect(pr)
        a, c = line_in_plot(pl, w[0], w[1], b, lim)
        halo = QColor(pal.text)
        halo.setAlphaF(0.2)
        p.setPen(QPen(halo, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(a, c)
        p.setPen(QPen(pal.text, 2.4))
        p.drawLine(a, c)
        lp = QPainterPath(a)
        lp.lineTo(c)
        st = QPainterPathStroker()
        st.setWidth(14)
        self.hit(st.createStroke(lp), "line", "decision_boundary")
        draw_points(self, p, pl, X, y, [pal.neg, pal.pos])
        # w is perpendicular to the line and points towards class 1
        n = float(np.linalg.norm(w)) or 1.0
        foot = -b / n ** 2 * w
        f0 = pl.pt(*foot)
        tip = pl.pt(*(foot + w / n * 0.45))
        self.wire(p, [(f0.x(), f0.y()), (tip.x(), tip.y())], "normal", pal.accent, width=2.6, concept="weights")
        p.setPen(pal.accent)
        p.setFont(MF(13, QFont.Weight.Bold))
        p.drawText(QRectF(tip.x() + 4, tip.y() - 18, 30, 18), Qt.AlignmentFlag.AlignLeft, "w")
        sx = self.val("sx")
        if sx is not None:
            q = pl.pt(*sx)
            self.glow(p, q, 22, pal.accent, 0.6)
            p.setPen(QPen(pal.accent, 2.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(q, 10, 10)
        p.restore()

        # ---------------- sigmoid panel: every point at its z
        sg = QRectF(636, 16, 544, 360)
        self.panel(p, sg, "p = σ(z)", "sig", "sigmoid")
        sp = QRectF(sg.x() + 50, sg.y() + 46, sg.width() - 76, sg.height() - 86)
        Z = np.asarray(self.val("z"))
        zl = max(6.0, float(np.ceil(np.abs(Z).max())) if Z.size else 6.0)
        spl = Plot(sp, -zl, zl, -0.05, 1.05)
        spl.axes(p, pal, ticks_x=(-zl, 0, zl), ticks_y=(0, 0.5, 1), label_x="z", label_y="p")
        path = QPainterPath()
        for k, zz in enumerate(np.linspace(-zl, zl, 120)):
            q = spl.pt(zz, 1 / (1 + math.exp(-zz)))
            path.moveTo(q) if k == 0 else path.lineTo(q)
        p.setPen(QPen(pal.accent, 2.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(QPen(pal.line2, 1, Qt.PenStyle.DashLine))
        p.drawLine(spl.pt(0, -0.05), spl.pt(0, 1.05))
        for zz, ci in zip(Z, y):
            q = spl.pt(float(zz), 1 / (1 + math.exp(-float(zz))))
            jitter = 6 if ci > 0.5 else -6
            p.setPen(QPen(pal.bg, 1))
            p.setBrush(pal.pos if ci > 0.5 else pal.neg)
            p.drawEllipse(QPointF(q.x(), q.y() + jitter), 4.2, 4.2)
        sz = self.val("sz")
        if sz is not None:
            q = spl.pt(float(sz), 1 / (1 + math.exp(-float(sz))))
            self.glow(p, q, 20, pal.accent, 0.6)
            p.setPen(QPen(pal.text, 2))
            p.setBrush(pal.accent)
            p.drawEllipse(q, 7, 7)

        # ---------------- loss
        lr = QRectF(636, 392, 544, 272)
        self.panel(p, lr, ui(L, "loss_curve") + " · BCE", "losscurve", "cross_entropy")
        curve(self, p, QRectF(lr.x() + 20, lr.y() + 48, lr.width() - 40, 120), self.val("losses"),
              xmax=self.trace.frames[-1].t, label=ui(L, "epoch"), fmt="L = {:.4f}")
        cells = [("w₁", f"{w[0]:+.2f}"), ("w₂", f"{w[1]:+.2f}"), ("b", f"{b:+.2f}"),
                 (ui(L, "accuracy"), f"{float(self.val('acc')) * 100:.0f}%")]
        cw = (lr.width() - 32 - 24) / 4
        for k, (name, val) in enumerate(cells):
            r = QRectF(lr.x() + 16 + k * (cw + 8), lr.y() + 196, cw, 60)
            p.setPen(QPen(pal.line, 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(r, 10, 10)
            p.setPen(pal.muted)
            p.setFont(MF(11))
            p.drawText(QRectF(r.x(), r.y() + 6, r.width(), 16), Qt.AlignmentFlag.AlignCenter, name)
            p.setPen(pal.good if k == 3 else pal.accent)
            p.setFont(MF(16, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.x(), r.y() + 24, r.width(), 28), Qt.AlignmentFlag.AlignCenter, val)
            self.hit(r, "par", "weights" if k < 3 else "classification")


# ====================================================================== overfitting
class OverfitView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        left = QRectF(20, 16, 640, 648)
        self.panel(p, left, ui(L, "data_line"))
        pr = QRectF(left.x() + 52, left.y() + 46, left.width() - 80, left.height() - 96)
        pl = Plot(pr, -1.1, 1.1, -2.2, 2.2)
        self.data_plot = pl
        pl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(-2, -1, 0, 1, 2), label_x="x", label_y="y")
        p.save()
        p.setClipRect(pr)
        xs, truth = meta["xs"], meta["truth"]
        if truth is not None:          # your own points have no known rule behind them
            path = QPainterPath()
            for k, (a, b) in enumerate(zip(xs, truth)):
                path.moveTo(pl.pt(a, b)) if k == 0 else path.lineTo(pl.pt(a, b))
            p.setPen(QPen(pal.faint, 1.4, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        cv = self.val("curve")
        if cv is not None:
            path = QPainterPath()
            for k, (a, b) in enumerate(zip(xs, np.clip(cv, -9, 9))):
                path.moveTo(pl.pt(a, b)) if k == 0 else path.lineTo(pl.pt(a, b))
            col = pal.good if ph == "of_done" else pal.accent
            halo = QColor(col)
            halo.setAlphaF(0.2)
            p.setPen(QPen(halo, 9))
            p.drawPath(path)
            p.setPen(QPen(col, 2.8))
            p.drawPath(path)
            st = QPainterPathStroker()
            st.setWidth(14)
            self.hit(st.createStroke(path), "curve", "model_capacity")
        for key_x, key_y, col, concept in (("xt", "yt", pal.h, "train_val"), ("xv", "yv", pal.pos, "train_val")):
            for a, b in zip(self.val(key_x), self.val(key_y)):
                q = pl.pt(a, b)
                p.setPen(QPen(pal.bg, 1.4))
                p.setBrush(col)
                if key_x == "xt":
                    p.drawEllipse(q, 5.6, 5.6)
                else:
                    p.drawRect(QRectF(q.x() - 5, q.y() - 5, 10, 10))
                self.hit(QRectF(q.x() - 7, q.y() - 7, 14, 14), "pts", concept)
        p.restore()
        ly = pr.bottom() + 22
        legend = [(pal.h, ui(L, "train"), False), (pal.pos, ui(L, "validation"), True)]
        if truth is not None:
            legend.append((pal.faint, ui(L, "truth"), None))
        for k, (col, name, sq) in enumerate(legend):
            x = pr.x() + k * 170
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            if sq is None:
                p.setPen(QPen(col, 1.6, Qt.PenStyle.DashLine))
                p.drawLine(QPointF(x, ly + 8), QPointF(x + 14, ly + 8))
            elif sq:
                p.drawRect(QRectF(x + 1, ly + 3, 10, 10))
            else:
                p.drawEllipse(QPointF(x + 6, ly + 8), 5, 5)
            p.setPen(pal.muted)
            p.setFont(F(12))
            p.drawText(QRectF(x + 20, ly, 150, 16), Qt.AlignmentFlag.AlignVCenter, name)

        # ---------------- error vs degree
        er = QRectF(676, 16, 504, 430)
        self.panel(p, er, ui(L, "error_vs_degree"), "errs", "overfitting")
        ep = QRectF(er.x() + 56, er.y() + 50, er.width() - 84, er.height() - 96)
        tr, va = self.val("tr"), self.val("va")
        top = 1.0
        if va is not None:
            top = max(1e-3, float(np.max(np.r_[tr, va])))
        lo = 1e-4
        ltop = math.log10(max(top, 1e-3)) + 0.2
        epl = Plot(ep, 0.5, 12.5, math.log10(lo), ltop)
        epl.axes(p, pal, ticks_x=(1, 3, 6, 9, 12), ticks_y=(), label_x="d", label_y="MSE")
        p.setFont(MF(10))
        p.setPen(pal.faint)
        for e in range(-4, int(ltop) + 1):
            q = epl.pt(0.5, e)
            if ep.top() <= q.y() <= ep.bottom():
                p.drawText(QRectF(q.x() - 46, q.y() - 7, 40, 14), Qt.AlignmentFlag.AlignRight, f"1e{e}")
        for arr, col in ((tr, pal.h), (va, pal.pos)):
            if arr is None:
                continue
            path = QPainterPath()
            for k, v in enumerate(arr):
                q = epl.pt(k + 1, math.log10(max(lo, float(v))))
                path.moveTo(q) if k == 0 else path.lineTo(q)
            p.setPen(QPen(col, 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            for k, v in enumerate(arr):
                q = epl.pt(k + 1, math.log10(max(lo, float(v))))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawEllipse(q, 3.6, 3.6)
        if ph == "of_done":
            q = epl.pt(meta["best"], math.log10(max(lo, float(va[meta["best"] - 1]))))
            self.glow(p, q, 22, pal.good, 0.7)
            p.setPen(QPen(pal.good, 2.4))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(q, 9, 9)

        # ---------------- numbers
        nr = QRectF(676, 462, 504, 202)
        self.panel(p, nr, f"λ = {meta['lam']:g}", "nums", "regularization")
        cells = [(ui(L, "degree"), f"{int(self.val('deg') or 0)}" if self.val("deg") is not None else "–", pal.text),
                 ("MSE " + ui(L, "train"), f"{float(self.val('et')):.3f}" if self.val("et") is not None else "–", pal.h),
                 ("MSE " + ui(L, "validation"), f"{float(self.val('ev')):.3f}" if self.val("ev") is not None else "–", pal.pos),
                 ("‖w‖", f"{float(self.val('wnorm')):.1f}" if self.val("wnorm") is not None else "–", pal.muted)]
        cw = (nr.width() - 32 - 24) / 4
        for k, (name, val, col) in enumerate(cells):
            r = QRectF(nr.x() + 16 + k * (cw + 8), nr.y() + 50, cw, 110)
            p.setPen(QPen(pal.line, 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(r, 10, 10)
            p.setPen(pal.muted)
            p.setFont(F(11))
            p.drawText(QRectF(r.x() + 4, r.y() + 10, r.width() - 8, 30), Qt.AlignmentFlag.AlignCenter |
                       Qt.TextFlag.TextWordWrap, name)
            p.setPen(col)
            p.setFont(MF(19, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.x(), r.y() + 50, r.width(), 40), Qt.AlignmentFlag.AlignCenter, val)
            self.hit(r, "n", ("model_capacity", "train_val", "overfitting", "regularization")[k])


# ====================================================================== k nearest neighbours
class KNNView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        X, y = np.asarray(self.val("X")), np.asarray(self.val("yc"))
        nc, lim = meta["nc"], meta["lim"]
        cols = class_cols(pal, nc)
        area = QRectF(20, 16, 700, 648)
        self.panel(p, area, "")
        side = min(area.width() - 80, area.height() - 60)
        pr = QRectF(area.x() + 46 + (area.width() - 80 - side) / 2, area.y() + 26, side, side)
        pl = Plot(pr, -lim, lim, -lim, lim)
        self.data_plot = pl
        grid = self.val("grid")
        if grid is not None:
            p.drawImage(pr, grid_image(pal, grid, cols, alpha=0.9, size=side))
            self.hit(pr, "map", "decision_boundary")
        pl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(-1, 0, 1), label_x="x₁", label_y="x₂")
        q = self.val("q")
        order = self.val("order")
        kk = int(self.val("kk") or 0)
        near = set(order[:kk].astype(int).tolist()) if (order is not None and kk) else set()
        p.save()
        p.setClipRect(pr)
        if q is not None and ph == "kn_dist":
            a = ease(self.progress)
            for xi in X:
                c = QColor(pal.line2)
                c.setAlphaF(0.55 * a)
                p.setPen(QPen(c, 1))
                p.drawLine(pl.pt(*q), pl.pt(*xi))
        if q is not None and near:
            d = self.val("dist")
            r_ = float(d[int(order[kk - 1])])
            c0, c1 = pl.pt(*q), pl.pt(q[0] + r_, q[1])
            rad = abs(c1.x() - c0.x())
            fill = QColor(pal.accent)
            fill.setAlphaF(0.08)
            p.setPen(QPen(pal.accent, 1.6, Qt.PenStyle.DashLine))
            p.setBrush(fill)
            p.drawEllipse(c0, rad, rad)
            self.hit(QRectF(c0.x() - rad, c0.y() - rad, 2 * rad, 2 * rad), "circle", "neighbours")
            for j in near:
                p.setPen(QPen(cols[int(y[j])], 2))
                p.drawLine(c0, pl.pt(*X[j]))
        draw_points(self, p, pl, X, y, cols, "knn", faded=None)
        for j in near:
            qq = pl.pt(*X[j])
            p.setPen(QPen(pal.text, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(qq, 8, 8)
        if q is not None:
            c0 = pl.pt(*q)
            pred = self.val("pred")
            col = cols[int(pred)] if pred is not None else pal.text
            self.glow(p, c0, 24, pal.accent, 0.6)
            path = QPainterPath()
            for k in range(5):
                ang = -math.pi / 2 + k * 4 * math.pi / 5
                pt = QPointF(c0.x() + 11 * math.cos(ang), c0.y() + 11 * math.sin(ang))
                path.moveTo(pt) if k == 0 else path.lineTo(pt)
            path.closeSubpath()
            p.setPen(QPen(pal.text, 1.6))
            p.setBrush(col)
            p.drawPath(path)
            self.hit(QRectF(c0.x() - 12, c0.y() - 12, 24, 24), "q", "knn")
        p.restore()

        # ---------------- nearest list and votes
        lr = QRectF(736, 16, 444, 648)
        self.panel(p, lr, ui(L, "nearest") + f" · k = {meta['k']}", "list", "neighbours")
        if q is not None and order is not None:
            d = self.val("dist")
            rows = min(12, len(order))
            rh = 30
            for r in range(rows):
                j = int(order[r])
                yy = lr.y() + 44 + r * rh
                inside = r < kk
                rect = QRectF(lr.x() + 14, yy, lr.width() - 28, rh - 4)
                p.setPen(QPen(pal.accent, 1.2) if inside else Qt.PenStyle.NoPen)
                p.setBrush(pal.raised if inside else pal.surface2)
                p.drawRoundedRect(rect, 7, 7)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(cols[int(y[j])])
                p.drawEllipse(QPointF(rect.x() + 16, rect.center().y()), 6, 6)
                p.setPen(pal.text if inside else pal.muted)
                p.setFont(MF(12, QFont.Weight.DemiBold if inside else QFont.Weight.Normal))
                p.drawText(QRectF(rect.x() + 32, yy, 80, rh - 4), Qt.AlignmentFlag.AlignVCenter, f"#{r + 1}")
                p.drawText(QRectF(rect.x() + 90, yy, 160, rh - 4), Qt.AlignmentFlag.AlignVCenter,
                           f"({X[j][0]:+.2f}, {X[j][1]:+.2f})")
                p.drawText(QRectF(rect.right() - 110, yy, 100, rh - 4),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, f"d = {float(d[j]):.3f}")
            votes = self.val("votes")
            if votes is not None:
                vy = lr.y() + 44 + rows * rh + 20
                p.setPen(pal.faint)
                f = F(10, QFont.Weight.DemiBold)
                p.setFont(f)
                p.drawText(QRectF(lr.x() + 16, vy, 200, 16), Qt.AlignmentFlag.AlignLeft, ui(L, "votes").upper())
                top = max(1.0, float(np.max(votes)))
                for c in range(nc):
                    by = vy + 24 + c * 30
                    track = QRectF(lr.x() + 50, by, lr.width() - 120, 18)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(pal.surface2)
                    p.drawRoundedRect(track, 6, 6)
                    p.setBrush(cols[c])
                    p.drawRoundedRect(QRectF(track.x(), by, track.width() * float(votes[c]) / top * ease(self.progress),
                                             18), 6, 6)
                    p.setPen(pal.text)
                    p.setFont(MF(13, QFont.Weight.DemiBold))
                    p.drawText(QRectF(track.right() + 8, by - 2, 40, 22), Qt.AlignmentFlag.AlignVCenter, str(int(votes[c])))
                    self.hit(QRectF(lr.x() + 14, by, lr.width() - 28, 18), "vote", "vote")
        elif ph in ("kn_map", "kn_done"):
            cells = [("k", str(meta["k"])), (ui(L, "train"), f"{float(self.val('train_acc')) * 100:.0f}%"),
                     ("LOO", f"{float(self.val('loo')) * 100:.0f}%")]
            for k, (name, val) in enumerate(cells):
                r = QRectF(lr.x() + 16, lr.y() + 50 + k * 96, lr.width() - 32, 82)
                p.setPen(QPen(pal.line, 1))
                p.setBrush(pal.surface2)
                p.drawRoundedRect(r, 10, 10)
                p.setPen(pal.muted)
                p.setFont(F(12))
                p.drawText(QRectF(r.x() + 16, r.y(), 200, r.height()), Qt.AlignmentFlag.AlignVCenter, name)
                p.setPen(pal.accent)
                p.setFont(MF(26, QFont.Weight.DemiBold))
                p.drawText(QRectF(r.x(), r.y(), r.width() - 18, r.height()),
                           Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, val)
                self.hit(r, "acc", "k_tradeoff")


# ====================================================================== decision tree
class TreeView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        X, y = np.asarray(self.val("X")), np.asarray(self.val("yc"))
        nc, lim = meta["nc"], meta["lim"]
        cols = class_cols(pal, nc)
        nodes = fr.extra["nodes"]
        cur = fr.extra.get("cur", -1)
        area = QRectF(20, 16, 600, 648)
        self.panel(p, area, "")
        side = min(area.width() - 80, area.height() - 60)
        pr = QRectF(area.x() + 46, area.y() + 26, side, side)
        pl = Plot(pr, -lim, lim, -lim, lim)
        self.data_plot = pl
        for nd in nodes:
            if not nd["leaf"]:
                continue
            x0, x1, y0, y1 = nd["box"]
            a, b = pl.pt(x0, y1), pl.pt(x1, y0)
            col = QColor(cols[nd["major"]])
            col.setAlphaF(0.10 + 0.22 * (1 - nd["gini"] * 2))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRect(QRectF(a, b))
            self.hit(QRectF(a, b), f"leaf:{nd['id']}", "leaf")
        pl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(-1, 0, 1), label_x="x₁", label_y="x₂")
        for nd in nodes:
            if nd["split"] is None:
                continue
            f, t = nd["split"]
            x0, x1, y0, y1 = nd["box"]
            a, b = (pl.pt(t, y0), pl.pt(t, y1)) if f == 0 else (pl.pt(x0, t), pl.pt(x1, t))
            new = nd["id"] == cur and ph == "tr_split"
            if new:
                e = ease(self.progress)
                b = QPointF(a.x() + (b.x() - a.x()) * e, a.y() + (b.y() - a.y()) * e)
            p.setPen(QPen(pal.accent if new else pal.text, 3 if new else 1.8))
            p.drawLine(a, b)
        if cur >= 0:
            x0, x1, y0, y1 = nodes[cur]["box"]
            p.setPen(QPen(pal.accent, 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(pl.pt(x0, y1), pl.pt(x1, y0)).adjusted(2, 2, -2, -2))
        draw_points(self, p, pl, X, y, cols, "decision_tree")

        # ---------------- scan (Gini along both features)
        sr = QRectF(636, 16, 544, 250)
        self.panel(p, sr, ui(L, "gini_scan"), "scan", "gini")
        scans = fr.extra.get("scans")
        if scans:
            spr = QRectF(sr.x() + 50, sr.y() + 46, sr.width() - 76, sr.height() - 84)
            gmax = max([g for sc in scans for _, g in sc] + [0.01])
            spl = Plot(spr, -lim, lim, 0, gmax * 1.1)
            spl.axes(p, pal, ticks_x=(-1, 0, 1), ticks_y=(0, round(gmax, 2)), label_x="θ", label_y="G")
            for f, sc in enumerate(scans):
                if not sc:
                    continue
                path = QPainterPath()
                for k, (t, g) in enumerate(sc):
                    q = spl.pt(t, g)
                    path.moveTo(q) if k == 0 else path.lineTo(q)
                p.setPen(QPen(pal.h if f == 0 else pal.o, 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                p.setPen(pal.h if f == 0 else pal.o)
                p.setFont(MF(11, QFont.Weight.DemiBold))
                p.drawText(QRectF(spr.right() - 60, spr.y() - 4 + f * 16, 60, 16), Qt.AlignmentFlag.AlignRight,
                           "x₁" if f == 0 else "x₂")
            f, t = fr.extra["f"], fr.extra["th"]
            best = min(g for tt, g in scans[f] if abs(tt - t) < 1e-9) if scans[f] else 0
            q = spl.pt(t, best)
            self.glow(p, q, 18, pal.accent, 0.6)
            p.setPen(QPen(pal.text, 1.6))
            p.setBrush(pal.accent)
            p.drawEllipse(q, 6, 6)

        # ---------------- tree diagram
        tr = QRectF(636, 282, 544, 382)
        self.panel(p, tr, ui(L, "tree_panel"), "treediag", "decision_tree")
        depth = max(nd["depth"] for nd in nodes) + 1
        by_depth: dict[int, list] = {}
        order = []

        def visit(nid):
            order.append(nid)
            for c in [n for n in nodes if n["parent"] == nid]:
                visit(c["id"])
        visit(0)
        leaves = [nid for nid in order if nodes[nid]["leaf"]]
        xs = {}
        for k, nid in enumerate(leaves):
            xs[nid] = tr.x() + 30 + (tr.width() - 60) * (k + 0.5) / max(1, len(leaves))
        for nid in reversed(order):
            kids = [n["id"] for n in nodes if n["parent"] == nid]
            if kids:
                xs[nid] = sum(xs[c] for c in kids) / len(kids)
        lh = (tr.height() - 90) / max(1, depth - 1) if depth > 1 else 0
        pos = {nd["id"]: QPointF(xs[nd["id"]], tr.y() + 56 + nd["depth"] * lh) for nd in nodes}
        for nd in nodes:
            if nd["parent"] >= 0:
                p.setPen(QPen(pal.line2, 1.6))
                p.drawLine(pos[nd["parent"]], pos[nd["id"]])
        bw = min(96.0, (tr.width() - 40) / max(1, len(leaves)) - 6)
        for nd in nodes:
            c = pos[nd["id"]]
            r = QRectF(c.x() - bw / 2, c.y() - 17, bw, 34)
            on = nd["id"] == cur
            fill = QColor(cols[nd["major"]]) if nd["leaf"] else QColor(pal.raised)
            if nd["leaf"]:
                fill.setAlphaF(0.75)
            p.setPen(QPen(pal.accent, 2) if on else QPen(pal.line, 1))
            p.setBrush(fill)
            p.drawRoundedRect(r, 8, 8)
            p.setPen(self.ink_on(fill) if nd["leaf"] else pal.text)
            p.setFont(MF(10 if bw < 80 else 11, QFont.Weight.DemiBold))
            if nd["split"] is not None:
                f, t = nd["split"]
                txt = f"x{'₁₂'[f]}≤{t:.2f}"
            else:
                txt = "/".join(map(str, nd["counts"]))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, txt)
            self.hit(r, f"node:{nd['id']}", "split" if nd["split"] is not None else "leaf")
