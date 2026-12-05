"""K-means: the points, the regions of the centres and their paths; cluster sizes and J."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen

from ...core.i18n import ui
from .base import Canvas, F, MF, Plot, curve, ease


class KMeansView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L = self.pal, self.frame, self.lang
        X = np.asarray(self.val("X"))
        C = self.val("C")
        labels = self.val("labels")
        trail = self.val("trail")
        k = self.trace.meta["k"]
        ph = fr.phase
        if C is not None and ph == "km_update" and trail is not None and len(trail) >= 2 and self.progress < 1:
            e = ease(self.progress)
            C = trail[-2] + (trail[-1] - trail[-2]) * e

        area = QRectF(20, 16, 760, 648)
        self.panel(p, area, "")
        pr = QRectF(area.x() + 46, area.y() + 26, area.width() - 72, area.height() - 62)
        pl = Plot(pr, 0, 10, 0, 10)
        self.data_plot = pl
        # regions of the centres
        if C is not None and labels is not None:
            N = 120
            g = np.linspace(0, 10, N)
            gx, gy = np.meshgrid(g, g[::-1])
            G = np.c_[gx.ravel(), gy.ravel()]
            near = np.linalg.norm(G[:, None, :] - np.asarray(C)[None, :, :], axis=2).argmin(axis=1).reshape(N, N)
            bg = np.array([pal.surface.red(), pal.surface.green(), pal.surface.blue()], float)
            cols = np.array([[pal.cat(j).red(), pal.cat(j).green(), pal.cat(j).blue()] for j in range(k)], float)
            rgb = bg + (cols[near] - bg) * 0.13
            edge = np.zeros((N, N), bool)
            edge[:, 1:] |= near[:, 1:] != near[:, :-1]
            edge[1:, :] |= near[1:, :] != near[:-1, :]
            rgb[edge] = bg * 0.4 + np.array([pal.line2.red(), pal.line2.green(), pal.line2.blue()]) * 0.6
            arr = np.ascontiguousarray(np.dstack([rgb, np.full((N, N), 255.0)]).astype(np.uint8))
            img = QImage(arr.data, N, N, 4 * N, QImage.Format.Format_RGBA8888).copy()
            p.drawImage(pr, img)
        pl.axes(p, pal, ticks_x=(0, 2, 4, 6, 8, 10), ticks_y=(0, 2, 4, 6, 8, 10), label_x="x₁", label_y="x₂")
        self.hit(pr, "plane", "clustering")
        # links from points to their centre
        if ph == "km_assign" and C is not None and labels is not None:
            a = min(1.0, self.progress * 1.4)
            for xi, li in zip(X, labels.astype(int)):
                col = QColor(pal.cat(li))
                col.setAlphaF(0.35 * a)
                p.setPen(QPen(col, 1.1))
                p.drawLine(pl.pt(*xi), pl.pt(*C[li]))
        # points
        for i, xi in enumerate(X):
            q = pl.pt(*xi)
            col = pal.cat(int(labels[i])) if labels is not None else QColor(pal.muted)
            p.setPen(QPen(pal.surface, 1.4))
            p.setBrush(col)
            p.drawEllipse(q, 5.2, 5.2)
            self.hit(QRectF(q.x() - 6, q.y() - 6, 12, 12), "points", "assignment" if labels is not None else "clustering")
        # paths and centres
        if trail is not None and C is not None:
            T = np.asarray(trail)
            for j in range(k):
                pts = [pl.pt(*T[s][j]) for s in range(len(T) - (1 if ph == "km_update" and self.progress < 1 else 0))]
                pts.append(pl.pt(*C[j]))
                if len(pts) > 1:
                    pp = QPainterPath(pts[0])
                    for q in pts[1:]:
                        pp.lineTo(q)
                    col = QColor(pal.cat(j))
                    p.setPen(QPen(col, 1.6, Qt.PenStyle.DashLine))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPath(pp)
                    for q in pts[:-1]:
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(col)
                        p.drawEllipse(q, 2.5, 2.5)
            for j in range(k):
                q = pl.pt(*C[j])
                col = pal.cat(j)
                if "centroids" in fr.active:
                    self.glow(p, q, 30, col, 0.45)
                p.setPen(QPen(pal.text, 2.4))
                p.setBrush(col)
                p.drawEllipse(q, 11, 11)
                p.setPen(self.ink_on(col))
                p.setFont(MF(11, QFont.Weight.Bold))
                p.drawText(QRectF(q.x() - 11, q.y() - 11, 22, 22), Qt.AlignmentFlag.AlignCenter, f"μ{j + 1}")
                self.hover_ring(p, QRectF(q.x() - 11, q.y() - 11, 22, 22), f"C:{j}", 11)
                self.hit(QRectF(q.x() - 13, q.y() - 13, 26, 26), f"C:{j}", "centroid")

        # ---------------- clusters
        side = QRectF(800, 16, 380, 330)
        self.panel(p, side, "k = %d" % k, "", "")
        if C is not None:
            sizes = [int(np.sum(labels == j)) if labels is not None else 0 for j in range(k)]
            top = max(1, max(sizes) if sizes else 1)
            rh = min(44.0, (side.height() - 60) / k)
            for j in range(k):
                y = side.y() + 44 + j * rh
                col = pal.cat(j)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawEllipse(QPointF(side.x() + 28, y + rh / 2 - 2), 9, 9)
                p.setPen(pal.text)
                p.setFont(MF(12, QFont.Weight.DemiBold))
                p.drawText(QRectF(side.x() + 44, y, 120, rh - 4), Qt.AlignmentFlag.AlignVCenter,
                           f"({C[j][0]:.2f}, {C[j][1]:.2f})")
                track = QRectF(side.x() + 170, y + rh / 2 - 9, side.width() - 230, 14)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(track, 5, 5)
                if labels is not None:
                    bar = QRectF(track.x(), track.y(), track.width() * sizes[j] / top, track.height())
                    p.setBrush(col)
                    p.drawRoundedRect(bar, 5, 5)
                p.setPen(pal.muted)
                p.setFont(MF(11))
                p.drawText(QRectF(track.right() + 6, y, 50, rh - 4), Qt.AlignmentFlag.AlignVCenter,
                           str(sizes[j]) if labels is not None else "–")
                self.hit(QRectF(side.x() + 10, y, side.width() - 20, rh - 4), f"C:{j}", "centroid")

        # ---------------- J over the rounds
        jr = QRectF(800, 362, 380, 302)
        self.panel(p, jr, "J = Σ ‖xᵢ − μ‖²", "jcurve", "inertia")
        hist = []
        for f in self.trace.frames[: self.index + 1]:
            if f.phase in ("km_assign", "km_update") and "inertia" in f.values:
                if not hist or f.values["inertia"] != hist[-1]:
                    hist.append(f.values["inertia"])
        total = sum(1 for f in self.trace.frames if f.phase in ("km_assign", "km_update"))
        curve(self, p, QRectF(jr.x() + 20, jr.y() + 52, jr.width() - 40, jr.height() - 86), hist, xmax=total,
              label=ui(L, "iteration"), fmt="J = {:.1f}")
