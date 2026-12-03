"""Self-attention: the sentence with arcs to the words the current word looks at,
the embedding and Q, K, V matrices, the attention map and the outputs."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from ...core import lexicon
from ...core.i18n import ui
from .base import Canvas, F, MF


class AttentionView(Canvas):
    def _mat(self, p, x, y, cell, M, title, key, concept, headers=None, rowhl=None, digits=1, scale=None):
        pal = self.pal
        M = np.asarray(M, float)
        n, m = M.shape
        sc = scale or max(1e-9, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0)
        on = key in self.frame.active
        p.setPen(pal.accent if on else pal.muted)
        p.setFont(MF(13, QFont.Weight.Bold))
        p.drawText(QRectF(x - 2, y - 56, 40, 18), Qt.AlignmentFlag.AlignLeft, title)
        if headers:
            p.setFont(MF(9))
            p.setPen(pal.faint)
            for c, h in enumerate(headers[:m]):
                p.save()
                p.translate(x + c * cell + cell * 0.55, y - 4)
                p.rotate(-50)
                p.drawText(QPointF(0, 0), h)
                p.restore()
        for r in range(n):
            for c in range(m):
                v = M[r, c]
                rc = QRectF(x + c * cell, y + r * cell, cell - 2, cell - 2)
                col = pal.heat(v, sc) if v == v else QColor(pal.surface2)
                p.setPen(QPen(pal.accent, 1.6) if rowhl == r else Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(rc, 3, 3)
                if v == v and cell >= 18 and abs(v) >= 0.05:
                    p.setPen(self.ink_on(col))
                    p.setFont(MF(cell * 0.34))
                    txt = f"{v:.{digits}f}".replace("0.", ".")
                    p.drawText(rc, Qt.AlignmentFlag.AlignCenter, txt)
        rect = QRectF(x, y, m * cell, n * cell)
        if on:
            p.setPen(QPen(pal.accent, 1.4, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(rect.adjusted(-4, -4, 2, 2), 6, 6)
        self.hit(rect, key, concept)
        return rect

    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        words = meta["words"]
        guessed = fr.extra.get("guessed", [False] * len(words))
        n = len(words)
        i = fr.t if 0 <= fr.t < n else None
        A = self.val("A")
        S = self.val("S")
        lang = meta.get("lang", "en")

        # ---------------- sentence and arcs
        top = QRectF(20, 16, 1160, 214)
        self.panel(p, top, "")
        fm = QFontMetricsF(MF(16, QFont.Weight.DemiBold))
        widths = [fm.horizontalAdvance(w) + 26 for w in words]
        total = sum(widths) + 12 * (n - 1)
        scale = min(1.0, (top.width() - 60) / total)
        x = top.x() + (top.width() - total * scale) / 2
        y = top.bottom() - 62
        centers = []
        rects = []
        for k, w in enumerate(words):
            ww = widths[k] * scale
            rects.append(QRectF(x, y, ww, 38))
            centers.append(QPointF(x + ww / 2, y))
            x += ww + 12 * scale
        # arcs
        rows = []
        if A is not None:
            Am = np.asarray(A)
            if i is not None and ph in ("at_softmax", "at_mix"):
                rows = [i]
            elif ph == "at_done":
                rows = list(range(n))
        for r in rows:
            row = np.asarray(A)[r]
            for j in range(n):
                a = float(row[j])
                if not (a == a) or a < 0.06 or j == r:
                    continue
                c1, c2 = centers[r], centers[j]
                h = min(150.0, 28 + abs(c1.x() - c2.x()) * 0.42)
                path = QPainterPath(QPointF(c1.x(), c1.y() - 2))
                path.cubicTo(QPointF(c1.x(), c1.y() - h), QPointF(c2.x(), c2.y() - h), QPointF(c2.x(), c2.y() - 2))
                col = QColor(pal.accent if len(rows) == 1 else pal.cat(r))
                col.setAlphaF(min(1.0, 0.25 + a) * (0.55 if len(rows) > 1 else 1.0))
                p.setPen(QPen(col, 1 + 9 * a, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                if len(rows) == 1 and a >= 0.08:
                    p.setPen(pal.text)
                    p.setFont(MF(12, QFont.Weight.DemiBold))
                    side = 1 if c2.x() < c1.x() else -1
                    p.drawText(QRectF(c2.x() - 30 + side * 24, c2.y() - 26, 60, 16), Qt.AlignmentFlag.AlignCenter,
                               f"{a * 100:.0f}%")
        for k, (w, rc) in enumerate(zip(words, rects)):
            cur = k == i
            fill = QColor(pal.accent) if cur else QColor(pal.surface2)
            self.chip(p, rc, w, fill, self.ink_on(fill) if cur else pal.text, border=None if cur else pal.line,
                      size=16 * max(0.7, scale), weight=QFont.Weight.DemiBold, radius=9)
            if guessed[k]:
                p.setPen(pal.o)
                p.setFont(MF(10, QFont.Weight.Bold))
                p.drawText(QRectF(rc.right() - 12, rc.y() - 12, 14, 14), Qt.AlignmentFlag.AlignCenter, "?")
            p.setPen(pal.faint)
            p.setFont(MF(10))
            p.drawText(QRectF(rc.x(), rc.bottom() + 3, rc.width(), 14), Qt.AlignmentFlag.AlignCenter, str(k))
            self.hit(rc, "word", "embedding" if ph in ("at_embed",) else "self_attention")

        # ---------------- matrices: X and Q on top, K and V below
        mr = QRectF(20, 246, 600, 418)
        self.panel(p, mr, "")
        feats = lexicon.FEATURES[lang if lang in lexicon.FEATURES else "en"]
        qk = lexicon.QK_CHANNELS[lang if lang in lexicon.QK_CHANNELS else "en"]
        vch = lexicon.V_CHANNELS[lang if lang in lexicon.V_CHANNELS else "en"]
        head = 58
        names_w = 62
        two_rows = max(9.0, min(26.0, (mr.height() - 2 * head - 30) / (2 * max(1, n)),
                                (mr.width() - names_w - 34 - 20) / 14))
        one_row = max(9.0, min(26.0, (mr.height() - head - 30) / max(1, n),
                               (mr.width() - names_w - 3 * 34 - 20) / 24))
        if two_rows >= one_row:
            cell = two_rows
            blocks = [[("E", "X", "embedding", feats, 1.0), ("Q", "Q", "query", qk, None)],
                      [("K", "K", "key", qk, None), ("V", "V", "value", vch, 1.0)]]
        else:
            cell = one_row
            blocks = [[("E", "X", "embedding", feats, 1.0), ("Q", "Q", "query", qk, None),
                       ("K", "K", "key", qk, None), ("V", "V", "value", vch, 1.0)]]
        for row, items in enumerate(blocks):
            y0 = mr.y() + 14 + head + row * (n * cell + head + 8)
            p.setFont(MF(10))
            for r, w in enumerate(words):
                p.setPen(pal.accent if r == i else pal.muted)
                p.drawText(QRectF(mr.x() + 4, y0 + r * cell, names_w - 6, cell - 2),
                           Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, w[:8])
            x = mr.x() + names_w
            for key, title, concept, hdr, sc in items:
                M = self.val(key)
                if M is None:
                    M = np.full((n, 6 if key != "V" else 4), np.nan)
                rr = self._mat(p, x, y0, cell, M, title, key, concept, hdr,
                               rowhl=i if key in ("E", "Q") else None, scale=sc)
                x = rr.right() + 34

        # ---------------- attention map
        ar = QRectF(636, 246, 330, 418)
        self.panel(p, ar, ui(L, "weights_a") if ph != "at_score" else ui(L, "scores"))
        c2 = min(26.0, (ar.width() - 90) / max(1, n), (ar.height() - 120) / max(1, n))
        ax, ay = ar.x() + 76, ar.y() + 96
        p.setFont(MF(10))
        for k, w in enumerate(words):
            p.setPen(pal.accent if k == i else pal.muted)
            p.drawText(QRectF(ar.x() + 6, ay + k * c2, 66, c2), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, w[:8])
            p.save()
            p.translate(ax + k * c2 + c2 * 0.6, ay - 6)
            p.rotate(-55)
            p.setPen(pal.muted)
            p.drawText(QPointF(0, 0), w[:8])
            p.restore()
        Am = np.asarray(A) if A is not None else np.full((n, n), np.nan)
        Sm = np.asarray(S) if S is not None else np.full((n, n), np.nan)
        causal = meta.get("causal")
        for r in range(n):
            for c in range(n):
                rc = QRectF(ax + c * c2, ay + r * c2, c2 - 2, c2 - 2)
                if causal and c > r:
                    p.setPen(QPen(pal.line, 1))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRoundedRect(rc, 3, 3)
                    p.drawLine(rc.topRight(), rc.bottomLeft())
                    continue
                show_s = ph == "at_score" and r == i
                v = Sm[r, c] if show_s else Am[r, c]
                if v == v:
                    col = pal.heat(v, 4.0) if show_s else pal.unit(v, pal.accent)
                else:
                    col = QColor(pal.surface2)
                p.setPen(QPen(pal.text, 1.4) if r == i else Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawRoundedRect(rc, 3, 3)
                if v == v and c2 >= 20 and (show_s or v >= 0.1):
                    p.setPen(self.ink_on(col))
                    p.setFont(MF(c2 * 0.34))
                    p.drawText(rc, Qt.AlignmentFlag.AlignCenter, f"{v:.1f}" if show_s else f"{v * 100:.0f}")
        amap = QRectF(ax, ay, n * c2, n * c2)
        self.hit(amap, "A", "causal_mask" if causal else ("attention_scores" if ph == "at_score" else "attention_weights"))
        p.setPen(pal.faint)
        p.setFont(MF(10))
        p.drawText(QRectF(ar.x() + 10, ar.bottom() - 26, ar.width() - 20, 16), Qt.AlignmentFlag.AlignCenter,
                   "softmax(q·kᵀ / √6)" if ph != "at_score" else "q·kᵀ / √6")

        # ---------------- outputs
        orr = QRectF(982, 246, 198, 418)
        self.panel(p, orr, ui(L, "output_o"))
        O = self.val("O")
        if O is None:
            O = np.full((n, 4), np.nan)
        c3 = min(30.0, (orr.width() - 30) / 4, (orr.height() - 120) / max(1, n))
        self._mat(p, orr.x() + 16, ar.y() + 96, c3, O, "", "O", "attention_mix", vch, rowhl=i, digits=2, scale=1.0)
