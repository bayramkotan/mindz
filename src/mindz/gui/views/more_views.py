"""Views of the convolution, word-embedding, Transformer-block, learned-attention,
beam-search, Q-learning and diffusion lessons."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen

from ...core import more_gen
from ...core.i18n import ui
from .base import Canvas, F, MF, Plot, curve, ease


def heat_grid(view, p, rect, M, *, scale=None, key="", concept="", digits=1, unit=False, labels=False,
              hl=None, hl_size=1, nanfill=None):
    """Matrix as rounded cells inside rect (cells stay square)."""
    pal = view.pal
    M = np.asarray(M, float)
    n, m = M.shape
    cell = min(rect.width() / m, rect.height() / n)
    x0 = rect.x() + (rect.width() - cell * m) / 2
    y0 = rect.y()
    sc = scale or max(1e-9, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0)
    for r in range(n):
        for c in range(m):
            v = M[r, c]
            rc = QRectF(x0 + c * cell, y0 + r * cell, cell - 1.5, cell - 1.5)
            if v == v:
                col = pal.unit(v / sc, pal.accent) if unit else pal.heat(v, sc)
            else:
                col = QColor(nanfill or pal.surface2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(rc, min(4, cell * 0.2), min(4, cell * 0.2))
            if labels and v == v and cell >= 22:
                p.setPen(view.ink_on(col))
                p.setFont(MF(cell * 0.3))
                p.drawText(rc, Qt.AlignmentFlag.AlignCenter, f"{v:.{digits}f}")
    if hl is not None:
        r, c = hl
        p.setPen(QPen(pal.accent, 2.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(x0 + c * cell - 2, y0 + r * cell - 2, cell * hl_size + 2.5, cell * hl_size + 2.5), 4, 4)
    out = QRectF(x0, y0, cell * m, cell * n)
    if key:
        view.hit(out, key, concept)
    return out, cell


# ====================================================================== convolution
class ConvView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        img = self.val("img")
        K = self.val("K")
        out = self.val("out")
        r0, c0 = fr.extra.get("r"), fr.extra.get("c")
        ir = QRectF(20, 16, 400, 470)
        self.panel(p, ir, ui(L, "input_image"))
        rect, cell = heat_grid(self, p, QRectF(ir.x() + 24, ir.y() + 48, ir.width() - 48, ir.height() - 64), img,
                               scale=1.0, key="img", concept="image_pixels", unit=True)
        if r0 is not None:
            p.setPen(QPen(pal.o, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(rect.x() + c0 * cell - 2, rect.y() + r0 * cell - 2, cell * 3 + 2.5, cell * 3 + 2.5), 6, 6)
        kr = QRectF(436, 16, 300, 470)
        self.panel(p, kr, ui(L, "filter") + " K", "K", "filter")
        if K is not None:
            heat_grid(self, p, QRectF(kr.x() + 40, kr.y() + 52, kr.width() - 80, 170), K, scale=max(1.0, float(np.abs(K).max())),
                      labels=True, digits=2 if np.abs(K).max() < 1 else 0, key="K", concept="filter")
            prod = self.val("prod")
            if prod is not None:
                p.setPen(pal.faint)
                p.setFont(F(10, QFont.Weight.DemiBold))
                p.drawText(QRectF(kr.x() + 16, kr.y() + 238, kr.width() - 32, 16), Qt.AlignmentFlag.AlignLeft, "X ⊙ K")
                heat_grid(self, p, QRectF(kr.x() + 40, kr.y() + 260, kr.width() - 80, 160), prod,
                          scale=max(1.0, float(np.abs(K).max())), labels=True, digits=1, key="prod", concept="convolution")
                p.setPen(pal.o)
                p.setFont(MF(16, QFont.Weight.DemiBold))
                p.drawText(QRectF(kr.x(), kr.bottom() - 36, kr.width(), 24), Qt.AlignmentFlag.AlignCenter,
                           f"Σ = {float(np.sum(prod)):.2f}")
        orr = QRectF(752, 16, 428, 470)
        self.panel(p, orr, ui(L, "feature_map") + " y = X ∗ K", "out", "feature_map")
        if out is not None:
            o = np.asarray(out)
            sc = max(1.0, float(np.nanmax(np.abs(o))) if np.isfinite(o).any() else 1.0)
            heat_grid(self, p, QRectF(orr.x() + 24, orr.y() + 48, orr.width() - 48, orr.height() - 64), o, scale=sc,
                      labels=True, hl=(r0, c0) if r0 is not None else None, key="out", concept="feature_map")
        br = QRectF(20, 502, 1160, 162)
        self.panel(p, br, "ReLU  →  max-pool 2×2", "post", "pooling")
        relu, pool = self.val("relu"), self.val("pool")
        if relu is not None:
            heat_grid(self, p, QRectF(br.x() + 160, br.y() + 34, 120, 120), relu, key="relu", concept="relu",
                      scale=max(1.0, float(relu.max())))
            p.setPen(pal.muted)
            p.setFont(MF(12))
            p.drawText(QRectF(br.x() + 20, br.y() + 34, 130, 120), Qt.AlignmentFlag.AlignVCenter, "max(0, y)")
        if pool is not None:
            p.setPen(pal.muted)
            p.setFont(F(20))
            p.drawText(QRectF(br.x() + 300, br.y() + 34, 60, 120), Qt.AlignmentFlag.AlignCenter, "→")
            heat_grid(self, p, QRectF(br.x() + 380, br.y() + 34, 120, 120), pool, key="pool", concept="pooling",
                      scale=max(1.0, float(pool.max())), labels=True)
        p.setPen(pal.faint)
        p.setFont(F(12))
        p.drawText(QRectF(br.x() + 540, br.y() + 34, br.width() - 560, 120),
                   Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, ui(L, "conv_note"))


# ====================================================================== word embeddings
class EmbedView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        ex = fr.extra
        tr = QRectF(20, 16, 560, 648)
        self.panel(p, tr, ui(L, "corpus_title"), "corpus", "distributional")
        sents = ex.get("sents") or []
        si, k = ex.get("si", -1), ex.get("k", -1)
        y = tr.y() + 44
        fm = QFontMetricsF(MF(12))
        limit = 15 if ph in ("em_near", "em_done") else 22
        for i, s in enumerate(sents[:limit]):
            words = s.split()
            x = tr.x() + 16
            for j, w in enumerate(words):
                tw = fm.horizontalAdvance(w) + 8
                on = i == si
                center = on and j == k
                ctx = on and k >= 0 and j != k and abs(j - k) <= 2
                if center or ctx:
                    fill = QColor(pal.accent if center else pal.raised)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(fill)
                    p.drawRoundedRect(QRectF(x - 2, y - 1, tw, 22), 5, 5)
                p.setPen(pal.accent_text if center else (pal.text if (on or ctx) else pal.muted))
                p.setFont(MF(12, QFont.Weight.DemiBold if (center or ctx) else QFont.Weight.Normal))
                p.drawText(QRectF(x + 2, y, tw, 20), Qt.AlignmentFlag.AlignVCenter, w)
                x += tw + 2
            y += 26
        if not sents:
            p.setPen(pal.faint)
            p.setFont(F(13))
            p.drawText(tr.adjusted(20, 50, -20, -20), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, "")
        top = ex.get("top")
        mr = QRectF(596, 16, 584, 648)
        if ph in ("em_window", "em_counts", "em_ppmi") and top:
            M = np.asarray(ex["M"] if ph == "em_window" else self.val("M"), float)
            self.panel(p, mr, "PPMI" if ph == "em_ppmi" else ui(L, "cooc"), "M", "ppmi" if ph == "em_ppmi" else "cooccurrence")
            grid = QRectF(mr.x() + 110, mr.y() + 110, mr.width() - 130, mr.height() - 130)
            rect, cell = heat_grid(self, p, grid, M, scale=max(1.0, float(M.max())), unit=True, labels=True, digits=0 if ph != "em_ppmi" else 1,
                                   key="M", concept="ppmi" if ph == "em_ppmi" else "cooccurrence")
            p.setFont(MF(10))
            for i, w in enumerate(top):
                p.setPen(pal.muted)
                p.drawText(QRectF(rect.x() - 100, rect.y() + i * cell, 94, cell), Qt.AlignmentFlag.AlignRight |
                           Qt.AlignmentFlag.AlignVCenter, w)
                p.save()
                p.translate(rect.x() + i * cell + cell * 0.6, rect.y() - 6)
                p.rotate(-55)
                p.drawText(QPointF(0, 0), w)
                p.restore()
        elif self.val("E2") is not None:
            self.panel(p, mr, ui(L, "word_map"), "map", "svd")
            E = np.asarray(self.val("E2"))
            vocab = meta["vocab"]
            lim = float(np.abs(E).max()) * 1.12 or 1.0
            pr = QRectF(mr.x() + 30, mr.y() + 44, mr.width() - 60, mr.height() - 64)
            pl = Plot(pr, -lim, lim, -lim, lim)
            a = ease(self.progress) if ph == "em_svd" else 1.0
            word = ex.get("word")
            near = [w for w, _ in ex.get("near", [])]
            if word and ph in ("em_near", "em_done"):
                c0 = pl.pt(*(E[vocab.index(word)] * a))
                for w in near:
                    q = pl.pt(*E[vocab.index(w)])
                    p.setPen(QPen(pal.accent, 1.6, Qt.PenStyle.DashLine))
                    p.drawLine(c0, q)
            fm2 = QFontMetricsF(MF(11))
            taken: list[QRectF] = []
            order = sorted(range(len(vocab)), key=lambda i: (vocab[i] != word, vocab[i] not in near))
            for i in order:
                w = vocab[i]
                q = pl.pt(*(E[i] * a))
                on = w == word
                nb = w in near
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.accent if on else (pal.pos if nb else pal.h))
                p.drawEllipse(q, 6 if on else 4, 6 if on else 4)
                self.hit(QRectF(q.x() - 6, q.y() - 6, 12, 12), "w", "word_vectors")
                tw = fm2.horizontalAdvance(w) + 6
                for dx, dy in ((7, -9), (-7 - tw, -9), (-tw / 2, -24), (-tw / 2, 6)):
                    box = QRectF(q.x() + dx, q.y() + dy, tw, 18)
                    if not any(box.intersects(o) for o in taken):
                        taken.append(box)
                        p.setPen(pal.text if (on or nb) else pal.muted)
                        p.setFont(MF(12 if on else 11, QFont.Weight.Bold if on else QFont.Weight.Normal))
                        p.drawText(box, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, w)
                        break
            if near and ph in ("em_near", "em_done"):
                y0 = tr.bottom() - 30 - 24 * len(ex["near"][:5])
                p.setPen(pal.faint)
                p.setFont(F(10, QFont.Weight.DemiBold))
                p.drawText(QRectF(tr.x() + 20, y0 - 26, 300, 16), Qt.AlignmentFlag.AlignLeft, f"cos(\"{word}\", ·)")
                for k2, (w, s) in enumerate(ex["near"][:5]):
                    yy = y0 + k2 * 24
                    p.setPen(pal.text)
                    p.setFont(MF(12))
                    p.drawText(QRectF(tr.x() + 20, yy, 120, 20), Qt.AlignmentFlag.AlignVCenter, w)
                    mr2 = tr
                    track = QRectF(mr2.x() + 150, yy + 6, 260, 8)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(pal.surface2)
                    p.drawRoundedRect(track, 3, 3)
                    p.setBrush(pal.pos)
                    p.drawRoundedRect(QRectF(track.x(), track.y(), track.width() * max(0.0, s), 8), 3, 3)
                    p.setPen(pal.muted)
                    p.drawText(QRectF(track.right() + 8, yy, 60, 20), Qt.AlignmentFlag.AlignVCenter, f"{s:.2f}")
                    self.hit(QRectF(tr.x() + 16, yy, 460, 20), "cos", "cosine")
        else:
            self.panel(p, mr, "")


# ====================================================================== Transformer block
class BlockView(Canvas):
    STAGES = [("X", "X", "embedding"), ("M", "MHA", "multi_head"), ("R1", "+", "residual_conn"), ("N1", "LN", "layer_norm"),
              ("F2", "FFN", "ffn"), ("R2", "+", "residual_conn"), ("OUT", "LN", "layer_norm")]

    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        words = meta["words"]
        n = len(words)
        hr = QRectF(20, 16, 1160, 300)
        self.panel(p, hr, ui(L, "heads"), "", "")
        names = [ui(L, "head_who"), ui(L, "head_belongs"), ui(L, "head_pos")]
        hw = (hr.width() - 40) / 3
        for h in range(3):
            A = self.val(f"A{h}")
            box = QRectF(hr.x() + 20 + h * hw, hr.y() + 36, hw - 16, hr.height() - 50)
            on = f"A{h}" in fr.active
            p.setPen(QPen(pal.accent if on else pal.line, 1.4 if on else 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(box, 10, 10)
            p.setPen(pal.accent if on else pal.muted)
            p.setFont(F(12, QFont.Weight.DemiBold))
            p.drawText(QRectF(box.x() + 12, box.y() + 6, box.width() - 24, 18), Qt.AlignmentFlag.AlignLeft,
                       f"head {h + 1} · {names[h]}")
            grid = QRectF(box.x() + 78, box.y() + 34, box.width() - 92, box.height() - 44)
            M = np.asarray(A) if A is not None else np.full((n, n), np.nan)
            rect, cell = heat_grid(self, p, grid, M, scale=1.0, unit=True, key=f"A{h}", concept="multi_head",
                                   labels=False)
            p.setFont(MF(9))
            for i, w in enumerate(words):
                p.setPen(pal.muted)
                p.drawText(QRectF(rect.x() - 72, rect.y() + i * cell, 68, cell), Qt.AlignmentFlag.AlignRight |
                           Qt.AlignmentFlag.AlignVCenter, w[:9])
        pr = QRectF(20, 332, 1160, 332)
        self.panel(p, pr, ui(L, "block_flow"), "", "")
        sw = (pr.width() - 40) / len(self.STAGES)
        p.setFont(MF(9))
        for k, (key, label, concept) in enumerate(self.STAGES):
            M = self.val(key)
            box = QRectF(pr.x() + 20 + k * sw, pr.y() + 40, sw - 22, pr.height() - 56)
            on = key in fr.active
            p.setPen(QPen(pal.accent if on else pal.line, 1.6 if on else 1))
            p.setBrush(pal.raised if on else pal.surface2)
            p.drawRoundedRect(box, 10, 10)
            p.setPen(pal.accent if on else pal.text)
            p.setFont(MF(13, QFont.Weight.Bold))
            p.drawText(QRectF(box.x(), box.y() + 6, box.width(), 20), Qt.AlignmentFlag.AlignCenter, label)
            if M is not None:
                heat_grid(self, p, QRectF(box.x() + 8, box.y() + 34, box.width() - 16, box.height() - 44), M,
                          key=key, concept=concept)
            else:
                self.hit(box, key, concept)
            if k < len(self.STAGES) - 1:
                a = QPointF(box.right() + 2, box.center().y())
                b = QPointF(box.right() + 20, box.center().y())
                self.wire(p, [(a.x(), a.y()), (b.x(), b.y())], "flow", pal.wire_on if on else pal.wire, width=2)
        # residual arcs
        for (s, e, key) in ((0, 2, "res1"), (3, 5, "res2")):
            x0 = pr.x() + 20 + s * sw + (sw - 22) / 2
            x1 = pr.x() + 20 + e * sw + (sw - 22) / 2
            yb = pr.bottom() - 8
            on = key in fr.wires
            path = QPainterPath(QPointF(x0, pr.y() + pr.height() - 16))
            path.cubicTo(QPointF(x0, yb + 2), QPointF(x1, yb + 2), QPointF(x1, pr.y() + pr.height() - 16))
            p.setPen(QPen(pal.o if on else pal.line2, 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)


def cell_ok(grid: QRectF, n: int) -> bool:
    return min(grid.width(), grid.height()) / max(1, n) >= 22


# ====================================================================== learned attention
class LearnAttnView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        T, Q, Vv, y = self.val("T"), self.val("Q"), self.val("Vv"), self.val("y")
        a, pred = self.val("a"), self.val("pred")
        ex = QRectF(20, 16, 700, 330)
        self.panel(p, ex, ui(L, "one_example"), "ex", "learned_attention")
        shapes = ["●", "▲", "■", "◆"]
        q = int(Q)
        qr = QRectF(ex.x() + 24, ex.y() + 60, 110, 110)
        p.setPen(QPen(pal.accent, 2))
        p.setBrush(pal.raised)
        p.drawRoundedRect(qr, 14, 14)
        p.setPen(pal.cat(q))
        p.setFont(F(40))
        p.drawText(qr, Qt.AlignmentFlag.AlignCenter, shapes[q])
        p.setPen(pal.muted)
        p.setFont(F(11))
        p.drawText(QRectF(qr.x(), qr.bottom() + 6, qr.width(), 16), Qt.AlignmentFlag.AlignCenter, "query")
        self.hit(qr, "query", "query")
        iw = (ex.width() - 200) / meta["seq"]
        for j in range(meta["seq"]):
            r = QRectF(ex.x() + 170 + j * iw, ex.y() + 60, iw - 14, 110)
            t = int(T[j])
            match = t == q
            p.setPen(QPen(pal.good if match else pal.line, 1.6 if match else 1))
            p.setBrush(pal.surface2)
            p.drawRoundedRect(r, 12, 12)
            p.setPen(pal.cat(t))
            p.setFont(F(30))
            p.drawText(QRectF(r.x(), r.y() + 6, r.width(), 60), Qt.AlignmentFlag.AlignCenter, shapes[t])
            p.setPen(pal.text)
            p.setFont(MF(15, QFont.Weight.DemiBold))
            p.drawText(QRectF(r.x(), r.y() + 66, r.width(), 30), Qt.AlignmentFlag.AlignCenter, f"{Vv[j]:+.2f}")
            self.hit(r, "item", "key")
            if a is not None:
                aj = float(a[j])
                bar = QRectF(r.x(), r.bottom() + 12, r.width(), 14)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(pal.surface2)
                p.drawRoundedRect(bar, 5, 5)
                p.setBrush(pal.accent)
                p.drawRoundedRect(QRectF(bar.x(), bar.y(), bar.width() * aj, 14), 5, 5)
                p.setPen(pal.muted)
                p.setFont(MF(11))
                p.drawText(QRectF(r.x(), bar.bottom() + 4, r.width(), 16), Qt.AlignmentFlag.AlignCenter, f"a = {aj:.2f}")
                self.hit(QRectF(r.x(), bar.y(), r.width(), 36), "a", "attention_weights")
        if pred is not None:
            p.setPen(pal.text)
            p.setFont(MF(15, QFont.Weight.DemiBold))
            p.drawText(QRectF(ex.x() + 24, ex.bottom() - 44, ex.width() - 48, 26), Qt.AlignmentFlag.AlignLeft,
                       f"ŷ = Σ aⱼ·vⱼ = {float(pred):+.3f}     y = {float(y):+.2f}")
        sr = QRectF(736, 16, 444, 470)
        self.panel(p, sr, "W_Q · W_Kᵀ / √d", "S", "query_key_match")
        S = self.val("S")
        if S is not None:
            g = QRectF(sr.x() + 70, sr.y() + 80, sr.width() - 100, sr.width() - 100)
            rect, cell = heat_grid(self, p, g, S, scale=max(1.0, float(np.abs(S).max())), labels=True, key="S",
                                   concept="query_key_match")
            p.setFont(F(18))
            for i in range(4):
                p.setPen(pal.cat(i))
                p.drawText(QRectF(rect.x() - 40, rect.y() + i * cell, 32, cell), Qt.AlignmentFlag.AlignCenter, shapes[i])
                p.drawText(QRectF(rect.x() + i * cell, rect.y() - 36, cell, 32), Qt.AlignmentFlag.AlignCenter, shapes[i])
            p.setPen(pal.faint)
            p.setFont(F(11))
            p.drawText(QRectF(sr.x() + 16, rect.bottom() + 10, sr.width() - 32, 40), Qt.AlignmentFlag.AlignCenter |
                       Qt.TextFlag.TextWordWrap, ui(L, "qk_note"))
        lr = QRectF(20, 362, 700, 302)
        self.panel(p, lr, ui(L, "loss_curve") + " · MSE", "loss", "learned_attention")
        curve(self, p, QRectF(lr.x() + 20, lr.y() + 50, lr.width() - 40, lr.height() - 84), self.val("losses"),
              xmax=self.trace.frames[-1].t, label=ui(L, "epoch"), fmt="L = {:.4f}")
        acc = self.val("acc")
        if acc is not None:
            p.setPen(pal.good)
            p.setFont(MF(12, QFont.Weight.DemiBold))
            p.drawText(QRectF(lr.x() + 16, lr.y() + 10, lr.width() - 32, 18), Qt.AlignmentFlag.AlignRight,
                       f"{ui(L, 'accuracy')} {float(acc) * 100:.0f}%")
        nr = QRectF(736, 502, 444, 162)
        self.panel(p, nr, "η = %g" % meta["lr"], "", "learning_rate")
        p.setPen(pal.muted)
        p.setFont(F(12))
        p.drawText(nr.adjusted(18, 36, -18, -12), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                   ui(L, "learnattn_note"))


# ====================================================================== beam search
class BeamView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        ex = fr.extra
        tree = ex["tree"]
        step = ex.get("step", 0)
        tr = QRectF(20, 16, 1160, 480)
        self.panel(p, tr, ui(L, "beam_tree") + f" · B = {meta['B']}", "tree", "beam_search")
        steps = max(n["step"] for n in tree) + 1
        sw = (tr.width() - 60) / max(1, meta["length"] + 1)
        cols: dict[int, list[int]] = {}
        for i, nd in enumerate(tree):
            cols.setdefault(nd["step"], []).append(i)
        pos = {}
        for s, idxs in cols.items():
            idxs.sort(key=lambda i: -tree[i]["score"])
            rh = min(46.0, (tr.height() - 70) / max(1, len(idxs)))
            for k, i in enumerate(idxs):
                pos[i] = QRectF(tr.x() + 20 + s * sw, tr.y() + 44 + k * rh, sw - 18, rh - 6)
        for i, nd in enumerate(tree):
            if nd["parent"] >= 0 and nd["parent"] in pos:
                a, b = pos[nd["parent"]], pos[i]
                col = QColor(pal.accent if nd["kept"] else pal.line2)
                if not nd["kept"]:
                    col.setAlphaF(0.5)
                p.setPen(QPen(col, 1.8 if nd["kept"] else 1))
                path = QPainterPath(QPointF(a.right(), a.center().y()))
                path.cubicTo(QPointF(a.right() + 14, a.center().y()), QPointF(b.x() - 14, b.center().y()),
                             QPointF(b.x(), b.center().y()))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
        best_text = ex.get("best", "")
        for i, nd in enumerate(tree):
            r = pos[i]
            fresh = nd["step"] == step and ph == "bm_expand"
            kept = nd["kept"]
            on_best = ph == "bm_done" and best_text.startswith(" ".join(nd["text"])) and kept
            fill = QColor(pal.accent) if on_best else (QColor(pal.raised) if kept else QColor(pal.surface2))
            p.setPen(QPen(pal.accent, 1.4) if (kept and not on_best) else QPen(pal.line, 1))
            p.setBrush(fill)
            p.drawRoundedRect(r, 7, 7)
            p.setPen(self.ink_on(fill) if on_best else (pal.text if kept or fresh else pal.faint))
            p.setFont(MF(min(12.0, r.height() * 0.36), QFont.Weight.DemiBold if kept else QFont.Weight.Normal))
            p.drawText(QRectF(r.x() + 6, r.y(), r.width() - 12, r.height()), Qt.AlignmentFlag.AlignVCenter |
                       Qt.AlignmentFlag.AlignLeft, nd["text"][-1])
            p.setFont(MF(min(10.0, r.height() * 0.3)))
            p.drawText(QRectF(r.x() + 6, r.y(), r.width() - 12, r.height()), Qt.AlignmentFlag.AlignVCenter |
                       Qt.AlignmentFlag.AlignRight, f"{nd['score']:.2f}")
            self.hit(r, "node", "beam_prune" if kept else "beam_expand")
        cr = QRectF(20, 512, 1160, 152)
        self.panel(p, cr, ui(L, "beam_vs_greedy"), "cmp", "greedy")
        g = " ".join(ex.get("greedy", []))
        rows = [(ui(L, "greedy_label"), g, f"{ex.get('gs', 0):.2f}", pal.h)]
        if ph == "bm_done" or ph == "bm_prune":
            rows.append((f"beam (B = {meta['B']})", ex.get("best", ""), ex.get("bs", ""), pal.accent))
        for k, (name, text, sc, col) in enumerate(rows):
            yy = cr.y() + 44 + k * 46
            p.setPen(col)
            p.setFont(F(13, QFont.Weight.DemiBold))
            p.drawText(QRectF(cr.x() + 20, yy, 170, 36), Qt.AlignmentFlag.AlignVCenter, name)
            p.setPen(pal.text)
            p.setFont(MF(15))
            p.drawText(QRectF(cr.x() + 200, yy, cr.width() - 380, 36), Qt.AlignmentFlag.AlignVCenter, text)
            p.setPen(pal.muted)
            p.setFont(MF(13, QFont.Weight.DemiBold))
            p.drawText(QRectF(cr.right() - 180, yy, 160, 36), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       f"log P = {sc}")


# ====================================================================== Q-learning
class QLearnView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        ex = fr.extra
        Q = np.asarray(self.val("Q"))
        gr = QRectF(20, 16, 648, 648)
        self.panel(p, gr, "")
        N = more_gen.N
        side = gr.height() - 60
        cell = side / N
        x0, y0 = gr.x() + (gr.width() - side) / 2, gr.y() + 30
        vmax = max(0.3, float(np.abs(Q).max()))
        for r in range(N):
            for c in range(N):
                rc = QRectF(x0 + c * cell, y0 + r * cell, cell - 4, cell - 4)
                s = (r, c)
                if s == more_gen.GOAL:
                    fill = QColor(pal.good)
                    fill.setAlphaF(0.85)
                elif s in more_gen.PITS:
                    fill = QColor(pal.bad)
                    fill.setAlphaF(0.75)
                else:
                    fill = pal.heat(float(Q[r, c].max()), vmax) if np.any(Q[r, c]) else QColor(pal.surface2)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(fill)
                p.drawRoundedRect(rc, 10, 10)
                concept = "reward" if (s == more_gen.GOAL or s in more_gen.PITS) else "q_value"
                self.hit(rc, f"cell:{r},{c}", concept)
                if s == more_gen.GOAL or s in more_gen.PITS:
                    p.setPen(self.ink_on(fill))
                    p.setFont(MF(16, QFont.Weight.Bold))
                    p.drawText(rc, Qt.AlignmentFlag.AlignCenter, "+1" if s == more_gen.GOAL else "−1")
                    continue
                # four Q values as small numbers at the edges, best one as an arrow
                if np.any(Q[r, c]):
                    p.setFont(MF(9))
                    p.setPen(self.ink_on(fill))
                    cx, cy = rc.center().x(), rc.center().y()
                    offs = [(0, -cell * 0.34), (cell * 0.32, 0), (0, cell * 0.34), (-cell * 0.32, 0)]
                    for a, (dx, dy) in enumerate(offs):
                        p.drawText(QRectF(cx + dx - 24, cy + dy - 8, 48, 16), Qt.AlignmentFlag.AlignCenter, f"{Q[r, c, a]:.2f}")
                    if "policy" in fr.active:
                        a = int(np.argmax(Q[r, c]))
                        p.setPen(self.ink_on(fill))
                        p.setFont(F(22, QFont.Weight.Bold))
                        p.drawText(rc, Qt.AlignmentFlag.AlignCenter, more_gen.ARROWS[a])
        if (more_gen.START[0], more_gen.START[1]):
            sr = QRectF(x0 + more_gen.START[1] * cell, y0 + more_gen.START[0] * cell, cell - 4, cell - 4)
            p.setPen(QPen(pal.accent, 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(sr.adjusted(3, 3, -3, -3), 8, 8)
        path = ex.get("path") or []
        if path:
            pts = [QPointF(x0 + c * cell + cell / 2 - 2, y0 + r * cell + cell / 2 - 2) for r, c in path]
            pp = QPainterPath(pts[0])
            for q in pts[1:]:
                pp.lineTo(q)
            col = QColor(pal.accent)
            col.setAlphaF(0.85)
            p.setPen(QPen(col, 4 if ph == "ql_done" else 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                          Qt.PenJoinStyle.RoundJoin))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(pp)
        s = ex.get("s")
        if s is not None:
            c0 = QPointF(x0 + s[1] * cell + cell / 2 - 2, y0 + s[0] * cell + cell / 2 - 2)
            if ph == "ql_step" and ex.get("s2") is not None:
                s2 = ex["s2"]
                c1 = QPointF(x0 + s2[1] * cell + cell / 2 - 2, y0 + s2[0] * cell + cell / 2 - 2)
                e = ease(self.progress)
                c0 = QPointF(c0.x() + (c1.x() - c0.x()) * e, c0.y() + (c1.y() - c0.y()) * e)
            self.glow(p, c0, 30, pal.accent, 0.6)
            p.setPen(QPen(pal.bg, 2))
            p.setBrush(pal.accent)
            p.drawEllipse(c0, 14, 14)
            self.hit(QRectF(c0.x() - 14, c0.y() - 14, 28, 28), "agent", "agent")
        ir = QRectF(684, 16, 496, 300)
        self.panel(p, ir, ui(L, "agent_step"), "step", "q_update")
        if ph == "ql_step":
            rows = [(ui(L, "state"), str(ex["s"])), (ui(L, "action"), f"{ex['a']}  ({ui(L, ex['kind'])})"),
                    (ui(L, "reward"), ex["r"]), (ui(L, "next_state"), str(ex["s2"])), ("Q(s, a)", ex["q"])]
            for k, (name, val) in enumerate(rows):
                yy = ir.y() + 46 + k * 46
                p.setPen(pal.muted)
                p.setFont(F(12))
                p.drawText(QRectF(ir.x() + 20, yy, 180, 36), Qt.AlignmentFlag.AlignVCenter, name)
                p.setPen(pal.accent if k == 4 else pal.text)
                p.setFont(MF(15, QFont.Weight.DemiBold))
                p.drawText(QRectF(ir.x() + 200, yy, ir.width() - 220, 36), Qt.AlignmentFlag.AlignVCenter, val)
        else:
            p.setPen(pal.muted)
            p.setFont(F(12))
            p.drawText(ir.adjusted(20, 46, -20, -16), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                       ui(L, "ql_note", eps=f"{meta['eps']:g}"))
        rr = QRectF(684, 332, 496, 332)
        self.panel(p, rr, ui(L, "returns"), "ret", "episode")
        ret = self.val("ret")
        if ret is not None:
            vals = np.asarray(ret, float)
            if len(vals) >= 5:
                k = min(10, len(vals))
                vals = np.convolve(vals, np.ones(k) / k, mode="valid")
            shifted = vals - min(0.0, float(vals.min()))
            curve(self, p, QRectF(rr.x() + 20, rr.y() + 54, rr.width() - 40, rr.height() - 90), shifted,
                  xmax=None, label=ui(L, "episode_axis"), fmt="{:.2f}")
            p.setPen(pal.text)
            p.setFont(MF(12, QFont.Weight.DemiBold))
            p.drawText(QRectF(rr.x() + 20, rr.y() + 32, rr.width() - 40, 16), Qt.AlignmentFlag.AlignRight,
                       f"G = {float(np.asarray(ret)[-1]):+.2f}")


# ====================================================================== diffusion
class DiffusionView(Canvas):
    def draw(self, p: QPainter) -> None:
        pal, fr, L, meta = self.pal, self.frame, self.lang, self.trace.meta
        ph = fr.phase
        x = np.asarray(self.val("x"))
        x0h = self.val("x0hat")
        main = QRectF(20, 16, 760, 648)
        self.panel(p, main, ui(L, "samples") if ph in ("df_noise", "df_reverse", "df_done") else ui(L, "training_data"))
        if meta["images"]:
            n = len(x)
            colsn = 3 if n > 4 else n
            rows = math.ceil(n / colsn)
            size = min((main.width() - 60) / colsn, (main.height() - 80) / rows) - 16
            for i in range(n):
                r, c = divmod(i, colsn)
                rect = QRectF(main.x() + 30 + c * (size + 16), main.y() + 50 + r * (size + 16), size, size)
                img = np.asarray(x[i]).reshape(12, 12)
                heat_grid(self, p, rect, (img + 1) / 2, scale=1.0, unit=True, key="x", concept="generative",
                          nanfill=pal.surface2)
        else:
            lim = 3.2
            side = min(main.width() - 60, main.height() - 60)
            pr = QRectF(main.x() + (main.width() - side) / 2, main.y() + 34, side, side)
            pl = Plot(pr, -lim, lim, -lim, lim)
            self.data_plot = pl
            p.setPen(QPen(pal.line, 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(pr, 8, 8)
            p.save()
            p.setClipRect(pr)
            if x0h is not None and ph == "df_reverse":
                for pt in np.asarray(x0h):
                    if pt[0] == pt[0]:
                        q = pl.pt(*pt)
                        c = QColor(pal.pos)
                        c.setAlphaF(0.75)
                        p.setPen(Qt.PenStyle.NoPen)
                        p.setBrush(c)
                        p.drawEllipse(q, 2.6, 2.6)
            col = pal.accent if ph in ("df_noise", "df_reverse", "df_done") else pal.h
            for pt in x:
                q = pl.pt(*pt)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawEllipse(q, 2.8, 2.8)
            p.restore()
            self.hit(pr, "x", "forward_diffusion" if ph == "df_forward" else "generative")
        # schedule
        sr = QRectF(796, 16, 384, 330)
        self.panel(p, sr, ui(L, "noise_schedule"), "sched", "noise_schedule")
        ab = np.asarray(meta["ab"])
        Tn = len(ab) - 1
        pr2 = QRectF(sr.x() + 44, sr.y() + 46, sr.width() - 70, sr.height() - 90)
        pl2 = Plot(pr2, 0, Tn, 0, 1.02)
        pl2.axes(p, pal, ticks_x=(0, Tn // 2, Tn), ticks_y=(0, 0.5, 1), label_x="t", label_y="")
        for arr, col, lab in ((np.sqrt(ab), pal.h, "√ᾱ"), (np.sqrt(1 - ab), pal.pos, "√(1−ᾱ)")):
            path = QPainterPath()
            for t, v in enumerate(arr):
                q = pl2.pt(t, v)
                path.moveTo(q) if t == 0 else path.lineTo(q)
            p.setPen(QPen(col, 2.2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        p.setFont(MF(11, QFont.Weight.DemiBold))
        p.setPen(pal.h)
        p.drawText(QRectF(pr2.x() + 6, pr2.bottom() + 20, 120, 16), Qt.AlignmentFlag.AlignLeft, "√ᾱ_t  " + ui(L, "signal"))
        p.setPen(pal.pos)
        p.drawText(QRectF(pr2.x() + 160, pr2.bottom() + 20, 160, 16), Qt.AlignmentFlag.AlignLeft, "√(1−ᾱ_t)  " + ui(L, "noise_word"))
        t = fr.extra.get("tt", 0)
        q = pl2.pt(t, 1.0)
        p.setPen(QPen(pal.accent, 2))
        p.drawLine(QPointF(q.x(), pr2.top()), QPointF(q.x(), pr2.bottom()))
        p.setPen(pal.accent)
        p.setFont(MF(12, QFont.Weight.Bold))
        p.drawText(QRectF(q.x() - 30, pr2.top() - 18, 60, 16), Qt.AlignmentFlag.AlignCenter, f"t = {t}")
        dr = QRectF(796, 362, 384, 302)
        self.panel(p, dr, "", "", "")
        p.setPen(pal.muted)
        p.setFont(F(12))
        key = "diff_note_fwd" if ph in ("df_data", "df_forward") else "diff_note_rev"
        p.drawText(dr.adjusted(18, 18, -18, -16), Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, ui(L, key))
